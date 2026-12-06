"""Load a private prepared cohort and verify the held-out rows of local fits."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


class Study:
    def __init__(self, args):
        self.ds = args.dataset
        self.fits = args.fits / self.ds
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.seeds = args.seeds
        self.input_hash=digest(args.cohort)
        self.checked=set()
        with np.load(args.cohort, allow_pickle=False) as f:
            self.raw = np.asarray(f["edges"], dtype=np.float32)
            self.y = f["labels"].astype(int).ravel()
            self.site = f["sites"].astype(str).ravel()
        if self.raw.ndim != 2 or len(self.raw) != len(self.y) or len(self.y) != len(self.site):
            raise ValueError("Cohort arrays must be aligned and edges must be two-dimensional")
        self.sites = np.unique(self.site)
        if not np.isfinite(self.raw).all() or any(set(self.y[self.site == s]) != {0, 1} for s in self.sites):
            raise ValueError("Expected finite features and both diagnostic classes at each held-out site")
        self.replicates = args.replicates
        self.k = min(args.top_k, self.raw.shape[1])
        self.metadata = None
        self.atlas = None
        if args.atlas_map is not None:
            self.atlas = pd.read_csv(args.atlas_map).sort_values("roi_index_0based")
            np.testing.assert_array_equal(self.atlas.roi_index_0based,np.arange(len(self.atlas)))
            if self.atlas.final_group.isna().any():
                raise ValueError("Missing network assignment in atlas map")
        if args.metadata:
            self.metadata = pd.read_csv(args.metadata,dtype={"subject_id":"string"}).sort_values("row")
            np.testing.assert_array_equal(self.metadata.row, np.arange(len(self.y)))
            for col, expected in (("site",self.site),("label",self.y)):
                if col in self.metadata:
                    np.testing.assert_array_equal(self.metadata[col],expected)
            self.metadata = self.metadata.set_index("row")

    def runs(self):
        for site in self.sites:
            for seed in self.seeds:
                yield seed, site

    def folder(self, arm, seed, site):
        return self.fits / arm / f"seed{seed}_{site}"

    def load(self, arm, seed, site):
        folder = self.folder(arm,seed,site)
        rec = json.loads((folder/"record.json").read_text(encoding="utf8"))
        if folder not in self.checked:
            if (rec["dataset"],rec["model"],rec["seed"],rec["site"],rec["input_sha256"]) != (
                self.ds,arm,seed,site,self.input_hash
            ) or digest(folder/"fold.npz")!=rec["sha256"]:
                raise ValueError(f"Input or fit receipt mismatch for {arm}, seed {seed}, site {site}")
            self.checked.add(folder)
        with np.load(folder/"fold.npz",allow_pickle=False) as f:
            z = {k:f[k] for k in f.files}
        tr,va,te = (z[k] for k in ("train_idx","val_idx","test_idx"))
        np.testing.assert_array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(self.y)))
        np.testing.assert_array_equal(te,np.flatnonzero(self.site==site))
        return z,rec["metrics"]

    def save(self, name, rows):
        tab = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
        tab.to_csv(self.out/(name+".csv"),index=False)
        return tab

    def scores(self):
        rows=[]
        for seed,site in self.runs():
            shape,meta=self.load("shape",seed,site)
            family=meta["overall_family"]
            te=shape["test_idx"]
            data=dict(seed=seed,site=site,row=te,label=self.y[te],
                      overall=shape[family+"_test_margin"],shape_lr=shape["lr_test_margin"])
            for arm,key,nm in (("lr","test_score","standalone_lr"),("mlp","test_score","mlp"),
                               ("full","test_margin","hybrid_full"),("no_explanation","test_margin","hybrid_no_explanation")):
                z,_=self.load(arm,seed,site)
                for split in ("train_idx","val_idx","test_idx"):
                    np.testing.assert_array_equal(shape[split],z[split])
                data[nm]=z[key]
                if arm=="full":
                    data["hybrid_off"]=z["backbone_test_margin"]
            rows.append(pd.DataFrame(data))
        frame=pd.concat(rows,ignore_index=True)
        if frame.duplicated(["seed","row"]).any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Duplicate, missing or nonfinite participant score")
        return frame


def standardize(raw, train):
    fit=np.asfortranarray(raw[train])
    mean=fit.mean(axis=0)
    sd=fit.std(axis=0).clip(1e-6)
    train_z=np.clip((fit-mean)/sd,-6,6)
    reference=train_z.astype(np.float64).mean(axis=0)
    return mean,sd,reference


def deviation(raw,sc):
    mean,sd,ref=sc
    return np.clip((raw-mean)/sd,-6,6).astype(np.float64)-ref


def contribution(d,z,family,indices=None):
    edges=slice(None) if indices is None else indices
    linear=d*z[family+"_w"][edges]
    if family=="lr":
        return linear
    weight=z[family+"_A"][edges]
    basis=z[family+"_phi_grid"]
    for k in range(weight.shape[1]):
        linear += .5*np.interp(d,z["grid"],basis[:,k])*weight[:,k]
    return linear


def ranked(x,k):
    x=np.asarray(x)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite importance")
    return np.lexsort((np.arange(len(x)),-x))[:k]
