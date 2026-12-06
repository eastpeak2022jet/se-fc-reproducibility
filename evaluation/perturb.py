"""Distinct perturbations for archived AOPC and the revision's PSD diagnostic."""
from collections import defaultdict
import hashlib

import numpy as np
import pandas as pd

from .context import standardize, deviation, contribution
from .spectra import smallest

RATIOS=(.01,.02,.05,.1,.2,.3,.5)


def psd(study):
    seed=study.seeds[0]; vals=defaultdict(list)
    scales=["archive_as_r","inverse_Fisher"]
    def collect(values,operation,amount):
        for scale in scales:
            vals[scale,operation,amount].append(smallest(values,scale))
    for site in study.sites:
        z,meta=study.load("shape",seed,site)
        full,_=study.load("full",seed,site)
        tr,te=z["train_idx"],z["test_idx"]
        sc=standardize(study.raw,tr); m,sd,_=sc
        d=deviation(study.raw[te],sc)
        e=contribution(d,z,meta["overall_family"])
        target=full["test_margin"]>0
        order=np.argsort(-full["evidence"]*np.where(target,1,-1)[:,None],axis=1,kind="stable")
        top=np.argsort(-np.abs(e),axis=1,kind="stable")
        ztr=np.clip((np.asfortranarray(study.raw[tr])-m)/sd,-6,6)
        baseline=(ztr.mean(0)*sd+m).astype(np.float64)
        clipped=np.clip((study.raw[te]-m)/sd,-6,6)*sd+m
        train_mean=study.raw[tr].astype(float).mean(0)
        ne=len(m)
        for j,idx in enumerate(te):
            collect(study.raw[idx],"unperturbed",0)
            collect(clipped[j],"after_clipping",0)
            for ratio in RATIOS:
                which=order[j,:int(round(ratio*ne))]
                v=clipped[j].astype(float); u=baseline.copy()
                v[which]=baseline[which]; u[which]=clipped[j,which]
                collect(v,"hybrid_delete",ratio);collect(u,"hybrid_insert",ratio)
            for rep in range(10):
                rd=np.random.default_rng([20261202,seed,int(idx),rep]).permutation(ne)
                v=clipped[j].astype(float)
                for ratio in RATIOS:
                    which=rd[:int(round(ratio*ne))];v[which]=baseline[which]
                    collect(v,"hybrid_random_delete",ratio)
            for k in [p for p in (5,10,20,50) if p<=ne]:
                idxs=top[j,:k]
                for value,mode in [(0,"zero"),(train_mean[idxs],"training_mean")]:
                    v=study.raw[idx].astype(float);v[idxs]=value
                    collect(v,"edgewise_to_"+mode,k)
    rows=[]
    for (scale,op,amount),ev in vals.items():
        x=np.array(ev)
        rows.append(dict(scale=scale,operation=op,amount=amount,n_matrices=len(x),n_non_PSD=(x< -1e-6).sum(),
                         fraction_non_PSD=(x< -1e-6).mean(),minimum=x.min(),median=np.median(x),
                         q05=np.quantile(x,.05),q95=np.quantile(x,.95),maximum=x.max()))
    study.save("psd",rows)


def aopc(study):
    from training.hybrid import load_predictor
    rows=[]
    if study.metadata is None or "subject_id" not in study.metadata:
        raise ValueError("AOPC requires the original local subject_id column in --metadata to reproduce random ranks")
    ids=study.metadata.subject_id
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Missing or duplicate original subject_id")
    for seed,site in study.runs():
        z,_=study.load("full",seed,site)
        tr,te=z["train_idx"],z["test_idx"]
        x=study.raw[te]; ne=x.shape[1]
        m,sd,_=standardize(study.raw,tr)
        predict=load_predictor(study.folder("full",seed,site))
        def probability(raw):
            return np.asarray(predict(np.clip((raw-m)/sd,-6,6))).ravel()
        orig=probability(x)
        np.testing.assert_allclose(orig,z["probability"],atol=2e-6,rtol=0)
        positive=orig>.5
        def target(p):
            return np.where(positive,p,1-p)
        original_target=target(orig)
        baseline_target=target(probability(np.zeros_like(x)))
        orders=[("absolute_edge_evidence",0,np.argsort(-abs(z["evidence"]),axis=1,kind="stable"))]
        for rep in range(10):
            order=[]
            for uid in ids.loc[te].astype(str):
                key="|".join(map(str,("minimal_v2_faithfulness",study.ds,seed,site,uid,rep)))
                h=hashlib.sha256(key.encode("utf8")).digest()
                rng=np.random.default_rng(int.from_bytes(h[:8],"little") % (2**32))
                order.append(rng.permutation(ne))
            orders.append(("random",rep,np.array(order)))
        for name,rep,order in orders:
            changes=[];gains=[]
            for ratio in RATIOS:
                selected=order[:,:int(round(ratio*ne))];r=np.arange(len(x))[:,None]
                deleted=x.copy();inserted=np.zeros_like(x)
                deleted[r,selected]=0; inserted[r,selected]=x[r,selected]
                changes.append(original_target-target(probability(deleted)))
                gains.append(target(probability(inserted))-baseline_target)
            rows.append(dict(seed=seed,site=site,ranking=name,repeat=rep,n=len(te),
                             deletion_aopc=np.mean(changes),insertion_gain=np.mean(gains)))
    folds=study.save("aopc_folds",rows)
    per_fold=folds.groupby(["seed","site","ranking"],as_index=False)[["n","deletion_aopc","insertion_gain"]].mean()
    per_seed=[]
    for (seed,ranking),g in per_fold.groupby(["seed","ranking"]):
        per_seed.append(dict(seed=seed,ranking=ranking,
                             deletion_aopc=np.average(g.deletion_aopc,weights=g.n),
                             insertion_gain=np.average(g.insertion_gain,weights=g.n)))
    tab=study.save("aopc_by_seed",per_seed)
    out=tab.groupby("ranking")[["deletion_aopc","insertion_gain"]].agg(["mean","std"])
    out.columns=["_".join(k) for k in out.columns]
    study.save("aopc_summary",out.reset_index())
