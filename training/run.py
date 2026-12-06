"""Train the manuscript models on locally reconstructed leave-one-site-out folds."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from models import shape_head, lr_baseline, mlp
from models.sefc.data import load_npz_dataset
from models.sefc.utils import write_csv
from training import hybrid


MODELS = ("shape","lr","mlp","full","no_explanation")
CONFIG = Path(__file__).resolve().parents[1] / "configs/study.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1 << 20),b""):
            h.update(block)
    return h.hexdigest()


def compact_config(config):
    """Small synthetic fixture; all conditional model-selection branches remain available."""
    config["shape"].update(K="1",c_grid="0.01",rounds=1,b_steps=2,hidden=4)
    config["lr"]["c_grid"] = "0.01"
    config["mlp"].update(configs=[[8,0.0001]], max_epochs=2, patience=1)
    for key in ("full","no_explanation"):
        config[key].update(epochs=2,patience=1,hidden_dim=16,gcn_hidden_dim=8,
                           explanation_hidden_dim=16,explanation_rank=4,amp=False)


def read_split(path, row, data):
    if row.get("sha256") and digest(path) != row["sha256"]:
        raise ValueError("Generated fold differs from its manifest")
    with np.load(path,allow_pickle=False) as split:
        train, val, test = (split[k].copy() for k in ("train","val","test"))
    site = row["heldout_site"]
    np.testing.assert_array_equal(test,np.flatnonzero(data.sites==site))
    np.testing.assert_array_equal(np.sort(np.concatenate((train,val,test))),np.arange(len(data.labels)))
    for part in (train,val,test):
        if not np.array_equal(np.unique(data.labels[part]), [0,1]):
            raise ValueError("Each split must contain both classes")
    return train,val,test


def run_one(model, seed, site, data, split, config, cli, dest):
    args = SimpleNamespace(**config[model],dataset_name=cli.dataset)
    if model in ("full","no_explanation"):
        torch.use_deterministic_algorithms(False)
        return hybrid.fit(data,split,args,seed,torch.device(cli.device),dest)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if model=="shape":
        row, cv, history = shape_head.run_fold(data,site,seed,args,dest,split)
        write_csv(dest/"cv.csv",cv)
        write_csv(dest/"optimization.csv",history)
        return row
    if model=="lr":
        row, fold, cv = lr_baseline.run_fold(data,site,seed,args,split)
        np.savez_compressed(dest/"fold.npz",**fold)
        write_csv(dest/"cv.csv",cv)
        return row
    mlp.run_fold(data,dest/"fold.npz",torch.device("cpu"),seed,site,split,config["mlp"])
    with np.load(dest/"fold.npz") as fold:
        return {"best_epoch":int(fold["best_epoch"]), "hidden_dim":int(fold["hidden_dim"]),
                "weight_decay":float(fold["weight_decay"]),
                "test_auc":roc_auc_score(fold["y_test"],fold["test_score"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=("ABIDE",),required=True)
    p.add_argument("--data",type=Path,required=True,help="Prepared local arrays with edges, labels and sites")
    p.add_argument("--folds",type=Path,required=True,help="Directory containing manifest.csv and fold files")
    p.add_argument("--out",type=Path,required=True,help="Private working directory outside the repository")
    p.add_argument("--models",default=",".join(MODELS))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu",help="Hybrid device; comparators run on CPU")
    p.add_argument("--seeds",help="Comma-separated subset, default all configured seeds")
    p.add_argument("--sites",help="Comma-separated subset, default all sites")
    p.add_argument("--smoke",action="store_true",help="Use shortened synthetic-fixture settings")
    cli=p.parse_args()
    config=json.loads(CONFIG.read_text(encoding="utf8"))
    if cli.smoke:
        compact_config(config)
    models=cli.models.split(",")
    if len(models)!=len(set(models)) or not set(models)<=set(MODELS):
        p.error("Unknown or duplicate model")
    seeds=[int(s) for s in cli.seeds.split(",")] if cli.seeds else config["seeds"][cli.dataset]
    data=load_npz_dataset(cli.data,config["shape"]["num_nodes"])
    sites=cli.sites.split(",") if cli.sites else sorted(set(data.sites))
    with (cli.folds/"manifest.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=[row for row in csv.DictReader(f) if row["dataset"]==cli.dataset]
    indexed={(int(row["seed"]),row["heldout_site"]):row for row in rows}
    if len(indexed)!=len(rows) or any((s,site) not in indexed for s in seeds for site in sites):
        p.error("Missing or duplicate seed/site in fold manifest")
    if not cli.smoke and not set(seeds)<=set(config["seeds"][cli.dataset]):
        p.error("Formal seeds must belong to the manuscript list")
    data_hash=digest(cli.data)
    for seed in seeds:
        for site in sites:
            if Path(site).name!=site or site in (".",".."):
                raise ValueError("Invalid site name")
            row=indexed[seed,site]
            path=cli.folds/row["file"]
            split=read_split(path,row,data)
            for model in models:
                dest=cli.out/cli.dataset/model/f"seed{seed}_{site}"
                identity={"dataset":cli.dataset,"model":model,"seed":seed,"site":site,"smoke":cli.smoke,
                          "input_sha256":data_hash,"split_sha256":digest(path),"settings":config[model],
                          "device":cli.device if model in ("full","no_explanation") else "cpu"}
                if dest.exists():
                    rec=json.loads((dest/"record.json").read_text(encoding="utf8"))
                    if any(rec.get(k)!=v for k,v in identity.items()) or digest(dest/"fold.npz")!=rec["sha256"]:
                        raise ValueError(f"Existing output differs: {dest}")
                    continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                working=Path(mkdtemp(prefix=".building-",dir=dest.parent))
                metrics=run_one(model,seed,site,data,split,config,cli,working)
                with np.load(working/"fold.npz",allow_pickle=False) as f:
                    for name,idx in zip(("train_idx","val_idx","test_idx"),split):
                        np.testing.assert_array_equal(f[name],idx)
                record={**identity,"metrics":metrics,"sha256":digest(working/"fold.npz")}
                (working/"record.json").write_text(json.dumps(record,indent=2,default=lambda v:v.item()),encoding="utf8")
                working.rename(dest)
                print(f"Completed {cli.dataset} {model} {seed} {site}",flush=True)


if __name__=="__main__":
    main()
