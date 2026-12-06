"""Generate or verify the manuscript's deterministic outer partitions."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_STORED
import numpy as np
from sklearn.model_selection import train_test_split

from .archive import write_npz

SEEDS = json.loads((Path(__file__).resolve().parents[1]/"configs"/"study.json").read_text())["seeds"]
CHECKS = Path(__file__).resolve().parents[1]/"checksums"/"folds.csv"


def generate(dataset, data, dest, verify=False, seeds=None):
    with np.load(data,allow_pickle=False) as z:
        labels, sites = z["labels"], z["sites"].astype(str)
    if labels.ndim!=1 or sites.shape!=labels.shape or set(np.unique(labels))!={0,1}:
        raise ValueError("Expected aligned binary labels and site codes")
    rows, actual = [], {}
    for seed in seeds or SEEDS[dataset]:
        bundle = {}
        for site in np.unique(sites):
            if not re.fullmatch(r"[A-Za-z0-9_-]+",str(site)):
                raise ValueError("Expected a simple site code")
            src, test = np.flatnonzero(sites!=site), np.flatnonzero(sites==site)
            strata = [f"{int(labels[j])}_{sites[j]}" for j in src]
            tr,va = train_test_split(src,test_size=0.2,random_state=seed,shuffle=True,stratify=strata)
            indices = {k:v.astype("<i8") for k,v in (("train",tr),("val",va),("test",test))}
            bundle.update({f"{site}__{k}":v for k,v in indices.items()})
            rel = Path(dataset)/f"seed_{seed}"/f"{site}.npz"
            digest = save_archive(dest/rel,indices)
            actual[rel.as_posix()] = digest
            rows.append([dataset,seed,site,rel.as_posix(),digest])
        rel = Path(dataset)/f"seed_{seed}"/"all_sites.npz"
        actual[rel.as_posix()] = save_archive(dest/rel,bundle)
    if verify:
        with CHECKS.open(newline="",encoding="utf8") as f:
            expected={r["file"]:r["sha256"] for r in csv.DictReader(f) if r["dataset"]==dataset}
        if actual != expected:
            raise ValueError("Fold checksums differ. Check cohort version, row order and software versions")
    manifest = dest/"manifest.csv"
    other=[]
    if manifest.exists():
        with manifest.open(newline="",encoding="utf8") as f:
            other=[r for r in list(csv.reader(f))[1:] if r[0]!=dataset]
    with manifest.open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["dataset","seed","heldout_site","file","sha256"])
        writer.writerows(other+rows)
    print(dataset,len(rows),"folds,",len(actual)-len(rows),"seed bundles")


def save_archive(path, arrays):
    buffer=io.BytesIO()
    write_npz(buffer, arrays, ZIP_STORED, creator_system=0, zip64=True)
    payload=buffer.getvalue()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=payload:
            raise FileExistsError("A different fold already exists at "+str(path))
    else:
        with path.open("xb") as f:
            f.write(payload)
    return hashlib.sha256(payload).hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=list(SEEDS),required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    generate(a.dataset,a.data,a.out,a.verify)
