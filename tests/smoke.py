"""Exercise preprocessing, all classifiers and evaluation on generated data using CPU."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from preparation.cohorts import prepare
from preparation.folds import generate


def make_cohort(work):
    rng=np.random.default_rng(8371)
    n_sites, per_site, n_time = 4, 24, 42
    sites=np.repeat([f"site{k}" for k in range(n_sites)],per_site)
    y=np.tile([0,1],len(sites)//2)
    ts=rng.normal(size=(len(sites),n_time,116)).astype("float32")
    ts[:,:,1]+=ts[:,:,0]*(.06*y[:,None])
    matrix=np.stack([np.corrcoef(s,rowvar=False) for s in ts])
    ages=rng.uniform(12,48,len(y))
    sex_codes=rng.integers(1,3,len(y))
    motion=rng.uniform(.04,.235,len(y))
    input_path=work/"synthetic_matrices.npz"
    np.savez(input_path,x=matrix,y=y,SITE_ID=sites,AGE_AT_SCAN=ages,SEX=sex_codes,func_mean_fd=motion)
    cohort=work/"cohort.npz"
    prepare("ABIDE",input_path,cohort,metadata_out=work/"abide_meta.csv")
    with (work/"synthetic_atlas.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.writer(f)
        writer.writerow(["roi_index_0based","final_group","aal_name"])
        writer.writerows((i,f"network{i%9}",f"roi{i}") for i in range(116))
    generate("ABIDE",cohort,work/"folds",seeds=[54,113])


def call(module,*args):
    subprocess.run([sys.executable,"-B","-m",module,*map(str,args)],cwd=ROOT,check=True)


def run(work):
    make_cohort(work)
    call("training.run","--dataset","ABIDE","--data",work/"cohort.npz","--folds",work/"folds",
         "--out",work/"fits","--device","cpu","--smoke","--seeds","54,113")
    report=work/"report_abide"
    call("evaluation.run","all","--cohort",work/"cohort.npz","--dataset","ABIDE","--fits",work/"fits",
         "--out",report,"--seeds","54,113","--metadata",work/"abide_meta.csv",
         "--atlas-map",work/"synthetic_atlas.csv","--replicates","8","--permutations","2","--top-k","3")
    required=["main_performance","hybrid_summary","exactness","components_summary","network_half_agreement",
              "paired_auc","raw_direction_count","psd","demographics"]
    required.extend(["motion_sensitivity","aopc_summary"])
    for table in required:
        with (report/(table+".csv")).open(encoding="utf-8-sig") as f:
            if next(csv.DictReader(f),None) is None:
                raise AssertionError("Empty output table: "+table)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,help="Fresh local directory to keep synthetic diagnostics")
    args=p.parse_args()
    if args.work:
        args.work.mkdir(parents=True,exist_ok=False)
        run(args.work.resolve())
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(Path(directory))
