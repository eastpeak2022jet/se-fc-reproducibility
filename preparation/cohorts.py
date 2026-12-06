"""Prepare private modelling inputs from local, authorized provider arrays."""
import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED
import numpy as np

from .archive import write_npz

I, J = np.triu_indices(116, 1)


def prepare(dataset, input_path, out_path, trusted_objects=False, metadata_out=None):
    if dataset != "ABIDE":
        raise ValueError("Expected ABIDE connectivity arrays")
    if metadata_out and (metadata_out.exists() or metadata_out.resolve()==out_path.resolve()):
        raise FileExistsError("Choose a new, distinct private metadata path")
    with np.load(input_path, allow_pickle=trusted_objects) as src:
        fc = np.asarray(src["x"])
        if fc.ndim != 3 or fc.shape[1:] != (116,116) or not np.allclose(fc,fc.transpose(0,2,1)):
            raise ValueError("Expected symmetric 116-region FC matrices")
        edges = np.asfortranarray(fc[:,I,J], dtype=np.float32)
        labels, sites = src["y"].reshape(-1), src["SITE_ID"].astype(str).reshape(-1)
        if metadata_out:
            age=np.asarray(src["AGE_AT_SCAN"],dtype=float).reshape(-1)
            sex=src["SEX"].reshape(-1)
            if not set(np.unique(sex)).issubset({1,2}):
                raise ValueError("Expected ABIDE sex codes 1 and 2")
            male=(sex==1).astype(int)
            fd=np.asarray(src["func_mean_fd"],dtype=float).reshape(-1)
    if set(np.unique(labels)) != {0,1} or len(labels)!=len(edges) or len(sites)!=len(edges):
        raise ValueError("Expected aligned binary case (1) and control (0) arrays")
    if not np.isfinite(edges).all():
        raise ValueError("Invalid edge values")
    if metadata_out and not len(labels)==len(age)==len(male)==len(fd):
        raise ValueError("Covariates must be aligned with the cohort")
    out_path.parent.mkdir(parents=True,exist_ok=True)
    arrays = dict(edges=edges, labels=labels.astype(np.int64), sites=sites)
    with out_path.open("xb") as stream:
        write_npz(stream, arrays, ZIP_DEFLATED, creator_system=3, zip64=False)
    if metadata_out:
        metadata_out.parent.mkdir(parents=True,exist_ok=True)
        with metadata_out.open("x",newline="",encoding="utf8") as f:
            writer=csv.writer(f)
            writer.writerow(["row","subject_id","site","label","age","male","mean_fd"])
            for i in range(len(labels)):
                writer.writerow([i,f"sub_{i:06d}",sites[i],int(labels[i]),age[i],male[i],
                                 float(fd[i]) if np.isfinite(fd[i]) else ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=["ABIDE"],required=True)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--metadata-out",type=Path,help="Write an aligned private covariate CSV for evaluation")
    p.add_argument("--trusted-objects",action="store_true",help="Allow a trusted local NumPy archive containing object arrays")
    a=p.parse_args()
    prepare(a.dataset,a.input,a.out,a.trusted_objects,a.metadata_out)
