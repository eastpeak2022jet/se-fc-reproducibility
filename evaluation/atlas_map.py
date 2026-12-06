"""Rebuild the bilateral AAL116-to-network assignments from locally obtained public atlases."""
import argparse
import csv
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

NETWORKS=("Visual","Somatomotor","Dorsal Attention","Salience / Ventral Attention","Limbic","Control","Default")
SUBCORTICAL={"Caudate","Putamen","Pallidum","Thalamus","Hippocampus","Amygdala"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aal",type=Path,required=True,help="PCP AAL mask or matching AAL ROI atlas")
    p.add_argument("--labels",type=Path,required=True,help="PCP aal_labels.csv")
    p.add_argument("--yeo",type=Path,required=True,help="Yeo 2011 seven-network liberal mask")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.labels.open(encoding="utf8") as file:
        ordered=sorted((int(i),name.strip()) for i,name in csv.reader(s for s in file if not s.startswith("#")))
    aal=nib.load(a.aal); yeo=nib.load(a.yeo)
    parcels=np.asarray(aal.dataobj); networks=np.squeeze(np.asarray(yeo.dataobj))
    ids=[v for v,_ in ordered]
    if len(ordered)!=116 or len(set(name for _,name in ordered))!=116 or set(np.unique(parcels))!={0,*ids}:
        raise ValueError("Parcellation and labels must identify the same 116 regions")
    coords=np.argwhere(parcels>0)
    transformed=nib.affines.apply_affine(np.linalg.inv(yeo.affine)@aal.affine,coords)
    ijk=np.rint(transformed).astype(int)
    if np.any(ijk<0) or np.any(ijk>=networks.shape) or np.any(networks<0) or np.any(networks>7):
        raise ValueError("Unexpected seven-network atlas grid")
    classes=networks[tuple(ijk.T)].astype(int)
    keys=parcels[tuple(coords.T)]
    counts={name:np.bincount(classes[keys==i],minlength=8) for i,name in ordered}
    rows=[]
    for idx,(value,name) in enumerate(ordered):
        base,_,side=name.rpartition("_")
        pooled=counts[base+"_L"]+counts[base+"_R"] if side in ("L","R") else counts[name]
        if base in SUBCORTICAL:
            group="Subcortical"
        elif name.startswith(("Cerebelum_","Cerebellum_","Vermis_")):
            group="Cerebellum"
        elif 5*pooled[1:].sum()<pooled.sum():
            group="Subcortical"
        else:
            winners=np.flatnonzero(pooled[1:]==pooled[1:].max())
            if len(winners)!=1:
                raise ValueError(f"Nonunique network for {name}")
            group=NETWORKS[winners[0]]
        rows.append(dict(roi_index_0based=idx,aal_name=name,aal_label_value=value,final_group=group))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out,index=False)


if __name__=="__main__":
    main()
