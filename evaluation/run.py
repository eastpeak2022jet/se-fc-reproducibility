"""Report a cohort's LOSO analyses from its completed local fold fits."""
import argparse
import json
from pathlib import Path
import os

for thread_variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[thread_variable]="1"

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc
from .context import Study
from .statistics import performance, bootstrap_aucs, paired_signed_rank
from .evidence import rankings,candidates,ranking_controls
from .components import components,exactness
from .covariates import motion,demographics
from .perturb import psd,aopc


def prediction(study):
    scores=study.scores()
    performance(scores,study.seeds,study.ds,study.out,study.replicates)
    models=["overall","shape_lr","standalone_lr","mlp"]
    avg=scores.groupby(["site","row","label"],as_index=False)[models].mean()
    boot={}; rows=[]
    for site,g in avg.groupby("site"):
        g=g.sort_values("row");y=g.label.to_numpy()
        p={name:g[name].to_numpy() for name in models}
        boot[site]=[(y,p)]
        rows.extend(dict(site=site,model=name,auc=auc(y,v)) for name,v in p.items())
    table=study.save("ensemble_sites",rows)
    means=table.groupby("model").auc.mean()
    draws=bootstrap_aucs(boot,models,study.replicates,20261130)
    single=pd.read_csv(study.out/"main_performance.csv").set_index("model").auc_mean
    summary=[]
    for j,name in enumerate(models):
        ci=np.quantile(draws[:,j],[.025,.975])
        delta=np.quantile(draws[:,j]-draws[:,0],[.025,.975])
        summary.append(dict(model=name,ensemble_auc=means[name],low=ci[0],high=ci[1],
                            single_seed_mean_auc=single[name],ensemble_gain_vs_mean_seed=means[name]-single[name],
                            diff_from_overall=means[name]-means.overall,paired_low=delta[0],paired_high=delta[1]))
    study.save("ensemble_summary",summary)


def hybrid(study):
    scores=study.scores()
    models=["hybrid_full","hybrid_off","hybrid_no_explanation"]
    hist=[]; selected=[];test=[]
    for seed,site in study.runs():
        g=scores[(scores.seed==seed)&(scores.site==site)]
        for arm in ("full","no_explanation"):
            _,meta=study.load(arm,seed,site)
            selected.append(dict(seed=seed,site=site,arm=arm,best_epoch=meta["best_epoch"]))
            for row in json.loads((study.folder(arm,seed,site)/"history.json").read_text()):
                hist.append(dict(arm=arm,seed=seed,site=site,**row))
        test.extend(dict(site=site,seed=seed,model=m,auc=auc(g.label,g[m])) for m in models)
    result=pd.DataFrame(test)
    by_seed=result.groupby(["model","seed"]).auc.mean()
    study.save("hybrid_summary",by_seed.groupby(level=0).agg(["mean","std"]).reset_index())
    out=pd.DataFrame(hist)
    cols=[c for c in ("train_base","train_fused","train_sparse","train_total","val_auc") if c in out]
    groups=out.groupby(["arm","epoch"])
    study.save("hybrid_epoch_curves",groups[cols].mean().join(groups.size().rename("folds")).reset_index())
    epochs=pd.DataFrame(selected).groupby("arm").best_epoch.agg(["median","min","max","count"])
    study.save("hybrid_selected_epochs",epochs.reset_index())
    grouped={}
    for site in study.sites:
        grouped[site]=[]
        for seed in study.seeds:
            g=scores[(scores.seed==seed)&(scores.site==site)].sort_values("row")
            grouped[site].append((g.label.to_numpy(),{m:g[m].to_numpy() for m in models}))
    boot=bootstrap_aucs(grouped,models,study.replicates,20261130)
    mean=result.groupby(["site","model"]).auc.mean().unstack()
    contrasts=[]
    for j,m in enumerate(models[1:],1):
        diff=mean[models[0]]-mean[m]
        stat,p,_=paired_signed_rank(diff)
        low,high=np.quantile(boot[:,0]-boot[:,j],[.025,.975])
        contrasts.append(dict(model=models[0],reference=m,delta_auc=diff.mean(),low=low,high=high,signed_rank=stat,p_two_sided=p))
    study.save("hybrid_comparisons",contrasts)


COMMANDS=("performance","stability","candidates","ranking-controls","components","exactness","hybrid","psd","aopc","motion","demographics")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis",choices=["all",*COMMANDS])
    p.add_argument("--cohort",required=True,type=Path);p.add_argument("--fits",required=True,type=Path)
    p.add_argument("--dataset",required=True,choices=["ABIDE"])
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--metadata",type=Path,help="Local CSV aligned by zero-based row, with age, male, mean_fd and optional subject_id")
    p.add_argument("--atlas-map",type=Path,help="Optional ROI table with roi_index_0based, final_group, and optionally aal_name")
    p.add_argument("--seeds",help="Ordered comma-separated seeds; defaults to the dataset configuration")
    p.add_argument("--replicates",type=int,default=2000);p.add_argument("--permutations",type=int,default=100)
    p.add_argument("--top-k",type=int,default=30)
    a=p.parse_args()
    config=json.loads((Path(__file__).resolve().parents[1]/"configs/study.json").read_text())
    explicit_seeds=a.seeds is not None
    a.seeds=[int(s) for s in a.seeds.split(",")] if explicit_seeds else config["seeds"][a.dataset]
    if min(a.replicates,a.permutations,a.top_k)<1 or len(a.seeds)!=len(set(a.seeds)):
        p.error("Positive counts and distinct seeds required")
    if a.analysis in {"all","motion","demographics","aopc"} and a.metadata is None:
        p.error("Provide --metadata for the requested analysis")
    study=Study(a)
    run={"performance":prediction,"stability":rankings,"candidates":candidates,
         "ranking-controls":ranking_controls,
         "components":lambda s:components(s,a.permutations),"exactness":exactness,"hybrid":hybrid,
         "psd":psd,"aopc":aopc,"motion":motion,"demographics":demographics}
    work=list(COMMANDS) if a.analysis=="all" else [a.analysis]
    if a.analysis=="all":
        work.remove("stability")  # candidates already computes the same ranking tables
    for task in work:
        study.seeds=a.seeds[:3] if task=="aopc" and not explicit_seeds and study.ds=="ABIDE" else a.seeds
        run[task](study)
        print(f"Completed {task}",flush=True)


if __name__=="__main__":
    main()
