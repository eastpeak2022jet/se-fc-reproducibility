"""Demographic baselines and post-fit motion sensitivity on held-out scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency, mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score as auc
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .controls import new_logistic


def associations(study, frame, continuous, models, name):
    frame=frame.dropna(subset=continuous+["male","site","label"]+models)
    y=frame.label.to_numpy()
    base=np.column_stack([np.ones(len(y)),StandardScaler().fit_transform(frame[continuous]),
                          frame.male,pd.get_dummies(frame.site,drop_first=True,dtype=float)])
    ll0,*_=new_logistic(base,y)
    out=[]
    for model in models:
        x=np.column_stack([base,StandardScaler().fit_transform(frame[[model]])])
        ll1,b,se,_=new_logistic(x,y);lr=2*(ll1-ll0)
        out.append(dict(model=model,n=len(y),df=1,LR_stat=lr,p_chi2=chi2.sf(lr,1),
                        OR_per_SD=np.exp(b[-1]),OR_CI95_low=np.exp(b[-1]-1.96*se[-1]),
                        OR_CI95_high=np.exp(b[-1]+1.96*se[-1])))
    study.save(name,out)


def motion(study):
    models=["overall","standalone_lr","mlp"]
    meta=study.metadata[["age","male","mean_fd"]]
    frame=study.scores()
    avg=frame.groupby(["row","site","label"])[models].mean().reset_index().set_index("row").join(meta)
    valid=avg.mean_fd.notna();low=valid & avg.mean_fd.le(.2)
    study.save("motion_counts",avg.assign(total=1,available=valid,missing=~valid,above=valid&~low,retained=low)
               .groupby(["site","label"])[["total","available","missing","above","retained"]].sum().reset_index())
    correlations=[]
    for site,g in avg[valid].groupby("site"):
        for model in models:
            rho,p=spearmanr(g[model],g.mean_fd)
            correlations.append(dict(site=site,model=model,n=len(g),rho=rho,descriptive_p=p))
    study.save("motion_site_correlations",correlations)
    associations(study,avg[valid],["age","mean_fd"],models[:2],"motion_adjusted")
    rows=[]
    for name,pop in (("all",avg),("available",avg[valid]),("FD_le_0p2",avg[low])):
        if len(pop.site.unique())!=len(study.sites) or not pop.groupby("site").label.nunique().eq(2).all():
            raise ValueError("Site-equal sensitivity AUC requires cases and controls in every retained site")
        for method,scores in [("single_seed",frame[frame.row.isin(pop.index)]),("ensemble",pop.assign(seed=-1))]:
            for (site,seed),g in scores.groupby(["site","seed"]):
                for m in models:
                    rows.append(dict(population=name,aggregation=method,site=site,seed=seed,model=m,n=len(g),auc=auc(g.label,g[m])))
    bysite=study.save("motion_site_auc",rows)
    byseed=bysite.groupby(["population","aggregation","model","seed"]).auc.mean()
    study.save("motion_sensitivity",byseed.groupby(level=[0,1,2]).agg(["mean","std"]).reset_index())


def demographics(study):
    md=study.metadata[["age","male","mean_fd"]].copy()
    md=md.assign(site=study.site,label=study.y)
    group=md.groupby(["site","label"])
    summary=group.agg(n=("age","size"),age_mean=("age","mean"),age_sd=("age","std"),male=("male","sum"),
                      fd_n=("mean_fd","count"),fd_mean=("mean_fd","mean"),fd_sd=("mean_fd","std"))
    study.save("demographics",summary.reset_index())
    tests=[]
    for feature in ["age","mean_fd","male"]:
        a=md.loc[md.label==1,feature].dropna();b=md.loc[md.label==0,feature].dropna()
        if not len(a) or not len(b):
            continue
        if feature=="male":
            stat,p,*_=chi2_contingency(pd.crosstab(md.label,md.male),correction=False)
        else:
            stat,p=mannwhitneyu(a,b,alternative="two-sided",method="asymptotic")
        tests.append(dict(variable=feature,statistic=stat,p=p))
    study.save("demographic_group_tests",tests)
    config=json.loads((Path(__file__).resolve().parents[1]/"configs/study.json").read_text())
    grid=[float(i) for i in config["lr"]["c_grid"].split(",")]
    rows=[]
    for seed,site in study.runs():
        z,_=study.load("shape",seed,site)
        for name,cols in (("age_sex",["age","male"]),("FD",["mean_fd"])):
            x=md[cols].to_numpy(); available=np.isfinite(x).all(1)
            indices=[z[name] for name in ("train_idx","val_idx","test_idx")]
            tr,va,te=[idx[available[idx]] for idx in indices]
            if min(map(len,(tr,va,te)))==0:
                continue
            scaler=StandardScaler().fit(x[tr])
            fit=[LogisticRegression(C=c,class_weight="balanced",max_iter=10000,tol=1e-6)
                 .fit(scaler.transform(x[tr]),study.y[tr]) for c in grid]
            j=np.argmax([auc(study.y[va],m.decision_function(scaler.transform(x[va]))) for m in fit])
            rows.append(dict(seed=seed,site=site,control=name,C=grid[j],n=len(te),
                             auc=auc(study.y[te],fit[j].decision_function(scaler.transform(x[te])))))
    t=study.save("demographic_controls_folds",rows)
    s=t.groupby(["control","seed"]).auc.mean().groupby(level=0).agg(["mean","std","min","max"])
    study.save("demographic_controls_summary",s.reset_index())
