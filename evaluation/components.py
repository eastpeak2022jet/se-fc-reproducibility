"""Post-fit component, coefficient-permutation and reference-deletion checks."""
import zlib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as auc

from .context import standardize,deviation,contribution
from .controls import features,global_control,nonlinear_parts,auc_columns


def exactness(study):
    from models.shape_head import ShapeModel,deletion_check
    results=[]
    for seed,site in study.runs():
        z,meta=study.load("shape",seed,site);family=meta["overall_family"]
        d=deviation(study.raw[z["test_idx"]],standardize(study.raw,z["train_idx"]))
        model=ShapeModel(z[family+"_w"],z.get(family+"_A"),z[family+"_b"].item(),z.get(family+"_phi_grid"),.5)
        e=model.contributions(d)
        ref=z[family+"_test_margin"];b=model.b
        base=b+e.sum(axis=1)
        row=dict(seed=seed,site=site,margin_evidence_error=np.max(abs(base-ref)),
                 replay_vs_saved_error=np.max(abs(model.margin(d)-ref)))
        np.testing.assert_allclose(base,ref,rtol=0,atol=1e-10)
        rng=np.random.default_rng(seed*1000+17)
        for k in (1,30,67,334):
            if k>d.shape[1]:
                continue
            row[f"deletion_error_k{k}"]=deletion_check(model,d,rng,ks=(k,))
        results.append(row)
    study.save("exactness",results)


def components(study,repetitions):
    rows=[]; null=[]; cors=[]; persons=[]
    for seed,site in study.runs():
        z,meta=study.load("shape",seed,site)
        fam=meta["overall_family"];tr,te=z["train_idx"],z["test_idx"]; y=study.y[te]
        sc=standardize(study.raw,tr)
        d=deviation(study.raw[te],sc)
        summary=features(d,study.raw[te])
        xtr=features(deviation(study.raw[tr],sc),study.raw[tr])
        control,best_c=global_control(xtr,study.y[tr],study.site[tr],summary)
        linear=d@z[fam+"_w"]+z[fam+"_b"].item()
        score=z[fam+"_test_margin"]
        if fam=="lr":
            nl=np.zeros(len(te));avg=nl.copy()
            shuffled=np.zeros((len(te),repetitions))
        else:
            A=z[fam+"_A"]
            basis,by_edge=nonlinear_parts(d,z["grid"],z[fam+"_phi_grid"],A)
            nl=by_edge.sum(1)
            avg=.5*(basis.sum(axis=1)@A.mean(0))
            rng=np.random.default_rng([seed,zlib.crc32(site.encode()),zlib.crc32(b"source")])
            weights=np.stack([A[rng.permutation(len(A))].reshape(-1) for rep in range(repetitions)],axis=1)
            shuffled=.5*basis.reshape(len(te),-1)@weights
        np.testing.assert_allclose(linear+nl,score,rtol=0,atol=1e-10)
        pf=auc_columns(y,linear[:,None]+shuffled);pn=auc_columns(y,shuffled)
        rows.append(dict(seed=seed,site=site,family=fam,global_C=best_c,full_auc=auc(y,score),
                         linear_auc=auc(y,linear),nonlinear_auc=auc(y,nl),shape_lr_auc=auc(y,z["lr_test_margin"]),
                         global_auc=auc(y,control),mean_coefficient_full_auc=auc(y,linear+avg),
                         mean_coefficient_nonlinear_auc=auc(y,avg)))
        for j in range(repetitions):
            null.append(dict(seed=seed,site=site,rep=j,full_auc=pf[j],nonlinear_auc=pn[j]))
        for j,name in enumerate(("mean_d","sd_d","mean_abs_d","share_abs_gt_two","mean_raw_fc","sd_raw_fc")):
            rho=spearmanr(nl,summary[:,j]).statistic if np.ptp(nl)>0 and np.ptp(summary[:,j])>0 else np.nan
            cors.append(dict(seed=seed,site=site,variable=name,rho=rho))
        persons.extend(dict(row=idx,site=site,label=study.y[idx],overall=score[j],nonlinear=nl[j],mean_abs_d=summary[j,2])
                       for j,idx in enumerate(te))
    tab=study.save("components_folds",rows)
    cols=[c for c in tab if c.endswith("_auc")]
    bysite=tab.groupby("site")[cols].mean()
    study.save("components_sites",bysite.reset_index())
    full=bysite.mean()
    measure=study.save("coefficient_permutations",null)
    vals=measure.groupby(["rep","site"])[["full_auc","nonlinear_auc"]].mean().groupby("rep").mean()
    gained=bysite.loc[(bysite.full_auc-bysite.shape_lr_auc)>=.05]
    global_share=((gained.global_auc-gained.shape_lr_auc)/(gained.full_auc-gained.shape_lr_auc)).mean()
    refit_delta=full.full_auc-full.shape_lr_auc
    summary=[]
    for method,f,n in [("selected",full.full_auc,full.nonlinear_auc),
                       ("mean_coefficients",full.mean_coefficient_full_auc,full.mean_coefficient_nonlinear_auc),
                       ("shuffled_coefficients",vals.full_auc.mean(),vals.nonlinear_auc.mean())]:
        delta=full.full_auc-full.linear_auc
        summary.append(dict(method=method,full_auc=f,nonlinear_auc=n,linear_auc=full.linear_auc,
                            same_program_lr_auc=full.shape_lr_auc,global_auc=full.global_auc,
                            linear_selected_folds=int((tab.family=="lr").sum()),
                            fixed_selected_folds=int((tab.family=="fixed").sum()),
                            learned_selected_folds=int((tab.family=="learned").sum()),
                            nonlinear_selected_folds=int((tab.family!="lr").sum()),n_folds=len(tab),
                            eligible_gain_sites="|".join(gained.index),global_gain_share_on_eligible_sites=global_share,
                            shuffle_q025=vals.full_auc.quantile(.025) if method=="shuffled_coefficients" else np.nan,
                            shuffle_q975=vals.full_auc.quantile(.975) if method=="shuffled_coefficients" else np.nan,
                            gain_ratio=(f-full.linear_auc)/delta if abs(delta)>1e-12 else np.nan,
                            gain_vs_refit_lr=(f-full.shape_lr_auc)/refit_delta if abs(refit_delta)>1e-12 else np.nan))
    study.save("components_summary",summary)
    cor=study.save("component_correlations_by_seed",cors)
    study.save("component_correlations_by_site",cor.groupby(["site","variable"]).rho.agg(["mean","count"]).reset_index())
    ensemble_deviation_correlations(study,persons,cor)


def ensemble_deviation_correlations(study,persons,cor):
    import pandas as pd
    people=pd.DataFrame(persons).groupby(["site","row","label"],as_index=False)[["overall","nonlinear","mean_abs_d"]].mean()
    fold_mean=cor[cor.variable=="mean_abs_d"].groupby("site").rho.mean()
    rows=[]
    for site,group in people.groupby("site"):
        rho=spearmanr(group.nonlinear,group.mean_abs_d).statistic if group.nonlinear.nunique()>1 else np.nan
        rows.append(dict(site=site,n=len(group),cases=int(group.label.sum()),controls=int((group.label==0).sum()),
                         rho=rho,mean_of_seed_rho=fold_mean[site]))
    study.save("ensemble_deviation_correlations",rows)
