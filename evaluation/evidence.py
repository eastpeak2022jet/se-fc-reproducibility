"""Edge rankings, held-out-site agreement and raw-scale candidate shape functions."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import hypergeom

from .context import standardize,deviation,contribution,ranked


def evidence(study, seed, site):
    z, meta = study.load("shape",seed,site)
    te=z["test_idx"]
    sc=standardize(study.raw,z["train_idx"])
    d=deviation(study.raw[te],sc)
    values={}
    for name,family in [("overall",meta["overall_family"]),("shape_lr","lr")]:
        e=contribution(d,z,family)
        np.testing.assert_allclose(e.sum(1)+z[family+"_b"],z[family+"_test_margin"],atol=1e-10,rtol=0)
        values[name]=e
    lr,_=study.load("lr",seed,site)
    x=np.clip((study.raw[te]-lr["std_mean"])/lr["std_std"],-6,6).astype(float)
    e=x*lr["coef"]
    np.testing.assert_allclose(e.sum(1)+lr["intercept"].item(),lr["test_score"],atol=1e-10,rtol=0)
    values["standalone_lr"]=e
    full,_=study.load("full",seed,site)
    values["hybrid_full"]=full["evidence"]
    return te,values


def rankings(study):
    ns=len(study.seeds)
    if ns<2 or ns%2:
        raise ValueError("Ranking stability requires an even number of ordered seeds")
    models=("overall","shape_lr","standalone_lr","hybrid_full")
    nsit=len(study.sites)
    dims=(len(models),nsit,ns,study.raw.shape[1])
    importance=np.empty(dims)
    ensemble=np.empty((len(models),nsit,3,study.raw.shape[1]))
    network_rows=[]
    if study.atlas is not None:
        atlas=study.atlas
        groups=atlas.final_group.astype(str).to_numpy()
        first,second=np.triu_indices(len(groups),1)
        if len(first)!=study.raw.shape[1]:
            raise ValueError("Atlas order must match the edges in the prepared cohort")
        pairs=[tuple(sorted((a,b))) for a,b in zip(groups[first],groups[second])]
        unique=sorted(set(pairs));codes={v:i for i,v in enumerate(unique)}
        codes=np.array([codes[p] for p in pairs]);count=np.bincount(codes)
    for i,site in enumerate(study.sites):
        n=(study.site==site).sum()
        # Each half is averaged with signed evidence before absolute values are taken.
        sums=np.zeros((len(models),2,n,study.raw.shape[1]))
        for j,seed in enumerate(study.seeds):
            _,scores=evidence(study,seed,site)
            for mi,model in enumerate(models):
                e=scores[model]
                importance[mi,i,j]=np.abs(e).mean(0)
                sums[mi,j//(ns//2)]+=e
        sums/=ns//2
        ensemble[:,i,:2]=np.abs(sums).mean(axis=2)
        ensemble[:,i,2]=np.abs(sums.mean(axis=1)).mean(axis=1)
        if study.atlas is not None:
            y=study.y[study.site==site]
            for mi,m in enumerate(models):
                for half in (0,1):
                    value=sums[mi,half]
                    contrast=value[y==1].mean(0)-value[y==0].mean(0)
                    delta=np.bincount(codes,weights=contrast)/count
                    network_rows.extend(dict(model=m,site=site,half=half+1,network_a=a,network_b=b,contrast=d)
                                        for (a,b),d in zip(unique,delta))
    rows=[]; ranked_edges=[]
    for mi,m in enumerate(models):
        by_seed=[ranked(a,study.k) for a in importance[mi].mean(0)]
        by_site=[[ranked(a,study.k) for a in site] for site in importance[mi]]
        ens=[ranked(a,study.k) for a in ensemble[mi].mean(0)]
        group=[("cross_seed_equal_sites",list(combinations(by_seed,2))),
               ("first_half_vs_last_half",[(ens[0],ens[1])]),
               ("cross_seed_fixed_site",[pair for site in by_site for pair in combinations(site,2)]),
               ("cross_site_fixed_seed",[pair for seed in zip(*by_site) for pair in combinations(seed,2)])]
        for key,pairs in group:
            overlap=np.array([len(set(a)&set(b)) for a,b in pairs])
            jac=overlap/(2*study.k-overlap)
            rows.append(dict(model=m,comparison=key,n_pairs=len(pairs),mean_overlap=overlap.mean(),
                             min_overlap=overlap.min(),max_overlap=overlap.max(),mean_jaccard=jac.mean(),
                             min_jaccard=jac.min(),max_jaccard=jac.max()))
        for rank,edge in enumerate(ens[-1],start=1):
            ranked_edges.append(dict(model=m,rank=rank,edge=int(edge),
                                     seed_hits=sum(edge in s for s in by_seed)))
    study.save("stability",rows)
    study.save("ensemble_rankings",ranked_edges)
    all_ranks=[set(ranked(array[:,2].mean(0),study.k)) for array in ensemble]
    between=[]
    for ia,ib in combinations(range(len(models)),2):
        a,b=all_ranks[ia],all_ranks[ib]
        between.append(dict(model=models[ia],other=models[ib],overlap=len(a&b),jaccard=len(a&b)/len(a|b)))
    study.save("between_model_stability",between)
    e=study.raw.shape[1];k=study.k;v=np.arange(k+1)
    study.save("uniform_list_expectation",[dict(edges=e,top_k=k,overlap=k*k/e,
               jaccard=np.dot(hypergeom.pmf(v,e,k,k),v/(2*k-v)))])
    if network_rows:
        means=pd.DataFrame(network_rows).groupby(["model","network_a","network_b","half"]).contrast.mean().unstack()
        study.save("network_half_contrasts",means.reset_index())
        rows=[dict(model=m,half_spearman=spearmanr(t[1],t[2]).statistic) for m,t in means.groupby(level="model")]
        study.save("network_half_agreement",rows)
    return list(models),importance,ensemble


def candidates(study):
    names,importance,ensemble=rankings(study)
    candidate_tables(study,names,importance,ensemble)


def ranking_controls(study):
    """Separate common-person and held-out explanations from raw case/control FC."""
    lists={name:[] for name in ("heldout_mean_absolute","common_cohort_mean_absolute",
                                "heldout_absolute_case_control_difference","absolute_raw_cohens_d")}
    for seed in study.seeds:
        per_site={name:[] for name in lists}
        for site in study.sites:
            fit,meta=study.load("shape",seed,site)
            tr,te=fit["train_idx"],fit["test_idx"]
            family=meta["overall_family"]
            scaling=standardize(study.raw,tr)
            case=study.y[te]==1
            heldout=contribution(deviation(study.raw[te],scaling),fit,family)
            raw=study.raw[te].astype(float)
            pooled_sd=np.sqrt(((case.sum()-1)*raw[case].var(0,ddof=1)+
                               ((~case).sum()-1)*raw[~case].var(0,ddof=1))/(len(te)-2))
            diff=raw[case].mean(0)-raw[~case].mean(0)
            d=np.divide(diff,pooled_sd,where=pooled_sd>0,out=np.zeros_like(diff))
            common=np.zeros(study.raw.shape[1])
            for start in range(0,len(study.raw),48):
                batch=deviation(study.raw[start:start+48],scaling)
                common+=np.abs(contribution(batch,fit,family)).sum(0)
            per_site["common_cohort_mean_absolute"].append(ranked(common/len(study.raw),study.k))
            per_site["heldout_mean_absolute"].append(ranked(np.abs(heldout).mean(0),study.k))
            per_site["heldout_absolute_case_control_difference"].append(ranked(
                np.abs(heldout[case].mean(0)-heldout[~case].mean(0)),study.k))
            per_site["absolute_raw_cohens_d"].append(ranked(np.abs(d),study.k))
        for name,ranks in per_site.items():
            lists[name].extend(len(set(a)&set(b)) for a,b in combinations(ranks,2))
    rows=[]
    for name,counts in lists.items():
        shared=np.array(counts)
        jac=shared/(2*study.k-shared)
        rows.append(dict(ranking=name,n_pairs=len(shared),overlap_mean=shared.mean(),overlap_min=shared.min(),
                         overlap_max=shared.max(),jaccard_mean=jac.mean(),jaccard_min=jac.min(),jaccard_max=jac.max()))
    study.save("alternative_rankings",rows)


def candidate_tables(study,names,importance,ensemble):
    # The raw-direction screen used mean absolute evidence separately per fit.
    # The earlier joint screen used absolute evidence after signed seed averaging.
    global_rank=ranked(importance[0].mean(0).mean(0),study.k)
    earlier_list=ranked(ensemble[0,:,2].mean(0),study.k)
    raw=study.raw.astype(float);label=study.y
    delta=raw[label==1].mean(0)-raw[label==0].mean(0)
    sd=np.sqrt(sum((len(g)-1)*g.var(0,ddof=1) for g in (raw[label==0],raw[label==1]))/(len(label)-2))
    group=np.stack([raw[(label==1)&(study.site==s)].mean(0)-raw[(label==0)&(study.site==s)].mean(0)
                    for s in study.sites])
    count=(np.sign(delta)==np.sign(group)).sum(0)
    required=int(np.ceil(.8*len(study.sites)))
    edges=global_rank[count[global_rank]>=required]
    membership=[]
    for rank,e in enumerate(global_rank,1):
        membership.append(dict(rank=rank,edge=int(e),sites_same_raw_direction=count[e],
                               pooled_difference=delta[e],cohens_d=(delta[e]/sd[e] if sd[e]>0 else np.nan),
                               passes=count[e]>=required))
    study.save("raw_direction_screen",membership)
    study.save("raw_direction_count",[dict(top_k=study.k,required_sites=required,count=len(edges))])
    if not len(edges):
        return
    # The original candidate table aligns the response curves on common raw FC values.
    raw_edges=study.raw[:,edges]
    ranges=np.stack([np.quantile(raw_edges[study.site==s],[.05,.95],axis=0) for s in study.sites])
    lo,hi=ranges[:,0].max(0),ranges[:,1].min(0)
    if (hi<=lo).any():
        raise ValueError("Candidate raw-FC intervals have no shared range")
    grid=np.linspace(lo,hi,101).astype(np.float32)
    curves=np.zeros((len(study.sites),101,len(edges)));contrasts=[];contrib=np.zeros((len(label),len(edges)))
    site_deviations=[];submodels={}
    for i,s in enumerate(study.sites):
        points=[]
        for seed in study.seeds:
            z,meta=study.load("shape",seed,s)
            sc=tuple(a[edges] for a in standardize(study.raw,z["train_idx"]))
            fam=meta["overall_family"];te=z["test_idx"]
            curves[i]+=contribution(deviation(grid,sc),z,fam,edges)/len(study.seeds)
            d=deviation(raw_edges[te],sc);points.append(d)
            contrib[te]+=contribution(d,z,fam,edges)/len(study.seeds)
            slim={fam+"_w":z[fam+"_w"][edges]}
            if fam!="lr":
                slim.update({fam+"_A":z[fam+"_A"][edges],fam+"_phi_grid":z[fam+"_phi_grid"],"grid":z["grid"]})
            submodels[s,seed]=fam,slim
        contrasts.append(contrib[(study.site==s)&(label==1)].mean(0)-contrib[(study.site==s)&(label==0)].mean(0))
        site_deviations.append(np.quantile(np.concatenate(points),[.05,.95],axis=0))
    x=grid.astype(float)-grid.astype(float).mean(0);yc=curves-curves.mean(1,keepdims=True)
    slope=(x[None]*yc).sum(1)/(x*x).sum(0)
    residual=yc-x[None]*slope[:,None,:]
    span=np.ptp(curves,axis=1)
    bend=100*np.divide(np.ptp(residual,axis=1),span,out=np.full_like(span,np.nan),where=span>0)
    table=pd.DataFrame(membership).set_index("edge").loc[edges].copy()
    table["seed_hits"]=[sum(e in ranked(v,study.k) for v in importance[0].mean(0)) for e in edges]
    for model in ("standalone_lr","shape_lr"):
        order=ranked(ensemble[names.index(model),:,2].mean(0),raw.shape[1])
        ranks=np.argsort(order)[edges]+1
        table[model+"_in_top_k"]=ranks<=study.k
        table[model+"_rank"]=([str(r) if r<=study.k else f">{study.k}" for r in ranks]
                              if model=="standalone_lr" else ranks)
    table["median_curve_departure_percent"]=np.nanmedian(bend,axis=0)
    table["min_site_departure_percent"]=np.nanmin(bend,axis=0)
    table["max_site_departure_percent"]=np.nanmax(bend,axis=0)
    contrasts=np.array(contrasts)
    table["sites_positive_contribution"]=(contrasts>0).sum(0)
    table["pooled_contribution_difference"]=contrib[label==1].mean(0)-contrib[label==0].mean(0)
    positive=((group[:,edges]>1e-12)&(contrasts>1e-12)).sum(0)
    negative=((group[:,edges]<-1e-12)&(contrasts< -1e-12)).sum(0)
    table["passes_earlier_joint_screen"]=np.isin(edges,earlier_list)&(np.maximum(positive,negative)>=required)
    ranges=np.stack(site_deviations);lo=ranges[:,0].max(0);hi=ranges[:,1].min(0)
    if (hi<=lo).any():
        raise ValueError("Candidate deviation intervals have no shared range")
    t=np.linspace(lo,hi,101)
    normalized=np.stack([np.mean([contribution(t,submodels[s,seed][1],submodels[s,seed][0])
                                  for seed in study.seeds],axis=0) for s in study.sites])
    xc=t-t.mean(0);yc=normalized-normalized.mean(1,keepdims=True)
    sl=(xc[None]*yc).sum(1)/(xc*xc).sum(0)
    residual=yc-xc[None]*sl[:,None,:];rng=np.ptp(normalized,axis=1)
    pct=100*np.divide(np.ptp(residual,axis=1),rng,out=np.full_like(rng,np.nan),where=rng>0)
    for name,reducer in [("min",np.nanmin),("median",np.nanmedian),("max",np.nanmax)]:
        table["deviation_grid_"+name+"_percent"]=reducer(pct,axis=0)
    table["sites_same_slope"]=(np.sign(sl)==np.sign(sl.mean(0))).sum(0)
    table["min_site_slope"]=sl.min(0)
    table["max_site_slope"]=sl.max(0)
    table["deviation_grid_low"]=t[0]
    table["deviation_grid_high"]=t[-1]
    if study.atlas is not None and "aal_name" in study.atlas:
        labels=study.atlas.aal_name.to_numpy()
        a,b=np.triu_indices(len(labels),1)
        table["AAL_i"]=labels[a[edges]]
        table["AAL_j"]=labels[b[edges]]
    result=[pd.DataFrame({"edge_index_0based":edge,"site":site,"t":t[:,j],"g":normalized[i,:,j]})
            for i,site in enumerate(study.sites) for j,edge in enumerate(edges)]
    study.save("candidate_deviation_curves",pd.concat(result,ignore_index=True))
    study.save("candidates",table.reset_index())
