"""Site-equal LOSO estimates with paired within-class bootstrap and exact site tests."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

MODELS = ["overall","shape_lr","standalone_lr","mlp","hybrid_full","hybrid_no_explanation"]
CONTRASTS = [(m, "overall") for m in MODELS[1:]] + [("hybrid_full", "hybrid_no_explanation")]
METRICS = ["auc","acc","bac","sensitivity","specificity"]
BOOT_SEED = 20261130

def bootstrap_aucs(by_site, models, n_replicates, seed):
    """Draw paired subjects within each site/class, using the same draw across seeds."""
    rng = np.random.default_rng(seed)
    totals = np.zeros((n_replicates, len(models)))
    for site_folds in by_site.values():
        labels = site_folds[0][0]
        positive, negative = labels == 1, labels == 0
        n_positive, n_negative = int(positive.sum()), int(negative.sum())
        wins = np.zeros((len(models), n_positive, n_negative))
        for y_test, scores in site_folds:
            np.testing.assert_array_equal(labels, y_test)
            for index, model in enumerate(models):
                score = scores[model]
                delta = score[positive, None] - score[None, negative]
                wins[index] += (delta > 0) + 0.5 * (delta == 0)
        wins /= len(site_folds)
        pos_counts = rng.multinomial(n_positive, np.full(n_positive, 1 / n_positive), size=n_replicates)
        neg_counts = rng.multinomial(n_negative, np.full(n_negative, 1 / n_negative), size=n_replicates)
        totals += np.einsum("bi,mij,bj->bm", pos_counts, wins, neg_counts, optimize=True) / (n_positive * n_negative)
    return totals / len(by_site)

def paired_signed_rank(differences):
    """Exact two-sided Wilcoxon random sign enumeration; drop zeroes, average tied ranks."""
    differences = np.round(np.asarray(differences, dtype=float), 14)
    values = differences[differences != 0]
    if not values.size:
        return 0.0, 1.0, 0
    ranks = rankdata(np.abs(values), method="average")
    observed = ranks[values > 0].sum()
    total = ranks.sum()
    threshold = abs(observed - total / 2)
    dist = np.asarray(list(product((0, 1), repeat=len(values)))) @ ranks
    p = (np.abs(dist - total / 2) >= threshold).mean()
    return float(min(observed, total - observed)), float(p), len(values)


def holm(rows):
    adjusted = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: x["p_two_sided"])):
        adjusted = max(adjusted, min(1.0, (len(rows) - i) * row["p_two_sided"]))
        row["p_holm"] = adjusted
        row["holm_family_size"] = len(rows)

def performance(data, seeds, ds, out, replicates=2000):
    out.mkdir(exist_ok=True, parents=True)
    rows, bootstrap_input = [], {}
    for site in sorted(set(data.site)):
        bootstrap_input[site] = []
        for seed in seeds:
            group = data[(data.site == site) & (data.seed == seed)].sort_values("row")
            y = group.label.to_numpy()
            assert set(y) == {0, 1}
            margins = {name: group[name].to_numpy(dtype=float) for name in MODELS}
            bootstrap_input[site].append((y, margins))
            for name, pred in margins.items():
                case = pred >= 0
                sen, spec = case[y == 1].mean(), (~case[y == 0]).mean()
                rows.append(dict(dataset=ds, model=name, seed=seed, site=site, n=len(y),
                                 auc=roc_auc_score(y, pred), acc=(case == y).mean(),
                                 bac=(sen + spec) / 2, sensitivity=sen, specificity=spec))
    folds = pd.DataFrame(rows)
    folds[["dataset","model","seed","site","n","auc"]].to_csv(out/"site_auc.csv",index=False)
    by_seed = folds.groupby(["dataset","model","seed"],as_index=False)[METRICS].mean()
    by_seed.to_csv(out/"per_seed.csv",index=False)
    summary = by_seed.groupby(["dataset","model"])[METRICS].agg(["mean","std","min","max"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out/"main_performance.csv",index=False)
    means = folds.groupby(["site","model"]).auc.mean().unstack()
    boot = bootstrap_aucs(bootstrap_input, MODELS, replicates, BOOT_SEED)
    contrasts = []
    for left, right in CONTRASTS:
        diff = (means[left] - means[right]).to_numpy()
        rank_stat, p, nontied = paired_signed_rank(diff)
        change = boot[:, MODELS.index(left)] - boot[:, MODELS.index(right)]
        q1, q2 = np.quantile(change,[.025,.975])
        contrasts.append(dict(dataset=ds,model=left,reference_model=right,delta_auc=diff.mean(),
                              ci95_low=q1,ci95_high=q2,better_sites=int(sum(diff.round(14)>0)),
                              tied_sites=len(diff)-nontied,n_sites=len(diff),signed_rank=rank_stat,
                              p_two_sided=p))
    holm(contrasts)
    pd.DataFrame(contrasts).to_csv(out/"paired_auc.csv",index=False)
    print(ds, len(folds), "fold AUCs;", len(contrasts), "paired contrasts")
