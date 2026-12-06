from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from .sefc.data import EdgeStandardizer
from .sefc.fc import vectorize_upper_triangular_numpy
from .sefc.utils import parse_float_list

def safe_auc(y, s):
    y = np.asarray(y).astype(int)
    return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def fit_lr(x, y, c):
    model = LogisticRegression(C=c, class_weight="balanced", max_iter=10000, tol=1e-6)
    model.fit(x, y)
    return model


def run_fold(data, target_site, seed, args, split):
    train_idx, val_idx, target_idx = split
    std = EdgeStandardizer(args.num_nodes, clip=args.standardize_clip).fit(data.fc[train_idx])
    edges = std.transform_edges(vectorize_upper_triangular_numpy(data.fc)).astype(np.float64)
    x_tr, y_tr = edges[train_idx], data.labels[train_idx]
    x_va, y_va = edges[val_idx], data.labels[val_idx]
    x_te, y_te = edges[target_idx], data.labels[target_idx]

    grid = parse_float_list(args.c_grid) if args.c_mode == "val" else [args.fixed_c]
    val_rows = []
    best = None
    for c in sorted(grid):  # ascending: ties keep the stronger regularization
        model = fit_lr(x_tr, y_tr, c)
        val_auc = safe_auc(y_va, model.decision_function(x_va))
        val_rows.append({"C": c, "val_auc": val_auc})
        if best is None or (not np.isnan(val_auc) and val_auc > best[1]):
            best = (c, val_auc, model)
    c, val_auc, model = best

    score_te = model.decision_function(x_te)
    w = model.coef_.ravel()
    # LR is itself additive: logit = sum_j w_j z_j + b, so e_j = w_j z_j is an exact decomposition.
    e_te = x_te * w
    rho = [spearmanr(np.abs(e_te[i]), np.abs(x_te[i]))[0] for i in range(len(target_idx))]
    row = {
        "model": "LogReg_L2",
        "dataset": args.dataset_name,
        "seed": seed,
        "held_out_site": target_site,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(target_idx),
        "n_test_label1": int(y_te.sum()),
        "validation_sites": ";".join(sorted(np.unique(data.sites[val_idx].astype(str)))),
        "c_mode": args.c_mode,
        "C": c,
        "val_auc": val_auc,
        "test_auc": safe_auc(y_te, score_te),
        "lr_spearman_abs_e_abs_z_median": float(np.median(rho)),
        "top30_abs_w_edges": ";".join(map(str, np.argsort(-np.abs(w))[:30])),
    }
    fold = {
        "train_idx": train_idx, "val_idx": val_idx, "test_idx": target_idx,
        "coef": w, "intercept": model.intercept_, "test_score": score_te,
        "std_mean": std.mean_, "std_std": std.std_,
    }
    return row, fold, val_rows
