"""One-hidden-layer MLP trained with grouped source-site validation."""

import time
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F
from .shape_head import balanced_weights, prepare, site_macro_auc

PREP = SimpleNamespace(num_nodes=116, standardize_clip=6.0, reference="source")


def fit(train_x, train_y, val_x, val_y, hidden, decay, seed, device, config):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(train_x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 1))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=decay)
    to_float = lambda values: torch.as_tensor(values, dtype=torch.float32, device=device)
    x_tr, y_tr = to_float(train_x), to_float(train_y)
    x_va, y_va = to_float(val_x), to_float(val_y)
    class_weights = np.bincount(train_y, minlength=2).astype(np.float64)
    if np.any(class_weights == 0):
        raise ValueError("Training partition has one class")
    tr_weights = to_float(balanced_weights(train_y))
    va_weights = to_float((len(train_y) / (2.0 * class_weights))[val_y])
    tr_weights /= tr_weights.sum()
    va_weights /= va_weights.sum()

    best_epoch, best_value = 0, float("inf")
    best_state, best_val = None, None
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_logit = model(x_tr).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(train_logit, y_tr, weight=tr_weights, reduction="sum")
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logit = model(x_va).squeeze(1)
            value = F.binary_cross_entropy_with_logits(val_logit, y_va, weight=va_weights, reduction="sum").item()
        if value < best_value:
            best_epoch, best_value = epoch, value
            best_val = val_logit.detach().clone()
            best_state = {name: param.detach().clone() for name, param in model.state_dict().items()}
        if epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("No finite validation loss was found")
    model.load_state_dict(best_state)
    return model, best_val.cpu().numpy(), best_epoch, best_value, epoch


def run_fold(data, output, device, seed, site, split, config):
    start = time.perf_counter()
    train, val, test = split
    candidates = config["configs"]
    target_indices = np.flatnonzero(data.sites == site)
    all_idx = np.concatenate([train, val, test])
    if not np.array_equal(test, target_indices) or not np.array_equal(np.sort(all_idx), np.arange(len(data.labels))):
        raise ValueError(f"Saved partition has unexpected indices: {site}")
    train_sites = data.sites[train]
    if np.any(train_sites == site) or np.any(data.sites[val] == site):
        raise ValueError(f"Target site appears in fit or validation: {site}")

    inner = list(GroupKFold(n_splits=3).split(train, groups=train_sites))
    candidate_auc = np.empty((len(candidates), len(inner)))
    candidate_epochs = np.empty_like(candidate_auc, dtype=np.int64)
    candidate_total_epochs = np.empty_like(candidate_epochs)
    for j, (tr_inner, va_inner) in enumerate(inner):
        tr, va = train[tr_inner], train[va_inner]
        tr_x, va_x = prepare(data, tr, va, PREP)
        for i, (hidden, decay) in enumerate(candidates):
            _, score, epoch, _, total = fit(tr_x, data.labels[tr], va_x, data.labels[va], hidden, decay, seed, device, config)
            candidate_auc[i, j] = site_macro_auc(data.labels[va], score, data.sites[va])
            candidate_epochs[i, j], candidate_total_epochs[i, j] = epoch, total

    means = candidate_auc.mean(axis=1)
    if not np.all(np.isfinite(means)):
        raise ValueError(f"Inner site-macro AUC is not finite: {site}")
    i = max(range(len(candidates)), key=lambda k: (means[k], -candidates[k][0], candidates[k][1]))
    hidden, decay = candidates[i]
    tr_x, eval_x = prepare(data, train, np.concatenate([val, test]), PREP)
    model, val_score, best_epoch, val_loss, total = fit(
        tr_x, data.labels[train], eval_x[:len(val)], data.labels[val], hidden, decay, seed, device, config
    )
    with torch.no_grad():
        target = torch.as_tensor(eval_x[len(val):], dtype=torch.float32, device=device)
        test_score = model(target).squeeze(1).cpu().numpy()
    test_auc = roc_auc_score(data.labels[test], test_score)
    seconds = time.perf_counter() - start
    params = {f"state_{name}": value.detach().cpu().numpy() for name, value in model.state_dict().items()}
    tmp = output.with_suffix(".partial")
    with tmp.open("wb") as handle:
        np.savez(
            handle, seed=seed, site=site, train_idx=train, val_idx=val, test_idx=test,
            y_val=data.labels[val], y_test=data.labels[test], val_score=val_score, test_score=test_score,
            best_epoch=best_epoch, val_loss=val_loss, total_epochs=total, hidden_dim=hidden, weight_decay=decay,
            candidate_auc=candidate_auc, candidate_epochs=candidate_epochs,
            candidate_total_epochs=candidate_total_epochs, seconds=seconds, **params,
        )
    tmp.replace(output)
    print(
        f"seed={seed} site={site} hidden={hidden} wd={decay:g} epoch={best_epoch}/{total} "
        f"test_auc={test_auc:.6f} wall={seconds:.2f}s",
        flush=True,
    )
