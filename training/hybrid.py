"""Training and inference for the joint minimal objective and backbone-only ablation."""
from __future__ import annotations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.hybrid import engine
from models.hybrid.losses import minimal_v2_loss
from models.hybrid.metrics import best_bac_threshold, binary_metrics
from models.sefc.data import EdgeStandardizer, TorchFCDataset
from models.sefc.fc import reconstruct_symmetric_matrix_torch
from models.sefc.utils import class_weight_from_labels, set_seed


def epoch_loss(model, loader, optimizer, scaler, weights, cfg, device):
    model.train()
    sums = {}
    for batch in loader:
        x = batch["fc"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with engine.autocast_context(scaler.is_enabled()):
            out = model(x, alpha=cfg.alpha, tau=1.0)
            loss, parts = minimal_v2_loss(out, y, cfg.lambda_fused, cfg.lambda_sparse, weights)
        scaler.scale(loss).backward()
        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        for key, value in parts.items():
            sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
    return {"train_" + k: v / len(loader) for k, v in sums.items()}


def fit(data, split, cfg, seed, device, dest):
    set_seed(seed)
    torch.set_num_threads(cfg.torch_threads)
    train_idx, val_idx, test_idx = split
    normalizer = EdgeStandardizer(cfg.num_nodes, clip=cfg.standardize_clip).fit(data.fc[train_idx])
    normalized = normalizer.transform(data.fc)
    train, val, test = [TorchFCDataset(normalized[idx], data.labels[idx], cfg.num_nodes) for idx in split]
    train_loader = engine.make_train_loader(train, cfg)
    val_loader = DataLoader(val, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    model = engine.build_model(cfg).to(device)
    weights = class_weight_from_labels(data.labels[train_idx]).to(device) if cfg.class_weight else None
    optimizer = engine.build_optimizer(model, cfg)
    scaler = engine.make_grad_scaler(cfg.amp and device.type == "cuda")
    best_score, best_epoch, best_state = -np.inf, 0, None
    history = []
    for epoch in range(1, cfg.epochs + 1):
        losses = epoch_loss(model, train_loader, optimizer, scaler, weights, cfg, device)
        val_out = engine.predict(model, val_loader, device, alpha=cfg.alpha, tau=1.0)
        threshold, _ = best_bac_threshold(val_out["labels"], val_out["prob"])
        metrics = binary_metrics(val_out["labels"], val_out["prob"], threshold)
        score = metrics["auc"] if np.isfinite(metrics["auc"]) else metrics["bac"]
        history.append({"epoch":epoch, **losses, **{"val_" + k:v for k,v in metrics.items()}})
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch - best_epoch >= cfg.patience:
            break
    if best_state is None:
        raise ValueError("No valid validation checkpoint")
    model.load_state_dict(best_state)
    full = cfg.ablation == "full"
    pred = engine.predict(model, test_loader, device, alpha=cfg.alpha, tau=1.0, return_explanations=full)
    val_pred = engine.predict(model, val_loader, device, alpha=cfg.alpha, tau=1.0)
    fused, base = pred["logits"].astype(np.float64), pred["base_logits"].astype(np.float64)
    arrays = dict(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, y_test=data.labels[test_idx],
                  test_margin=fused[:,1]-fused[:,0], backbone_test_margin=base[:,1]-base[:,0],
                  probability=pred["prob"], backbone_probability=torch.softmax(torch.from_numpy(pred["base_logits"]),dim=1)[:,1].numpy(),
                  y_val=data.labels[val_idx], val_score=val_pred["prob"])
    if full:
        arrays["evidence"] = pred["evidence"]
    np.savez_compressed(dest / "fold.npz", **arrays)
    np.savez(dest / "standardizer.npz", **normalizer.state_dict())
    torch.save(best_state, dest / "checkpoint.pt")
    (dest / "config.json").write_text(json.dumps(vars(cfg),indent=2), encoding="utf8")
    (dest / "history.json").write_text(json.dumps(history,indent=2), encoding="utf8")
    return {"best_epoch":best_epoch,"n_epochs":len(history),"val_auc":best_score,
            "test_auc":binary_metrics(pred["labels"],arrays["test_margin"])["auc"]}


def load_predictor(fold_dir, device="cpu"):
    """Return case probabilities for a batch of already standardized upper triangles."""
    path = Path(fold_dir)
    cfg = SimpleNamespace(**json.loads((path / "config.json").read_text(encoding="utf8")))
    model = engine.build_model(cfg).to(device)
    model.load_state_dict(torch.load(path / "checkpoint.pt",map_location=device))
    model.eval()

    @torch.no_grad()
    def probability(standardized_edges):
        edges = torch.as_tensor(standardized_edges,dtype=torch.float32,device=device)
        fc = reconstruct_symmetric_matrix_torch(edges,cfg.num_nodes)
        logits = model(fc, alpha=cfg.alpha,tau=1.0)["logits"]
        return torch.softmax(logits,dim=1)[:,1].cpu().numpy().astype(np.float64)

    return probability
