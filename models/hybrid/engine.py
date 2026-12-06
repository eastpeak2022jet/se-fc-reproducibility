from __future__ import annotations
import argparse
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..sefc.data import TorchFCDataset
from ..sefc.fc import SparsifyConfig
from .model import SEFCModel

def build_model(args: argparse.Namespace) -> SEFCModel:
    return SEFCModel(num_nodes=args.num_nodes, backbone=args.backbone, hidden_dim=args.hidden_dim, gcn_hidden_dim=args.gcn_hidden_dim, gcn_layers=args.gcn_layers, mlp_depth=args.mlp_depth, explanation_rank=args.explanation_rank, explanation_hidden_dim=args.explanation_hidden_dim, dropout=args.dropout, sparsify_config=SparsifyConfig(mode=args.sparsify_mode, top_k=args.top_k, threshold=args.threshold, proportion=args.proportion), detach_backbone_logits=args.detach_backbone_logits, stop_explainer_gradient_to_backbone=args.stop_explainer_gradient_to_backbone, coefficient_mode="signed_tanh", gate_init_mode=args.gate_init_mode, target_sparsity=args.target_sparsity, gate_prior_target=args.gate_prior_target, tau_start=args.tau_start, gate_sharpness=args.gate_sharpness, use_explanation=args.ablation != "no_explanation")


def build_optimizer(model: SEFCModel, args: argparse.Namespace) -> torch.optim.Optimizer:
    groups = [{"params": list(model.backbone_parameters()), "lr": args.lr}]
    explainer_parameters = list(model.explainer_parameters())
    if explainer_parameters:
        groups.append({"params": explainer_parameters, "lr": args.lr * args.explainer_lr_mult})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def make_train_loader(dataset: TorchFCDataset, args: argparse.Namespace) -> DataLoader:
    if not args.full_batch:
        raise ValueError("The hybrid training protocol requires full batches")
    return DataLoader(dataset, batch_size=max(len(dataset), 1), shuffle=False, num_workers=args.num_workers)


@torch.no_grad()
def predict(model: SEFCModel, loader: DataLoader, device: torch.device, alpha: float,
            return_explanations: bool = False, tau: float = 1.0) -> dict[str, np.ndarray]:
    model.eval()
    rows = {"labels": [], "prob": [], "base_logits": [], "logits": []}
    if return_explanations:
        rows["evidence"] = []
    for batch in loader:
        out = model(batch["fc"].to(device), alpha=alpha, tau=tau)
        rows["labels"].append(batch["label"].cpu().numpy())
        rows["prob"].append(torch.softmax(out["logits"], dim=-1)[:, 1].cpu().numpy())
        for key in ("base_logits", "logits"):
            rows[key].append(out[key].cpu().numpy())
        if return_explanations:
            rows["evidence"].append(out["evidence"].cpu().numpy())
    return {key: np.concatenate(values) for key, values in rows.items()}
