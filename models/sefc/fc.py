from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal

import numpy as np
import torch

SparsifyMode = Literal["topk", "threshold", "proportional", "none"]


@dataclass(frozen=True)
class SparsifyConfig:
    mode: SparsifyMode = "topk"
    top_k: int = 20
    threshold: float = 0.2
    proportion: float = 0.15
    add_self_loops: bool = True
    eps: float = 1e-8


def num_fc_edges(num_nodes: int) -> int:
    return num_nodes * (num_nodes - 1) // 2


def upper_triangular_indices(num_nodes: int, device: torch.device | None = None) -> torch.Tensor:
    return torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)


def upper_triangular_indices_numpy(num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(num_nodes, k=1)


def vectorize_upper_triangular(fc: torch.Tensor) -> torch.Tensor:
    if fc.ndim not in (2, 3):
        raise ValueError(f"Expected FC tensor with 2 or 3 dimensions, got {tuple(fc.shape)}")
    if fc.shape[-1] != fc.shape[-2]:
        raise ValueError(f"Expected square FC matrix, got {tuple(fc.shape)}")
    idx = upper_triangular_indices(fc.shape[-1], fc.device)
    return fc[..., idx[0], idx[1]]


def vectorize_upper_triangular_numpy(fc: np.ndarray) -> np.ndarray:
    arr = np.asarray(fc)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected FC array with 2 or 3 dimensions, got {arr.shape}")
    if arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"Expected square FC matrix, got {arr.shape}")
    row, col = upper_triangular_indices_numpy(arr.shape[-1])
    return arr[..., row, col]


def reconstruct_symmetric_matrix(edges: np.ndarray, num_nodes: int) -> np.ndarray:
    arr = np.asarray(edges)
    expected = num_fc_edges(num_nodes)
    if arr.shape[-1] != expected:
        raise ValueError(f"Expected last dimension {expected}, got {arr.shape[-1]}")
    out = np.zeros(arr.shape[:-1] + (num_nodes, num_nodes), dtype=arr.dtype)
    row, col = upper_triangular_indices_numpy(num_nodes)
    out[..., row, col] = arr
    out[..., col, row] = arr
    return out


def reconstruct_symmetric_matrix_torch(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    expected = num_fc_edges(num_nodes)
    if edges.shape[-1] != expected:
        raise ValueError(f"Expected last dimension {expected}, got {edges.shape[-1]}")
    out = edges.new_zeros(edges.shape[:-1] + (num_nodes, num_nodes))
    idx = upper_triangular_indices(num_nodes, edges.device)
    out[..., idx[0], idx[1]] = edges
    out[..., idx[1], idx[0]] = edges
    return out


def preprocess_fc_matrices(fc: np.ndarray, num_nodes: int, fisher_z: bool = False) -> np.ndarray:
    arr = np.asarray(fc)
    if arr.ndim == 2 and arr.shape[1] == num_fc_edges(num_nodes):
        arr = reconstruct_symmetric_matrix(arr, num_nodes)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (num_nodes, num_nodes):
        raise ValueError(f"Expected FC shape (N, {num_nodes}, {num_nodes}) or edge shape (N, {num_fc_edges(num_nodes)}), got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = 0.5 * (arr + np.swapaxes(arr, -1, -2))
    diag = np.arange(num_nodes)
    arr[:, diag, diag] = 0.0
    if fisher_z:
        arr = np.clip(arr, -0.999999, 0.999999)
        arr = np.arctanh(arr).astype(np.float32)
        arr[:, diag, diag] = 0.0
    return arr.astype(np.float32, copy=False)


def build_normalized_adjacency(fc: torch.Tensor, config: SparsifyConfig) -> torch.Tensor:
    if fc.ndim != 3 or fc.shape[-1] != fc.shape[-2]:
        raise ValueError(f"Expected batch of square FC matrices, got {tuple(fc.shape)}")
    batch_size, num_nodes, _ = fc.shape
    values = fc.abs()
    eye_bool = torch.eye(num_nodes, dtype=torch.bool, device=fc.device).unsqueeze(0)
    values = values.masked_fill(eye_bool, 0.0)
    if config.mode == "none":
        mask = ~eye_bool.expand(batch_size, -1, -1)
    elif config.mode == "topk":
        k = max(1, min(config.top_k, num_nodes - 1))
        top_idx = values.topk(k, dim=-1).indices
        mask = torch.zeros_like(values, dtype=torch.bool)
        mask.scatter_(-1, top_idx, True)
        mask = mask.masked_fill(eye_bool, False)
        mask = mask | mask.transpose(-1, -2)
    elif config.mode == "threshold":
        mask = (values >= config.threshold).masked_fill(eye_bool, False)
    elif config.mode == "proportional":
        idx = upper_triangular_indices(num_nodes, fc.device)
        upper = values[:, idx[0], idx[1]]
        keep = max(1, min(num_fc_edges(num_nodes), ceil(config.proportion * num_fc_edges(num_nodes))))
        top_idx = upper.topk(keep, dim=-1).indices
        flat_mask = torch.zeros_like(upper, dtype=torch.bool)
        flat_mask.scatter_(1, top_idx, True)
        mask = torch.zeros_like(values, dtype=torch.bool)
        mask[:, idx[0], idx[1]] = flat_mask
        mask[:, idx[1], idx[0]] = flat_mask
    else:
        raise ValueError(f"Unknown sparsification mode: {config.mode}")
    adj = values * mask.to(values.dtype)
    if config.add_self_loops:
        adj = adj + torch.eye(num_nodes, dtype=adj.dtype, device=fc.device).unsqueeze(0)
    degree = adj.sum(dim=-1).clamp_min(config.eps)
    inv = degree.rsqrt()
    return adj * inv.unsqueeze(-1) * inv.unsqueeze(-2)
