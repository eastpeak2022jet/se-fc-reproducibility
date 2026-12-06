from __future__ import annotations

import torch
import torch.nn.functional as F

def minimal_v2_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    lambda_fused: float = 1.0,
    lambda_sparse: float = 1e-4,
    class_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    base = F.cross_entropy(
        outputs["base_logits"],
        labels,
        weight=class_weight,
    )
    fused = (
        F.cross_entropy(outputs["logits"], labels, weight=class_weight)
        if float(lambda_fused) != 0.0
        else base.new_zeros(())
    )
    theta = outputs.get("theta")
    if theta is None:
        if float(lambda_sparse) != 0.0:
            raise KeyError("theta is required when lambda_sparse is non-zero")
        sparse = base.new_zeros(())
    else:
        sparse = (
            theta.abs().mean()
            if float(lambda_sparse) != 0.0
            else base.new_zeros(())
        )
    total = base + float(lambda_fused) * fused + float(lambda_sparse) * sparse
    parts = {
        "total": total.detach(),
        "base": base.detach(),
        "fused": fused.detach(),
        "sparse": sparse.detach(),
    }
    return total, parts
