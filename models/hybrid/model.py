from __future__ import annotations

from math import log, sqrt

import torch
from torch import nn
import torch.nn.functional as F

from .backbones import build_backbone
from ..sefc.fc import SparsifyConfig, num_fc_edges, vectorize_upper_triangular


class SelfExplainingHead(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int = 512, rank: int = 48, dropout: float = 0.2, detach_backbone_logits: bool = False, coefficient_mode: str = "signed_tanh", gate_init_mode: str = "zero", target_sparsity: float = 0.15, gate_prior_target: float = 0.3, tau_start: float = 1.0, gate_sharpness: float = 1.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_edges = num_fc_edges(num_nodes)
        self.rank = rank
        self.detach_backbone_logits = detach_backbone_logits
        if coefficient_mode not in {"signed_tanh", "temperature_mask"}:
            raise ValueError(f"Unknown coefficient mode: {coefficient_mode}")
        self.coefficient_mode = coefficient_mode
        if gate_init_mode not in {"zero", "soft_prior", "sparse_prior"}:
            raise ValueError(f"Unknown gate initialization mode: {gate_init_mode}")
        if gate_init_mode != "zero" and coefficient_mode != "temperature_mask":
            raise ValueError("gate prior initialization requires temperature_mask")
        if not 0.0 < target_sparsity < 1.0:
            raise ValueError("target_sparsity must be strictly between 0 and 1")
        if not 0.0 < gate_prior_target < 1.0:
            raise ValueError("gate_prior_target must be strictly between 0 and 1")
        if tau_start <= 0:
            raise ValueError("tau_start must be positive")
        if gate_sharpness <= 0:
            raise ValueError("gate_sharpness must be positive")
        self.gate_init_mode = gate_init_mode
        self.gate_sharpness = float(gate_sharpness)
        self.edge_encoder = nn.Sequential(nn.LayerNorm(self.num_edges), nn.Linear(self.num_edges, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.logit_encoder = nn.Sequential(nn.LayerNorm(2), nn.Linear(2, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, hidden_dim))
        self.context_encoder = nn.Sequential(nn.LayerNorm(hidden_dim * 2), nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, rank), nn.Tanh())
        self.edge_basis = nn.Parameter(torch.empty(rank, self.num_edges))
        self.class_templates = nn.Parameter(torch.zeros(2, self.num_edges))
        self.edge_bias = nn.Parameter(torch.zeros(self.num_edges))
        self.coef_scale = nn.Parameter(torch.tensor(0.5))
        self.delta_bias = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.edge_basis, mean=0.0, std=0.02)
        if gate_init_mode != "zero":
            prior_target = (
                float(target_sparsity)
                if gate_init_mode == "sparse_prior"
                else float(gate_prior_target)
            )
            theta_target = float(tau_start) / self.gate_sharpness * log(
                prior_target / (1.0 - prior_target)
            )
            initial_scale = float(F.softplus(self.coef_scale.detach()).item())
            nn.init.constant_(self.edge_bias, theta_target / initial_scale)

    def forward(self, edge_values: torch.Tensor, base_logits: torch.Tensor, tau: float = 1.0) -> dict[str, torch.Tensor]:
        logits_for_head = base_logits.detach() if self.detach_backbone_logits else base_logits
        edge_context = self.edge_encoder(edge_values)
        logit_context = self.logit_encoder(logits_for_head)
        context = self.context_encoder(torch.cat([edge_context, logit_context], dim=-1))
        base_prob = torch.softmax(logits_for_head, dim=-1)
        template = base_prob @ self.class_templates
        raw_coef = context @ self.edge_basis + template + self.edge_bias
        theta_logits = F.softplus(self.coef_scale) * raw_coef
        if self.coefficient_mode == "temperature_mask":
            temperature = max(float(tau), 1e-6)
            coef = torch.sigmoid(
                self.gate_sharpness * theta_logits / temperature
            )
        else:
            coef = torch.tanh(theta_logits)
        evidence = coef * edge_values
        delta = evidence.sum(dim=-1) / sqrt(self.num_edges) + self.delta_bias
        explanation_logits = torch.stack([-delta, delta], dim=-1)
        return {"context": context, "coef": coef, "theta": coef, "theta_logits": theta_logits, "gate": coef, "evidence": evidence, "delta": delta, "explanation_logits": explanation_logits}


class SEFCModel(nn.Module):
    def __init__(self, num_nodes: int = 116, backbone: str = "hybrid", hidden_dim: int = 512, gcn_hidden_dim: int = 128, gcn_layers: int = 2, mlp_depth: int = 3, explanation_rank: int = 48, explanation_hidden_dim: int = 512, dropout: float = 0.2, sparsify_config: SparsifyConfig | None = None, detach_backbone_logits: bool = False, stop_explainer_gradient_to_backbone: bool = False, coefficient_mode: str = "signed_tanh", gate_init_mode: str = "zero", target_sparsity: float = 0.15, gate_prior_target: float = 0.3, tau_start: float = 1.0, gate_sharpness: float = 1.0, use_explanation: bool = True):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_edges = num_fc_edges(num_nodes)
        cfg = sparsify_config or SparsifyConfig()
        self.backbone_name = backbone
        self.use_explanation = bool(use_explanation)
        self.stop_explainer_gradient_to_backbone = stop_explainer_gradient_to_backbone
        self.backbone = build_backbone(backbone, num_nodes, hidden_dim, gcn_hidden_dim, mlp_depth, gcn_layers, dropout, cfg)
        self.explainer = (
            SelfExplainingHead(num_nodes=num_nodes, hidden_dim=explanation_hidden_dim, rank=explanation_rank, dropout=dropout, detach_backbone_logits=detach_backbone_logits, coefficient_mode=coefficient_mode, gate_init_mode=gate_init_mode, target_sparsity=target_sparsity, gate_prior_target=gate_prior_target, tau_start=tau_start, gate_sharpness=gate_sharpness)
            if self.use_explanation
            else None
        )

    def forward(self, fc: torch.Tensor, alpha: float | torch.Tensor = 1.0, tau: float = 1.0) -> dict[str, torch.Tensor]:
        backbone_out = self.backbone(fc)
        edge_values = backbone_out.get("edge_values")
        if edge_values is None:
            edge_values = vectorize_upper_triangular(fc)
        base_logits = backbone_out["logits"]
        if self.explainer is None:
            out = {
                "logits": base_logits,
                "base_logits": base_logits,
                "graph_embedding": backbone_out["embedding"],
                "edge_values": edge_values,
                "delta": base_logits.new_zeros(base_logits.shape[0]),
                "explanation_logits": base_logits.new_zeros(base_logits.shape),
            }
            if "adjacency" in backbone_out:
                out["adjacency"] = backbone_out["adjacency"]
            return out
        if self.stop_explainer_gradient_to_backbone:
            explainer_edge_values = edge_values.detach()
            explainer_base_logits = base_logits.detach()
            fusion_base_logits = base_logits.detach()
        else:
            explainer_edge_values = edge_values
            explainer_base_logits = base_logits
            fusion_base_logits = base_logits
        explainer_out = self.explainer(explainer_edge_values, explainer_base_logits, tau=tau)
        logits = fusion_base_logits + alpha * explainer_out["explanation_logits"]
        out = {"logits": logits, "base_logits": base_logits, "graph_embedding": backbone_out["embedding"], "edge_values": explainer_edge_values}
        if "adjacency" in backbone_out:
            out["adjacency"] = backbone_out["adjacency"]
        out.update(explainer_out)
        return out

    def backbone_parameters(self):
        return self.backbone.parameters()

    def explainer_parameters(self):
        if self.explainer is not None:
            yield from self.explainer.parameters()
