from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ..sefc.fc import SparsifyConfig, build_normalized_adjacency, num_fc_edges, vectorize_upper_triangular


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class EdgeMLPBackbone(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int = 512, depth: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_edges = num_fc_edges(num_nodes)
        layers: list[nn.Module] = [nn.LayerNorm(self.num_edges), nn.Linear(self.num_edges, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(max(depth - 1, 0)):
            layers.append(ResidualMLPBlock(hidden_dim, dropout))
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 2))
        self.embedding_dim = hidden_dim

    def forward(self, fc: torch.Tensor) -> dict[str, torch.Tensor]:
        edges = vectorize_upper_triangular(fc)
        emb = self.encoder(edges)
        logits = self.classifier(emb)
        return {"logits": logits, "embedding": emb, "edge_values": edges}


class DenseGraphLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        msg = torch.bmm(adj, h)
        out = self.linear(msg)
        out = self.norm(out)
        out = F.gelu(out)
        return self.dropout(out) + self.skip(h)


class FCGraphBackbone(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int = 128, depth: int = 2, dropout: float = 0.2, sparsify_config: SparsifyConfig | None = None):
        super().__init__()
        self.num_nodes = num_nodes
        self.sparsify_config = sparsify_config or SparsifyConfig()
        layers = []
        in_dim = num_nodes
        for _ in range(max(depth, 1)):
            layers.append(DenseGraphLayer(in_dim, hidden_dim, dropout))
            in_dim = hidden_dim
        self.layers = nn.ModuleList(layers)
        self.classifier = nn.Sequential(nn.LayerNorm(hidden_dim * 3), nn.Linear(hidden_dim * 3, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2))
        self.embedding_dim = hidden_dim * 3

    def forward(self, fc: torch.Tensor) -> dict[str, torch.Tensor]:
        if fc.ndim != 3 or fc.shape[1:] != (self.num_nodes, self.num_nodes):
            raise ValueError(f"Expected FC tensor shape (B, {self.num_nodes}, {self.num_nodes}), got {tuple(fc.shape)}")
        adj = build_normalized_adjacency(fc, self.sparsify_config)
        h = fc
        for layer in self.layers:
            h = layer(h, adj)
        emb = torch.cat([h.mean(dim=1), h.amax(dim=1), h.amin(dim=1)], dim=-1)
        logits = self.classifier(emb)
        return {"logits": logits, "embedding": emb, "adjacency": adj}


class HybridBackbone(nn.Module):
    def __init__(self, num_nodes: int, edge_hidden_dim: int = 512, graph_hidden_dim: int = 128, edge_depth: int = 3, graph_depth: int = 2, dropout: float = 0.2, sparsify_config: SparsifyConfig | None = None):
        super().__init__()
        self.edge = EdgeMLPBackbone(num_nodes, edge_hidden_dim, edge_depth, dropout)
        self.graph = FCGraphBackbone(num_nodes, graph_hidden_dim, graph_depth, dropout, sparsify_config)
        dim = self.edge.embedding_dim + self.graph.embedding_dim
        self.classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, max(128, dim // 2)), nn.GELU(), nn.Dropout(dropout), nn.Linear(max(128, dim // 2), 2))
        self.embedding_dim = dim

    def forward(self, fc: torch.Tensor) -> dict[str, torch.Tensor]:
        edge_out = self.edge(fc)
        graph_out = self.graph(fc)
        emb = torch.cat([edge_out["embedding"], graph_out["embedding"]], dim=-1)
        logits = self.classifier(emb)
        return {"logits": logits, "embedding": emb, "edge_values": edge_out["edge_values"], "adjacency": graph_out.get("adjacency")}


def build_backbone(kind: str, num_nodes: int, hidden_dim: int, gcn_hidden_dim: int, mlp_depth: int, gcn_layers: int, dropout: float, sparsify_config: SparsifyConfig) -> nn.Module:
    if kind != "hybrid":
        raise ValueError("Expected the hybrid backbone")
    return HybridBackbone(num_nodes=num_nodes, edge_hidden_dim=hidden_dim, graph_hidden_dim=gcn_hidden_dim, edge_depth=mlp_depth, graph_depth=gcn_layers, dropout=dropout, sparsify_config=sparsify_config)
