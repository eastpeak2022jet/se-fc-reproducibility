"""Print cohort counts for Table 1 or the configured Hybrid architecture for Table 2."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def cohort_rows(path):
    with np.load(path, allow_pickle=False) as arrays:
        y, site = arrays["labels"], arrays["sites"].astype(str)
    if y.ndim != 1 or site.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned prepared site codes and binary labels")
    yield ("group", "sites", "participants", "cases", "controls")
    yield ("all", len(np.unique(site)), len(y), int((y == 1).sum()), int((y == 0).sum()))
    for name in np.unique(site):
        group = y[site == name]
        yield (name, 1, len(group), int((group == 1).sum()), int((group == 0).sum()))


def architecture_rows():
    import torch
    from torch import nn
    from models.hybrid.engine import build_model

    config = Path(__file__).resolve().parents[1] / "configs" / "study.json"
    args = SimpleNamespace(**json.loads(config.read_text(encoding="utf8"))["full"])
    with torch.device("meta"):
        model = build_model(args)
    edge = model.backbone.edge
    graph = model.backbone.graph

    def layer(layer):
        if isinstance(layer, nn.Linear):
            return f"Linear({layer.in_features}, {layer.out_features})"
        if isinstance(layer, nn.LayerNorm):
            return f"LayerNorm({layer.normalized_shape[0]})"
        if isinstance(layer, nn.Dropout):
            return f"Dropout({layer.p})"
        return type(layer).__name__

    def sequence(children):
        return " -> ".join(layer(child) for child in children)

    yield ("module", "operations in forward order")
    blocks = [child for child in edge.encoder if hasattr(child, "net")]
    yield ("backbone edge embedding", sequence(c for c in edge.encoder if not hasattr(c, "net")))
    for i, block in enumerate(blocks, 1):
        yield (f"residual edge block {i}", sequence(block.net) + " -> add input")
    for i, g in enumerate(graph.layers, 1):
        operations = sequence((g.linear, g.norm)) + " -> GELU -> " + layer(g.dropout)
        yield (f"graph layer {i}", f"adjacency aggregation -> {operations} -> add {layer(g.skip)}(input)")
    width = graph.layers[-1].linear.out_features
    yield ("graph pooling", f"concatenate mean, maximum and minimum ({width} each, {graph.embedding_dim} total)")
    yield ("hybrid classifier", sequence(model.backbone.classifier))
    yield ("evidence edge encoder", sequence(model.explainer.edge_encoder))
    yield ("backbone-logit encoder", sequence(model.explainer.logit_encoder))
    yield ("context projection", sequence(model.explainer.context_encoder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--cohort", type=Path, help="Prepared private cohort NPZ")
    choice.add_argument("--architecture", action="store_true")
    args = parser.parse_args()
    output = architecture_rows() if args.architecture else cohort_rows(args.cohort)
    csv.writer(sys.stdout, delimiter="\t", lineterminator="\n").writerows(output)
