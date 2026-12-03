# -*- coding: utf-8 -*-
"""Standalone FNN (ReLU feed-forward net) extracted from
case2_compare/recompare_v2/run_fdon_v2.py for the embed-when pilot harness,
so that case5_ablation is self-contained."""
import torch.nn as nn


class FNN(nn.Module):
    """ReLU feed-forward net (branch)."""

    def __init__(self, layer_sizes, activation):
        super().__init__()
        self.activation = activation
        self.linears = nn.ModuleList()
        for i in range(1, len(layer_sizes)):
            self.linears.append(nn.Linear(layer_sizes[i - 1], layer_sizes[i]))

    def forward(self, x):
        for j, lin in enumerate(self.linears[:-1]):
            x = self.activation(lin(x))
        return self.linears[-1](x)
