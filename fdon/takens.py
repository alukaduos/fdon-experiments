# -*- coding: utf-8 -*-
"""Delay-embedding building blocks used by the FDON operator models.

Extracted verbatim (class bodies only) from
``case2_compare/recompare_v2/run_fdon_v2.py`` (lines 90-105 and 130-142), the
training harness used for the cross-bifurcation and ablation experiments.

Only ``TakensEmbedding`` and ``FNN`` are kept: the surrounding harness carries
third-party baseline code and machine-specific paths and is intentionally not
redistributed here.  ``Siren``/``DeepONetV2``/``FastDeepONetV2`` live in
``fdon.fdon_opt`` / ``fdon.fastformer`` instead.
"""
import torch
import torch.nn as nn


class TakensEmbedding(nn.Module):
    """True Takens delay embedding: delay-coordinate vectors [x_i, x_{i+tau}, ...].

    Input (B, lookback) -> output (B, n_token, m), n_token = lookback - (m-1)*tau.
    """
    def __init__(self, tau, m, lookback):
        super().__init__()
        self.tau = tau
        self.m = m
        self.n_token = lookback - (m - 1) * tau
        idx = torch.arange(m) * tau                     # (m,)
        idx = idx.unsqueeze(0) + torch.arange(self.n_token).unsqueeze(1)  # (n_token, m)
        self.register_buffer("idx", idx)

    def forward(self, x):
        return x[:, self.idx]  # (B, n_token, m)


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
