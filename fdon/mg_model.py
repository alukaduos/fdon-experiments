# -*- coding: utf-8 -*-
"""
FDON-MG model: LearnableTakens -> Fastformer(fused) -> residual proj -> DeepONet.

Structure/optimisation copied from fdon_opt/exp_fdon.py (the wrapped-FDON
reference), changes for the MG large-scale experiment:
  * Takens delay is a LEARNABLE continuous parameter (linear-interpolation
    gather, differentiable) instead of a fixed integer index table.
  * DeepONet branch/trunk widened +2 layers x2 width (default 5x256).
  * Trunk location coords normalised to [-1,1] (raw 0..587 integers are not
    ReLU-friendly).
  * no_embed ablation: contiguous chunks instead of delay sampling
    (isolates the delay-embedding contribution).
  * no_fastformer ablation: raw window straight into the DeepONet head.
"""
import numpy as np
import torch
import torch.nn as nn


class FNN(nn.Module):
    """ReLU feed-forward net (branch/trunk)."""

    def __init__(self, layer_sizes, activation):
        super().__init__()
        self.activation = activation
        self.linears = nn.ModuleList()
        for i in range(1, len(layer_sizes)):
            self.linears.append(nn.Linear(layer_sizes[i - 1], layer_sizes[i]))

    def forward(self, x):
        for lin in self.linears[:-1]:
            x = self.activation(lin(x))
        return self.linears[-1](x)


class FastformerOpt(nn.Module):
    """Fused Fastformer (numerically equivalent to Fastformer for all-True
    masks; no padding here)."""

    def __init__(self, dim, decode_dim):
        super().__init__()
        self.to_qkv = nn.Linear(dim, decode_dim * 3, bias=False)
        self.weight_r = nn.Linear(decode_dim, decode_dim, bias=False)
        self.weight_alpha = nn.Parameter(torch.randn(decode_dim))
        self.weight_beta = nn.Parameter(torch.randn(decode_dim))
        self.scale_factor = decode_dim ** -0.5

    def forward(self, x, mask=None):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        alpha_weight = (q * self.weight_alpha * self.scale_factor).softmax(dim=-1)
        global_query = (q * alpha_weight).sum(dim=1)
        p = global_query.unsqueeze(1) * k
        beta_weight = (p * self.weight_beta * self.scale_factor).softmax(dim=-1)
        global_key = (p * beta_weight).sum(dim=1)
        return self.weight_r(global_key.unsqueeze(1) * v) + q


class LearnableTakens(nn.Module):
    """Takens delay embedding with a learnable CONTINUOUS delay tau.

    x: (B, L) -> (B, n_token, m) with positions P[i,j] = i + j*tau sampled by
    linear interpolation (differentiable w.r.t. tau). Indices are clamped to
    the window, so tau may safely explore past the full-coverage limit
    (n_token-1)+(m-1)*tau = L-1.
    """

    def __init__(self, tau_init, m, lookback, n_token, tau_min=2.0, tau_max=None):
        super().__init__()
        self.m = int(m)
        self.L = int(lookback)
        self.n_token = int(n_token)
        self.tau_min = float(tau_min)
        if tau_max is None:
            tau_max = tau_init + 4.0
        self.tau_max = float(max(tau_max, tau_init + 1e-3))
        p = (float(tau_init) - self.tau_min) / (self.tau_max - self.tau_min)
        p = min(max(p, 1e-3), 1.0 - 1e-3)
        self.theta = nn.Parameter(torch.tensor(float(np.log(p / (1.0 - p)))))
        self.register_buffer("i_idx", torch.arange(self.n_token, dtype=torch.float32).unsqueeze(1))
        self.register_buffer("j_idx", torch.arange(self.m, dtype=torch.float32).unsqueeze(0))
        self.tau_safe_max = (self.L - 1 - (self.n_token - 1)) / max(self.m - 1, 1)

    def tau_tensor(self):
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.theta)

    def tau_value(self):
        with torch.no_grad():
            return float(self.tau_tensor())

    def forward(self, x):
        tau = self.tau_tensor()                      # differentiable
        P = self.i_idx + self.j_idx * tau            # (n_token, m)
        i0 = P.floor().clamp(0.0, self.L - 2)
        frac = (P - i0).clamp(0.0, 1.0)
        i0 = i0.long()
        i1 = (i0 + 1).clamp(max=self.L - 1)
        x0 = x[:, i0]                                # (B, n_token, m)
        x1 = x[:, i1]
        return (1.0 - frac) * x0 + frac * x1


class DeepONetHead(nn.Module):
    """Deep-DeepONet head: branch FNN over the window, trunk FNN over the
    horizon location, einsum inner product (classic DeepONet)."""

    def __init__(self, branch_sizes, trunk_sizes, trunk_type="relu"):
        super().__init__()
        self.trunk_type = trunk_type
        self.branch = FNN(branch_sizes, nn.functional.relu)
        self.trunk = FNN(trunk_sizes, nn.functional.relu)
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_func, x_loc):
        b_out = self.branch(x_func)                  # (B, p)
        t_out = self.trunk(x_loc)                    # (n, p)
        if self.trunk_type == "relu":
            t_out = nn.functional.relu(t_out)
        return torch.einsum("bi,ni->bn", b_out, t_out) + self.b


class FDONMG(nn.Module):
    """FDON for MG with learnable Takens delay + ablations."""

    def __init__(self, lookback, horizon, m, n_token, tau_init,
                 learn_tau=True, branch_hidden=(256, 256, 256, 256, 256),
                 trunk_hidden=(256, 256, 256, 256, 256), fast_opt=True,
                 no_embed=False, no_fastformer=False, trunk_norm=True,
                 tau_min=2.0, tau_max=None):
        super().__init__()
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.m = int(m)
        self.n_token = int(n_token)
        self.no_embed = no_embed
        self.no_fastformer = no_fastformer
        self.trunk_norm = trunk_norm
        self.learn_tau = learn_tau
        if not no_fastformer:
            self.takens = LearnableTakens(tau_init, m, lookback, n_token,
                                          tau_min=tau_min, tau_max=tau_max)
            if not learn_tau:
                self.takens.theta.requires_grad_(False)
            self.fast = FastformerOpt(dim=m, decode_dim=m) if fast_opt \
                else FastformerOpt(dim=m, decode_dim=m)
            self.proj = nn.Linear(n_token * m, lookback)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        self.don = DeepONetHead([lookback] + list(branch_hidden),
                                [1] + list(trunk_hidden), trunk_type="relu")

    def tau_value(self):
        if self.no_fastformer or self.no_embed:
            return None
        return self.takens.tau_value()

    def forward(self, x, x_loc):
        if self.no_fastformer:
            z = x
        else:
            if self.no_embed:
                emb = x.reshape(x.size(0), self.n_token, self.m)
            else:
                emb = self.takens(x)
            att = self.fast(emb)
            z = self.proj(att.reshape(x.size(0), -1)) + x
        if self.trunk_norm:
            x_loc = (x_loc / (self.horizon - 1.0)) * 2.0 - 1.0
        return self.don(z, x_loc)
