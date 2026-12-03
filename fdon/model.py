# -*- coding: utf-8 -*-
"""FDON (wrapped) model for the MG 1-LS short-term prediction task.

Structure = final FDON wrap configuration (reference: fdon_opt/exp_fdon.py):
  Takens(tau=7, m=28) -> FastformerOpt -> residual proj -> DeepONet head with
  in_fnn / out_fnn wrappers, branch/trunk single LINEAR layer, einsum combine,
  trunk location coords normalised to [-1, 1].

Width note: MG lookback=horizon=196 > 128, so the original Lorenz width (128)
formed a bottleneck in the in/out FNN waist. Widened to 256 (in_fnn 196->256->
256->196, out_fnn 196->256->196, branch/trunk p=256) to remove the 128<196
information bottleneck while keeping the DeepONet head linear (the wrap).

lookback = horizon = d*tau = 28*7 = 196 = 1 Lyapunov scale (lambda=0.005, dt=1).
"""
import torch
import torch.nn as nn

LOOKBACK = 196
HORIZON = 196
TAU = 7
M_EMB = 28
N_TOKEN = LOOKBACK - (M_EMB - 1) * TAU  # 7


class FNN(nn.Module):
    """ReLU feed-forward net (branch / trunk / wrappers)."""

    def __init__(self, layer_sizes, activation=nn.functional.relu):
        super().__init__()
        self.activation = activation
        self.linears = nn.ModuleList(
            nn.Linear(layer_sizes[i - 1], layer_sizes[i])
            for i in range(1, len(layer_sizes)))

    def forward(self, x):
        for lin in self.linears[:-1]:
            x = self.activation(lin(x))
        return self.linears[-1](x)


class TakensEmbedding(nn.Module):
    """True Takens delay embedding: delay-coordinate vectors [x_i, x_{i+tau}, ...].

    Input (B, lookback) -> output (B, n_token, m), n_token = lookback - (m-1)*tau.
    """

    def __init__(self, tau, m, lookback):
        super().__init__()
        self.tau = tau
        self.m = m
        self.n_token = lookback - (m - 1) * tau
        idx = torch.arange(m) * tau                      # (m,)
        idx = idx.unsqueeze(0) + torch.arange(self.n_token).unsqueeze(1)
        self.register_buffer("idx", idx)                 # (n_token, m)

    def forward(self, x):
        return x[:, self.idx]                            # (B, n_token, m)


class FastformerOpt(nn.Module):
    """Fused Fastformer (numerically equivalent for all-True masks)."""

    def __init__(self, dim):
        super().__init__()
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.weight_r = nn.Linear(dim, dim, bias=False)
        self.weight_alpha = nn.Parameter(torch.randn(dim))
        self.weight_beta = nn.Parameter(torch.randn(dim))
        self.scale_factor = dim ** -0.5

    def forward(self, x):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        alpha = (q * self.weight_alpha * self.scale_factor).softmax(dim=-1)
        gq = (q * alpha).sum(dim=1)
        p = gq.unsqueeze(1) * k
        beta = (p * self.weight_beta * self.scale_factor).softmax(dim=-1)
        gk = (p * beta).sum(dim=1)
        return self.weight_r(gk.unsqueeze(1) * v) + q


class DeepONetHead(nn.Module):
    """DeepONet with input/output FNN wrappers (reduced depth).

    branch_sizes: [in, h, ..., p]; trunk_sizes: [1, h, ..., p] (p = latent dim).
    in_fnn : extra hidden sizes before the branch, e.g. (128, 128) -> [in,128,128,in].
    out_fnn: extra hidden sizes after einsum,      e.g. (128,)      -> [H,128,H].
    """

    def __init__(self, branch_sizes, trunk_sizes, horizon, in_fnn=None, out_fnn=None):
        super().__init__()
        self.in_fnn = None
        if in_fnn:
            self.in_fnn = FNN([branch_sizes[0]] + list(in_fnn) + [branch_sizes[0]])
        self.branch = FNN(branch_sizes)
        self.trunk = FNN(trunk_sizes)
        self.b = nn.Parameter(torch.tensor(0.0))
        self.out_fnn = None
        if out_fnn:
            self.out_fnn = FNN([horizon] + list(out_fnn) + [horizon])

    def forward(self, x_func, x_loc):
        if self.in_fnn is not None:
            x_func = self.in_fnn(x_func)
        b_out = self.branch(x_func)                     # (B, p)
        t_out = nn.functional.relu(self.trunk(x_loc))   # (n, p)
        y = torch.einsum("bi,ni->bn", b_out, t_out) + self.b
        if self.out_fnn is not None:
            y = self.out_fnn(y)
        return y


class FDON(nn.Module):
    """Wrapped FDON for MG short-term forecasting."""

    def __init__(self, lookback=LOOKBACK, horizon=HORIZON, tau=TAU, m=M_EMB,
                 branch_hidden=(256,), trunk_hidden=(256,),
                 in_fnn=(256, 256), out_fnn=(256,), trunk_norm=True):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.trunk_norm = trunk_norm
        self.takens = TakensEmbedding(tau, m, lookback)
        n_token = lookback - (m - 1) * tau
        self.fast = FastformerOpt(m)
        self.proj = nn.Linear(n_token * m, lookback)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.don = DeepONetHead([lookback] + list(branch_hidden),
                                [1] + list(trunk_hidden), horizon,
                                in_fnn=in_fnn, out_fnn=out_fnn)

    def forward(self, x, x_loc):
        emb = self.takens(x)
        att = self.fast(emb)
        z = self.proj(att.reshape(x.size(0), -1)) + x
        if self.trunk_norm:
            x_loc = (x_loc / (self.horizon - 1.0)) * 2.0 - 1.0
        return self.don(z, x_loc)
