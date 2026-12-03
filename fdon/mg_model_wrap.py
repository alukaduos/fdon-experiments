# -*- coding: utf-8 -*-
"""Deepened FDON WITH the in/out FNN wrap (MG 1-LS).

This is the "Deepened FDON" requested as the wrap-added counterpart of the
archived no-wrap model (old2/old/mg_model.py::FDONMG, displayed as
"Deepened FDON-nowrap"). Everything below is kept IDENTICAL to that model:

  * learnable continuous Takens delay (tau_init=7, m=28, n_token=7),
  * FastformerOpt + zero-initialised residual projection  z = proj(att) + x,
  * deep classic DeepONet head: branch/trunk 5 x 256 FNN, ReLU trunk output,
  * trunk coordinate normalisation to [-1, 1],

and the ONLY structural change is that the DeepONet head now carries the same
in_fnn / out_fnn wrappers as the Task-1 primary model
(fdon/model.py::DeepONetHead):

    in_fnn  : 196 -> 256 -> 256 -> 196   (ReLU hidden, linear output)
    out_fnn : 196 -> 256 -> 196         (applied after the einsum + bias)

so the wrapped head is
    in_fnn(z) -> branch FNN -> <., trunk(x_loc)> + b -> out_fnn .

Parameter count: 619,086 (no-wrap) + 267,400 (wrappers) = 886,486.
State-dict keys are identical to FDONMG except for the added
don.in_fnn.linears.* / don.out_fnn.linears.* entries, which makes the
wrap-vs-no-wrap comparison a clean single-factor ablation when both are
trained with the same data / seed / schedule.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "old2", "old"))
from mg_model import FNN, FastformerOpt, LearnableTakens  # noqa: E402


class DeepONetHeadWrap(nn.Module):
    """Classic deep DeepONet + the Task-1 in_fnn / out_fnn wrappers."""

    def __init__(self, branch_sizes, trunk_sizes, horizon,
                 in_fnn=(256, 256), out_fnn=(256,), trunk_type="relu"):
        super().__init__()
        self.trunk_type = trunk_type
        self.in_fnn = None
        if in_fnn:
            self.in_fnn = FNN(
                [branch_sizes[0]] + list(in_fnn) + [branch_sizes[0]],
                nn.functional.relu)
        self.branch = FNN(branch_sizes, nn.functional.relu)
        self.trunk = FNN(trunk_sizes, nn.functional.relu)
        self.b = nn.Parameter(torch.tensor(0.0))
        self.out_fnn = None
        if out_fnn:
            self.out_fnn = FNN(
                [horizon] + list(out_fnn) + [horizon], nn.functional.relu)

    def forward(self, x_func, x_loc):
        if self.in_fnn is not None:
            x_func = self.in_fnn(x_func)
        b_out = self.branch(x_func)                    # (B, p)
        t_out = self.trunk(x_loc)                      # (n, p)
        if self.trunk_type == "relu":
            t_out = nn.functional.relu(t_out)
        y = torch.einsum("bi,ni->bn", b_out, t_out) + self.b
        if self.out_fnn is not None:
            y = self.out_fnn(y)
        return y


class FDONMGWrap(nn.Module):
    """FDONMG (5x256, learnable tau) with the in/out FNN wrap attached."""

    def __init__(self, lookback, horizon, m, n_token, tau_init,
                 learn_tau=True, branch_hidden=(256, 256, 256, 256, 256),
                 trunk_hidden=(256, 256, 256, 256, 256), fast_opt=True,
                 no_embed=False, no_fastformer=False, trunk_norm=True,
                 tau_min=2.0, tau_max=None,
                 in_fnn=(256, 256), out_fnn=(256,)):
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
            self.fast = FastformerOpt(dim=m, decode_dim=m)
            self.proj = nn.Linear(n_token * m, lookback)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        self.don = DeepONetHeadWrap(
            [self.lookback] + list(branch_hidden),
            [1] + list(trunk_hidden), self.horizon,
            in_fnn=in_fnn, out_fnn=out_fnn, trunk_type="relu")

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


if __name__ == "__main__":
    # structural self-check: parameter delta and forward shape
    from mg_model import FDONMG
    kw = dict(lookback=196, horizon=196, m=28, n_token=7, tau_init=7,
              learn_tau=True, branch_hidden=(256,) * 5,
              trunk_hidden=(256,) * 5, fast_opt=True,
              no_embed=False, no_fastformer=False, trunk_norm=True)
    a = FDONMG(**kw)
    b = FDONMGWrap(**kw)
    pa = sum(p.numel() for p in a.parameters())
    pb = sum(p.numel() for p in b.parameters())
    ka, kb = set(a.state_dict()), set(b.state_dict())
    print("no-wrap params :", pa)
    print("wrapped params :", pb, " (delta", pb - pa, ")")
    print("added keys     :", sorted(kb - ka))
    print("removed keys   :", sorted(ka - kb))
    x = torch.randn(4, 196)
    loc = torch.arange(196, dtype=torch.float32).unsqueeze(1)
    ya, yb = a(x, loc), b(x, loc)
    print("forward shapes :", tuple(ya.shape), tuple(yb.shape))
    # With zero-initialised proj the front end is an identity, so both heads
    # see the same z. Sanity: outputs are finite and not identically zero.
    print("finite         :", bool(torch.isfinite(yb).all()),
          "std", float(yb.std()))
