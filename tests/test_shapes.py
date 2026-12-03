"""Model forward shapes and parameter counts (CPU, no training)."""
import sys

import torch

from fdon.model import FDON
from fdon.takens import TakensEmbedding, FNN
import fdon.mg_model as mg_model

# fdon/mg_model_wrap.py still imports ``mg_model`` as a top-level module;
# bind it to the package copy so the test stays inside this repository.
sys.modules.setdefault("mg_model", mg_model)
from fdon.mg_model_wrap import FDONMGWrap  # noqa: E402


def test_takens_embedding_shape():
    emb = TakensEmbedding(tau=7, m=28, lookback=196)
    y = emb(torch.randn(4, 196))
    assert tuple(y.shape) == (4, 7, 28)


def test_fnn_shape():
    fnn = FNN([28, 32, 28], torch.nn.functional.relu)
    assert tuple(fnn(torch.randn(5, 28)).shape) == (5, 28)


def test_wrapped_fdon_mg_params_and_shape():
    # exp1 default configuration (paper Sec.4.1.1): 360,149 trainable parameters.
    model = FDON()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n == 360149
    x = torch.randn(2, 196)
    loc = torch.arange(196, dtype=torch.float32).unsqueeze(1)
    assert tuple(model(x, loc).shape) == (2, 196)


def test_wrapped_fdon_lorenz_params_and_shape():
    # exp2 configuration (paper Sec.4.1.2): 42,197 trainable parameters.
    model = FDON(lookback=36, horizon=36, tau=3, m=12,
                 branch_hidden=(128,), trunk_hidden=(128,),
                 in_fnn=(128, 128), out_fnn=(128,))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n == 42197
    x = torch.randn(2, 36)
    loc = torch.arange(36, dtype=torch.float32).unsqueeze(1)
    assert tuple(model(x, loc).shape) == (2, 36)


def test_deepened_fdon_nowrap_and_wrap_shapes():
    hidden = (256, 256, 256, 256, 256)
    common = dict(lookback=196, horizon=196, m=28, n_token=7, tau_init=7,
                  branch_hidden=hidden, trunk_hidden=hidden)
    nowrap = mg_model.FDONMG(**common)
    wrapped = FDONMGWrap(**common, in_fnn=(256, 256), out_fnn=(256,))
    assert sum(p.numel() for p in nowrap.parameters()) == 619086
    assert sum(p.numel() for p in wrapped.parameters()) == 886486
    x = torch.randn(2, 196)
    loc = torch.arange(196, dtype=torch.float32).unsqueeze(1)
    assert tuple(nowrap(x, loc).shape) == (2, 196)
    assert tuple(wrapped(x, loc).shape) == (2, 196)


def test_deepened_fdon_3ls_shape():
    # exp4: 588-step lookback/horizon, tau=21, n_token=21, 1,027,158 params.
    hidden = (256, 256, 256, 256, 256)
    model = mg_model.FDONMG(lookback=588, horizon=588, m=28, n_token=21,
                            tau_init=21, branch_hidden=hidden,
                            trunk_hidden=hidden)
    assert sum(p.numel() for p in model.parameters()) == 1027158
    x = torch.randn(1, 588)
    loc = torch.arange(588, dtype=torch.float32).unsqueeze(1)
    assert tuple(model(x, loc).shape) == (1, 588)
