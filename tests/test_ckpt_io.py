"""Frozen checkpoints load into the exact paper model configurations (CPU)."""
import sys

import torch

from conftest import ROOT
from fdon.model import FDON
import fdon.mg_model as mg_model

sys.modules.setdefault("mg_model", mg_model)
from fdon.mg_model_wrap import FDONMGWrap  # noqa: E402


def _ckpt(rel):
    return torch.load(ROOT / rel, map_location="cpu", weights_only=False)


def _n_params(model):
    return sum(p.numel() for p in model.parameters())


def _assert_load(model, rel, expected_params):
    state = _ckpt(rel)["state"]
    model.load_state_dict(state, strict=True)
    assert _n_params(model) == expected_params


def test_exp01_mg_noisefree_w256_checkpoint():
    ck = _ckpt("weights/exp01/mg_noisefree_w256_seed2025.pt")
    cfg = ck["cfg"]
    model = FDON(lookback=cfg["lookback"], horizon=cfg["horizon"])
    _assert_load(model, "weights/exp01/mg_noisefree_w256_seed2025.pt", 360149)


def test_exp01_mg_noisy20_checkpoint():
    ck = _ckpt("weights/exp01/mg_noisy20_seed2025.pt")
    cfg = ck["cfg"]
    model = FDON(lookback=cfg["lookback"], horizon=cfg["horizon"])
    _assert_load(model, "weights/exp01/mg_noisy20_seed2025.pt", 360149)


def test_exp02_lorenz_checkpoint():
    ck = _ckpt("weights/exp02/lorenz_noisefree_seed2025.pt")
    cfg = ck["cfg"]
    model = FDON(lookback=cfg["lookback"], horizon=cfg["horizon"],
                 tau=cfg["tau"], m=cfg["m"],
                 branch_hidden=tuple(cfg["branch_hidden"]),
                 trunk_hidden=tuple(cfg["trunk_hidden"]),
                 in_fnn=tuple(cfg["in_fnn"]), out_fnn=tuple(cfg["out_fnn"]))
    _assert_load(model, "weights/exp02/lorenz_noisefree_seed2025.pt", 42197)


def _deepened_from_cfg(ck):
    cfg = ck["cfg"]
    return mg_model.FDONMG(
        lookback=cfg["lookback"], horizon=cfg["horizon"], m=cfg["d"],
        n_token=cfg["n_token"], tau_init=cfg["tau_init"],
        learn_tau=cfg["learn_tau"], no_embed=cfg["no_embed"],
        no_fastformer=cfg["no_fastformer"],
        branch_hidden=tuple(cfg["branch_hidden"]),
        trunk_hidden=tuple(cfg["trunk_hidden"]))


def test_exp04_mg3ls_checkpoint():
    rel = "weights/exp04/mg3ls_full_seed20261101.pt"
    model = _deepened_from_cfg(_ckpt(rel))
    _assert_load(model, rel, 1027158)


def test_exp05_nowrap_checkpoint():
    rel = "weights/exp05/mg1ls_full_seed20261101.pt"
    model = _deepened_from_cfg(_ckpt(rel))
    _assert_load(model, rel, 619086)


def test_exp05_wrapped_checkpoint():
    rel = "weights/exp05/deepened_FDON_wrap_seed20261101.pt"
    ck = _ckpt(rel)
    cfg = ck["cfg"]
    model = FDONMGWrap(
        lookback=cfg["lookback"], horizon=cfg["horizon"], m=cfg["d"],
        n_token=cfg["n_token"], tau_init=cfg["tau_init"],
        learn_tau=cfg["learn_tau"], no_embed=cfg["no_embed"],
        no_fastformer=cfg["no_fastformer"],
        branch_hidden=tuple(cfg["branch_hidden"]),
        trunk_hidden=tuple(cfg["trunk_hidden"]),
        in_fnn=tuple(cfg["in_fnn"]), out_fnn=tuple(cfg["out_fnn"]))
    _assert_load(model, rel, 886486)
