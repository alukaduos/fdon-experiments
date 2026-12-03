# -*- coding: utf-8 -*-
"""Unified FDON configuration: DeepONet branch/trunk = 2 hidden layers x 128.

All real-data experiments are reported with the SAME FDON depth.  The only
things that vary across experiments are the window length and the corresponding
delay-embedding recipe (dim_emb x dim_delay = lookback):

    lookback=24 : dim_emb=12, dim_delay=2, horizon=24, label_len=12
    lookback=36 : dim_emb=12, dim_delay=3, horizon=36, label_len=18
    lookback=48 : dim_emb=12, dim_delay=4, horizon=48, label_len=16

Architecture (identical family for every window):
    Embedding(dim_delay, dim_emb) -> Fastformer -> Unfolding -> residual (+x)
    -> in_fnn (128) -> DeepONetWrapped[branch N-128-128 / trunk 1-128-128]
    -> out_fnn (128) -> horizon outputs

Only ``build_model`` needs patching: ``forward_model`` is depth-independent.
Baseline models are delegated to the ORIGINAL module so their architectures,
parameter counts and previously measured results stay untouched.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import models_real_v2 as V2  # noqa: E402  lookback=48, already 2 hidden layers
import models_real_v3 as V3  # noqa: E402  lookback=36, originally 3 hidden layers
import models_real_v4 as V4  # noqa: E402  lookback=24, originally 3 hidden layers
import models_real_v5 as V5  # noqa: E402  lookback=24, already 2 hidden layers

BASES = {'v2': V2, 'v3': V3, 'v4': V4, 'v5': V5}

# (version -> lookback, horizon, emb, delay, unified 2-layer param count)
WINDOW_SPEC = {
    'v2': (48, 48, 12, 4),
    'v3': (36, 36, 12, 3),
    'v4': (24, 24, 12, 2),
    'v5': (24, 24, 12, 2),
}


def build_fdon(version):
    """FDON with branch/trunk = (128, 128), i.e. exactly 2 hidden layers."""
    base = BASES[version]
    return base.FastDeepONetWrapped(
        base.DIM_EMB, base.DIM_DELAY,
        (128, 128), (128, 128), (128,), (128,))


def patch_runner(runner_module, version):
    """Inject the 2-layer FDON into a training module, keep all baselines intact.

    ``train_one`` resolves ``build_model`` from its defining module's globals,
    so patching that module is sufficient for every script that imports its
    ``train_one`` (run_zs_multiseed, run_chaos_zs, run_eeg_zs, ...).
    """
    orig_build = BASES[version].build_model

    def patched_build(name):
        if name == 'FDON':
            return build_fdon(version)
        return orig_build(name)

    runner_module.build_model = patched_build
    return patched_build


def count_params(version):
    m = build_fdon(version)
    return sum(p.numel() for p in m.parameters())


if __name__ == '__main__':
    for v in ('v2', 'v3', 'v4', 'v5'):
        lb, hz, emb, delay = WINDOW_SPEC[v]
        print(f'{v}: lookback={lb} horizon={hz} emb={emb} delay={delay} '
              f'FDON-2L params={count_params(v):,}  '
              f'(original {v} params='
              f'{sum(p.numel() for p in BASES[v].build_model("FDON").parameters()):,})')
