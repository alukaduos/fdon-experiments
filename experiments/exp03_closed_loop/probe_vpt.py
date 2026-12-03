# -*- coding: utf-8 -*-
"""Probe script: print stepwise-NRMSE profiles to choose VPT thresholds epsilon.

Two modes:
  --mode closed : closed-loop rolling (n_rolls) NRMSE profile for the LOW-noise
                  levels {0.01,0.03,0.05,0.1} (figure 1, 2-4 Lyapunov scales).
  --mode open   : open-loop NRMSE profile for the MID-HIGH noise levels
                  {0.05,0.1,0.15,0.2} (figure 2, one Lyapunov scale).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fdon.data import load_data, add_noise, system_config  # noqa: E402
from fdon.model import FDON  # noqa: E402
from fdon.metrics import stepwise_nrmse  # noqa: E402
from fdon.rollout import rollout_stepwise_nrmse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["closed", "open"])
    ap.add_argument("--system", type=str, default="mg", choices=["mg", "lorenz"])
    ap.add_argument("--n-rolls", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    sc = system_config(args.system)
    LOOKBACK = sc["lookback"]
    HORIZON = sc["horizon"]
    trajs, meta = load_data(args.system)
    std = float(np.std(trajs))
    n_train = int(meta["n_train"])
    n_val = int(meta["n_val"])
    clean_traj = trajs[n_train + n_val]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_loc = torch.arange(HORIZON, dtype=torch.float32, device=device).unsqueeze(1)

    levels = [0.01, 0.03, 0.05, 0.1] if args.mode == "closed" else [0.05, 0.1, 0.15, 0.2]

    print(f"mode={args.mode}  n_rolls={args.n_rolls}")
    for nl in levels:
        ck_path = f"case1_noisy/results/{args.system}_scan_{nl}_seed{args.seed}.pt"
        if not os.path.exists(ck_path):
            print(f"noise {nl}: MISSING ckpt {ck_path}")
            continue
        ck = torch.load(ck_path, map_location=device)
        model = FDON(lookback=sc["lookback"], horizon=sc["horizon"], tau=sc["tau"], m=sc["d"],
                     branch_hidden=sc["branch_hidden"], trunk_hidden=sc["trunk_hidden"],
                     in_fnn=sc["in_fnn"], out_fnn=sc["out_fnn"]).to(device)
        model.load_state_dict(ck["state"])
        model.eval()

        if args.mode == "closed":
            noisy = add_noise(trajs, nl, args.seed)[n_train + n_val]
            span = LOOKBACK + args.n_rolls * HORIZON
            starts = np.linspace(0, len(clean_traj) - span, 9).astype(int)
            nr = rollout_stepwise_nrmse(model, noisy, clean_traj, starts,
                                        LOOKBACK, HORIZON, args.n_rolls,
                                        device, x_loc, std)
            if nr is None:
                print(f"noise {nl}: no rollout")
                continue
        else:
            z = np.load(f"case1_noisy/results/pred_{args.system}_scan_{nl}_seed{args.seed}.npz")
            nr = stepwise_nrmse(z["pred"], z["true"], std)

        L = len(nr)
        idx = sorted(set([0, L // 4, L // 2, 3 * L // 4, L - 1]))
        row = "  ".join(f"t{int(i)}={nr[i]:.4f}" for i in idx)
        print(f"noise {nl:4.2f}  len={L}  {row}")
        # also print the first crossing step for a few candidate epsilons
        cross = []
        for ep in [0.03, 0.05, 0.08, 0.10, 0.13]:
            ex = np.where(nr > ep)[0]
            cross.append(f"e={ep}:{int(ex[0]) if len(ex) else 'X'}")
        print(f"         cross  " + "  ".join(cross))


if __name__ == "__main__":
    main()
