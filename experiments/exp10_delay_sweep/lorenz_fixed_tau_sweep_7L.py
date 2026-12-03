#!/usr/bin/env python
"""Section 4.6.3 extension: 7-window fixed-tau sweep (290 runs).

This script is a thin, INDEPENDENT driver on top of lorenz_fixed_tau_sweep.py:
it reuses the already smoke-validated model / CUDA-Graph train loop / metrics
but writes ONLY to new output files:

    lorenz_fixed_tau_sweep_7L.csv
    lorenz_fixed_tau_sweep_7L_summary.csv

The original 5-L sweep script and its 200-row CSV are never touched.

Configuration (z-cheng's plan B', m = d = 12):
    L=24  -> tau {1,2}            L=36  -> tau {1,2,3}
    L=60  -> tau {1,2,3,5}        L=72  -> tau {1,2,3,5}
    L=96  -> tau {1,2,3,5,8}      L=120 -> tau {1,2,3,5,8}
    L=144 -> tau {1,2,3,5,8,12}
29 configs x 10 seeds (2025-2034) = 290 runs. All tau satisfy the geometric
bound tau <= (L-1)/11. Raw trajectory caches are L-independent and reused.

Usage:
  python lorenz_fixed_tau_sweep_7L.py --seeds 2025,...,2034
  python lorenz_fixed_tau_sweep_7L.py --only 60,3,2025   (single run)
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lorenz_fixed_tau_sweep as base  # noqa: E402  (read-only reuse)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DETAIL_7L = os.path.join(OUT_DIR, "lorenz_fixed_tau_sweep_7L.csv")
SUMMARY_7L = os.path.join(OUT_DIR, "lorenz_fixed_tau_sweep_7L_summary.csv")

LOOKBACKS_7L = [24, 36, 60, 72, 96, 120, 144]
TAU_GRID_7L = {24: [1, 2],
               36: [1, 2, 3],
               60: [1, 2, 3, 5],
               72: [1, 2, 3, 5],
               96: [1, 2, 3, 5, 8],
               120: [1, 2, 3, 5, 8],
               144: [1, 2, 3, 5, 8, 12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str,
                    default="2025,2026,2027,2028,2029,"
                            "2030,2031,2032,2033,2034")
    ap.add_argument("--m", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--rho", type=float, default=28.0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--n-traj-train", type=int, default=6)
    ap.add_argument("--n-traj-val", type=int, default=2)
    ap.add_argument("--n-traj-test", type=int, default=4)
    ap.add_argument("--n-pts", type=int, default=4000)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--only", type=str, default="",
                    help="single run 'L,tau,seed'")
    args = ap.parse_args()

    if args.m != base.M_FIXED:
        raise SystemExit(f"m must be {base.M_FIXED} for this grid")
    for L in LOOKBACKS_7L:
        if L % args.m != 0:
            raise SystemExit(f"L={L} not a multiple of m={args.m}")
        if L // args.m < 2:
            raise SystemExit(f"L={L} gives n_token<2")
        for tau in TAU_GRID_7L[L]:
            tau_max = (L - 1.0) / (args.m - 1.0)
            assert tau <= tau_max + 1e-9, (
                f"L={L} tau={tau} violates tau_max={tau_max:.3f}")

    # Redirect the base driver's globals to the NEW outputs / NEW grid only.
    # The base module file itself is never modified.
    base.LOOKBACKS = LOOKBACKS_7L
    base.TAU_GRID = TAU_GRID_7L
    base.DETAIL_CSV = DETAIL_7L
    base.SUMMARY_CSV = SUMMARY_7L

    device = base.get_device()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    n_cfg = sum(len(v) for v in TAU_GRID_7L.values())
    print(f"7L sweep: configs={n_cfg} seeds={len(seeds)} "
          f"expected_runs={n_cfg * len(seeds)}", flush=True)
    print("config coverage: " + ", ".join(
        f"L={L}:tau{TAU_GRID_7L[L]}" for L in LOOKBACKS_7L), flush=True)
    print(f"outputs: {DETAIL_7L} | {SUMMARY_7L}", flush=True)

    only = None
    if args.only:
        parts = [int(v) for v in args.only.split(",")]
        assert len(parts) == 3, "--only expects 'L,tau,seed'"
        only = tuple(parts)

    base.run_sweep(device, args, seeds, only=only)


if __name__ == "__main__":
    main()
