#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fixed-tau x window-length sweep auditor (7L / 5L compatible).

Read-only with respect to the frozen result CSV. Writes ONLY a new audit
summary CSV (never the old summary and never the input file).

Protocol (identical to the finalized 5L audit):
  Delta_i = NRMSE(L, tau=1, seed_i) - NRMSE(L, tau, seed_i), paired by seed.
  Per (L,tau): NRMSE mean/std(ddof=1)/min/max, Delta mean, rel%,
               n_params, mean train_time.
  Per L: tau* = argmax Delta over tau>1; paired t (df=9, two-sided, scipy)
         and Cohen's d_z = mean(Delta)/std(Delta) are computed ONLY at tau*.
  Significance: stars only (* p<0.05, ** p<0.01, *** p<0.001, else n.s.).
                 No numeric p-value is printed or written.
  Confirmatory: AMI-anchored tau=5 test (no post-hoc selection), printed
                separately for every L where tau=5 exists.
  Hump: peak of Delta(tau*) over L, and whether L>=108 has no positive gain.

Usage:
  # formal run (7L)
  C:/Users/aluka/anaconda3/envs/s3gm/python.exe audit_fixed_tau_sweep_7L.py
  # dry-run on frozen 5L data (dedicated output file, no 7L file created)
  C:/Users/aluka/anaconda3/envs/s3gm/python.exe audit_fixed_tau_sweep_7L.py \
      --csv lorenz_fixed_tau_sweep.csv \
      --out lorenz_fixed_tau_sweep_5L_dryrun_audit.csv
  # logic check without writing any output file
  C:/Users/aluka/anaconda3/envs/s3gm/python.exe audit_fixed_tau_sweep_7L.py \
      --csv lorenz_fixed_tau_sweep.csv --stdout-only
"""

import argparse
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

SEEDS = tuple(range(2025, 2035))          # 10 paired seeds
TAU_CANDIDATES = (1, 2, 3, 5, 8, 12)      # frozen staircase tau grid
M = 12                                    # fixed embedding dimension
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(BASE_DIR, "lorenz_fixed_tau_sweep_7L.csv")
DEFAULT_OUT = os.path.join(BASE_DIR, "lorenz_fixed_tau_sweep_7L_audit.csv")
INT_COLS = {"L", "tau", "seed", "n_token", "m", "n_params",
            "epochs", "epochs_run", "vpt03_steps", "n_train", "n_test"}
FLOAT_COLS = {"train_time", "nrmse", "nmse", "vpt03_LS", "ac1", "pr", "L_over_LS"}

CSV_FIELDS = [
    "L", "tau", "test_type", "n_seeds", "n_params", "n_token",
    "nrmse_mean", "nrmse_std", "nrmse_min", "nrmse_max",
    "delta_mean", "delta_std", "delta_min", "delta_max", "rel_pct",
    "t_stat", "stars", "d_z", "ci95_low", "ci95_high",
    "is_tau_star", "no_positive_gain", "train_time_mean", "epochs_run_mean",
    "n_train", "n_test",
]


def expected_taus(L, m=M):
    """Geometric constraint tau_max=(L-1)/(m-1); tau in frozen candidate set."""
    tau_max = (L - 1.0) / (m - 1.0)
    return [t for t in TAU_CANDIDATES if t <= tau_max + 1e-9]


def load_rows(path):
    if not os.path.isfile(path):
        raise SystemExit("ERROR: input CSV not found: %s" % path)
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(["L", "tau", "seed", "nrmse", "n_params", "train_time",
                       "epochs_run", "n_token", "n_train", "n_test"]) - set(reader.fieldnames or [])
        if missing:
            raise SystemExit("ERROR: missing columns: %s" % sorted(missing))
        for lineno, raw in enumerate(reader, start=2):
            row = {}
            for k, v in raw.items():
                if k in INT_COLS:
                    row[k] = int(v)
                elif k in FLOAT_COLS:
                    row[k] = float(v)
                else:
                    row[k] = v
            if not math.isfinite(row["nrmse"]) or row["nrmse"] <= 0:
                raise SystemExit("ERROR: invalid NRMSE at line %d" % lineno)
            rows.append(row)
    return rows


def validate(rows):
    """Fail closed: no partial/inconsistent data may enter an audit."""
    errors = []
    by_cfg = defaultdict(dict)
    for r in rows:
        key = (r["L"], r["tau"])
        if r["seed"] in by_cfg[key]:
            errors.append("duplicate (L,tau,seed) = %s" % (key + (r["seed"],),))
        by_cfg[key][r["seed"]] = r

    if len(rows) != len(by_cfg) * 10:
        errors.append("row count mismatch: %d rows for %d configs" % (len(rows), len(by_cfg)))

    for (L, tau), by_seed in sorted(by_cfg.items()):
        if tuple(sorted(by_seed)) != SEEDS:
            errors.append("L=%d tau=%d seeds incomplete: %s" % (L, tau, sorted(by_seed)))
        if len(set(r["n_params"] for r in by_seed.values())) != 1:
            errors.append("L=%d tau=%d n_params not constant" % (L, tau))
    for L in sorted(set(L for L, _ in by_cfg)):
        actual = sorted(t for (l, t) in by_cfg if l == L)
        want = expected_taus(L)
        if actual != want:
            errors.append("L=%d tau grid %s != expected %s" % (L, actual, want))
        if (L, 1) not in by_cfg:
            errors.append("L=%d missing tau=1 baseline" % L)
        if len(set(r["n_token"] for (l, t), d in by_cfg.items() if l == L
                  for r in d.values())) != 1:
            errors.append("L=%d n_token not constant" % L)
    if errors:
        raise SystemExit("ERROR: completeness validation failed:\n  " + "\n  ".join(errors[:40]))
    return by_cfg


def stars_from_p(p):
    """Stars only; never expose the numeric p-value."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def stats_for(L, tau, by_cfg):
    """Per-config summary + paired Delta (relative to tau=1)."""
    base = by_cfg[(L, 1)]
    cur = by_cfg[(L, tau)]
    x = np.array([cur[s]["nrmse"] for s in SEEDS])
    a = np.array([base[s]["nrmse"] for s in SEEDS])
    d = a - x                                   # positive => embedding better
    return {
        "L": L, "tau": tau, "n_seeds": 10,
        "n_params": cur[2025]["n_params"], "n_token": cur[2025]["n_token"],
        "nrmse_mean": x.mean(), "nrmse_std": x.std(ddof=1),
        "nrmse_min": x.min(), "nrmse_max": x.max(),
        "delta_mean": d.mean(), "delta_std": d.std(ddof=1),
        "delta_min": d.min(), "delta_max": d.max(),
        "rel_pct": 100.0 * d.mean() / a.mean(),
        "train_time_mean": np.mean([cur[s]["train_time"] for s in SEEDS]),
        "epochs_run_mean": np.mean([cur[s]["epochs_run"] for s in SEEDS]),
        "n_train": cur[2025]["n_train"], "n_test": cur[2025]["n_test"],
        "_a": a, "_x": x, "_d": d,
    }


def add_test_fields(rec, force=False):
    """t-test and d_z at tau* (or at forced AMI-anchored tau=5)."""
    d = rec["_d"]
    if not force and rec["delta_mean"] <= 0:
        # No positive gain: leave test columns blank, matching finalized report.
        rec.update(t_stat="", stars="", d_z="", ci95_low="", ci95_high="",
                   no_positive_gain="YES")
        return rec
    t_stat, p = stats.ttest_rel(rec["_a"], rec["_x"])   # df=9, two-sided
    ci = stats.t.ppf(0.975, 9) * d.std(ddof=1) / math.sqrt(10)
    rec.update(t_stat=t_stat, stars=stars_from_p(p),
               d_z=d.mean() / d.std(ddof=1),
               ci95_low=d.mean() - ci, ci95_high=d.mean() + ci,
               no_positive_gain="YES" if d.mean() <= 0 else "NO")
    return rec


def fmt_test(rec):
    """One paper-table row: tau*, Delta%, stars, d_z (no numeric p)."""
    L = rec["L"]
    tau = rec["tau"]
    star = rec["stars"] or "—"
    dz = "%+.2f" % rec["d_z"] if rec["d_z"] != "" else "—"
    extra = "  [NO POSITIVE GAIN]" if rec["no_positive_gain"] == "YES" else ""
    return ("L=%3d  tau=%2d  Delta%%=%+6.2f  stars=%-4s  d_z=%s%s"
            % (L, tau, rec["rel_pct"], star, dz, extra))


def write_csv(out_path, out_rows):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for rec in out_rows:
            row = {}
            for k in CSV_FIELDS:
                v = rec.get(k, "")
                if isinstance(v, float):
                    row[k] = "%.6f" % v
                else:
                    row[k] = v
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV, help="frozen result CSV (7L by default)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="NEW audit summary CSV (never overwrites input)")
    ap.add_argument("--stdout-only", action="store_true", help="do not write any output file")
    args = ap.parse_args()

    rows = load_rows(args.csv)
    by_cfg = validate(rows)
    Ls = sorted(set(L for L, _ in by_cfg))
    print("INPUT : %s" % args.csv)
    print("ROWS  : %d | configs: %d | L set: %s"
          % (len(rows), len(by_cfg), ",".join(str(L) for L in Ls)))
    print("CHECK : 10 paired seeds 2025-2034, tau grid per L, n_params/n_token constant — PASS")

    out_rows = []
    best_by_L = {}
    print("\n=== per-(L,tau) summary (NRMSE mean+-std [min,max], Delta, rel%) ===")
    for L in Ls:
        for tau in expected_taus(L):
            rec = stats_for(L, tau, by_cfg)
            out_rows.append(dict(rec, test_type="summary", is_tau_star=""))
            if tau == 1:
                continue
            print("  L=%3d tau=%2d  %.6f+-%.6f [%.6f,%.6f]  Delta=%+.6f  rel%%=%+.2f"
                  % (L, tau, rec["nrmse_mean"], rec["nrmse_std"], rec["nrmse_min"],
                     rec["nrmse_max"], rec["delta_mean"], rec["rel_pct"]))

    print("\n=== per-L post-hoc tau* (paper table rows; no numeric p) ===")
    for L in Ls:
        cands = [r for r in out_rows if r["L"] == L and r["tau"] != 1 and r["test_type"] == "summary"]
        best = max(cands, key=lambda r: r["delta_mean"])   # ties -> smaller tau
        best = add_test_fields(best)
        best_by_L[L] = best
        for r in out_rows:
            if r["L"] == L and r["tau"] == best["tau"] and r["test_type"] == "summary":
                r.update(test_type="tau_star", is_tau_star="YES",
                         t_stat=best["t_stat"], stars=best["stars"], d_z=best["d_z"],
                         ci95_low=best["ci95_low"], ci95_high=best["ci95_high"],
                         no_positive_gain=best["no_positive_gain"])
        print("  " + fmt_test(best))

    print("\n=== tau=5 confirmatory (AMI-anchored, selection-bias-free) ===")
    for L in Ls:
        if 5 not in expected_taus(L):
            continue
        rec = add_test_fields(stats_for(L, 5, by_cfg), force=True)
        out_rows.append(dict(rec, test_type="confirmatory_tau5", is_tau_star=""))
        print("  " + fmt_test(rec))

    print("\n=== hump verdict ===")
    peak_L = max(Ls, key=lambda L: best_by_L[L]["delta_mean"])
    print("  peak of Delta(tau*) over L: L=%d (Delta%%=%+.2f)"
          % (peak_L, best_by_L[peak_L]["rel_pct"]))
    high = [L for L in Ls if L >= 108]
    no_gain = [L for L in high if best_by_L[L]["no_positive_gain"] == "YES"]
    print("  L>=108 with no positive gain: %s"
          % (",".join(str(L) for L in no_gain) if no_gain else "NONE"))
    print("  hump-at-72 verdict: %s (peak L=72: %s; L>=108 all no-gain: %s)"
          % ("PASS" if peak_L == 72 and high and len(no_gain) == len(high) else "CHECK DATA",
             "YES" if peak_L == 72 else "NO",
             "YES" if high and len(no_gain) == len(high) else "NO"))

    if args.stdout_only:
        print("\nOUTPUT: skipped (--stdout-only)")
    else:
        if os.path.abspath(args.out) == os.path.abspath(args.csv):
            raise SystemExit("ERROR: --out must differ from --csv (input must stay frozen)")
        write_csv(args.out, out_rows)
        print("\nOUTPUT: %s (%d rows)" % (args.out, len(out_rows)))


if __name__ == "__main__":
    main()
