# -*- coding: utf-8 -*-
"""Task 5g: sunspot monthly (SILSO, 2505 months) — 8-model test.

Strong quasi-periodic (11-year cycle), low-dimensional — FDON's sweet spot.
lookback=24 / horizon=24 / seed 2025, models_real_v4 (FDON 3 hidden layers).
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_santafe24 import standardize_split24, train_one, get_device, FIELDS
from run_real_v2 import MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "climate", "sunspot_monthly.npy")
OUT_DIR = os.path.join(HERE, "results_sunspot24")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    series = np.load(DATA)
    data = standardize_split24(series)
    print(f"sunspot-monthly: n={data['n']} train={data['train'][0].shape} "
          f"val={data['val'][0].shape} test={data['test'][0].shape}", flush=True)

    device = get_device()
    seed = 2025
    detail_path = os.path.join(OUT_DIR, 'detail.csv')
    done = set()
    if os.path.exists(detail_path):
        with open(detail_path) as f:
            for r in csv.DictReader(f):
                done.add((r['model'], int(r['seed'])))
    if not os.path.exists(detail_path):
        with open(detail_path, 'w', newline='') as f:
            csv.writer(f).writerow(FIELDS)

    for model_name in MODELS:
        if (model_name, seed) in done:
            print(f"[SKIP] {model_name}", flush=True)
            continue
        r = train_one(model_name, data, seed, device)
        r['dataset'] = 'sunspot'
        with open(detail_path, 'a', newline='') as f:
            csv.writer(f).writerow([r[k] for k in FIELDS])
        print(f"[DONE] {model_name}: epochs={r['epochs']} time={r['train_time']:.1f}s "
              f"mse={r['mse_mean']:.4f}±{r['mse_std']:.4f} nrmse={r['nrmse_mean']:.4f}",
              flush=True)

    print(f"\nSaved -> {detail_path}", flush=True)


if __name__ == '__main__':
    main()
