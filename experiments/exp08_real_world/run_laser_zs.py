# -*- coding: utf-8 -*-
"""Task 5i: Santa Fe laser with zero-shot (block-interleaved) split.

laser has no natural period, so we cut it into equal-length blocks and
interleave: even-index blocks -> train/val, odd-index blocks -> test (unseen
time segments). Windows are cut within blocks only (no cross-block leakage);
the scaler is fitted on train blocks only.

lookback=24 / horizon=24 / seed 2025 / models_real_v4 (FDON 3 hidden layers).
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_santafe24 import train_one, get_device, FIELDS
from run_real_v2 import MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(os.path.dirname(HERE), "santa_fe", "laser.txt")
OUT_DIR = os.path.join(HERE, "results_laser_zs")
os.makedirs(OUT_DIR, exist_ok=True)

LOOKBACK = 24
HORIZON = 24
BLOCK = 400  # ~16x lookback; 10093 pts -> 25 blocks (13 even / 12 odd)


def zero_shot_split(series, block=BLOCK, lookback=LOOKBACK, horizon=HORIZON):
    n = len(series)
    n_blocks = n // block
    even = [i for i in range(n_blocks) if i % 2 == 0]   # train/val
    odd = [i for i in range(n_blocks) if i % 2 == 1]    # test (unseen segments)
    val_blocks = [even[-1]]
    train_blocks = even[:-1]

    def seg(blocks):
        idx = []
        for b in blocks:
            idx += list(range(b * block, min((b + 1) * block, n)))
        return np.array(idx, dtype=int)

    train_seg = series[seg(train_blocks)]
    mean = train_seg.mean()
    std = train_seg.std()
    if std < 1e-8:
        std = 1.0
    z = (series - mean) / std

    def make_windows(blocks):
        X, y = [], []
        for b in blocks:
            start = b * block
            end = min((b + 1) * block, n)
            nw = end - start - lookback - horizon + 1
            for i in range(nw):
                s = start + i
                X.append(z[s:s + lookback])
                y.append(z[s + lookback:s + lookback + horizon])
        return (np.array(X, dtype=np.float32), np.array(y, dtype=np.float32))

    return dict(
        train=make_windows(train_blocks),
        val=make_windows(val_blocks),
        test=make_windows(odd),
        n=n,
        n_train_blocks=len(train_blocks),
        n_test_blocks=len(odd),
    )


def main():
    series = np.loadtxt(DATA_PATH)
    data = zero_shot_split(series)
    print(f"laser zero-shot: n={data['n']} "
          f"train_blocks={data['n_train_blocks']} test_blocks={data['n_test_blocks']} "
          f"train={data['train'][0].shape} val={data['val'][0].shape} "
          f"test={data['test'][0].shape}", flush=True)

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
        r['dataset'] = 'laser_zs'
        with open(detail_path, 'a', newline='') as f:
            csv.writer(f).writerow([r[k] for k in FIELDS])
        print(f"[DONE] {model_name}: epochs={r['epochs']} time={r['train_time']:.1f}s "
              f"mse={r['mse_mean']:.4f}±{r['mse_std']:.4f} nrmse={r['nrmse_mean']:.4f}",
              flush=True)

    print(f"\nSaved -> {detail_path}", flush=True)


if __name__ == '__main__':
    main()
