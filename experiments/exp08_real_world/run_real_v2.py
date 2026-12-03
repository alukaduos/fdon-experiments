# -*- coding: utf-8 -*-
"""Task 5 (real-world): 8-model comparison on 7 real datasets.

lookback=48, label=16, horizon=48, single seed 2025.
Models use task-4 rescaled configs (models_real_v2).
Metrics: n_params, per-window MSE mean+std, per-window NRMSE mean+std,
         train_time, epochs, epoch_time (= train_time / epochs).

Run:
  python run_real_v2.py --datasets ETTh1 --models FDON,LSTM --smoke
  python run_real_v2.py   # full 7 datasets x 8 models x seed 2025
"""
import os
import sys
import csv
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_real import DATASETS, load_series, standardize_split, compute_metrics
from models_real_v2 import build_model, forward_model, LOOKBACK, HORIZON

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = ['FDON', 'LSTM', 'GRU', 'TCN', 'NBEATS', 'TimesNet', 'TimeXer', 'iTransformer']
DATASET_ORDER = ['ETTh1', 'ETTh2', 'exchange_rate', 'sunspot', 'traffic',
                 'windspeed', 'illness']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, name, X, device, x_loc, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).unsqueeze(-1).to(device)
        outs.append(forward_model(model, name, xb, x_loc).squeeze(-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def window_metrics(pred, true):
    """Per-window MSE/NRMSE statistics (mean + std over test windows).

    pred, true: (n_windows, HORIZON). NRMSE uses the global test-set std as
    denominator, so per-window values remain comparable.
    """
    global_std = float(np.std(true))
    per_mse = np.mean((pred - true) ** 2, axis=1)          # (n_windows,)
    mse_mean = float(per_mse.mean())
    mse_std = float(per_mse.std(ddof=1)) if len(per_mse) > 1 else 0.0
    per_nrmse = np.sqrt(per_mse) / global_std
    nrmse_mean = float(per_nrmse.mean())
    nrmse_std = float(per_nrmse.std(ddof=1)) if len(per_nrmse) > 1 else 0.0
    return mse_mean, mse_std, nrmse_mean, nrmse_std


def train_one(model_name, data, seed, device, max_epochs=300, patience=20,
              lr=1e-3, batch_size=128):
    train_X, train_y = data['train']
    val_X, val_y = data['val']
    test_X, test_y = data['test']

    set_seed(seed)
    model = build_model(model_name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    x_loc = torch.arange(LOOKBACK, dtype=torch.float32).unsqueeze(1).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(train_X).unsqueeze(-1),
                       torch.from_numpy(train_y).unsqueeze(-1))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    best_test_pred = None
    hist = []

    torch.cuda.synchronize()
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = forward_model(model, model_name, xb, x_loc)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_pred = predict(model, model_name, val_X, device, x_loc)
        val_mse = float(np.mean((val_pred - val_y) ** 2))
        sched.step(val_mse)
        test_pred = predict(model, model_name, test_X, device, x_loc)
        test_mse = float(np.mean((test_pred - test_y) ** 2))
        hist.append((epoch, val_mse, test_mse))

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_test_pred = test_pred

        if epoch % 20 == 0 or epoch == 1:
            print(f"  [{model_name} s={seed}] ep {epoch}: val={val_mse:.5f} "
                  f"test={test_mse:.5f} lr={opt.param_groups[0]['lr']:.2e}", flush=True)

        if epoch - best_epoch >= patience:
            print(f"  [{model_name} s={seed}] early stop @{epoch} "
                  f"(best val={best_val:.5f})", flush=True)
            break

    torch.cuda.synchronize()
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    mse_m, mse_s, nrmse_m, nrmse_s = window_metrics(best_test_pred, test_y)
    _, mse_overall, _, _, nrmse_overall = compute_metrics(best_test_pred, test_y)
    return dict(model=model_name, seed=seed, epochs=len(hist),
                train_time=round(train_time, 2),
                epoch_time=round(train_time / len(hist), 4),
                best_val=round(best_val, 6), n_params=n_params,
                mse_mean=round(mse_m, 6), mse_std=round(mse_s, 6),
                nrmse_mean=round(nrmse_m, 6), nrmse_std=round(nrmse_s, 6),
                mse_overall=round(mse_overall, 6),
                nrmse_overall=round(nrmse_overall, 6)), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default=','.join(DATASET_ORDER))
    ap.add_argument('--models', type=str, default=','.join(MODELS))
    ap.add_argument('--seeds', type=str, default='2025')
    ap.add_argument('--max-epochs', type=int, default=300)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--smoke', action='store_true', help='3 epochs sanity check')
    cfg = ap.parse_args()

    datasets = [d.strip() for d in cfg.datasets.split(',') if d.strip()]
    models = [m.strip() for m in cfg.models.split(',') if m.strip()]
    seeds = [int(s) for s in cfg.seeds.split(',') if s.strip()]
    max_epochs = 3 if cfg.smoke else cfg.max_epochs
    device = get_device()
    print(f"device={device} datasets={datasets} models={models} seeds={seeds} "
          f"smoke={cfg.smoke}", flush=True)

    detail_path = os.path.join(OUT_DIR, 'detail.csv')
    done = set()
    if os.path.exists(detail_path):
        with open(detail_path) as f:
            for r in csv.DictReader(f):
                done.add((r['dataset'], r['model'], int(r['seed'])))

    FIELDS = ['dataset', 'model', 'seed', 'epochs', 'train_time', 'epoch_time',
              'best_val', 'n_params', 'mse_mean', 'mse_std', 'nrmse_mean',
              'nrmse_std', 'mse_overall', 'nrmse_overall']
    write_header = not os.path.exists(detail_path)
    if write_header:
        with open(detail_path, 'w', newline='') as f:
            csv.writer(f).writerow(FIELDS)

    for ds in datasets:
        series = load_series(ds)
        data = standardize_split(series)
        print(f"\n===== dataset {ds}: n={data['n']} "
              f"train={data['train'][0].shape} =====", flush=True)
        for model_name in models:
            for seed in seeds:
                if (ds, model_name, seed) in done:
                    print(f"  [SKIP] {ds}/{model_name} s={seed} already done", flush=True)
                    continue
                r, hist = train_one(model_name, data, seed, device,
                                    max_epochs=max_epochs, patience=cfg.patience)
                r['dataset'] = ds
                np.save(os.path.join(OUT_DIR, f'hist_{ds}_{model_name}_{seed}.npy'),
                        np.array(hist, dtype=np.float64))
                with open(detail_path, 'a', newline='') as f:
                    csv.writer(f).writerow([r[k] for k in FIELDS])
                print(f"  [DONE] {ds}/{model_name} s={seed}: epochs={r['epochs']} "
                      f"time={r['train_time']:.1f}s epoch={r['epoch_time']:.3f}s "
                      f"params={r['n_params']} mse={r['mse_mean']:.4f}±{r['mse_std']:.4f} "
                      f"nrmse={r['nrmse_mean']:.4f}±{r['nrmse_std']:.4f}", flush=True)

    print(f"\nSaved -> {detail_path}", flush=True)


if __name__ == '__main__':
    main()
