# -*- coding: utf-8 -*-
"""
train_mg.py -- FDON-MG training (reference: fdon_opt/exp_fdon.py).

Protocol
  * one-shot (teacher-free) direct multi-step prediction: window L -> next H,
    L = H = d*tau (3-LS arm: 588; 1-LS arm: 196).
  * clean targets, per-epoch val (unseen-IC? no: val trajs) / test (zero-shot,
    unseen ICs) MSE, early stop on val, best-val checkpoint.
  * Adam 1e-3 + ReduceLROnPlateau(0.5, patience=10), batch 128 -- copied from
    the fdon_opt reference. Data gathered straight from the trajectory tensor
    on GPU (memory-light, stride-configurable).

Ablations
  --fix-tau        freeze tau at the recipe value (learnable-tau contribution)
  --no-embed       contiguous chunks instead of delay sampling (embedding
                   contribution -- the core question)
  --no-fastformer  raw window straight into the DeepONet head
"""
import os
import sys
import csv
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mg_model import FDONMG  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "mg_data.npz")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    mae = np.mean(np.abs(pred - true))
    mse = np.mean((pred - true) ** 2)
    rmse = np.sqrt(mse)
    std = np.std(true)
    return mae, mse, rmse, mse / (std ** 2), rmse / std


def make_idx(trajs, traj_ids, stride, lookback, horizon):
    L = trajs.shape[1]
    ts, os_ = [], []
    for k in traj_ids:
        for o in range(0, L - lookback - horizon + 1, stride):
            ts.append(k)
            os_.append(o)
    return np.array(ts, dtype=np.int64), np.array(os_, dtype=np.int64)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)


@torch.no_grad()
def predict_gpu(model, trajs_gpu, idx_t, idx_o, ar, lookback, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(idx_t), batch):
        t = idx_t[i:i + batch]
        o = idx_o[i:i + batch]
        X = trajs_gpu[t[:, None], o[:, None] + ar]
        outs.append(model(X, x_loc_static).cpu().numpy())
    return np.concatenate(outs, axis=0)


x_loc_static = None  # set in main (horizon coords, (H,1))


def train_one(cfg, seed, device, data):
    trajs = data["trajs"]
    n_traj = trajs.shape[0]
    n_train = data["n_train"]
    trajs_gpu = torch.from_numpy(trajs).to(device)
    ar = torch.arange(cfg["lookback"], device=device)

    it, ot = make_idx(trajs, np.arange(n_train), cfg["stride"], cfg["lookback"], cfg["horizon"])
    iv, ov = make_idx(trajs, np.arange(n_train, n_train + data["n_val"]), 20,
                      cfg["lookback"], cfg["horizon"])
    ie, oe = make_idx(trajs, np.arange(n_train + data["n_val"], n_traj), 20,
                      cfg["lookback"], cfg["horizon"])
    it = torch.from_numpy(it).to(device)
    ot = torch.from_numpy(ot).to(device)
    iv = torch.from_numpy(iv).to(device)
    ov = torch.from_numpy(ov).to(device)
    ie = torch.from_numpy(ie).to(device)
    oe = torch.from_numpy(oe).to(device)
    n_train_w = len(it)

    set_seed(seed)
    model = FDONMG(lookback=cfg["lookback"], horizon=cfg["horizon"], m=cfg["d"],
                   n_token=cfg["n_token"], tau_init=cfg["tau_init"],
                   learn_tau=cfg["learn_tau"], branch_hidden=cfg["branch_hidden"],
                   trunk_hidden=cfg["trunk_hidden"], fast_opt=True,
                   no_embed=cfg["no_embed"], no_fastformer=cfg["no_fastformer"],
                   trunk_norm=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    tau0 = model.tau_value()
    print(f"[{cfg['name']} seed={seed}] params={n_params:,} tau_init={tau0} "
          f"train_windows={n_train_w:,} val={len(iv)} test={len(ie)}", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    ema = EMA(model, cfg["ema"]) if cfg["ema"] > 0 else None
    loss_fn = nn.MSELoss()
    batch = cfg["batch"]

    # ---- precompute eval ground truth once (does not change across epochs) ----
    def gather_true(idx_t, idx_o):
        t = idx_t.cpu().numpy()
        o = idx_o.cpu().numpy()
        cols = o[:, None] + np.arange(cfg["lookback"],
                                      cfg["lookback"] + cfg["horizon"])[None, :]
        return trajs[t[:, None], cols]              # (n, horizon)

    val_true = gather_true(iv, ov)
    test_true = gather_true(ie, oe)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    best_test = None
    hist = []
    torch.cuda.synchronize()
    t0 = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n_train_w, device=device)
        tot, nb = 0.0, 0
        for i in range(0, n_train_w, batch):
            sel = perm[i:i + batch]
            X = trajs_gpu[it[sel][:, None], ot[sel][:, None] + ar]
            Y = trajs_gpu[it[sel][:, None], (ot[sel][:, None] + cfg["lookback"]) + ar]
            loss = loss_fn(model(X, x_loc_static), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema is not None:
                ema.update(model)
            tot += float(loss)
            nb += 1

        eval_model = model
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow)
            eval_model = model
        val_pred = predict_gpu(eval_model, trajs_gpu, iv, ov, ar, cfg["lookback"])
        val_mse = float(np.mean((val_pred - val_true) ** 2))
        test_pred = predict_gpu(eval_model, trajs_gpu, ie, oe, ar, cfg["lookback"])
        test_mse = float(np.mean((test_pred - test_true) ** 2))
        if ema is not None:
            model.load_state_dict(backup)
        sched.step(val_mse)
        tau_now = model.tau_value()
        hist.append((epoch, val_mse, test_mse, tau_now if tau_now else -1.0))

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_test = test_pred
            # periodic checkpoint so a pause never loses the best model
            if epoch % 20 == 0:
                torch.save(dict(state=best_state, cfg=cfg, best_epoch=best_epoch,
                                best_val=best_val, tau=model.tau_value()),
                           os.path.join(RESULTS, f"{cfg['name']}_seed{seed}_tmp.pt"))
        if epoch % 20 == 0 or epoch == 1:
            print(f"  [{cfg['name']} s={seed}] ep {epoch}: loss={tot/max(nb,1):.6f} "
                  f"val={val_mse:.6f} test={test_mse:.6f} tau={tau_now} "
                  f"lr={opt.param_groups[0]['lr']:.2e} t={time.time()-t0:.0f}s", flush=True)
        if epoch - best_epoch >= cfg["patience"]:
            print(f"  [{cfg['name']} s={seed}] early stop @{epoch} (best val={best_val:.6f})",
                  flush=True)
            break

    torch.cuda.synchronize()
    train_time = time.time() - t0
    mae, mse, rmse, nmse, nrmse = compute_metrics(best_test, test_true)
    ckpt = os.path.join(RESULTS, f"{cfg['name']}_seed{seed}.pt")
    torch.save(dict(state=best_state, cfg=cfg, best_epoch=best_epoch,
                    best_val=best_val, tau=model.tau_value()), ckpt)
    np.save(os.path.join(RESULTS, f"hist_{cfg['name']}_{seed}.npy"),
            np.array(hist, dtype=np.float64))
    return dict(config=cfg["name"], seed=seed, epochs=len(hist), train_time=round(train_time, 2),
                best_val=round(best_val, 8), n_params=n_params, mae=round(mae, 6),
                mse=round(mse, 6), rmse=round(rmse, 6), nmse=round(nmse, 6),
                nrmse=round(nrmse, 6), tau_final=model.tau_value()), ckpt


def main():
    global x_loc_static
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--scale", type=int, default=3, choices=[1, 3])
    ap.add_argument("--d", type=int, default=0, help="embedding dim (0=recipe)")
    ap.add_argument("--tau-init", type=float, default=0, help="delay init (0=recipe)")
    ap.add_argument("--fix-tau", action="store_true")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--no-fastformer", action="store_true")
    ap.add_argument("--branch-hidden", type=str, default="256,256,256,256,256")
    ap.add_argument("--trunk-hidden", type=str, default="256,256,256,256,256")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()

    d = np.load(DATA_PATH, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    trajs = d["trajs"]
    LS = int(meta["LS"])
    D_EMB = int(meta["d_emb"])
    TAU_1LS = int(meta["tau_1ls"]) if "tau_1ls" in meta else int(meta["tau_1LS"])
    scale = args.scale
    # general recipe: tau = round(scale*LS/d), N = d*tau, n_token = N-(d-1)*tau
    d_emb = args.d if args.d > 0 else D_EMB
    tau_recipe = int(round(scale * LS / d_emb))
    lookback = d_emb * tau_recipe
    horizon = lookback
    n_token = lookback - (d_emb - 1) * tau_recipe
    tau_init = args.tau_init if args.tau_init > 0 else tau_recipe
    print(f"[recipe] LS={LS} scale={scale} -> d={d_emb} tau={tau_recipe} "
          f"N={lookback} n_token={n_token} (1-LS: d={D_EMB} tau={TAU_1LS} N={D_EMB*TAU_1LS})",
          flush=True)

    cfg = dict(name=args.name, seed=args.seed, scale=scale, d=d_emb,
               tau_init=tau_init, learn_tau=not args.fix_tau,
               no_embed=bool(args.no_embed), no_fastformer=bool(args.no_fastformer),
               branch_hidden=tuple(int(x) for x in args.branch_hidden.split(",")),
               trunk_hidden=tuple(int(x) for x in args.trunk_hidden.split(",")),
               lookback=lookback, horizon=horizon, n_token=n_token,
               max_epochs=args.epochs, patience=args.patience, batch=args.batch,
               lr=args.lr, ema=args.ema, stride=args.stride,
               recipe=dict(LS=LS, d_emb=D_EMB, tau_1ls=TAU_1LS, lam=meta["lam"]))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_loc_static = torch.arange(horizon, dtype=torch.float32, device=device).unsqueeze(1)
    print(f"device={device}")
    print(f"cfg={json.dumps({k: str(v) for k, v in cfg.items()})}", flush=True)

    data = dict(trajs=trajs, n_train=int(meta["n_train"]), n_val=int(meta["n_val"]))
    r, ckpt = train_one(cfg, args.seed, device, data)

    detail = os.path.join(RESULTS, "train_mg_detail.csv")
    header = not os.path.exists(detail)
    with open(detail, "a", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["config", "seed", "epochs", "train_time", "best_val", "n_params",
                        "mae", "mse", "rmse", "nmse", "nrmse", "tau_final",
                        "scale", "d", "tau_init", "learn_tau", "no_embed",
                        "no_fastformer", "lookback", "horizon"])
        w.writerow([r["config"], r["seed"], r["epochs"], r["train_time"], r["best_val"],
                    r["n_params"], r["mae"], r["mse"], r["rmse"], r["nmse"], r["nrmse"],
                    f"{r['tau_final']:.4f}" if r["tau_final"] else "", cfg["scale"], cfg["d"],
                    f"{cfg['tau_init']:.2f}", cfg["learn_tau"], cfg["no_embed"],
                    cfg["no_fastformer"], cfg["lookback"], cfg["horizon"]])
        f.flush()
    print(f"[DONE] {r}  ckpt={ckpt}", flush=True)


if __name__ == "__main__":
    main()
