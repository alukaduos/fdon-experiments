# -*- coding: utf-8 -*-
"""FDON training loop (Adam + ReduceLROnPlateau + early stop) for MG 1-LS.

Denoising protocol: train/val/test inputs may be noisy (per-seed noise draw),
targets are always the clean future (noise-free), matching op_generalization.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fdon.data import (add_noise, load_data, make_idx,  # noqa: E402
                            system_config)
from fdon.model import FDON  # noqa: E402
from fdon.metrics import compute_metrics  # noqa: E402

DEFAULT_SEEDS = ",".join(str(s) for s in range(2025, 2045))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _gather_true(trajs, idx_t, idx_o, lookback, horizon):
    cols = idx_o[:, None] + np.arange(lookback, lookback + horizon)[None, :]
    return trajs[idx_t[:, None], cols]


@torch.no_grad()
def _predict(model, inputs_gpu, idx_t, idx_o, ar, x_loc, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(idx_t), batch):
        t = idx_t[i:i + batch]
        o = idx_o[i:i + batch]
        X = inputs_gpu[t[:, None], o[:, None] + ar]
        outs.append(model(X, x_loc).cpu().numpy())
    return np.concatenate(outs, axis=0)


def capture_train_graph(model, opt, loss_fn, x_static, y_static, x_loc):
    """Capture forward+backward+optimizer.step into a CUDA Graph.

    Replay with graph.replay() after copying a batch into x_static/y_static.
    LR is baked into the graph, so re-capture whenever lr changes.

    The side-stream warmup is required (capturable Adam must allocate its
    exp_avg/exp_avg_sq tensors before capture) but must not perturb the
    trajectory, so params are restored and Adam moments reset to zero after
    the warmup (same pattern as fdon_opt/exp_fdon.py).
    """
    model_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_static, x_loc), y_static)
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(s)
    model.load_state_dict(model_sd)
    for group in opt.param_groups:
        for p in group["params"]:
            st = opt.state[p]
            if "exp_avg" in st:
                st["exp_avg"].zero_()
                st["exp_avg_sq"].zero_()
            if "step" in st:
                st["step"].zero_()
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        loss = loss_fn(model(x_static, x_loc), y_static)
        loss.backward()
        opt.step()
    return g


def train_one(cfg, seed, device, trajs, inputs, idx_sets, x_loc):
    lookback = cfg["lookback"]
    horizon = cfg["horizon"]

    inputs_gpu = torch.from_numpy(inputs).to(device)
    trajs_gpu = torch.from_numpy(trajs).to(device)
    ar = torch.arange(lookback, device=device)
    ar_h = torch.arange(lookback, lookback + horizon, device=device)

    (it, ot), (iv, ov), (ie, oe) = idx_sets
    it = torch.from_numpy(it).to(device); ot = torch.from_numpy(ot).to(device)
    iv = torch.from_numpy(iv).to(device); ov = torch.from_numpy(ov).to(device)
    ie = torch.from_numpy(ie).to(device); oe = torch.from_numpy(oe).to(device)

    val_true = _gather_true(trajs, iv.cpu().numpy(), ov.cpu().numpy(), lookback, horizon)
    test_true = _gather_true(trajs, ie.cpu().numpy(), oe.cpu().numpy(), lookback, horizon)

    set_seed(seed)
    use_cg = bool(cfg.get("cuda_graph", False)) and (device.type == "cuda")
    model = FDON(lookback=lookback, horizon=horizon, tau=cfg["tau"], m=cfg["m"],
                 branch_hidden=cfg["branch_hidden"], trunk_hidden=cfg["trunk_hidden"],
                 in_fnn=cfg["in_fnn"], out_fnn=cfg["out_fnn"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], capturable=use_cg)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    loss_fn = nn.MSELoss()

    n_w = len(it)
    if use_cg:
        train_X = inputs_gpu[it[:, None], ot[:, None] + ar]     # (n_w, lookback)
        train_Y = trajs_gpu[it[:, None], ot[:, None] + ar_h]    # (n_w, horizon)
    graph = None
    x_static = y_static = None
    cur_lr = None
    if use_cg:
        x_static = torch.empty(cfg["batch"], lookback, device=device)
        y_static = torch.empty(cfg["batch"], horizon, device=device)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    best_test = None
    hist = []
    torch.cuda.synchronize()
    t0 = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        if use_cg:
            if opt.param_groups[0]["lr"] != cur_lr:
                if graph is not None:
                    del graph
                else:
                    idx0 = torch.arange(min(cfg["batch"], n_w), device=device)
                    x_static.copy_(train_X[idx0])
                    y_static.copy_(train_Y[idx0])
                graph = capture_train_graph(model, opt, loss_fn, x_static, y_static, x_loc)
                cur_lr = opt.param_groups[0]["lr"]
            perm = torch.randperm(n_w, device=device)
            n_full = (n_w // cfg["batch"]) * cfg["batch"]
            for i in range(0, n_full, cfg["batch"]):
                idx = perm[i:i + cfg["batch"]]
                x_static.copy_(train_X[idx])
                y_static.copy_(train_Y[idx])
                graph.replay()
        else:
            perm = torch.randperm(n_w, device=device)
            for i in range(0, n_w, cfg["batch"]):
                sel = perm[i:i + cfg["batch"]]
                X = inputs_gpu[it[sel][:, None], ot[sel][:, None] + ar]
                Y = trajs_gpu[it[sel][:, None], ot[sel][:, None] + ar_h]
                loss = loss_fn(model(X, x_loc), Y)
                opt.zero_grad()
                loss.backward()
                opt.step()

        val_pred = _predict(model, inputs_gpu, iv, ov, ar, x_loc)
        val_mse = float(np.mean((val_pred - val_true) ** 2))
        test_pred = _predict(model, inputs_gpu, ie, oe, ar, x_loc)
        test_mse = float(np.mean((test_pred - test_true) ** 2))
        sched.step(val_mse)
        hist.append((epoch, val_mse, test_mse))

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_test = test_pred

        if epoch % 20 == 0 or epoch == 1:
            print(f"  [{cfg['name']} s={seed}] ep {epoch}: val={val_mse:.6f} "
                  f"test={test_mse:.6f} lr={opt.param_groups[0]['lr']:.2e} "
                  f"t={time.time()-t0:.0f}s", flush=True)
        if epoch - best_epoch >= cfg["patience"]:
            print(f"  [{cfg['name']} s={seed}] early stop @{epoch} "
                  f"(best val={best_val:.6f})", flush=True)
            break

    torch.cuda.synchronize()
    m = compute_metrics(best_test, test_true)
    return (dict(name=cfg["name"], seed=seed, epochs=len(hist),
                 train_time=round(time.time() - t0, 2),
                 best_val=round(best_val, 6), n_params=n_params,
                 mae=round(m["mae"], 6), mse=round(m["mse"], 6),
                 rmse=round(m["rmse"], 6), nmse=round(m["nmse"], 6),
                 nrmse=round(m["nrmse"], 6)),
            np.array(hist, dtype=np.float64), best_state, best_test, test_true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=str, default=DEFAULT_SEEDS)
    ap.add_argument("--noise", type=float, default=0.0,
                    help="noise strength (0=clean, 0.2=MG 20%%, 0.1=Lorenz 10%%)")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--system", type=str, default="mg", choices=["mg", "lorenz"])
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="capture training step into a CUDA Graph (much faster for tiny models)")
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 3 epochs (sanity check)")
    args = ap.parse_args()

    sc = system_config(args.system)
    LOOKBACK = sc["lookback"]
    HORIZON = sc["horizon"]
    STRIDE_TRAIN = sc["stride_train"]
    STRIDE_EVAL = sc["stride_eval"]

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()
    x_loc = torch.arange(HORIZON, dtype=torch.float32, device=device).unsqueeze(1)

    trajs, meta = load_data(args.system)
    n_train = int(meta["n_train"])
    n_val = int(meta["n_val"])
    n_test = int(meta["n_test"])
    L = trajs.shape[1]

    it, ot = make_idx(np.arange(n_train), L, LOOKBACK, HORIZON, STRIDE_TRAIN)
    iv, ov = make_idx(np.arange(n_train, n_train + n_val), L, LOOKBACK, HORIZON, STRIDE_EVAL)
    ie, oe = make_idx(np.arange(n_train + n_val, n_train + n_val + n_test),
                      L, LOOKBACK, HORIZON, STRIDE_EVAL)
    idx_sets = ((it, ot), (iv, ov), (ie, oe))
    print(f"device={device} noise={args.noise} train_windows={len(it)} "
          f"val={len(iv)} test={len(ie)}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.smoke:
        seeds = seeds[:1]

    cfg = dict(name=args.name, lookback=LOOKBACK, horizon=HORIZON,
               tau=sc["tau"], m=sc["d"],
               branch_hidden=sc["branch_hidden"], trunk_hidden=sc["trunk_hidden"],
               in_fnn=sc["in_fnn"], out_fnn=sc["out_fnn"],
               max_epochs=(3 if args.smoke else args.epochs),
               patience=args.patience, batch=args.batch, lr=args.lr,
               noise=args.noise, cuda_graph=args.cuda_graph)

    csv_path = os.path.join(args.out_dir, f"{args.name}.csv")
    write_header = not os.path.exists(csv_path)
    done = set()
    if not write_header:
        with open(csv_path) as fh:
            for r in csv.DictReader(fh):
                done.add((r["name"], int(r["seed"])))

    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["name", "seed", "epochs", "train_time", "best_val",
                        "n_params", "mae", "mse", "rmse", "nmse", "nrmse"])
        for seed in seeds:
            if (args.name, seed) in done:
                print(f"[SKIP] {args.name} seed={seed} already done", flush=True)
                continue
            inputs = add_noise(trajs, args.noise, seed) if args.noise > 0 else trajs
            r, hist, state, test_pred, test_true = train_one(
                cfg, seed, device, trajs, inputs, idx_sets, x_loc)
            w.writerow([r["name"], r["seed"], r["epochs"], r["train_time"],
                        r["best_val"], r["n_params"], r["mae"], r["mse"],
                        r["rmse"], r["nmse"], r["nrmse"]])
            f.flush()
            torch.save(dict(state=state, cfg=cfg, best_val=r["best_val"], seed=seed),
                       os.path.join(args.out_dir, f"{args.name}_seed{seed}.pt"))
            np.savez_compressed(
                os.path.join(args.out_dir, f"pred_{args.name}_seed{seed}.npz"),
                pred=test_pred.astype(np.float32), true=test_true.astype(np.float32))
            print(f"[DONE] {json.dumps(r)}", flush=True)


if __name__ == "__main__":
    main()
