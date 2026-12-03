# -*- coding: utf-8 -*-
"""Train "Deepened FDON" = FDONMG (5x256, learnable tau) + in/out FNN wrap.

Fairness: every setting is copied from the archived no-wrap run
`old2/old/results/mg1ls_full_seed20261101.pt` (displayed as
"Deepened FDON-nowrap"): same mg_data.npz split, seed 20261101, scale=1,
d=28, tau_init=7, learnable tau, 5x256 branch/trunk, stride=4, batch=128,
Adam lr=1e-3 + ReduceLROnPlateau(0.5, patience=10), 600 epochs,
patience=30, EMA off. The ONLY difference is the added in_fnn/out_fnn wrap.

Speed: the training step is captured into a CUDA Graph (default ON), using the
same side-stream warmup / LR re-capture pattern as fdon/train.py.
Adam uses capturable=True. Only complete batches of `batch` samples are
replayed (the trailing 24 windows are dropped per epoch, i.e. 0.012% of the
data; they are re-sampled by the next epoch's permutation).

Checkpointing: best-val state is written every 20 epochs to
results/<name>_seed<seed>_tmp.pt together with the full optimiser/scheduler/
RNG state, so a paused run can be continued with --resume.

Usage
  python train_deepened_wrap.py                       # CUDA Graph, full run
  python train_deepened_wrap.py --resume             # continue from _tmp.pt
  python train_deepened_wrap.py --epochs 3 --smoke   # quick structural check
  python train_deepened_wrap.py --no-cuda-graph      # eager fallback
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mg_model_wrap import FDONMGWrap  # noqa: E402

DATA_PATH = os.path.join(HERE, "old2", "old", "data", "mg_data.npz")
RESULTS = os.path.join(HERE, "results")
BASE_CFG = os.path.join(HERE, "old2", "old", "results",
                        "mg1ls_full_seed20261101.pt")
os.makedirs(RESULTS, exist_ok=True)

x_loc_static = None


def set_seed(seed):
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


def capture_train_graph(model, opt, loss_fn, x_static, y_static, x_loc):
    """Capture fwd + bwd + optimiser.step; replay after copying a new batch.

    LR is baked into the graph, so the caller re-captures whenever the
    scheduler changes the LR. The side-stream warmup lets capturable Adam
    allocate exp_avg / exp_avg_sq before capture; parameters and moments are
    restored afterwards so the optimisation trajectory is untouched.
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


def train_one(cfg, seed, device, data, resume_path=None):
    trajs = data["trajs"]
    n_traj = trajs.shape[0]
    trajs_gpu = torch.from_numpy(trajs).to(device)
    L, H = cfg["lookback"], cfg["horizon"]
    ar = torch.arange(L, device=device)

    it, ot = make_idx(trajs, np.arange(data["n_train"]), cfg["stride"], L, H)
    iv, ov = make_idx(trajs, np.arange(data["n_train"],
                                      data["n_train"] + data["n_val"]), 20, L, H)
    ie, oe = make_idx(trajs, np.arange(data["n_train"] + data["n_val"],
                                      n_traj), 20, L, H)
    it = torch.from_numpy(it).to(device); ot = torch.from_numpy(ot).to(device)
    iv = torch.from_numpy(iv).to(device); ov = torch.from_numpy(ov).to(device)
    ie = torch.from_numpy(ie).to(device); oe = torch.from_numpy(oe).to(device)
    n_train_w = len(it)

    def gather_true(idx_t, idx_o):
        t = idx_t.cpu().numpy()
        o = idx_o.cpu().numpy()
        cols = o[:, None] + np.arange(L, L + H)[None, :]
        return trajs[t[:, None], cols]

    val_true = gather_true(iv, ov)
    test_true = gather_true(ie, oe)

    set_seed(seed)
    model = FDONMGWrap(
        lookback=L, horizon=H, m=cfg["d"], n_token=cfg["n_token"],
        tau_init=cfg["tau_init"], learn_tau=cfg["learn_tau"],
        branch_hidden=tuple(cfg["branch_hidden"]),
        trunk_hidden=tuple(cfg["trunk_hidden"]), fast_opt=True,
        no_embed=cfg["no_embed"], no_fastformer=cfg["no_fastformer"],
        trunk_norm=True,
        in_fnn=tuple(cfg["in_fnn"]) if cfg["in_fnn"] else None,
        out_fnn=tuple(cfg["out_fnn"]) if cfg["out_fnn"] else None,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg['name']} seed={seed}] params={n_params:,} "
          f"tau_init={model.tau_value()} train_windows={n_train_w:,} "
          f"val={len(iv)} test={len(ie)} cuda_graph={cfg['cuda_graph']}",
          flush=True)

    use_cg = bool(cfg["cuda_graph"]) and device.type == "cuda"
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           capturable=use_cg)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5,
        patience=cfg.get("sched_patience", 10),
        min_lr=cfg.get("min_lr", 1e-6))
    loss_fn = nn.MSELoss()
    batch = cfg["batch"]

    # CUDA Graph needs static input buffers and a fixed batch shape.
    train_X = train_Y = None
    x_static = y_static = None
    if use_cg:
        print("[cuda-graph] materialising full training tensors on GPU ...",
              flush=True)
        train_X = trajs_gpu[it[:, None], ot[:, None] + ar]
        train_Y = trajs_gpu[it[:, None], (ot[:, None] + L) + ar]
        x_static = torch.empty(batch, L, device=device, dtype=train_X.dtype)
        y_static = torch.empty(batch, H, device=device, dtype=train_Y.dtype)
        x_static.copy_(train_X[:batch])
        y_static.copy_(train_Y[:batch])
        torch.cuda.synchronize()
        print(f"[cuda-graph] train_X {tuple(train_X.shape)} "
              f"train_Y {tuple(train_Y.shape)} "
              f"({2*train_X.numel()*train_X.element_size()/2**20:.0f} MiB)",
              flush=True)

    best_val, best_epoch, best_state, best_test = float("inf"), 0, None, None
    hist = []
    start_epoch = 1
    graph, cur_lr = None, None

    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["cur_state"])
        opt.load_state_dict(ck["opt_state"])
        sched.load_state_dict(ck["sched_state"])
        best_val, best_epoch = ck["best_val"], ck["best_epoch"]
        best_state = ck["best_state"]
        best_test = ck["best_test"]
        hist = list(ck["hist"])
        start_epoch = int(ck["epoch"]) + 1
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        print(f"[resume] from epoch {ck['epoch']} (best_val={best_val:.3e} "
              f"@ ep {best_epoch}); CUDA Graph will be re-captured", flush=True)

    torch.cuda.synchronize()
    t0 = time.time()
    tmp_path = os.path.join(RESULTS, f"{cfg['name']}_seed{seed}_tmp.pt")

    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        model.train()
        if use_cg:
            if opt.param_groups[0]["lr"] != cur_lr:
                if graph is not None:
                    del graph
                graph = capture_train_graph(model, opt, loss_fn,
                                            x_static, y_static, x_loc_static)
                cur_lr = opt.param_groups[0]["lr"]
                print(f"[cuda-graph] captured lr={cur_lr:.2e} @ ep {epoch}",
                      flush=True)
            perm = torch.randperm(n_train_w, device=device)
            n_full = (n_train_w // batch) * batch
            for i in range(0, n_full, batch):
                idx = perm[i:i + batch]
                x_static.copy_(train_X[idx])
                y_static.copy_(train_Y[idx])
                graph.replay()
        else:
            perm = torch.randperm(n_train_w, device=device)
            for i in range(0, n_train_w, batch):
                sel = perm[i:i + batch]
                X = trajs_gpu[it[sel][:, None], ot[sel][:, None] + ar]
                Y = trajs_gpu[it[sel][:, None], (ot[sel][:, None] + L) + ar]
                loss = loss_fn(model(X, x_loc_static), Y)
                opt.zero_grad()
                loss.backward()
                opt.step()

        val_pred = predict_gpu(model, trajs_gpu, iv, ov, ar, L)
        val_mse = float(np.mean((val_pred - val_true) ** 2))
        test_pred = predict_gpu(model, trajs_gpu, ie, oe, ar, L)
        test_mse = float(np.mean((test_pred - test_true) ** 2))
        sched.step(val_mse)
        tau_now = model.tau_value()
        hist.append((epoch, val_mse, test_mse, tau_now if tau_now else -1.0))

        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
            best_test = test_pred
        if epoch % 20 == 0 or epoch == 1:
            print(f"  [{cfg['name']} s={seed}] ep {epoch}: "
                  f"val={val_mse:.8f} test={test_mse:.8f} "
                  f"tau={tau_now:.5f} lr={opt.param_groups[0]['lr']:.2e} "
                  f"t={time.time()-t0:.0f}s", flush=True)
            torch.save(dict(
                cur_state={k: v.detach().clone()
                           for k, v in model.state_dict().items()},
                best_state=best_state, best_test=best_test,
                best_val=best_val, best_epoch=best_epoch,
                epoch=epoch, hist=np.array(hist, dtype=np.float64),
                opt_state=opt.state_dict(), sched_state=sched.state_dict(),
                torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
                cfg=cfg, tau=tau_now), tmp_path)
        if epoch - best_epoch >= cfg["patience"]:
            print(f"  [{cfg['name']} s={seed}] early stop @{epoch} "
                  f"(best val={best_val:.8f})", flush=True)
            break

    torch.cuda.synchronize()
    train_time = time.time() - t0
    mae, mse, rmse, nmse, nrmse = compute_metrics(best_test, test_true)
    ckpt = os.path.join(RESULTS, f"{cfg['name']}_seed{seed}.pt")
    torch.save(dict(state=best_state, cfg=cfg, best_epoch=best_epoch,
                    best_val=best_val, tau=model.tau_value(),
                    n_params=n_params), ckpt)
    np.save(os.path.join(RESULTS, f"hist_{cfg['name']}_{seed}.npy"),
            np.array(hist, dtype=np.float64))
    return dict(config=cfg["name"], seed=seed, epochs=len(hist),
                train_time=round(train_time, 2), best_val=round(best_val, 8),
                n_params=n_params, mae=round(mae, 6), mse=round(mse, 6),
                rmse=round(rmse, 6), nmse=round(nmse, 6),
                nrmse=round(nrmse, 6), tau_final=model.tau_value(),
                cuda_graph=use_cg), ckpt


def main():
    global x_loc_static
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="deepened_FDON_wrap")
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sched-patience", type=int, default=10,
                    help="ReduceLROnPlateau patience (diagnostic: avoid early "
                         "LR collapse on deeper/wrapped models)")
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--cuda-graph", dest="cuda_graph", action="store_true",
                    default=True,
                    help="capture the training step in a CUDA Graph (default ON)")
    ap.add_argument("--no-cuda-graph", dest="cuda_graph", action="store_false")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-wrap", action="store_true",
                    help="control: train the archived no-wrap architecture "
                         "with the SAME CUDA Graph implementation")
    ap.add_argument("--smoke", action="store_true",
                    help="quick 3-epoch structural / speed check")
    args = ap.parse_args()
    if args.no_wrap and args.name == "deepened_FDON_wrap":
        args.name = "deepened_FDON_nowrap_cg"

    # Copy the exact no-wrap recipe from the archived checkpoint.
    base = torch.load(BASE_CFG, map_location="cpu", weights_only=False)["cfg"]
    cfg = dict(
        name=args.name, seed=args.seed,
        scale=base["scale"], d=base["d"], tau_init=base["tau_init"],
        learn_tau=base["learn_tau"], n_token=base["n_token"],
        lookback=base["lookback"], horizon=base["horizon"],
        branch_hidden=list(base["branch_hidden"]),
        trunk_hidden=list(base["trunk_hidden"]),
        no_embed=base["no_embed"], no_fastformer=base["no_fastformer"],
        max_epochs=3 if args.smoke else args.epochs,
        patience=args.patience, batch=args.batch, lr=args.lr,
        sched_patience=args.sched_patience, min_lr=args.min_lr,
        ema=base["ema"], stride=args.stride,
        in_fnn=None if args.no_wrap else [256, 256],
        out_fnn=None if args.no_wrap else [256],
        cuda_graph=args.cuda_graph,
        wrap=("NONE (no-wrap control)" if args.no_wrap
              else "Task-1 FDON in_fnn=(256,256), out_fnn=(256,)"),
        reference_cfg=base["name"])
    print("[recipe] copied from", BASE_CFG, flush=True)
    print("cfg=" + json.dumps({k: str(v) for k, v in cfg.items()}), flush=True)

    d = np.load(DATA_PATH, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    print(f"[data] {d['trajs'].shape} LS={meta['LS']} "
          f"n_train={meta['n_train']} n_val={meta['n_val']}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x_loc_static = torch.arange(cfg["horizon"], dtype=torch.float32,
                                device=device).unsqueeze(1)
    print("device=", device,
          torch.cuda.get_device_name(0) if device.type == "cuda" else "",
          flush=True)

    data = dict(trajs=d["trajs"], n_train=int(meta["n_train"]),
                n_val=int(meta["n_val"]))
    tmp = os.path.join(RESULTS, f"{cfg['name']}_seed{args.seed}_tmp.pt")
    r, ckpt = train_one(cfg, args.seed, device, data,
                        resume_path=tmp if args.resume else None)

    detail = os.path.join(RESULTS, "train_deepened_wrap_detail.csv")
    header = not os.path.exists(detail) or os.path.getsize(detail) == 0
    with open(detail, "a", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["config", "seed", "epochs", "train_time", "best_val",
                        "n_params", "mae", "mse", "rmse", "nmse", "nrmse",
                        "tau_final", "cuda_graph", "in_fnn", "out_fnn"])
        w.writerow([r["config"], r["seed"], r["epochs"], r["train_time"],
                    r["best_val"], r["n_params"], r["mae"], r["mse"],
                    r["rmse"], r["nmse"], r["nrmse"],
                    f"{r['tau_final']:.4f}", r["cuda_graph"],
                    cfg["in_fnn"], cfg["out_fnn"]])
    print(f"[DONE] {r}  ckpt={ckpt}", flush=True)


if __name__ == "__main__":
    main()
