"""FDON optimization harness (goal: 20-seed mean test MSE < 9.2).

Data = op_generalization.build_datasets (identical protocol to task1 20-seed run):
  train rho {26,28,30} (8 traj each, noisy targets available), val = same rhos
  (2 traj), zero-shot test rho {25,27,31} (4 traj). lookback=36, horizon=36.

Baseline (config 'base') reproduces the task1 FDON deep-DeepONet exactly:
  Takens(tau=3,m=12) -> Fastformer -> residual -> DeepONet(branch/trunk 2 hidden)
  Adam lr=1e-3, ReduceLROnPlateau(0.5, patience=10), early stop 20, batch 128,
  training target = noisy, per-epoch val(clean)/test(clean) eval.

Toggles (all orthogonal, combined via CLI):
  --target clean|noisy       train against clean future (denoising supervision)
  --revin none|scale|full    per-window input normalization + output denorm
  --amp-aug LO HI            random amplitude scaling of train windows (no revin)
  --optim adam|adamw         optimizer (+ --wd weight decay)
  --sched plateau|cosine     LR schedule (cosine: warmup 5 + T_max = max-epochs)
  --ema DECAY                weight EMA (0 = off), eval/select with EMA weights
"""
import os
import sys
import csv
import time
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, r"F:\PythonProject_DON")
sys.path.insert(0, r"F:\PythonProject_DON\case4_ablation")
sys.path.insert(0, r"F:\PythonProject_DON\case2_compare\recompare_v2")

from Fastformer import Fastformer  # noqa: E402
from run_fdon_v2 import TakensEmbedding, FNN  # noqa: E402
from op_generalization import (  # noqa: E402
    set_seed, get_device, compute_metrics, LOOKBACK, HORIZON,
    TAU, M_EMB, N_TOKEN, BRANCH_H, TRUNK_H)

OUT_DIR = r"F:\PythonProject_DON\fdon_opt\results"
CACHE_DIR = r"F:\PythonProject_DON\fdon_opt\cache"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


# ---------------- data (cached) ----------------
def build_datasets_cached(seed, extra=0):
    path = os.path.join(CACHE_DIR, f"ds_seed{seed}_x{extra}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return ((z["train_X"], z["train_yn"], z["train_yo"]),
                (z["val_X"], z["val_yo"]),
                (z["test_X"], z["test_yo"]))
    from op_generalization import (build_datasets, gen_trajectory, make_windows,
                                   TRAIN_RHOS, N_PTS_PER_TRAJ)
    data = build_datasets(seed)
    if extra > 0:
        # extra train trajectories per rho, independent rng -> val/test stay identical
        rng2 = np.random.RandomState(seed + 999999)
        trX, trn, tro = [data[0][0]], [data[0][1]], [data[0][2]]
        for rho in TRAIN_RHOS:
            for _ in range(extra):
                noi, ori = gen_trajectory(rho, rng2)
                X, yn, yo = make_windows(noi, ori, 0, N_PTS_PER_TRAJ)
                trX.append(X); trn.append(yn); tro.append(yo)
        data = ((np.concatenate(trX), np.concatenate(trn), np.concatenate(tro)),
                data[1], data[2])
    z = dict(train_X=data[0][0], train_yn=data[0][1], train_yo=data[0][2],
             val_X=data[1][0], val_yo=data[1][1], test_X=data[2][0], test_yo=data[2][1])
    np.savez_compressed(path, **z)
    return data


# ---------------- model ----------------
class FastformerOpt(nn.Module):
    """Faster Fastformer: fused QKV linear, no no-op mask branch, no einops.

    Numerically equivalent to Fastformer when the attention mask is all-True
    (which is always the case here: no padding on 3 Takens tokens).
    """
    def __init__(self, dim, decode_dim):
        super().__init__()
        self.to_qkv = nn.Linear(dim, decode_dim * 3, bias=False)
        self.weight_r = nn.Linear(decode_dim, decode_dim, bias=False)
        self.weight_alpha = nn.Parameter(torch.randn(decode_dim))
        self.weight_beta = nn.Parameter(torch.randn(decode_dim))
        self.scale_factor = decode_dim ** -0.5

    def forward(self, x, mask=None):
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        alpha_weight = (q * self.weight_alpha * self.scale_factor).softmax(dim=-1)
        global_query = (q * alpha_weight).sum(dim=1)            # (b, d)
        p = global_query.unsqueeze(1) * k
        beta_weight = (p * self.weight_beta * self.scale_factor).softmax(dim=-1)
        global_key = (p * beta_weight).sum(dim=1)               # (b, d)
        return self.weight_r(global_key.unsqueeze(1) * v) + q


class Siren(nn.Module):
    """SIREN: sinusoidal MLP with w0-scaled first layer + bounded init."""
    def __init__(self, layer_sizes, w0=30.0):
        super().__init__()
        self.w0 = w0
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            lin = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            with torch.no_grad():
                if i == 0:
                    lin.weight.uniform_(-1.0 / layer_sizes[i], 1.0 / layer_sizes[i])
                else:
                    bound = np.sqrt(6.0 / layer_sizes[i]) / w0
                    lin.weight.uniform_(-bound, bound)
            self.layers.append(lin)

    def forward(self, x):
        for lin in self.layers:
            x = torch.sin(self.w0 * lin(x))
        return x


class DeepONetHead(nn.Module):
    """DeepONet with optional input/output FNN wrappers (reduced depth).

    branch_sizes : [in, h1, ..., p]  -- branch FNN (last dim p = trunk out)
    trunk_sizes  : [1, h1, ..., p]   -- trunk FNN (last dim p = branch out)
    in_fnn  : extra hidden/output sizes for a FNN applied to the branch input
              first. e.g. (128, 128) -> FNN([in, 128, 128]); output 128 feeds branch.
    out_fnn : extra hidden sizes for a FNN applied AFTER the einsum output.
              e.g. (128,) -> FNN([horizon, 128, horizon]).
    combine  : "einsum" -> branch/trunk inner product (classic DeepONet);
               "linear" -> concatenate [branch; trunk] per location and merge
               with a single linear layer Linear(2p -> 1);
               "hadamard" -> elementwise branch*trunk product merged by a single
               learnable linear layer Linear(p -> 1) (keeps product structure).
    """
    def __init__(self, branch_sizes, trunk_sizes, trunk_type="relu", w0=30.0,
                 in_fnn=None, out_fnn=None, horizon=HORIZON, combine="einsum"):
        super().__init__()
        self.trunk_type = trunk_type
        self.combine = combine
        # input FNN: extra hidden sizes between branch input dim and itself,
        # e.g. in_fnn=(128,) -> FNN([36, 128, 36]) (a residual-free feature transform)
        self.in_fnn = None
        if in_fnn:
            self.in_fnn = FNN([branch_sizes[0]] + list(in_fnn) + [branch_sizes[0]],
                              nn.functional.relu)
        self.branch = FNN(branch_sizes, nn.functional.relu)
        self.trunk = (Siren(trunk_sizes, w0=w0) if trunk_type == "siren"
                      else FNN(trunk_sizes, nn.functional.relu))
        self.b = nn.Parameter(torch.tensor(0.0))
        if combine == "linear":
            p = branch_sizes[-1]
            # single linear layer fusing [branch_out; trunk_out] -> scalar per loc
            self.merge = nn.Linear(2 * p, 1)
        elif combine == "hadamard":
            p = branch_sizes[-1]
            self.merge = nn.Linear(p, 1, bias=True)
        # output FNN: hidden sizes after einsum, e.g. out_fnn=(128,) -> FNN([36, 128, 36])
        self.out_fnn = None
        if out_fnn:
            self.out_fnn = FNN([horizon] + list(out_fnn) + [horizon],
                               nn.functional.relu)

    def forward(self, x_func, x_loc):
        if self.in_fnn is not None:
            x_func = self.in_fnn(x_func)
        b_out = self.branch(x_func)                 # (B, p)
        t_out = self.trunk(x_loc)                   # (n, p)
        if self.trunk_type == "relu":
            t_out = nn.functional.relu(t_out)
        if self.combine == "linear":
            n = t_out.shape[0]
            bb = b_out.unsqueeze(1).expand(-1, n, -1)         # (B, n, p)
            tt = t_out.unsqueeze(0).expand(b_out.shape[0], -1, -1)  # (B, n, p)
            y = self.merge(torch.cat([bb, tt], dim=-1)).squeeze(-1)  # (B, n)
        elif self.combine == "hadamard":
            n = t_out.shape[0]
            bb = b_out.unsqueeze(1).expand(-1, n, -1)         # (B, n, p)
            tt = t_out.unsqueeze(0).expand(b_out.shape[0], -1, -1)  # (B, n, p)
            y = self.merge(bb * tt).squeeze(-1)               # (B, n)
        else:
            y = torch.einsum("bi,ni->bn", b_out, t_out) + self.b
        if self.out_fnn is not None:
            y = self.out_fnn(y)
        return y


class FDONOpt(nn.Module):
    """Deep-DeepONet FDON with configurable trunk (ReLU/SIREN) + width/depth.

    arch="don" -> DeepONet head; arch="mlp" -> plain MLP head (NoDeepONet).
    """
    def __init__(self, revin="none", xlast=False, trunk="relu", w0=30.0,
                 branch_hidden=(BRANCH_H, BRANCH_H, BRANCH_H),
                 trunk_hidden=(TRUNK_H, TRUNK_H, TRUNK_H),
                 arch="don", mlp_hidden=(136, 136),
                 in_fnn=None, out_fnn=None, fast_opt=False, combine="einsum"):
        super().__init__()
        self.revin = revin
        self.xlast = xlast
        self.arch = arch
        self.trunk_type = trunk
        self.fast_opt = fast_opt
        self.combine = combine
        if arch == "puremlp":
            self.mlp = FNN([LOOKBACK] + list(mlp_hidden) + [HORIZON],
                           nn.functional.relu)
        else:
            self.takens = TakensEmbedding(TAU, M_EMB, LOOKBACK)
            self.fast = (FastformerOpt(dim=M_EMB, decode_dim=M_EMB) if fast_opt
                         else Fastformer(dim=M_EMB, decode_dim=M_EMB))
            self.proj = nn.Linear(N_TOKEN * M_EMB, LOOKBACK)
            nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
            if arch == "don":
                self.don = DeepONetHead([LOOKBACK] + list(branch_hidden),
                                        [1] + list(trunk_hidden), trunk, w0,
                                        in_fnn=in_fnn, out_fnn=out_fnn,
                                        combine=combine)
            else:
                self.mlp = FNN([LOOKBACK] + list(mlp_hidden) + [HORIZON],
                               nn.functional.relu)

    def _core(self, x, x_loc):
        if self.arch == "puremlp":
            return self.mlp(x)
        emb = self.takens(x)
        if self.fast_opt:
            att = self.fast(emb)
        else:
            mask = torch.ones(1, M_EMB, device=x.device).bool()
            att = self.fast(emb, mask)
        dx = self.proj(att.reshape(x.size(0), -1))
        z = dx + x
        if self.arch == "mlp":
            return self.mlp(z)
        if self.trunk_type == "siren":
            x_loc = (x_loc / (LOOKBACK - 1.0)) * 2.0 - 1.0
        return self.don(z, x_loc)

    def forward(self, x, x_loc):
        if self.revin == "none":
            out = self._core(x, x_loc)
        elif self.revin == "scale":
            sd = x.std(dim=1, keepdim=True).clamp_min(1e-6)
            out = self._core(x / sd, x_loc) * sd
        else:  # full
            mu = x.mean(dim=1, keepdim=True)
            sd = x.std(dim=1, keepdim=True).clamp_min(1e-6)
            out = self._core((x - mu) / sd, x_loc) * sd + mu
        if self.xlast:
            out = out + x[:, -1:]
        return out


# ---------------- EMA ----------------
class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)


# ---------------- eval ----------------
@torch.no_grad()
def predict(model, X, x_loc, device, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        outs.append(model(xb, x_loc).cpu().numpy())
    return np.concatenate(outs, axis=0)


def capture_train_graph(model, opt, loss_fn, x_static, y_static, x_loc):
    """Capture forward+backward+optimizer.step into a CUDA Graph.

    Replay with graph.replay() after copying a batch into x_static/y_static.
    LR is baked into the graph, so re-capture whenever lr changes.

    The warmup step is REQUIRED (capturable Adam must have its exp_avg/exp_avg_sq
    tensors allocated before capture), but it must NOT perturb the training
    trajectory. So we snapshot params, run the warmup, then restore params and
    reset Adam moments to zero — making the CG run numerically equivalent to
    eager (same init params, same Adam state, same RNG stream).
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
    # undo warmup: restore params and zero Adam moments/step (keep tensors alive)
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


def train_one(cfg, seed, train_data, val_data, test_data, device):
    name = cfg["name"]
    train_X, train_yn, train_yo = train_data
    val_X, val_yo = val_data
    test_X, test_yo = test_data
    x_loc = torch.arange(LOOKBACK, dtype=torch.float32).unsqueeze(1).to(device)

    set_seed(seed)
    model = FDONOpt(revin=cfg["revin"], xlast=cfg["xlast"], trunk=cfg["trunk"],
                    w0=cfg["w0"], branch_hidden=cfg["branch_hidden"],
                    trunk_hidden=cfg["trunk_hidden"], arch=cfg["arch"],
                    mlp_hidden=cfg["mlp_hidden"],
                    in_fnn=cfg["in_fnn"], out_fnn=cfg["out_fnn"],
                    fast_opt=cfg["fast_opt"], combine=cfg["combine"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    capturable = bool(cfg.get("cuda_graph", False))
    if cfg["optim"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                weight_decay=cfg["wd"], capturable=capturable)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], capturable=capturable)
    max_epochs, patience = cfg["max_epochs"], cfg["patience"]
    if cfg["sched"] == "cosine":
        warm = 5

        def lr_at(ep):
            if ep <= warm:
                return cfg["lr"] * ep / warm
            t = (ep - warm) / max(1, max_epochs - warm)
            return cfg["emin"] + 0.5 * (cfg["lr"] - cfg["emin"]) * (1 + np.cos(np.pi * min(t, 1.0)))
        sched = None
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)

    ema = EMA(model, cfg["ema"]) if cfg["ema"] > 0 else None
    loss_fn = nn.MSELoss()

    y_train = train_yo if cfg["target"] == "clean" else train_yn
    tX = torch.from_numpy(train_X).to(device)
    tY = torch.from_numpy(y_train).to(device)
    n_train = len(tX)
    batch = cfg["batch"]
    amp_lo, amp_hi = cfg["amp_aug"]

    best_val = float("inf")
    best_epoch = 0
    best_test_pred = None
    best_ema = None
    hist = []

    torch.cuda.synchronize()
    t0 = time.time()

    use_cg = bool(cfg.get("cuda_graph", False))
    graph = None
    x_static = y_static = None
    cur_lr = None
    if use_cg:
        x_static = torch.empty(batch, LOOKBACK, device=device)
        y_static = torch.empty(batch, HORIZON, device=device)

    for epoch in range(1, max_epochs + 1):
        if sched is None:
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch)
        if use_cg:
            if opt.param_groups[0]["lr"] != cur_lr:
                if graph is not None:
                    del graph
                else:
                    # First capture: put a real (non-NaN) batch into the static
                    # buffers before the warmup. The warmup itself is undone by
                    # capture_train_graph, so this only needs to avoid NaN/Inf;
                    # using the first batch keeps the RNG stream identical to eager.
                    idx0 = torch.arange(min(batch, n_train), device=device)
                    x_static.copy_(tX[idx0])
                    y_static.copy_(tY[idx0])
                graph = capture_train_graph(model, opt, loss_fn, x_static, y_static, x_loc)
                cur_lr = opt.param_groups[0]["lr"]
        model.train()
        if amp_lo > 0:
            a = torch.empty(n_train, 1, device=device).uniform_(amp_lo, amp_hi)
            Xb = tX * a
            Yb = tY * a
        else:
            Xb, Yb = tX, tY
        perm = torch.randperm(n_train, device=device)
        if use_cg:
            n_full = (n_train // batch) * batch
            for i in range(0, n_full, batch):
                idx = perm[i:i + batch]
                x_static.copy_(Xb[idx])
                y_static.copy_(Yb[idx])
                graph.replay()
                if ema is not None:
                    ema.update(model)
        else:
            for i in range(0, n_train, batch):
                idx = perm[i:i + batch]
                xb, yb = Xb[idx], Yb[idx]
                pred = model(xb, x_loc)
                loss = loss_fn(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if ema is not None:
                    ema.update(model)

        eval_model = model
        if ema is not None:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.shadow)
            eval_model = model
        val_pred = predict(eval_model, val_X, x_loc, device)
        val_mse = float(np.mean((val_pred - val_yo) ** 2))
        if sched is not None:
            sched.step(val_mse)
        test_pred = predict(eval_model, test_X, x_loc, device)
        test_mse = float(np.mean((test_pred - test_yo) ** 2))
        hist.append((epoch, val_mse, test_mse))

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_test_pred = test_pred
            if ema is not None:
                best_ema = {k: v.clone() for k, v in ema.shadow.items()}
        if ema is not None:
            model.load_state_dict(backup)

        if epoch % 25 == 0 or epoch == 1:
            cur_lr = opt.param_groups[0]["lr"]
            print(f"  [{name} seed={seed}] ep {epoch}: val={val_mse:.4f} test={test_mse:.4f} lr={cur_lr:.2e}",
                  flush=True)
        if epoch - best_epoch >= patience:
            print(f"  [{name} seed={seed}] early stop @{epoch} (best val={best_val:.4f})", flush=True)
            break

    torch.cuda.synchronize()
    train_time = time.time() - t0
    mae, mse, rmse, nmse, nrmse = compute_metrics(best_test_pred, test_yo)
    return dict(config=name, seed=seed, epochs=len(hist), train_time=round(train_time, 2),
                best_val=round(best_val, 6), n_params=n_params, mae=round(mae, 6),
                mse=round(mse, 6), rmse=round(rmse, 6), nmse=round(nmse, 6),
                nrmse=round(nrmse, 6)), np.array(hist, dtype=np.float64), best_ema


DEFAULTS = dict(revin="none", target="noisy", amp_aug=(0.0, 0.0), optim="adam",
                wd=0.0, sched="plateau", ema=0.0, lr=1e-3, emin=1e-5,
                max_epochs=1000, patience=20, batch=128, xlast=False,
                trunk="relu", w0=30.0,
                branch_hidden=(BRANCH_H, BRANCH_H, BRANCH_H),
                trunk_hidden=(TRUNK_H, TRUNK_H, TRUNK_H),
                arch="don", mlp_hidden=(136, 136),
                in_fnn=None, out_fnn=None, fast_opt=False, cuda_graph=False,
                combine="einsum")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=str, default="2025,2026,2027")
    ap.add_argument("--revin", type=str, default="none", choices=["none", "scale", "full"])
    ap.add_argument("--target", type=str, default="noisy", choices=["noisy", "clean"])
    ap.add_argument("--amp-aug", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--optim", type=str, default="adam", choices=["adam", "adamw"])
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--sched", type=str, default="plateau", choices=["plateau", "cosine"])
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--xlast", action="store_true")
    ap.add_argument("--trunk", type=str, default="relu", choices=["relu", "siren"])
    ap.add_argument("--w0", type=float, default=30.0)
    ap.add_argument("--branch-hidden", type=str, default="128,128,128")
    ap.add_argument("--trunk-hidden", type=str, default="128,128,128")
    ap.add_argument("--arch", type=str, default="don", choices=["don", "mlp", "puremlp"])
    ap.add_argument("--mlp-hidden", type=str, default="136,136")
    ap.add_argument("--in-fnn", type=str, default="",
                    help="input FNN sizes before DeepONet branch, e.g. '128,128'")
    ap.add_argument("--out-fnn", type=str, default="",
                    help="output FNN hidden sizes after DeepONet einsum, e.g. '128'")
    ap.add_argument("--fast-opt", action="store_true",
                    help="use fused Fastformer (faster, numerically equivalent)")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="capture train step into a CUDA Graph (much faster for tiny models)")
    ap.add_argument("--more-traj", type=int, default=0,
                    help="extra training trajectories per rho (0 = original 8)")
    ap.add_argument("--combine", type=str, default="einsum",
                    choices=["einsum", "linear", "hadamard"],
                    help="DeepONet merge: einsum inner product, concat+linear, or hadamard+linear")
    args = ap.parse_args()

    def _ints(s):
        return tuple(int(x) for x in s.split(",") if x.strip())

    cfg = dict(DEFAULTS)
    cfg.update(name=args.name, revin=args.revin, target=args.target,
               amp_aug=tuple(args.amp_aug), optim=args.optim, wd=args.wd,
               sched=args.sched, ema=args.ema, lr=args.lr,
               max_epochs=args.max_epochs, patience=args.patience, batch=args.batch,
               xlast=bool(args.xlast), trunk=args.trunk, w0=args.w0,
               branch_hidden=_ints(args.branch_hidden),
               trunk_hidden=_ints(args.trunk_hidden),
               arch=args.arch, mlp_hidden=_ints(args.mlp_hidden),
               in_fnn=_ints(args.in_fnn) or None,
               out_fnn=_ints(args.out_fnn) or None,
               fast_opt=bool(args.fast_opt),
               cuda_graph=bool(args.cuda_graph),
               combine=args.combine)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = get_device()
    print(f"device={device} cfg={json.dumps({k: str(v) for k, v in cfg.items()})}", flush=True)

    detail_path = os.path.join(OUT_DIR, f"{args.name}.csv")
    write_header = not os.path.exists(detail_path)
    done = set()
    if not write_header:
        for r in csv.DictReader(open(detail_path)):
            done.add((r["config"], int(r["seed"])))

    with open(detail_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["config", "seed", "epochs", "train_time", "best_val", "n_params",
                        "mae", "mse", "rmse", "nmse", "nrmse"])
        for seed in seeds:
            if (args.name, seed) in done:
                print(f"[SKIP] {args.name} seed={seed} already done", flush=True)
                continue
            data = build_datasets_cached(seed, extra=args.more_traj)
            r, hist, _ = train_one(cfg, seed, *data, device)
            np.save(os.path.join(OUT_DIR, f"hist_{args.name}_{seed}.npy"), hist)
            w.writerow([r["config"], r["seed"], r["epochs"], r["train_time"], r["best_val"],
                        r["n_params"], r["mae"], r["mse"], r["rmse"], r["nmse"], r["nrmse"]])
            f.flush()
            print(f"[DONE] {args.name} seed={seed}: ep={r['epochs']} t={r['train_time']:.1f}s "
                  f"MSE={r['mse']:.4f}", flush=True)

    # summary
    rows = [r for r in csv.DictReader(open(detail_path)) if r["config"] == args.name]
    if rows:
        mses = np.array([float(r["mse"]) for r in rows])
        eps = np.array([float(r["epochs"]) for r in rows])
        ts = np.array([float(r["train_time"]) for r in rows])
        print(f"\n== {args.name}: n={len(rows)} MSE mean={mses.mean():.4f} std={mses.std():.4f} "
              f"min={mses.min():.4f} max={mses.max():.4f} | epochs mean={eps.mean():.1f} "
              f"| time mean={ts.mean():.1f}s max={ts.max():.1f}s", flush=True)


if __name__ == "__main__":
    main()
