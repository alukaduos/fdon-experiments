"""Task 3 (v2): operator-generalization ablation on Lorenz.

Validates DeepONet's operator-learning value by zero-shot generalization:
train on Lorenz trajectories with rho in {26, 28, 30}, test on UNSEEN rho in
{25, 27, 31}. All data has 10% std Gaussian noise. Training data consists of
MANY independent short trajectories per rho (random initial conditions), not a
single long trajectory, so the model sees diverse attractor realizations.

4 variants (one component changed at a time, all on the final FDON backbone):
  FDON          Takens(tau=3,m=12) -> Fastformer -> residual -> DeepONet(ReLU)
  NoEmbed       continuous-segmentation (no delay sampling) -> Fastformer -> DeepONet
  NoFastformer  pure DeepONet (x straight through)
  NoDeepONet    Takens -> Fastformer -> residual -> MLP (replaces operator learning)

Key metric: zero-shot test MSE on unseen rho (DeepONet should generalize better
than MLP if operator learning matters).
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

sys.path.insert(0, r"F:\PythonProject_DON")
from Fastformer import Fastformer  # noqa: E402
sys.path.insert(0, r"F:\PythonProject_DON\case2_compare\recompare_v2")
from run_fdon_v2 import TakensEmbedding, FNN  # noqa: E402
sys.path.insert(0, r"F:\PythonProject_DON\case4_ablation")
from lorenz_gen import lorenz_trajectory, add_noise  # noqa: E402

OUT_DIR = r"F:\PythonProject_DON\case4_ablation\op_results"
DATA_CACHE = r"F:\PythonProject_DON\case4_ablation\op_data"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DATA_CACHE, exist_ok=True)

LOOKBACK = 36
HORIZON = 36
TAU = 3
M_EMB = 12
N_TOKEN = LOOKBACK - (M_EMB - 1) * TAU  # 3
BRANCH_H = 128
TRUNK_H = 128

TRAIN_RHOS = [26, 28, 30]
TEST_RHOS = [25, 27, 31]
N_TRAJ_TRAIN = 8       # independent trajectories per training rho
N_TRAJ_VAL = 2         # independent trajectories per training rho (validation)
N_TRAJ_TEST = 4        # independent trajectories per test rho (zero-shot)
N_PTS_PER_TRAJ = 800   # usable points per trajectory
DISCARD = 1000         # transient points discarded (~30 time units >> Lyapunov time)
NOISE_STR = 0.1


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def gen_trajectory(rho, rng):
    """One independent trajectory: random initial condition + random noise seed.

    rng is a np.random.RandomState tied to the training seed, so all 4 variants
    within one seed share identical data, while different seeds get different
    data (initial conditions AND noise both vary).
    """
    x0 = tuple(rng.uniform(-0.5, 0.5, 3))
    s = lorenz_trajectory(rho, n_pts=N_PTS_PER_TRAJ, discard=DISCARD, x0=x0)
    ori = s.astype(np.float32)
    noi = add_noise(s, strength=NOISE_STR, seed=int(rng.randint(0, 2 ** 31 - 1))).astype(np.float32)
    return noi, ori


def make_windows(noi, ori, seg_start, seg_len):
    n = seg_len - LOOKBACK - HORIZON + 1
    X = np.empty((n, LOOKBACK), dtype=np.float32)
    yn = np.empty((n, HORIZON), dtype=np.float32)
    yo = np.empty((n, HORIZON), dtype=np.float32)
    for i in range(n):
        s = seg_start + i
        X[i] = noi[s:s + LOOKBACK]
        yn[i] = noi[s + LOOKBACK:s + LOOKBACK + HORIZON]
        yo[i] = ori[s + LOOKBACK:s + LOOKBACK + HORIZON]
    return X, yn, yo


def build_datasets(seed):
    """Train (rho in TRAIN_RHOS) + zero-shot test (rho in TEST_RHOS).

    Uses MANY independent short trajectories per rho (random initial conditions),
    so the model sees diverse realizations of the Lorenz attractor rather than a
    single long trajectory cut into heavily-overlapping windows.
    """
    rng = np.random.RandomState(seed)
    train_X, train_yn, train_yo = [], [], []
    val_X, val_yo = [], []
    test_X, test_yo = [], []

    for rho in TRAIN_RHOS:
        for _ in range(N_TRAJ_TRAIN):
            noi, ori = gen_trajectory(rho, rng)
            X, yn, yo = make_windows(noi, ori, 0, N_PTS_PER_TRAJ)
            train_X.append(X); train_yn.append(yn); train_yo.append(yo)
        for _ in range(N_TRAJ_VAL):
            noi, ori = gen_trajectory(rho, rng)
            X, _, yo = make_windows(noi, ori, 0, N_PTS_PER_TRAJ)
            val_X.append(X); val_yo.append(yo)

    for rho in TEST_RHOS:
        for _ in range(N_TRAJ_TEST):
            noi, ori = gen_trajectory(rho, rng)
            X, _, yo = make_windows(noi, ori, 0, N_PTS_PER_TRAJ)
            test_X.append(X); test_yo.append(yo)

    train_X = np.concatenate(train_X); train_yn = np.concatenate(train_yn); train_yo = np.concatenate(train_yo)
    val_X = np.concatenate(val_X); val_yo = np.concatenate(val_yo)
    test_X = np.concatenate(test_X); test_yo = np.concatenate(test_yo)
    return (train_X, train_yn, train_yo), (val_X, val_yo), (test_X, test_yo)


# ---------------- 4 variants (tau=3/m=12 backbone, ReLU trunk) ----------------
class ReLUTrunkDeepONet(nn.Module):
    def __init__(self, branch_sizes, trunk_sizes):
        super().__init__()
        self.branch = FNN(branch_sizes, nn.functional.relu)
        self.trunk = FNN(trunk_sizes, nn.functional.relu)
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x_func, x_loc):
        b_out = self.branch(x_func)
        t_out = nn.functional.relu(self.trunk(x_loc))
        return torch.einsum("bi,ni->bn", b_out, t_out) + self.b


class FDON(nn.Module):
    def __init__(self):
        super().__init__()
        self.takens = TakensEmbedding(TAU, M_EMB, LOOKBACK)
        self.fast = Fastformer(dim=M_EMB, decode_dim=M_EMB)
        self.proj = nn.Linear(N_TOKEN * M_EMB, LOOKBACK)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.don = ReLUTrunkDeepONet([LOOKBACK, BRANCH_H, BRANCH_H, BRANCH_H], [1, TRUNK_H, TRUNK_H, TRUNK_H])

    def forward(self, x, x_loc):
        emb = self.takens(x)
        mask = torch.ones(1, M_EMB, device=x.device).bool()
        att = self.fast(emb, mask)
        dx = self.proj(att.reshape(x.size(0), -1))
        z = dx + x
        return self.don(z, x_loc)


class NoEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.fast = Fastformer(dim=M_EMB, decode_dim=M_EMB)
        self.proj = nn.Linear(LOOKBACK, LOOKBACK)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.don = ReLUTrunkDeepONet([LOOKBACK, BRANCH_H, BRANCH_H, BRANCH_H], [1, TRUNK_H, TRUNK_H, TRUNK_H])

    def forward(self, x, x_loc):
        emb = x.reshape(x.size(0), -1, M_EMB)  # (B, 3, 12) continuous segments
        mask = torch.ones(1, M_EMB, device=x.device).bool()
        att = self.fast(emb, mask)
        dx = self.proj(att.reshape(x.size(0), -1))
        z = dx + x
        return self.don(z, x_loc)


class NoFastformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.don = ReLUTrunkDeepONet([LOOKBACK, BRANCH_H, BRANCH_H, BRANCH_H], [1, TRUNK_H, TRUNK_H, TRUNK_H])

    def forward(self, x, x_loc):
        return self.don(x, x_loc)


class NoDeepONet(nn.Module):
    def __init__(self):
        super().__init__()
        self.takens = TakensEmbedding(TAU, M_EMB, LOOKBACK)
        self.fast = Fastformer(dim=M_EMB, decode_dim=M_EMB)
        self.proj = nn.Linear(N_TOKEN * M_EMB, LOOKBACK)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.mlp = FNN([LOOKBACK, BRANCH_H, LOOKBACK], nn.functional.relu)

    def forward(self, x, x_loc):
        emb = self.takens(x)
        mask = torch.ones(1, M_EMB, device=x.device).bool()
        att = self.fast(emb, mask)
        dx = self.proj(att.reshape(x.size(0), -1))
        z = dx + x
        return self.mlp(z)


VARIANTS = {"FDON": FDON, "NoEmbed": NoEmbed, "NoFastformer": NoFastformer, "NoDeepONet": NoDeepONet}


def compute_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    mae = np.mean(np.abs(pred - true))
    mse = np.mean((pred - true) ** 2)
    rmse = np.sqrt(mse)
    std = np.std(true)
    nmse = mse / (std ** 2)
    nrmse = rmse / std
    return mae, mse, rmse, nmse, nrmse


@torch.no_grad()
def predict(model, X, x_loc, device, batch=2048):
    model.eval()
    outs = []
    for i in range(0, len(X), batch):
        xo = torch.from_numpy(X[i:i + batch]).to(device)
        outs.append(model(xo, x_loc).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_one(variant, seed, train_data, val_data, test_data, device,
              max_epochs=1000, patience=20, lr=1e-3, batch_size=128):
    train_X, train_yn, train_yo = train_data
    val_X, val_yo = val_data
    test_X, test_yo = test_data
    x_loc = torch.arange(LOOKBACK, dtype=torch.float32).unsqueeze(1).to(device)

    set_seed(seed)
    model = VARIANTS[variant]().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=10, min_lr=1e-6)
    loss_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_yn))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    best_test = None

    torch.cuda.synchronize()
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb, x_loc)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_pred = predict(model, val_X, x_loc, device)
        val_mse = float(np.mean((val_pred - val_yo) ** 2))
        sched.step(val_mse)

        test_pred = predict(model, test_X, x_loc, device)
        test_mse = float(np.mean((test_pred - test_yo) ** 2))

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_test = (test_pred, test_mse)

        if epoch % 50 == 0 or epoch == 1:
            print(f"[{variant} seed={seed}] epoch {epoch}: val={val_mse:.4f} "
                  f"zero-shot_test={test_mse:.4f} lr={sched.optimizer.param_groups[0]['lr']:.2e}")

        if epoch - best_epoch >= patience:
            print(f"[{variant} seed={seed}] early stop at {epoch} (best val={best_val:.4f})")
            break

    torch.cuda.synchronize()
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    mae, mse, rmse, nmse, nrmse = compute_metrics(best_test[0], test_yo)
    return dict(variant=variant, seed=seed, epochs=epoch, train_time=train_time,
                best_val=best_val, mae=mae, mse=mse, rmse=rmse, nmse=nmse, nrmse=nrmse,
                n_params=n_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=str, default="FDON,NoEmbed,NoFastformer,NoDeepONet")
    ap.add_argument("--seeds", type=str, default="2025,2026,2027")
    ap.add_argument("--max-epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()
    variants = [v for v in args.variants.split(",") if v.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    device = get_device()
    print(f"device={device} variants={variants} seeds={seeds} train_rhos={TRAIN_RHOS} test_rhos={TEST_RHOS}")

    rows = []
    for seed in seeds:
        train_data, val_data, test_data = build_datasets(seed)
        print(f"[seed {seed}] train windows={train_data[0].shape[0]} "
              f"val={val_data[0].shape[0]} zero-shot test={test_data[0].shape[0]}")
        for variant in variants:
            r = train_one(variant, seed, train_data, val_data, test_data, device,
                          max_epochs=args.max_epochs, patience=args.patience)
            rows.append(r)
            print(f"[DONE] {variant} seed={seed}: epochs={r['epochs']} time={r['train_time']:.1f}s "
                  f"params={r['n_params']} zero-shot MSE={r['mse']:.4f} NMSE={r['nmse']:.4f}")

    csv_path = os.path.join(OUT_DIR, "op_generalization.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed", "epochs", "train_time", "best_val", "n_params",
                    "mae", "mse", "rmse", "nmse", "nrmse"])
        for r in rows:
            w.writerow([r["variant"], r["seed"], r["epochs"], f"{r['train_time']:.2f}",
                        f"{r['best_val']:.6f}", r["n_params"], f"{r['mae']:.6f}",
                        f"{r['mse']:.6f}", f"{r['rmse']:.6f}", f"{r['nmse']:.6f}",
                        f"{r['nrmse']:.6f}"])
    print(f"Saved -> {csv_path}")


if __name__ == "__main__":
    main()
