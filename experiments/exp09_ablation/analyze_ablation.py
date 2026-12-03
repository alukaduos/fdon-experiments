"""Aggregate FDON-opt ablation results (full + 4 leave-one-out variants) and
produce a summary CSV + a figure (MSE bars + per-component contribution).

Variants (identical w18 protocol: --more-traj 16 + CUDA Graph + batch 128, 20 seeds):
  full          wrapped-DON  (Takens + Fastformer + residual + [in_fnn+DeepONet+out_fnn])
  ab_no_wrap    -wrap        (plain DeepONet, no in_fnn/out_fnn)
  ab_no_deeponet -DeepONet   (MLP head 205,205 replaces operator head)
  ab_no_fastformer -Fastformer (raw window straight into wrapped head)
  ab_no_embed   -delay-emb   (continuous segmentation instead of Takens)
"""
import os
import csv
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = r"F:\PythonProject_DON\fdon_opt\results"


def paired_ttest(a, b):
    """Two-sided paired t-test via scipy.stats.ttest_rel.

    Returns (t, p). The previous incomplete-beta approximation produced p
    values that did not match Tab.4; scipy reproduces the paper values from
    the frozen per-seed CSVs.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size < 2:
        return (np.nan, np.nan)
    result = stats.ttest_rel(a, b)
    return (float(result.statistic), float(result.pvalue))

VARIANTS = [
    ("full", "w18_cg128_mt16", "wrapped-DON\n(完整)", 58709),
    ("no_wrap", "ab_no_wrap", "−wrap\n(去掉 in/out FNN)", 39949),
    ("no_deeponet", "ab_no_deeponet", "−DeepONet\n(MLP 头 205×205)", 59163),
    ("no_fastformer", "ab_no_fastformer", "−Fastformer\n(纯 DeepONet)", 56777),
    ("no_embed", "ab_no_embed", "−延迟嵌入\n(连续分段)", 58709),
    ("puremlp", "ab_puremlp", "取消 wrapped-DON 整体\n(纯 MLP 208×208)", 58692),
]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_mse(csv_name):
    path = os.path.join(OUT_DIR, csv_name + ".csv")
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((int(r["seed"]), float(r["mse"]),
                         float(r["train_time"]), int(r["epochs"])))
    rows.sort(key=lambda t: t[0])
    return rows  # list of (seed, mse, time, epochs)


def main():
    data = {}
    for key, csv_name, label, params in VARIANTS:
        rows = load_mse(csv_name)
        data[key] = dict(label=label, params=params, rows=rows)

    # summary
    full_mses = np.array([r[1] for r in data["full"]["rows"]])
    summary = []
    for key, csv_name, label, params in VARIANTS:
        mses = np.array([r[1] for r in data[key]["rows"]])
        times = np.array([r[2] for r in data[key]["rows"]])
        summary.append(dict(key=key, label=label, params=params,
                            mse_mean=mses.mean(), mse_std=mses.std(ddof=1),
                            mse_min=mses.min(), mse_max=mses.max(),
                            time_mean=times.mean()))

    # paired t-test: full vs each ablation
    print("=" * 100)
    print(f"{'变体':<26} {'参数':>8} {'MSE均值':>8} {'MSE±std':>20} {'ΔMSE':>7} {'配对t p值':>10}")
    print("-" * 100)
    for s in summary:
        if s["key"] == "full":
            print(f"{s['label'].replace(chr(10),' '):<24} {s['params']:>8,} "
                  f"{s['mse_mean']:>8.3f} {s['mse_mean']:>8.3f}±{s['mse_std']:.3f} "
                  f"{'—':>7} {'—':>10}")
            continue
        mses = np.array([r[1] for r in data[s["key"]]["rows"]])
        t, p = paired_ttest(mses, full_mses)
        d = mses.mean() - full_mses.mean()
        print(f"{s['label'].replace(chr(10),' '):<24} {s['params']:>8,} "
              f"{s['mse_mean']:>8.3f} {s['mse_mean']:>8.3f}±{s['mse_std']:.3f} "
              f"{d:>+7.3f} {p:>10.4f}")
    print("=" * 100)

    # write summary CSV
    csv_out = os.path.join(OUT_DIR, "ablation_summary.csv")
    with open(csv_out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "label", "n_params", "mse_mean", "mse_std",
                    "mse_min", "mse_max", "time_mean_s", "delta_mse", "p_vs_full"])
        for s in summary:
            d = s["mse_mean"] - full_mses.mean()
            p = ""
            if s["key"] != "full":
                mses = np.array([r[1] for r in data[s["key"]]["rows"]])
                _, p = paired_ttest(mses, full_mses)
                p = f"{p:.4g}"
            w.writerow([s["key"], s["label"].replace("\n", " "), s["params"],
                        f"{s['mse_mean']:.4f}", f"{s['mse_std']:.4f}",
                        f"{s['mse_min']:.4f}", f"{s['mse_max']:.4f}",
                        f"{s['time_mean']:.1f}", f"{d:.4f}", p])
    print(f"\nSaved -> {csv_out}")

    # ---- figure ----
    keys = [v[0] for v in VARIANTS]
    labels = [data[k]["label"] for k in keys]
    means = [np.array([r[1] for r in data[k]["rows"]]).mean() for k in keys]
    stds = [np.array([r[1] for r in data[k]["rows"]]).std(ddof=1) for k in keys]
    params = [data[k]["params"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})

    # panel A: MSE bars
    ax = axes[0]
    colors = ["#c0392b"] + ["#7f8c8d"] * 4
    ypos = np.arange(len(keys))[::-1]
    ax.barh(ypos, means, xerr=stds, color=colors, capsize=4, alpha=0.9, height=0.6)
    for y, m, s, p in zip(ypos, means, stds, params):
        ax.text(m + s + 0.06, y, f"{m:.2f}±{s:.2f}  ({p:,}参数)",
                va="center", fontsize=9, color="#333")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("测试 MSE（20 种子均值，误差棒 = 标准差）", fontsize=10)
    ax.set_title("FDON-opt 消融：各组件对精度的影响", fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(means) + max(stds) + 3.5)
    ax.invert_yaxis()
    ax.grid(axis="x", ls="--", alpha=0.3)

    # panel B: contribution (delta MSE vs full)
    ax = axes[1]
    full_mean = np.array([r[1] for r in data["full"]["rows"]]).mean()
    ab_keys = [k for k in keys if k != "full"]
    deltas = []
    for k in ab_keys:
        m = np.array([r[1] for r in data[k]["rows"]]).mean()
        deltas.append(m - full_mean)
    short = [data[k]["label"].replace("−", "").split("\n")[0] for k in ab_keys]
    ypos = np.arange(len(ab_keys))[::-1]
    ax.barh(ypos, deltas, color="#c0392b", alpha=0.85, height=0.6)
    for y, d in zip(ypos, deltas):
        ax.text(d + 0.02, y, f"+{d:.2f}", va="center", fontsize=9, color="#333")
    ax.set_yticks(ypos)
    ax.set_yticklabels(short, fontsize=10)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("ΔMSE（去掉该组件后 MSE 上升）", fontsize=10)
    ax.set_title("各组件贡献大小（越大越关键）", fontsize=12, fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.3)
    ax.invert_yaxis()

    fig.tight_layout()
    png = os.path.join(OUT_DIR, "ablation_bar.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    print(f"Saved -> {png}")


if __name__ == "__main__":
    main()
