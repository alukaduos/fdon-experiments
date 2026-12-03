# FastDON / FDON

> **Release status — pre-release, not published.** This directory is a complete
> local code-and-artifact bundle prepared alongside the paper. It has **not**
> been released publicly. Before any public release, the authors must resolve
> the ESN upstream-licence question (see `THIRD_PARTY_NOTICES.md` and
> `experiments/exp06_esn/NOTICE.md`), fill in the `<YEAR> <AUTHOR NAME>`
> placeholders in `LICENSE`, and complete the items marked
> `<TO BE VERIFIED BY THE AUTHOR>` throughout this README. The compliance
> review is kept as `_COMPLIANCE_REVIEW.md`.

Fastformer–DeepONet (FDON) is a lightweight framework for direct multi-step forecasting of noisy chaotic series from a scalar observable: a Fastformer–DeepONet model that decodes a whole future block in one pass as a time-shift operator.

This repository contains the code and frozen artifacts for the paper *Fastformer–DeepONet for Direct Multi-Step Forecasting of Noisy Chaotic Time Series via Time-Shift Operator Learning*.

## Contents at a glance

### What this repository contains

- The FDON method: the importable `fdon/` core library (Takens embedding, Fastformer front end, wrapped and unstacked DeepONet heads, training/evaluation, metrics, rollout).
- `experiments/exp01` … `experiments/exp10`: scripts for the ten experiments reported in the paper (Sections 4.1–4.7).
- `configs/`: CLI parameter snapshots for each experiment; `tests/`: shape, split, metric, checkpoint-I/O and frozen-table checks.
- `data/synthetic/` and `data/opgen/`: synthetic Mackey–Glass / Lorenz data and the fixed operator-generalization cache; `weights/`: released checkpoints trained on synthetic data; `results/`: frozen per-seed metrics and curves; `figures/`: output location for redrawn figures.
- A windowed echo-state-network (ESN) baseline implementation adapted from an external project. The ESN adaptation is adapted from Norden's repository; its redistribution status is pending the authors' decision (see `experiments/exp06_esn/NOTICE.md`). It is not presented as our own method; see [Third-party code](#third-party-code) and [License](#license).

### What this repository does not contain

- Third-party baseline implementations (LSTM, GRU, TCN, N-BEATS, TimesNet, TimeXer, iTransformer). Only links are provided; see [Third-party code](#third-party-code).
- The four real-world datasets (traffic, sunspot, laser, EEG). Only download sources, citations and preprocessing notes are provided; see [Datasets](#datasets).
- Non-paper experiments (the untabled 3LS-vs-ESN setting, the FDON+RNN hybrid, archived intermediate weights and diagnostic logs), and no checkpoints trained on real-world data.
- A claim that the released numbers can be regenerated for the third-party baselines or the real-world series without external resources; see [Reproducibility scope](#reproducibility-scope).

## Installation

The released environment uses **Python 3.9.23**, **PyTorch 2.7.1+cu126**, **CUDA 12.6** and **Windows 11** (paper Appendix B). Pip cannot pin the interpreter, so install Python 3.9.23 first.

```bash
# Install the CUDA wheel first (CPU-only machines may use a CPU wheel; see note below)
pip install torch==2.7.1+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
```

Pinned packages in `requirements.txt`:

```txt
torch==2.7.1+cu126
numpy==1.26.3
matplotlib==3.8.4
scipy==1.11.4
einops==0.8.0
pandas==2.3.1
scikit-learn==1.6.1
```

Notes:

- Keep `numpy==1.26.3`. `numpy` 2.x with `scipy` 1.11.4 is binary-incompatible (`from scipy import stats` fails), which breaks the ablation statistics.
- On CPU-only machines, drop the `+cu126` suffix. Scripts fall back to CPU; the CUDA Graph acceleration path used for experiments 1/2/5/7/9 needs a CUDA GPU and will be slower without one.
- `einops` is imported by Fastformer; `pandas` and `scikit-learn` are used by the real-data and statistics scripts.

## Quick start

From the repository root, draw the paper's noise-free Mackey–Glass prediction figure from the released checkpoint and frozen predictions (no training required):

```bash
python experiments/exp01_short_mg/fig_a.py --pred-dir results/exp01 --system mg \
  --name mg_noisefree_w256 --ckpt weights/exp01/mg_noisefree_w256_seed2025.pt \
  --out-prefix figures/exp01/mg_noisefree
```

To see the frozen numbers in one line, check the noise-free and 20%-noise NRMSE:

```bash
python -c "import csv;print([(r['n_params'],r['nrmse']) for r in csv.DictReader(open('results/exp01/mg_noisefree_w256.csv'))])"
python -c "import csv;print([(r['nrmse'],) for r in csv.DictReader(open('results/exp01/mg_noisy20.csv'))])"
```

Expected values: 360,149 parameters and NRMSE 0.017241 (paper: 0.0172) for noise-free MG; NRMSE 0.092627 (paper: 0.0926) for MG at 20% noise. Use `mg_noisefree_w256_seed2025.pt` for the paper model: another similarly named checkpoint in the original logs corresponds to a different, smaller configuration.

## Repository layout

```text
fdonexperiments/
├── README.md, LICENSE, THIRD_PARTY_NOTICES.md, third_party_links.md
├── requirements.txt, pyproject.toml, MANIFEST.sha256
├── fdon/                       # importable core library
│   ├── model.py, mg_model.py, mg_model_wrap.py, data.py, metrics.py, rollout.py
│   ├── plot_utils.py, train.py, fastformer.py
│   ├── takens.py, fdon_opt.py, op_generalization.py, lorenz_gen.py, fnn_v2.py
│   └── esn_window_model.py      # adapted third-party code, attributed in NOTICE
├── experiments/
│   ├── exp01_short_mg/          exp02_short_lorenz/    exp03_closed_loop/
│   ├── exp04_mg_3ls/            exp05_closed10/        exp06_esn/
│   ├── exp07_eight_models/      exp08_real_world/      exp09_ablation/
│   └── exp10_delay_sweep/
├── configs/                     # exp01.json … exp10.json
├── data/
│   ├── synthetic/               # mg_data.npz, lorenz_data.npz, mg_test_closed.npz
│   ├── opgen/                   # ds_seed2025_x16.npz … ds_seed2044_x16.npz
│   └── REAL_DATA_NOT_INCLUDED.md
├── results/                     # exp01/ … exp10/: frozen CSV / NPZ / JSON
├── weights/                     # exp01/ … exp06/: released synthetic-data checkpoints
├── figures/                     # output location for redrawn figures
└── tests/                       # shapes, splits, metrics, checkpoint I/O, frozen tables
```

## Reproducing the experiments

All commands run from the repository root and use relative paths. "Train" means retraining from the synthetic data (or from data you obtained yourself); "check" means reading frozen artifacts to verify a paper table or figure. Scripts marked *path/IO-only patch* require the mechanical, non-scientific path changes listed in [Path/IO-only changes](#pathio-only-changes-relative-to-the-original-scripts); no model, metric or seed changes are involved. Timing differences across machines are expected.

Shared shell variables for experiments 7 and 9:

```bash
SEEDS="2025,2026,2027,2028,2029,2030,2031,2032,2033,2034,2035,2036,2037,2038,2039,2040,2041,2042,2043,2044"
COMMON="--seeds $SEEDS --more-traj 16 --cuda-graph --batch 128 --fast-opt \
  --branch-hidden 128,128 --trunk-hidden 128,128 --target noisy --sched plateau \
  --lr 0.001 --patience 20 --max-epochs 1000"
```

`--more-traj 16` must stay fixed: it selects the `x16` data cache that the frozen results use. Other cache variants are not included and are not comparable.

### exp1 — Short MG (Section 4.1.1, Fig. 4/5)

Train (path/IO-only patch: add `--ckpt-dir` to `fdon/train.py`):

```bash
python -m fdon.train --name mg_noisefree_w256 --system mg --noise 0 \
  --seeds 2025 --epochs 800 --out-dir results/exp01 --ckpt-dir weights/exp01
python -m fdon.train --name mg_noisy20 --system mg --noise 0.2 \
  --seeds 2025 --epochs 400 --out-dir results/exp01 --ckpt-dir weights/exp01
```

Check (360,149 / 0.017241 and 0.092627) and redraw with the frozen weight:

```bash
python -c "import csv;print([(r['n_params'],r['nrmse']) for r in csv.DictReader(open('results/exp01/mg_noisefree_w256.csv'))])"
python -c "import csv;print([(r['nrmse'],) for r in csv.DictReader(open('results/exp01/mg_noisy20.csv'))])"
python experiments/exp01_short_mg/fig_a.py --pred-dir results/exp01 --system mg \
  --name mg_noisefree_w256 --ckpt weights/exp01/mg_noisefree_w256_seed2025.pt \
  --out-prefix figures/exp01/mg_noisefree
```

### exp2 — Short Lorenz (Section 4.1.2, Fig. 6)

```bash
python -m fdon.train --name lorenz_noisefree --system lorenz --noise 0 \
  --seeds 2025 --out-dir results/exp02 --ckpt-dir weights/exp02
python -m fdon.train --name lorenz_scan_0.1 --system lorenz --noise 0.1 \
  --seeds 2025 --out-dir results/exp02 --ckpt-dir weights/exp02
python -c "import csv;print([(r['n_params'],r['nrmse']) for r in csv.DictReader(open('results/exp02/lorenz_noisefree.csv'))])"
python -c "import csv;print([(r['nrmse'],) for r in csv.DictReader(open('results/exp02/lorenz_scan_0.1.csv'))])"
```

The corresponding values are 42,197 parameters / NRMSE 0.0321 (noise-free) and 0.2426 (10% noise).

### exp3 — Closed-loop FDON (Section 4.2, Fig. 7)

Train six noise levels for MG (example; change `--system` and file names for Lorenz):

```bash
for s in 0.01 0.03 0.05 0.1 0.15 0.2; do \
  python -m fdon.train --name mg_scan_$s --system mg --noise $s \
    --seeds 2025 --out-dir results/exp03 --ckpt-dir weights/exp03; done
```

Regenerate the growth plot (path/IO-only patch: `--noisefree-ckpt` / `--scan-dir` use relative paths); the frozen NPZ below is checked without recomputing its levels or endpoint:

```bash
python experiments/exp03_closed_loop/fig_a4_growth.py --system mg --seed 2025 \
  --scan-dir results/exp03 --out-prefix figures/exp03/mg_growth
python -c "import numpy as np;z=np.load('results/exp03/mg_a4_growth_curves.npz');print(z['levels'],z['n_rolls'],z['nr_sigma_0_20'][-1])"
```

Valid-prediction time is the first crossing of the threshold in Section 4.2; stronger noise shortens it monotonically.

### exp4 — Shallow Deepened FDON, 3 LS (Section 4.3.1, Fig. 8)

Train (path/IO-only patch: `DATA_PATH` / `OUT_DIR` relative, no intermediate `*_tmp.pt`):

```bash
python experiments/exp04_mg_3ls/train_mg3ls.py --name mg3ls_full --scale 3 \
  --seed 20261101 --out-dir results/exp04 --ckpt-dir weights/exp04
python experiments/exp04_mg_3ls/plot_3ls_lookback_predict.py
python -c "import json;d=json.load(open('results/exp04/eval_mg3ls_full_20261101.json'));print(d['tau_eff'],d['nrmse_full_window'],d['rollout']['div_LS'])"
```

The model has 1,027,158 parameters; the frozen metrics are τ_eff = 21.2079 and divergence at 20.58 LS. Panels drawn by `plot_rollout3_nrmse.py` / `split_b3_rollout3_nrmse.py` are **frozen-number redraws**: their per-window NRMSE values are hard-coded and are not recomputed from raw predictions, so they are not from-scratch recomputation evidence.

### exp5 — Deepened FDON 1 LS / ten closed-loop rolls (Section 4.3.2, Tab. 1 / Fig. 9)

Train two 1-LS variants (path/IO-only patch: parameterize result and weight directories), evaluate and redraw:

```bash
python experiments/exp05_closed10/train_deepened_wrap.py --name deepened_FDON_wrap --seed 20261101
python experiments/exp05_closed10/train_deepened_wrap.py --name deepened_FDON_nowrap --seed 20261101 --no-wrap
python experiments/exp05_closed10/eval_closed10.py
python experiments/exp05_closed10/plot_closed10_attractor.py
python experiments/exp05_closed10/plot_closed10_integrated.py
python -c "import json;d=json.load(open('results/exp05/closed10_3models_summary.json'))['models'];print({k:round(v['vpt_mean_ls'][2],2) for k,v in d.items()})"
```

Tab. 1 VPT at ε = 0.5 is 4.13 ± 0.32 / 3.83 ± 0.39 / 5.09 ± 0.55 LS (Task-1 / Deepened / nowrap; 360,149 / 886,486 / 619,086 parameters). The ten-roll nowrap NRMSE curve is available only as a frozen artifact (`closed10_nrmse_curves_nowrap.npz`); its generation script is not included. Over long closed-loop rollouts the loop diverges numerically at about 20 Lyapunov scales and becomes phase-decorrelated, so exponential sensitivity is not eliminated.

### exp6 — FDON-nowrap vs ESN (Section 4.4, Tab. 2 / Fig. 10)

Refit the ESN (path/IO-only patch: legacy diagnostic weights are opt-in, `--device cpu` supported), then check and redraw:

```bash
python experiments/exp06_esn/run_compare.py --device cuda:0
python experiments/exp06_esn/plot_compare.py
python -c "import json;d=json.load(open('results/exp06/fdnowrap_vs_esn_5roll_metrics.json'));print(d['protocol']['total_steps'],d['protocol']['total_LS'])"
```

Protocol: five rolls, 980 steps (4.9 LS), eight origins from the same real 196-step history. Within the first window, amplification is about 1.356× per LS for FDON-nowrap versus 3.565× for the ESN. The ESN adaptation is adapted from Norden's repository; its redistribution status is pending the authors' decision (see `experiments/exp06_esn/NOTICE.md` and [Third-party code](#third-party-code)).

### exp7 — Eight-model comparison (Section 4.5, Tab. 3 / Fig. 11)

Train the paper method (path/IO-only patch: relative `sys.path`, `OUT_DIR` and `CACHE_DIR`):

```bash
python -m fdon.fdon_opt --name w18_cg128_mt16 $COMMON --arch don --in-fnn 128 --out-fnn 128
```

The seven baseline rows are not reproducible from this repository alone; obtain their code from the links in [Third-party code](#third-party-code). Check Tab. 3 / Fig. 11:

```bash
python experiments/exp07_eight_models/plot_task4.py
python -c "import csv;print(list(csv.DictReader(open('results/exp07/summary.csv')))[0])"
```

FDON has 58,709 parameters. It is statistically on par with LSTM and GRU (paired t-test, n.s., p = 0.99 and p = 0.59) while using about 2.3× fewer parameters and roughly 7× less training time; it is significantly more accurate than the other five baselines and is not uniformly optimal. This is an empirical zero-shot transfer test on the finite held-out set ρ ∈ {25, 27, 31} after training on ρ ∈ {26, 28, 30}, not a proof of extrapolation to arbitrary parameters.

### exp8 — Real-world series (Section 4.6, Tab. D.7–D.10 / Fig. 12)

First obtain the four series as described in [Datasets](#datasets) and place them under `data/real/`. Then:

```bash
python experiments/exp08_real_world/run_fdon_2l.py --only E04,E05,E07
python experiments/exp08_real_world/aggregate_unified.py
python experiments/exp08_real_world/extract_selected.py
python experiments/exp08_real_world/plot_task5_pareto.py \
  --csv results/exp08/任务5_节选_三组合并表.csv
python -c "import csv;r=list(csv.DictReader(open('results/exp08/任务5_节选_三组合并表.csv',encoding='utf-8-sig')));print(len(r))"
```

The first three commands need the path/IO-only patch that makes the real-data script roots relative. FDON ranks in the top three on accuracy on all four real-world datasets and trains faster than LSTM, GRU, TimesNet and iTransformer; wall-clock numbers depend on hardware, and FDON's time saving comes from a lower per-epoch cost rather than from fewer epochs.

### exp9 — FDON ablation (Section 4.7.1, Tab. 4 / Fig. 13)

Six arms (reuse `$SEEDS` / `$COMMON` above):

```bash
python -m fdon.fdon_opt --name ab_no_wrap $COMMON --arch don
python -m fdon.fdon_opt --name ab_no_deeponet $COMMON --arch mlp --mlp-hidden 205,205
python -m fdon.fdon_opt --name ab_no_fastformer $COMMON --arch don --in-fnn 128 --out-fnn 128 --no-fastformer
python -m fdon.fdon_opt --name ab_no_embed $COMMON --arch don --in-fnn 128 --out-fnn 128 --no-embed
python -m fdon.fdon_opt --name ab_puremlp $COMMON --arch puremlp --mlp-hidden 208,208
python experiments/exp09_ablation/plot_ablation_en.py
```

Do not overwrite the frozen `ablation_summary.csv`. The packaged `analyze_ablation.py` computes paired two-sided t-tests with `scipy.stats.ttest_rel` and writes to a separate `--out` file; its results match Tab. 4, whose exact p values are 7.76e-12 (−in/out FNN wrap), 0.00766 (−DeepONet head), 0.0199 (−Fastformer front end), 0.321 (−delay embedding) and 4.79e-7 (parameter-matched pure MLP). The wrap arm also drops to 39,949 parameters, so its degradation is confounded with capacity; the −Fastformer arm does not survive Bonferroni correction; the delay-embedding arm is not significant here.

### exp10 — Delay-embedding sweep (Section 4.7.2, Tab. 5 / Fig. 14)

Seven window lengths L ∈ {24, 36, 60, 72, 96, 120, 144} × staircase delays × ten seeds; defaults are the paper setting:

```bash
python experiments/exp10_delay_sweep/lorenz_fixed_tau_sweep_7L.py
python experiments/exp10_delay_sweep/plot_fixed_tau_sweep_7L.py \
  --csv results/exp10/lorenz_fixed_tau_sweep_7L.csv --out-dir figures/exp10
python experiments/exp10_delay_sweep/audit_fixed_tau_sweep_7L.py \
  --csv results/exp10/lorenz_fixed_tau_sweep_7L.csv --stdout-only
```

Delay embedding gives a modest gain (about 2%) only for scalar/low-dimensional observations with windows of order 1–2 Lyapunov scales and a delay near the AMI first minimum; it is harmful at long windows. The per-window selected delay is chosen post hoc and is therefore optimistically biased.

## Path/IO-only changes relative to the original scripts

These are mechanical path/IO adaptations made for packaging. None changes model structure, data content, metric definitions or seeds.

1. `fdon_base` → `fdon` mechanical rename; imports updated to `from fdon.X`.
2. `data.py` uses an in-package `../data/synthetic/` path with an `FDON_DATA_ROOT` override.
3. `train.py` gains `--ckpt-dir`; checkpoint and prediction files are written separately.
4. `sys.path.insert(...old2/old)` in `mg_model_wrap.py`, `eval_closed10.py` and `plot_3ls_lookback_predict.py` points to the in-package `fdon/`.
5. Old absolute `old2/data/*.npz` and `old2/old/results/*.pt` paths become in-package relative paths.
6. `fdon_opt.py` / `op_generalization.py` use relative `sys.path`, `OUT_DIR` and `CACHE_DIR`; only `TakensEmbedding` and `FNN` were extracted from the original runner into `fdon/takens.py`.
7. `fig_a4_growth.py` gains `--noisefree-ckpt`, defaulting to `weights/exp01/`.
8. The ESN runner makes the legacy diagnostic optional (`--with-legacy-esn`) and supports `--device cpu`.
9. `analyze_ablation.py` uses `scipy.stats.ttest_rel` and a configurable output path; the frozen CSV is not modified.
10. Real-data script roots, climate/TSL roots and CSV paths become relative paths or environment variables; default writes to external drives are removed.
11. The exp10 plot/audit scripts default `--csv` to `results/exp10/`.
12. `train_mg3ls.py` writes intermediate `*_tmp.pt` files to a temporary directory and removes them on success.

## Reproducibility scope

```text
Reproducibility scope
---------------------
What you can reproduce from this repository:
  * The FDON method (core model, training/evaluation code, configs, seeds).
  * Synthetic Mackey-Glass / Lorenz data generation (RK4, burn-in, lambda
    self-check) and the noise protocols described in the paper.
  * Frozen result artifacts (per-seed metrics) and released model weights for
    the synthetic-data experiments.
  * The ablations. The ESN adaptation is adapted from Norden's repository;
    its redistribution status is pending the authors' decision (see
    experiments/exp06_esn/NOTICE.md and Third-party code below).

What requires external resources and can only be checked against frozen
results:
  * Third-party baselines (TimesNet, TimeXer, iTransformer from
    Time-Series-Library; LSTM, GRU, TCN, N-BEATS): their code is NOT included.
    To re-run those rows, obtain the implementations from the official sources
    listed above at <TO BE VERIFIED BY THE AUTHOR: exact commit/version>. The numbers in our
    tables are frozen artifacts; we provide per-seed values so they can be
    checked, but a from-scratch baseline re-run needs the external repository.
  * The four real-world datasets: not redistributed; obtain them under their
    own terms, then apply our documented splits/preprocessing.

Timing and statistics: wall-clock comparisons (e.g., ~7x faster training than
LSTM) depend on hardware; Intel i9-13900HX CPU, NVIDIA RTX 4080 laptop GPU,
32 GB RAM, Windows 11, Python 3.9.23, PyTorch 2.7.1+cu126, CUDA 12.6 (paper
Appendix B).
Significance tests use paired two-sided t-tests over 20 seeds (TimesNet: 5
seeds); see the frozen per-seed arrays in results/exp07/ and results/exp09/.
```

## Datasets

### Synthetic data (included)

`data/synthetic/mg_data.npz` (48 trajectories × 20,000 steps; 40/4/4 split), `data/synthetic/lorenz_data.npz` (40 × 10,000; 32/4/4) and `data/synthetic/mg_test_closed.npz` (16 fresh zero-shot test trajectories) are included. `data/opgen/` holds 20 fixed `ds_seed*_x16.npz` caches for experiments 7 and 9. All released checkpoints in `weights/` were trained on these synthetic series; no real-data checkpoints are distributed.

### Real-world datasets (not distributed here)

```text
Real-world datasets (not distributed here)
------------------------------------------
We do NOT redistribute the following third-party datasets. Download them from
their official sources and cite them as required by their licenses.

1) Traffic - road occupancy, sensor 0 (hourly). Source / license:
   <TO BE VERIFIED BY THE AUTHOR: exact repository, version, URL and license>.
   Internal source notes point to PEMS / Time-Series-Library data descriptions
   and the local name traffic/traffic/traffic.csv; the download page is not
   pinned to a file in the current Time-Series-Library tree.
   Standard chronological 70/10/20 split; scaler fitted on the training segment only.

2) Sunspot - monthly total sunspot number, 2505 months (SILSO V2.0).
   Download: https://www.sidc.be/SILSO/datafiles  (monthly mean total sunspot
   number, V2.0; note: the exact 2505-month series used here is a specific
   subset/preprocessing -- see the reproduction script).
   License: CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
   Required credit: "Source: WDC-SILSO, Royal Observatory of Belgium, Brussels,
   DOI: 10.24414/qnza-ac80".
   Paper-specific note (from our data audit): the series used in this paper
   (2505 months) is NOT the standard SN_m_tot_V2.0.csv (3319 months).
   <Author to confirm the exact source file and the preprocessing that yields
   2505 months; pin it in the reproduction script.>

3) Laser - Santa Fe laser (far-infrared laser in a chaotic state), 10093 points.
   Source / license: <TO BE VERIFIED BY THE AUTHOR>. The commonly cited
   reference is the Santa Fe Time Series Competition (A. S. Weigend, ed.,
   "Time Series Prediction: Forecasting the Future and Understanding the Past",
   1993); the 10093-point series used here must be tied to its exact download
   source and license before release. <Do not assume a Kaggle copy's license.>
   An older, possibly unavailable page is
   http://www-psych.stanford.edu/~andreas/Time-Series/SantaFe.html ; its
   current availability and the exact file are <TO BE VERIFIED BY THE AUTHOR>.

4) EEG - resting-state EEG, channel Cz, 160 Hz, 9760 samples, 1-45 Hz bandpass.
   Source / license / access conditions: <TO BE VERIFIED BY THE AUTHOR>.
   A candidate source noted in our internal records is PhysioNet EEGMMIDB
   v1.0.0, https://physionet.org/content/eegmmidb/1.0.0/ (S001R01.edf, Cz,
   160 Hz, 1-45 Hz); whether it is the exact series used in the paper, and
   whether registration or a data-use agreement applies, must be confirmed.
   <If the source requires registration or a data-use agreement, state that
   here and do not redistribute.> The exact dataset and preprocessing are not
   specified in the paper and must be documented in the reproduction script.

For all four series, the block-interleaved split (sunspot/laser/EEG) and the
window construction are described in the paper (Sec. 4.6) and implemented in our
scripts; obtaining the original series is the user's responsibility under the
source's own terms.
```

## Third-party code

### ESN implementation (adapted; redistribution pending)

```text
The ESN baseline code, if distributed with this repository, is an adapted,
windowed version of the implementation by William Norden, "Echo_State_Chaotic_Time-Series"
(https://github.com/WillForEternity/Echo_State_Chaotic_Time-Series, 2025),
which follows the standard echo-state formulation of Jaeger (2001) and
Lukosevicius & Jaeger (2009). We modified it for our sliding-window evaluation
protocol; any errors introduced by the adaptation are our own. Please refer to
THIRD_PARTY_NOTICES.md for the upstream license and copyright information.

Reference: W. Norden, Echo_State_Chaotic_Time-Series, computer software
(2025). The accompanying PDF is an unpublished project report, Santa Clara
University, Department of Electrical and Computer Engineering.
```

Status: the ESN adaptation is adapted from Norden's repository; its redistribution status is pending the authors' decision (see `experiments/exp06_esn/NOTICE.md`). No upstream authorization is asserted here. The upstream repository has no LICENSE file; its license and copyright notice are **<TO BE VERIFIED BY THE AUTHOR>** and must be resolved before these files are redistributed. Do not read the main MIT license as covering these files; see the ESN entry under [License](#license).

### Baselines (code not redistributed here)

```text
Baselines (code not redistributed here)
---------------------------------------
We do not include third-party baseline code. To reproduce or verify the
baseline rows in our tables, obtain the implementations from their official
repositories and cite the corresponding papers:

* Time-Series-Library (TimesNet, TimeXer, iTransformer):
  https://github.com/thuml/Time-Series-Library  (MIT license)
  - TimesNet: https://github.com/thuml/Time-Series-Library/blob/main/models/TimesNet.py
    H. Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General Time
    Series Analysis", ICLR 2023. arXiv:2210.02186.
  - TimeXer: https://github.com/thuml/Time-Series-Library/blob/main/models/TimeXer.py
    Y. Wang et al., "TimeXer: Empowering Transformers for Time Series
    Forecasting with Exogenous Variables", NeurIPS 2024, 37:469-498.
    arXiv:2402.19072.
  - iTransformer: https://github.com/thuml/Time-Series-Library/blob/main/models/iTransformer.py
    Y. Liu et al., "iTransformer: Inverted Transformers Are Effective for
    Time Series Forecasting", ICLR 2024. arXiv:2310.06625.
* LSTM: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
* GRU: https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
* TCN: https://github.com/locuslab/TCN
* N-BEATS: https://github.com/ServiceNow/N-BEATS  (upstream license: CC BY-NC 4.0;
  not MIT; code not redistributed here)
  For LSTM, GRU, TCN and N-BEATS, <TO BE VERIFIED BY THE AUTHOR: exact library,
  version and local adaptation used in the paper>. The current
  Time-Series-Library main tree does not list TCN or N-BEATS under models/.
We acknowledge the authors of these projects; we claim no ownership of their
code. Our comparison uses their implementations under their respective licenses.
```

The paper's citation of "Time-Series-Library [43]" does not match reference [43] in the bibliography (a survey); the repository is the source for the library, and the survey should be cited separately in a future paper revision.

## Results correspondence

| Paper item | Frozen artifacts under `results/` | Generating / checking script |
|---|---|---|
| §4.1.1, Fig. 4/5, NRMSE 0.0172 / 0.0926 | `exp01/mg_noisefree_w256.csv`, `exp01/mg_noisy20.csv`, `exp01/pred_*.npz` | `fdon/train.py`, `experiments/exp01_short_mg/fig_a.py`, `fig_c_samples.py` (Appendix E) |
| §4.1.2, Fig. 6, NRMSE 0.0321 / 0.2426 | `exp02/lorenz_noisefree.csv`, `exp02/lorenz_scan_0.1.csv`, `exp02/pred_*.npz` | `fdon/train.py`, `exp01_short_mg/fig_a.py`, `fig_c_samples.py` |
| §4.2, Fig. 7 | `exp03/{mg,lorenz}_a4_growth_curves.npz` | `exp03_closed_loop/fig_a4_growth.py`, `fig_a4_vpt.py`, `probe_vpt.py` |
| §4.3.1, Fig. 8, τ_eff = 21.2079, divergence at 20.58 LS | `exp04/eval_mg3ls_full_20261101.json`, frozen rollout NPZ in `exp04/` | `exp04_mg_3ls/train_mg3ls.py`, `plot_3ls_lookback_predict.py`, `diag_window_error_profile.py`, `split_b1/b2/b3_*.py`; panels (e/f) are frozen-number redraws |
| §4.3.2, Tab. 1 / Fig. 9, VPT 4.13 / 3.83 / 5.09 LS | `exp05/closed10_3models_summary.json`, `closed10_nrmse_curves{,_nowrap}.npz`, `closed10_attractor_rollouts{,_nowrap}.npz`, `closed10_attractor_metrics{,_nowrap}.json` | `exp05_closed10/eval_closed10.py`, `plot_closed10_attractor.py`, `plot_closed10_integrated.py`, `split_closed10.py` (nowrap 10-roll curve: frozen only) |
| §4.4, Tab. 2 / Fig. 10, 1.356× vs 3.565× per LS | `exp06/fdnowrap_vs_esn_5roll_curves.npz`, `fdnowrap_vs_esn_5roll_metrics.json`, `protocol.json` | `exp06_esn/run_compare.py`, `plot_compare.py` |
| §4.5, Tab. 3 / Fig. 11, 58,709 params | `exp07/summary.csv`, `detail*.csv`, `significance.txt` | `fdon/fdon_opt.py`, `exp07_eight_models/plot_task4.py` |
| §4.6, Tab. D.7–D.10 / Fig. 12 | `exp08/任务5_节选_三组合并表.csv`, `report_tables.md`, `results_v2/detail.csv`, `results_{sunspot_zs,laser_zs,eeg_zs}/detail.csv`, `results_fdon_2l/{E04,E05,E07}.csv` | `exp08_real_world/run_*.py`, `aggregate_unified.py`, `extract_selected.py`, `plot_task5_pareto.py` |
| §4.7.1, Tab. 4 / Fig. 13, exact p values 7.76e-12 / 0.00766 / 0.0199 / 0.321 / 4.79e-7 | `exp09/w18_cg128_mt16.csv`, `ab_*.csv`, `ablation_summary.csv` | `fdon/fdon_opt.py`, `exp09_ablation/analyze_ablation.py` (scipy `ttest_rel`), `plot_ablation_en.py` |
| §4.7.2, Tab. 5 / Fig. 14 | `exp10/lorenz_fixed_tau_sweep_7L{,_summary,_audit}.csv` | `exp10_delay_sweep/lorenz_fixed_tau_sweep_7L.py`, `plot_fixed_tau_sweep_7L.py`, `audit_fixed_tau_sweep_7L.py` |

A `MANIFEST.sha256` generated at packaging time locks the frozen data, weights, configs and result files. Absolute wall-clock values and parameter counts in the paper are tied to the hardware stack listed in [Reproducibility scope](#reproducibility-scope).

## License

```text
Copyright (c) <YEAR> <AUTHOR NAME>

Released under the MIT License; see the LICENSE file for the full text.
```

- **Code.** The FDON method code in this repository is MIT-licensed. The MIT text contains no explicit patent grant; authors and users should be aware of this.
- **Data and weights.** The synthetic `.npz` data and model weights were generated by the authors and are released with this repository under the same MIT terms; they may be used, modified and redistributed under those terms. If the authors instead choose CC BY 4.0 for these non-code assets, the README and `LICENSE` must be updated together to state the difference. Released weights are trained only on synthetic MG / Lorenz data; adding any checkpoint trained on real-world data (in particular SILSO sunspot data, CC BY-NC) requires a new license review before distribution.
- **Adapted ESN code (status pending).** `fdon/esn_window_model.py` and `experiments/exp06_esn/esn_model.py` are adapted from William Norden's `Echo_State_Chaotic_Time-Series`. The ESN adaptation is adapted from Norden's repository; its redistribution status is pending the authors' decision (see `experiments/exp06_esn/NOTICE.md`). No authorization is asserted here. The upstream repository page shows no LICENSE file; the exact upstream license and copyright notice are **<TO BE VERIFIED BY THE AUTHOR>**. Until the decision and notice are in place, these files are not covered by this repository's MIT license and must not be treated as cleared for redistribution. See [Third-party code](#third-party-code).
- **Third-party baselines and datasets** are not redistributed and remain under their own licenses.

The copyright holder and year above are placeholders to be completed by the authors; they are not inferred here.

## Citation

```bibtex
@article{fdon,
  author  = {<AUTHOR NAME et al.>},
  year    = {<YEAR>},
  title   = {Fastformer--DeepONet for Direct Multi-Step Forecasting of Noisy
             Chaotic Time Series via Time-Shift Operator Learning},
  journal = {<TO BE COMPLETED BY THE AUTHOR>},
  volume  = {<TO BE COMPLETED BY THE AUTHOR>},
  pages   = {<TO BE COMPLETED BY THE AUTHOR>},
  doi     = {<TO BE COMPLETED BY THE AUTHOR>}
}
```

The author list, year, venue, volume, pages and DOI must be completed by the authors from the final published version before release; no journal or DOI is asserted here.
