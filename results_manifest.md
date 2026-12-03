# Results manifest — paper figure/table → frozen artifact → script

Every figure/table in the paper can be traced to a frozen result file and a
checking script. Paths are relative to the repository root. `MANIFEST.sha256`
locks all frozen files listed here.

| Paper item | Frozen artifacts (`results/`) | Checking / generating script |
|---|---|---|
| §4.1.1, Fig. 4/5, NRMSE 0.0172 / 0.0926 | `exp01/mg_noisefree_w256.csv`, `exp01/mg_noisy20.csv`, `exp01/pred_*.npz` (`weights/exp01/mg_noisefree_w256_seed2025.pt`) | `fdon/train.py`; `experiments/exp01_short_mg/fig_a.py`, `fig_c_samples.py` |
| §4.1.2, Fig. 6, NRMSE 0.0321 / 0.2426 | `exp02/lorenz_noisefree.csv`, `exp02/lorenz_scan_0.1.csv`, `exp02/pred_*.npz` | `fdon/train.py`; `experiments/exp01_short_mg/fig_a.py` |
| §4.2, Fig. 7, closed-loop growth & VPT | `exp03/{mg,lorenz}_a4_growth_curves.npz` | `experiments/exp03_closed_loop/fig_a4_growth.py`, `fig_a4_vpt.py`, `probe_vpt.py` |
| §4.3.1, Fig. 8, τ_eff=21.2079, divergence ≈20.58 LS | `exp04/eval_mg3ls_full_20261101.json` (`weights/exp04/mg3ls_full_seed20261101.pt`) | `experiments/exp04_mg_3ls/train_mg3ls.py`, `plot_3ls_lookback_predict.py`, `diag_window_error_profile.py`, `split_b1/b2/b3_*.py`. Panels (e/f) are frozen-number redraws: the NRMSE arrays are hard-coded in `split_b3_*.py`/`plot_rollout3_nrmse.py` and cannot be recomputed from raw data |
| §4.3.2, Tab. 1 / Fig. 9, VPT 4.13/3.83/5.09 LS | `exp05/closed10_3models_summary.json`, `closed10_nrmse_curves{,_nowrap}.npz`, `closed10_attractor_rollouts{,_nowrap}.npz`, `closed10_attractor_metrics{,_nowrap}.json` | `experiments/exp05_closed10/eval_closed10.py`, `plot_closed10_attractor.py`, `plot_closed10_integrated.py`, `split_closed10.py`. nowrap 10-roll curve: frozen only (no script that regenerates this exact curve) |
| §4.4, Tab. 2 / Fig. 10, 1.356× vs 3.565× per LS | `exp06/fdnowrap_vs_esn_5roll_curves.npz`, `fdnowrap_vs_esn_5roll_metrics.json`, `protocol.json` (`weights/exp06/esn_window_weights.npz`) | `experiments/exp06_esn/run_compare.py`, `plot_compare.py` |
| §4.5, Tab. 3 / Fig. 11, 58,709 params | `exp07/summary.csv`, `detail*.csv`, `fdon_opt_w18.csv`, `significance.txt` | `fdon/fdon_opt.py`; `experiments/exp07_eight_models/plot_task4.py`. Baselines: frozen per-seed only (external code required) |
| §4.6, Tab. D.7–D.10 / Fig. 12 | `exp08/任务5_节选_三组合并表.csv`, `report_tables.md`, `traffic_detail.csv`, `sunspot_detail.csv`, `laser_detail.csv`, `eeg_detail.csv`, `E04/E05/E07.csv` | `experiments/exp08_real_world/run_*.py`, `aggregate_unified.py`, `extract_selected.py`, `plot_task5_pareto.py`. Raw real data not included |
| §4.7.1, Tab. 4 / Fig. 13, p = 7.76e−12 / 0.00766 / 0.0199 / 0.321 / 4.79e−7 | `exp09/w18_cg128_mt16.csv`, `ab_*.csv`, `ablation_summary.csv`, `ablation_bar_en.{pdf,png}` | `fdon/fdon_opt.py`; `experiments/exp09_ablation/analyze_ablation.py` (scipy `ttest_rel` — the frozen `ablation_summary.csv` uses a beta approximation for p values and does not match the paper; recompute from per-seed CSVs), `plot_ablation_en.py` |
| §4.7.2, Tab. 5 / Fig. 14 | `exp10/lorenz_fixed_tau_sweep_7L{,_summary,_audit}.csv` | `experiments/exp10_delay_sweep/lorenz_fixed_tau_sweep_7L.py`, `plot_fixed_tau_sweep_7L.py`, `audit_fixed_tau_sweep_7L.py` |

## Reading notes

- Numbers in the paper are tied to the hardware/software stack in the README
  ("Reproducibility scope"); wall-clock times are hardware-dependent.
- Where a panel is labelled "frozen-number redraw", the plotted values are
  frozen in a script or artifact and cannot be recomputed from raw trajectories.
- Statistical claims (p values) should be recomputed from the per-seed CSVs,
  not read from aggregate summaries that used approximations.
