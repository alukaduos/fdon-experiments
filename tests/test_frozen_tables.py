"""Frozen tables and config snapshots agree with the paper's reported values."""
import json

import numpy as np
from scipy import stats

from conftest import ROOT, read_csv, read_json, read_json as _read_json  # noqa: F401


def _row(rows, key, value):
    matches = [r for r in rows if r[key] == value]
    assert len(matches) == 1, (key, value, len(matches))
    return matches[0]


def _per_seed_mse(name):
    rows = read_csv(f"results/exp09/{name}")
    rows = sorted(rows, key=lambda r: int(r["seed"]))
    assert len(rows) == 20
    return np.array([float(r["mse"]) for r in rows], dtype=np.float64)


def test_exp01_and_exp02_frozen_nrmse():
    mg = read_csv("results/exp01/mg_noisefree_w256.csv")[0]
    assert int(mg["n_params"]) == 360149
    assert abs(float(mg["nrmse"]) - 0.017241) < 1e-6
    mg20 = read_csv("results/exp01/mg_noisy20.csv")[0]
    assert abs(float(mg20["nrmse"]) - 0.092627) < 1e-6

    lor = read_csv("results/exp02/lorenz_noisefree.csv")[0]
    assert int(lor["n_params"]) == 42197
    assert abs(float(lor["nrmse"]) - 0.032132) < 1e-6
    lor10 = read_csv("results/exp02/lorenz_scan_0.1.csv")[0]
    assert abs(float(lor10["nrmse"]) - 0.242627) < 1e-6


def test_exp04_and_exp05_frozen_json_values():
    exp4 = read_json("results/exp04/eval_mg3ls_full_20261101.json")
    assert abs(float(exp4["tau_eff"]) - 21.2079) < 1e-4
    assert abs(float(exp4["rollout"]["div_LS"]) - 20.58) < 1e-2

    exp5 = read_json("results/exp05/closed10_3models_summary.json")
    models = exp5["models"]
    vpt = {k: round(v["vpt_mean_ls"][2], 2) for k, v in models.items()}
    assert vpt["Task-1 FDON"] == 4.13
    assert vpt["Deepened FDON"] == 3.83
    assert vpt["Deepened FDON-nowrap"] == 5.09


def test_exp06_protocol_is_5roll_980step_only():
    protocol = read_json("results/exp06/protocol.json")
    assert int(protocol["n_rolls"]) == 5
    assert int(protocol["total_steps"]) == 980
    assert abs(float(protocol["total_LS"]) - 4.9) < 1e-9
    assert protocol["fdon"]["checkpoint"] == "mg1ls_full_seed20261101.pt"


def test_exp07_summary_table():
    rows = read_csv("results/exp07/summary.csv")
    assert len(rows) == 8
    fdon = _row(rows, "model", "FDON-opt")
    assert int(fdon["n_params"]) == 58709
    assert abs(float(fdon["mse_mean"]) - 8.5306) < 1e-4
    assert abs(float(fdon["nrmse_mean"]) - 0.3711) < 1e-4
    timesnet = _row(rows, "model", "TimesNet")
    assert int(timesnet["n_seeds"]) == 5


def test_exp08_chinese_selected_csv_exists_and_has_four_groups():
    rel = "results/exp08/任务5_节选_三组合并表.csv"
    assert (ROOT / rel).exists()
    rows = read_csv(rel)
    assert len(rows) == 32
    groups = {r["exp_key"] for r in rows}
    assert groups == {"A1/traffic", "B5/sunspot_zs", "B6/laser_zs", "B8/eeg_zs"}


def test_exp09_p_values_recomputed_with_scipy_ttest_rel():
    full = _per_seed_mse("w18_cg128_mt16.csv")
    expected = {
        "ab_no_wrap.csv": 7.76e-12,
        "ab_no_deeponet.csv": 0.00766,
        "ab_no_fastformer.csv": 0.0199,
        "ab_no_embed.csv": 0.321,
        "ab_puremlp.csv": 4.79e-7,
    }
    for name, paper_p in expected.items():
        p = float(stats.ttest_rel(_per_seed_mse(name), full).pvalue)
        assert np.isclose(p, paper_p, rtol=1e-2, atol=0.0), (name, p, paper_p)

    cfg = read_json("configs/exp09.json")
    for name, paper_p in expected.items():
        variant = name.removeprefix("ab_").removesuffix(".csv")
        recomputed = cfg["statistics"]["recomputed_p_values"][variant]
        assert np.isclose(recomputed, paper_p, rtol=1e-2)


def test_exp10_summary_grid_and_params():
    summary = read_csv("results/exp10/lorenz_fixed_tau_sweep_7L_summary.csv")
    assert len(summary) == 29
    lookbacks = {int(r["L"]) for r in summary}
    assert lookbacks == {24, 36, 60, 72, 96, 120, 144}
    cfg = read_json("configs/exp10.json")
    for L, expected_params in cfg["model"]["params_by_L"].items():
        vals = {int(r["n_params"]) for r in summary if int(r["L"]) == int(L)}
        assert vals == {int(expected_params)}


def test_all_config_snapshots_have_required_snapshot_fields():
    for i in range(1, 11):
        rel = f"configs/exp{i:02d}.json"
        cfg = read_json(rel)
        for key in ("schema_version", "experiment", "paper", "data",
                    "task", "model", "training", "frozen_results"):
            assert key in cfg, (rel, key)
        assert "seeds" in cfg["training"], rel
        blob = json.dumps(cfg, ensure_ascii=False)
        assert '"d"' in blob, rel
        assert any(k in blob for k in ('"tau"', '"tau_init"', '"tau_eff"',
                                       '"tau_grid"', '"delays"')), rel
        assert "params" in blob, rel
        assert "figures" in cfg["paper"] or "tables" in cfg["paper"], rel
