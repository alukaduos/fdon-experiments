# -*- coding: utf-8 -*-
"""Re-run ONLY FDON (2 hidden layers) on the selected 3-layer experiments.

Selection rule (agreed with z-ge): among the experiments whose FDON was 3-layer
(models_real_v3 / models_real_v4), re-run those where FDON's original MSE rank
was in the top half: rank <= ceil(n_models / 2)  (8-model -> top 4, 5-model -> top 3).

Everything else is REUSED verbatim from the original CSVs: data generation /
split, training hyper-parameters, seeds, and all seven (or four) baseline models.
The 2-layer FDON is injected by monkeypatching the ``build_model`` global of the
module that owns ``train_one``; ``forward_model`` is depth-independent.

Outputs: results_fdon_2l/<exp_id>.csv (same FIELDS as the original files),
         results_fdon_2l/manifest.json (merge map + provenance).

Resumable: existing (model, seed) rows in the output CSV are skipped.

Usage:
    python run_fdon_2l.py --list
    python run_fdon_2l.py                       # all selected experiments
    python run_fdon_2l.py --only E01,E09       # subset
"""
import os
import sys
import csv
import json
import time
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BASE = os.path.dirname(HERE)
CLIMATE = os.path.join(BASE, 'climate')

import run_santafe24 as R24          # noqa: E402
import run_santafe36 as R36          # noqa: E402
import run_eeg as RE                 # noqa: E402
import run_sunspot_zs as RSZ         # noqa: E402
import run_laser_zs as RLZ           # noqa: E402
import run_eeg_zs as REZ             # noqa: E402
import run_eeg_cross as REC          # noqa: E402
import run_chaos_zs as RCZ           # noqa: E402
import models_real_2l as M2L         # noqa: E402

OUT_DIR = os.path.join(HERE, 'results_fdon_2l')
os.makedirs(OUT_DIR, exist_ok=True)
FIELDS = R24.FIELDS

LASER_PATH = os.path.join(BASE, 'santa_fe', 'laser.txt')
SUNSPOT_PATH = os.path.join(CLIMATE, 'sunspot_monthly.npy')

S5 = list(range(2026, 2031))    # 5 seeds
S10 = list(range(2026, 2036))   # 10 seeds

# id, source csv (relative), dataset field, runner, model version, seeds,
# data key, split key, original FDON hidden layers, original rank / n_models
SPECS = [
    dict(id='E01', src='results_santafe36/detail.csv', dataset='laser',
         runner='R36', version='v3', seeds=[2025], data='laser', split='chrono36',
         orig_layers=3, orig_rank=3, n_models=8, lb=36),
    dict(id='E02', src='results_santafe24/detail.csv', dataset='laser',
         runner='R24', version='v4', seeds=[2025], data='laser', split='chrono24',
         orig_layers=3, orig_rank=3, n_models=8, lb=24),
    dict(id='E03', src='results_sunspot24/detail.csv', dataset='sunspot',
         runner='R24', version='v4', seeds=[2025], data='sunspot', split='chrono24',
         orig_layers=3, orig_rank=3, n_models=8, lb=24),
    dict(id='E04', src='results_sunspot_zs/detail.csv', dataset='sunspot_zs',
         runner='R24', version='v4', seeds=[2025], data='sunspot', split='zs132',
         orig_layers=3, orig_rank=1, n_models=8, lb=24),
    dict(id='E05', src='results_laser_zs/detail.csv', dataset='laser_zs',
         runner='R24', version='v4', seeds=[2025], data='laser', split='zs400',
         orig_layers=3, orig_rank=3, n_models=8, lb=24),
    dict(id='E06', src='results_eeg/detail.csv', dataset='eeg',
         runner='RE', version='v4', seeds=[2025], data='eeg', split='chrono24',
         orig_layers=3, orig_rank=3, n_models=8, lb=24),
    dict(id='E07', src='results_eeg_zs/detail.csv', dataset='eeg_zs',
         runner='R24', version='v4', seeds=[2025], data='eeg', split='zs400',
         orig_layers=3, orig_rank=3, n_models=8, lb=24),
    dict(id='E08', src='results_eeg_cross/detail.csv', dataset='eeg_cross',
         runner='R24', version='v4', seeds=[2025], data='eeg', split='cross_subject',
         orig_layers=3, orig_rank=3, n_models=8, lb=24),
    dict(id='E09', src='results_zs_multiseed/sunspot_zs.csv', dataset='sunspot_zs',
         runner='R24', version='v4', seeds=S10, data='sunspot', split='zs132',
         orig_layers=3, orig_rank=1, n_models=5, lb=24),
    dict(id='E10', src='results_zs_multiseed/laser_zs.csv', dataset='laser_zs',
         runner='R24', version='v4', seeds=S10, data='laser', split='zs400',
         orig_layers=3, orig_rank=3, n_models=5, lb=24),
    dict(id='E11', src='results_chaos5/rr_interval.csv', dataset='rr_interval',
         runner='R24', version='v4', seeds=S5, data='rr', split='chrono24',
         orig_layers=3, orig_rank=3, n_models=5, lb=24),
    dict(id='E12', src='results_chaos_zs/chua_circuit.csv', dataset='chua_circuit',
         runner='R36', version='v3', seeds=S5, data='chua', split='cross_param',
         orig_layers=3, orig_rank=3, n_models=5, lb=36),
]

RUNNERS = {'R24': R24, 'R36': R36, 'RE': RE}

_CACHE = {}


def _series(key):
    if key in _CACHE:
        return _CACHE[key]
    if key == 'laser':
        s = np.loadtxt(LASER_PATH)
    elif key == 'sunspot':
        s = np.load(SUNSPOT_PATH)
    elif key == 'eeg':
        s = RE.load_eeg_cz()
    elif key == 'rr':
        s = np.load(os.path.join(CLIMATE, 'rr_interval.npy'))
    elif key == 'chua':
        with open(os.path.join(CLIMATE, 'chaos_zero_shot_meta.json')) as f:
            meta = json.load(f)
        _CACHE[key] = RCZ.load_split('chua_circuit', meta)
        return _CACHE[key]
    else:
        raise KeyError(key)
    _CACHE[key] = s
    return s


def load_data(spec):
    """Produce exactly the same train/val/test dict as the original experiment."""
    key, split = spec['data'], spec['split']
    if split == 'chrono36':
        return R36.standardize_split36(_series(key))
    if split == 'chrono24':
        return R24.standardize_split24(_series(key))
    if split == 'zs132':
        return RSZ.zero_shot_split(_series(key), block=132)
    if split == 'zs400':
        fn = RLZ.zero_shot_split if key == 'laser' else REZ.zero_shot_split
        return fn(_series(key), block=400)
    if split == 'cross_subject':
        return REC.cross_subject_split(REC.TRAIN_SUBS, REC.VAL_SUB, REC.TEST_SUBS)
    if split == 'cross_param':
        return _series(key)
    raise KeyError(split)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def mean_mse_by_model(src_rows, seeds=None):
    key = 'mse_mean' if src_rows and 'mse_mean' in src_rows[0] else 'mse'
    agg = {}
    for r in src_rows:
        if seeds is not None and int(r['seed']) not in seeds:
            continue
        agg.setdefault(r['model'], []).append(float(r[key]))
    return {m: float(np.mean(v)) for m, v in agg.items()}


def ranking_line(spec, new_rows):
    src = os.path.join(HERE, spec['src'].replace('/', os.sep))
    old = mean_mse_by_model(read_csv(src), set(spec['seeds']))
    if not old or not new_rows:
        return ''
    new_fd = float(np.mean([float(r['mse_mean']) for r in new_rows]))
    old_fd = old.get('FDON', float('nan'))
    order_old = sorted(old, key=old.get)
    rk_old = order_old.index('FDON') + 1 if 'FDON' in old else -1
    merged = dict(old)
    merged['FDON'] = new_fd
    order_new = sorted(merged, key=merged.get)
    rk_new = order_new.index('FDON') + 1
    return (f"  >> MSE FDON-3L={old_fd:.4f} (rank {rk_old}/{len(old)}) "
            f"-> FDON-2L={new_fd:.4f} (rank {rk_new}/{len(merged)}), "
            f"delta={100 * (new_fd - old_fd) / old_fd:+.2f}%")


def run_one(spec, device):
    out_csv = os.path.join(OUT_DIR, f"{spec['id']}.csv")
    done = set()
    rows = read_csv(out_csv)
    for r in rows:
        if r['model'] == 'FDON':
            done.add(int(r['seed']))
    if not os.path.exists(out_csv):
        with open(out_csv, 'w', newline='') as f:
            csv.writer(f).writerow(FIELDS)

    todo = [s for s in spec['seeds'] if s not in done]
    if not todo:
        print(f"[{spec['id']}] all {len(done)} seeds done -> SKIP", flush=True)
        return

    runner = RUNNERS[spec['runner']]
    M2L.patch_runner(runner, spec['version'])
    data = load_data(spec)
    print(f"\n[{spec['id']}] {spec['src']} | dataset={spec['dataset']} "
          f"| runner={spec['runner']} version={spec['version']} lb={spec['lb']} "
          f"| train={data['train'][0].shape} val={data['val'][0].shape} "
          f"test={data['test'][0].shape} | todo={len(todo)} seeds",
          flush=True)

    t_start = time.time()
    for i, seed in enumerate(todo, 1):
        r = runner.train_one('FDON', data, seed, device)
        r['dataset'] = spec['dataset']
        with open(out_csv, 'a', newline='') as f:
            csv.writer(f).writerow([r[k] for k in FIELDS])
        rows.append(r)
        print(f"  [DONE {spec['id']} {i}/{len(todo)}] seed={seed} "
              f"ep={r['epochs']} t={r['train_time']:.1f}s "
              f"mse={r['mse_mean']:.4f}±{r['mse_std']:.4f} "
              f"nrmse={r['nrmse_mean']:.4f} params={r['n_params']} "
              f"elapsed={time.time() - t_start:.0f}s", flush=True)

    print(ranking_line(spec, [r for r in rows if r['model'] == 'FDON']), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--only', type=str, default='')
    cfg = ap.parse_args()
    if cfg.list:
        for s in SPECS:
            print(f"{s['id']:4s} {s['src']:48s} rank {s['orig_rank']}/{s['n_models']} "
                  f"seeds={len(s['seeds'])} lb={s['lb']} runner={s['runner']}")
        return
    only = {x.strip() for x in cfg.only.split(',') if x.strip()}
    selected = [s for s in SPECS if not only or s['id'] in only]
    manifest = dict(
        created='2026-11-07',
        rule='rank <= ceil(n_models/2) among experiments with 3-layer FDON',
        unified_fdon='branch/trunk = (128,128), 2 hidden layers; '
                     'in_fnn=(128,), out_fnn=(128,); Embedding->Fastformer->residual',
        params_by_version={v: M2L.count_params(v) for v in ('v2', 'v3', 'v4', 'v5')},
        experiments=[],
    )
    for s in SPECS:
        item = dict(s)
        item['new_csv'] = f"results_fdon_2l/{s['id']}.csv"
        item['fdon_2l_params'] = M2L.count_params(s['version'])
        manifest['experiments'].append(item)
    with open(os.path.join(OUT_DIR, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    device = RUNNERS['R24'].get_device()
    print(f"device={device}  selected={len(selected)} experiments, "
          f"total FDON jobs={sum(len(s['seeds']) for s in selected)}", flush=True)
    for s in selected:
        run_one(s, device)
    print('\nALL DONE ->', OUT_DIR, flush=True)


if __name__ == '__main__':
    main()
