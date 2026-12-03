# -*- coding: utf-8 -*-
"""Merge the FDON-2L reruns into all real-data results and build the full audit tables.

Outputs (all under results_merged/):
    all_raw_rows.csv          per-seed rows, original + FDON-2L (audit trail)
    all_results_unified.csv   one row per experiment x dataset x model x variant
    fdon_2l_vs_3l.csv         2-layer vs 3-layer FDON on the 12 re-run experiments
    report_tables.md          per-experiment accuracy / efficiency tables (mean +/- std)
    summary.json              headline numbers for the narrative report

Nothing in the original results_* directories is modified.
"""
import os
import csv
import json
import math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results_merged')
os.makedirs(OUT, exist_ok=True)

# --------------------------------------------------------------------------
# Textual descriptions (used verbatim in the report)
# --------------------------------------------------------------------------
DATA_INFO = {
    'ETTh1': 'ETT-small/ETTh1.csv 的 OT 列（电力变压器油温，小时级）',
    'ETTh2': 'ETT-small/ETTh2.csv 的 OT 列（第二个电力变压器油温，小时级）',
    'exchange_rate': 'exchange_rate/exchange_rate.csv 的 OT 列（8 国日度汇率的目标列）',
    'sunspot': 'SILSO SN_m_tot_V2.0.csv 的月太阳黑子数（月值，~1700–2025）',
    'traffic': 'traffic.csv 的第 0 号道路占有率传感器（小时级）',
    'windspeed': 'windspeed/T1.csv 的 Wind Speed (m/s) 列',
    'illness': 'national_illness.csv 的 % WEIGHTED ILI 列（美国周度流感样病例）',
    'laser': 'Santa Fe 时间序列竞赛 Dataset A：远红外激光混沌强度，10093 点、8-bit 量化 (0–255)',
    'sunspot_zs': '同 sunspot（月值），但按太阳周期块交错划分',
    'laser_zs': '同 Santa Fe 激光，但按等长块交错划分',
    'eeg': 'PhysioNet EEGMMIDB S001R01 静息睁眼段，Cz 通道，160 Hz、9760 点，4 阶 Butterworth 1–45 Hz 零相位带通',
    'eeg_zs': '同 EEG Cz 单受试者，但按等长块交错划分',
    'eeg_cross': 'PhysioNet EEGMMIDB S001–S010 各受试者 R01 静息 Cz 通道；每人单独 z-score（消除电极阻抗差异）',
    'sunspot_daily': 'SILSO 日太阳黑子数 sn_daily.csv → sn_daily_clean.npy（1818 年起，缺失标记清洗）',
    'f107_daily': 'GFZ Niemegk 日值太阳/地磁指数文件 gfz.txt 中的 F10.7 射电通量 → f107_clean.npy',
    'qbo': 'NOAA PSL 赤道平流层 QBO 月值指数 qbo.txt（1948–2026）→ qbo_clean.npy',
    'rr_interval': '心电 RR 间期序列 rr_interval.npy（R 峰检测用 90 分位阈值 + 0.5 s 不应期，均值心率约 60.6 bpm）',
    'double_pendulum': '数值仿真双摆 sin(theta1) 观测量 + 10% 观测噪声（**仿真数据，非实测**）',
    'chua_circuit': '数值仿真 Chua 电路 x 分量 + 10% 观测噪声（**仿真数据，非实测**）',
}

SPLIT_INFO = {
    'chrono': ('时间顺序 70/10/20',
               '按时间先后切成 train/val/test = 70/10/20；仅用训练段拟合 z-score（均值/标准差），'
               '再对全序列标准化；窗口 (lookback→horizon) 在各段内逐点滑动，val/test 段起点向前回退 lookback '
               '以覆盖段边界，窗口不跨段混洗、不重叠混洗。'),
    'chrono36': ('时间顺序 70/10/20（36 窗）', '同时间顺序 70/10/20，窗口长度改为 36/36。'),
    'zs132': ('跨周期 zero-shot（block=132 月）',
              '把序列按 1 个太阳周期 ≈132 个月切成连续块；偶数块 = train/val（最后 1 个偶数块作 val），'
              '奇数块 = test（训练时完全未见的太阳周期实例）。窗口只在块内生成，不跨块；'
              '标准化系数只用 train 块拟合。'),
    'zs400': ('块交错 zero-shot（block=400 点）',
              '序列切成 400 点等长块；偶数块 = train/val（最后 1 个偶数块作 val），奇数块 = test（未见时间段）。'
              '窗口只在块内生成，不跨块；标准化系数只用 train 块拟合。'),
    'zs4000': ('跨周期 zero-shot（block=4000 天）',
               '按 1 个太阳周期 ≈4000 天切块，偶数块 train/val、奇数块 test；窗口只在块内生成，'
               '标准化只用 train 块拟合。'),
    'zs84': ('跨周期 zero-shot（block=84 月）',
             '按 ≈3 个 QBO 周期 = 84 个月切块，偶数块 train/val、奇数块 test；窗口只在块内生成。'),
    'cross_subject': ('跨受试者 zero-shot',
                      '训练 = S001–S006（6 人），验证 = S007，测试 = S008–S010（3 个完全未见受试者）。'
                      '每个受试者单独 z-score 后各自生成窗口，再拼接；任何受试者不同时出现在 train 与 test。'),
    'cross_param': ('跨参数 zero-shot',
                    '每系统 3 个训练参数 × 3 条训练轨迹 + 1 条验证轨迹；测试 = 2 个完全未见参数 × 4 条轨迹。'
                    '全局 z-score 只在训练轨迹上拟合；窗口在每条轨迹内部生成，不跨轨迹。'),
}

MODEL_STRUCT = {
    'FDON': 'Embedding(d=12, τ=L/12) → Fastformer → Unfolding → 残差 (+x) → in_fnn(128) → '
            'DeepONetWrapped[branch L-128-128 / trunk 1-128-128] → out_fnn(128) → H 输出',
    'LSTM': 'encoder LSTM(1→128, 1 layer) + decoder LSTM 自回归 48/36/24 步 + Linear(128→1)',
    'GRU': 'encoder GRU(1→128, 1 layer) + decoder GRU 自回归 + Linear(128→1)',
    'TCN': '3 层膨胀因果卷积 (64,64,64), kernel=3, dropout=0.2 + 输出头到 H',
    'NBEATS': '1 stack × 1 block, hidden=(64,64), θ=108, basis=108（通用趋势/季节基）',
    'TimesNet': 'TSL TimesNet: d_model=16, d_ff=32, e_layers=2, top_k=5, num_kernels=6，周期→2D 卷积',
    'TimeXer': 'TSL TimeXer: features=M, d_model=48, d_ff=64, e_layers=2，patch_len=16 + 全局 token',
    'iTransformer': 'TSL iTransformer: d_model=48, d_ff=88, e_layers=3，变量维倒置注意力',
}

PARAMS_BY_VERSION = {'v2': 65513, 'v3_3l': 90833, 'v3_2l': 57809,
                     'v4_3l': 83129, 'v4_2l': 50105, 'v5_2l': 50105}


def data_desc(exp_key, ds):
    """Dataset provenance can differ between experiments with the same name."""
    if ds == 'sunspot':
        if exp_key.split('/')[0] in ('A1', 'H1'):
            return ('long_term_forecast/sunspot/SN_m_tot_V2.0.csv 的月太阳黑子数，'
                    '3319 个月（1749 起，旧版黑子数标定）')
        return ('climate/sunspot_monthly.npy 的月太阳黑子数，2505 个月'
                '（SILSO V2.0 重算 / 日值月平均口径）')
    if ds == 'sunspot_zs':
        return ('climate/sunspot_monthly.npy 的月太阳黑子数，2505 个月（同上，'
                '但与 A1 的 SN_m_tot_V2.0.csv **不是同一序列**）')
    return DATA_INFO.get(ds, ds)

# --------------------------------------------------------------------------
# Experiment catalog.  `new` = id of the FDON-2L rerun CSV (or None).
# --------------------------------------------------------------------------
def E(**kw):
    kw.setdefault('datasets', None)
    kw.setdefault('new', None)
    kw.setdefault('note', '')
    kw.setdefault('seeds', [2025])
    kw.setdefault('label', 12)
    return kw


CATALOG = [
    # ---- A. task-5 original 7 datasets (already 2 layers) ------------------
    E(id='A1', group='A 任务5原始 7 数据集', name='7 数据集·时间顺序·8 模型·seed2025',
      src='results_v2/detail.csv', split='chrono', lb=48, hz=48, label=16,
      mod='v2', layers=2, params=65513, datasets=None),
    # ---- B. window-length / single seed experiments ------------------------
    E(id='B1', group='B 激光与 EEG 单种子实验', name='激光 48/48（8 模型）',
      src='results_santafe/detail.csv', split='chrono', lb=48, hz=48, label=16,
      mod='v2', layers=2, params=65513),
    E(id='B2', group='B 激光与 EEG 单种子实验', name='激光 36/36（8 模型，+1 隐藏层）',
      src='results_santafe36/detail.csv', split='chrono36', lb=36, hz=36, label=18,
      mod='v3', layers=3, params=90833, new='E01'),
    E(id='B3', group='B 激光与 EEG 单种子实验', name='激光 24/24（8 模型）',
      src='results_santafe24/detail.csv', split='chrono', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E02'),
    E(id='B4', group='B 激光与 EEG 单种子实验', name='太阳黑子月值 24/24（8 模型）',
      src='results_sunspot24/detail.csv', split='chrono', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E03'),
    E(id='B5', group='B 激光与 EEG 单种子实验', name='太阳黑子跨周期 zero-shot（8 模型）',
      src='results_sunspot_zs/detail.csv', split='zs132', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E04'),
    E(id='B6', group='B 激光与 EEG 单种子实验', name='激光块交错 zero-shot（8 模型）',
      src='results_laser_zs/detail.csv', split='zs400', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E05'),
    E(id='B7', group='B 激光与 EEG 单种子实验', name='EEG 单受试者 24/24（8 模型）',
      src='results_eeg/detail.csv', split='chrono', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E06'),
    E(id='B8', group='B 激光与 EEG 单种子实验', name='EEG 块交错 zero-shot（8 模型）',
      src='results_eeg_zs/detail.csv', split='zs400', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E07'),
    E(id='B9', group='B 激光与 EEG 单种子实验', name='EEG 跨受试者 zero-shot（8 模型）',
      src='results_eeg_cross/detail.csv', split='cross_subject', lb=24, hz=24,
      mod='v4', layers=3, params=83129, new='E08'),
    E(id='B10', group='B 激光与 EEG 单种子实验', name='EEG FDON 减层消融（仅 FDON，2 层）',
      src='results_eeg_v5/detail.csv', split='chrono', lb=24, hz=24,
      mod='v5', layers=2, params=50105, note='仅重跑 FDON 的深度消融，无基线；可与 B7/E06 交叉验证'),
    # ---- C. 10-seed four zero-shot groups ----------------------------------
    E(id='C1', group='C 四组 zero-shot·10 种子', name='太阳黑子跨周期（5 模型×10 种子）',
      src='results_zs_multiseed/sunspot_zs.csv', split='zs132', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2036)), new='E09'),
    E(id='C2', group='C 四组 zero-shot·10 种子', name='激光块交错（5 模型×10 种子）',
      src='results_zs_multiseed/laser_zs.csv', split='zs400', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2036)), new='E10'),
    E(id='C3', group='C 四组 zero-shot·10 种子', name='EEG 单受试者块交错（5 模型×10 种子）',
      src='results_zs_multiseed/eeg_zs.csv', split='zs400', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2036))),
    E(id='C4', group='C 四组 zero-shot·10 种子', name='EEG 跨受试者（5 模型×10 种子）',
      src='results_zs_multiseed/eeg_cross.csv', split='cross_subject', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2036))),
    # ---- D. 5-seed extended data -------------------------------------------
    E(id='D1', group='D 扩展真实数据·5 种子', name='太阳黑子日值跨周期（3/5 种子，未跑满）',
      src='results_zs_new5/sunspot_daily.csv', split='zs4000', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=[2026, 2027, 2028],
      note='该组仅完成 3 个种子（15 行），统计稳健性不足'),
    E(id='D2', group='D 扩展真实数据·5 种子', name='F10.7 跨周期 zero-shot',
      src='results_zs_f107_qbo/f107_daily.csv', split='zs4000', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2031))),
    E(id='D3', group='D 扩展真实数据·5 种子', name='QBO 跨周期 zero-shot',
      src='results_zs_f107_qbo/qbo.csv', split='zs84', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2031))),
    E(id='D4', group='D 扩展真实数据·5 种子', name='F10.7 时间顺序（4/5 种子，未跑满）',
      src='results_chaos5/f107_daily.csv', split='chrono', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=[2026, 2027, 2028, 2029],
      note='该组仅完成 4 个种子（16 行）'),
    E(id='D5', group='D 扩展真实数据·5 种子', name='心电 RR 间期 时间顺序',
      src='results_chaos5/rr_interval.csv', split='chrono', lb=24, hz=24,
      mod='v4', layers=3, params=83129, seeds=list(range(2026, 2031)), new='E11'),
    E(id='D6', group='D 扩展真实数据·5 种子', name='双摆跨参数 zero-shot（含 10% 噪声，仿真）',
      src='results_chaos_zs/double_pendulum.csv', split='cross_param', lb=36, hz=36,
      label=18, mod='v3', layers=3, params=90833, seeds=list(range(2026, 2031))),
    E(id='D7', group='D 扩展真实数据·5 种子', name='Chua 跨参数 zero-shot（含 10% 噪声，仿真）',
      src='results_chaos_zs/chua_circuit.csv', split='cross_param', lb=36, hz=36,
      label=18, mod='v3', layers=3, params=90833, seeds=list(range(2026, 2031)), new='E12'),
    # ---- H. historical protocol (superseded) --------------------------------
    E(id='H1', group='H 历史口径（已被 A1 取代）', name='7 数据集·旧 models_real.py·3 种子',
      src='results/detail_full.csv', split='chrono', lb=48, hz=48, label=24,
      mod='old', layers=2, params=None, seeds=[2025, 2026, 2027],
      note='旧实现（无 in_fnn/out_fnn 的 FastDeepONet，非 wrapped），与 A1 的 rescale 配置不同；'
           '仅作留档，不进入主结论。results/detail.csv 与 task2b_deep_detail.csv 为其子集。'),
]

OLD_FIELDS = {'mse': 'mse_mean', 'nrmse': 'nrmse_mean'}

# --------------------------------------------------------------------------
def read_csv(rel):
    p = os.path.join(HERE, rel.replace('/', os.sep))
    if not os.path.exists(p):
        return []
    with open(p, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def norm_row(r):
    """Normalise the two CSV schemas into one."""
    d = dict(r)
    if 'mse_mean' not in d and 'mse' in d:
        d['mse_mean'] = d['mse']
        d['nrmse_mean'] = d['nrmse']
        d['mse_std'] = ''
        d['nrmse_std'] = ''
        d['n_params'] = ''
        d['epoch_time'] = ''
        d['mse_overall'] = d['mse']
        d['nrmse_overall'] = d['nrmse']
    return d


def fnum(r, k, default=float('nan')):
    try:
        return float(r.get(k, ''))
    except (TypeError, ValueError):
        return default


def agg_stats(rows, params_fallback=None):
    """Return per-model aggregate statistics with an explicit std basis."""
    n = len(rows)
    finite = lambda k: [fnum(r, k) for r in rows if not math.isnan(fnum(r, k))]

    def ms(k):
        v = finite(k)
        return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else (float('nan'), 0.0)

    multi = n > 1
    # accuracy: multi-seed -> across-seed std; single-seed -> within-window std
    mse_mean, seed_std = ms('mse_mean')
    nrmse_mean, nrmse_seed_std = ms('nrmse_mean')
    within_mse = ms('mse_std')[0]
    within_nrmse = ms('nrmse_std')[0]
    if multi:
        mse_std, nrmse_std, basis = seed_std, nrmse_seed_std, 'seed'
    else:
        mse_std, nrmse_std, basis = within_mse, within_nrmse, 'window'

    out = dict(n_seeds=n, std_basis=basis,
               mse_mean=mse_mean, mse_std=mse_std, mse_within_std=within_mse,
               nrmse_mean=nrmse_mean, nrmse_std=nrmse_std, nrmse_within_std=within_nrmse)
    for k, name in [('train_time', 'train_time'), ('epochs', 'epochs'),
                    ('epoch_time', 'epoch_time'), ('best_val', 'best_val'),
                    ('mse_overall', 'mse_overall'), ('nrmse_overall', 'nrmse_overall')]:
        m, s = ms(k)
        out[name + '_mean'], out[name + '_std'] = m, s
    pn = [fnum(r, 'n_params') for r in rows if not math.isnan(fnum(r, 'n_params'))]
    out['n_params'] = int(round(float(np.mean(pn)))) if pn else (params_fallback or 0)
    return out


def fmt(v, sd=None, p=4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '—'
    if sd is None:
        return f'{v:.{p}f}'
    return f'{v:.{p}f} ± {sd:.{p}f}'


# --------------------------------------------------------------------------
def build():
    unified, raw, comparison = [], [], []
    tables = {}

    for cat in CATALOG:
        src_rows = [norm_row(r) for r in read_csv(cat['src'])]
        if not src_rows:
            print('MISSING', cat['src'])
            continue
        new_rows = [norm_row(r) for r in read_csv(f"results_fdon_2l/{cat['new']}.csv")] if cat['new'] else []
        datasets = cat['datasets'] or sorted({r['dataset'] for r in src_rows})

        for ds in datasets:
            sub = [r for r in src_rows if r['dataset'] == ds]
            newsub = [r for r in new_rows if r['dataset'] == ds] if new_rows else []
            if not sub:
                continue
            key = f"{cat['id']}/{ds}"
            models = {}

            for r in sub:
                m = r['model']
                models.setdefault(m, []).append(r)
                raw.append(dict(exp_key=key, src=cat['src'], variant='original',
                                fdon_layers=cat['layers'], **r))

            if newsub:
                # canonical FDON becomes the 2-layer rerun; keep the old one as
                # an explicitly-labelled comparison row.
                models['FDON (3L, original)'] = models.pop('FDON', [])
                models['FDON'] = list(newsub)
                for r in newsub:
                    raw.append(dict(exp_key=key,
                                    src=f"results_fdon_2l/{cat['new']}.csv",
                                    variant='FDON-2L rerun', fdon_layers=2, **r))

            stats = {m: agg_stats(rs, PARAMS_BY_VERSION.get(
                {'v2': 'v2', 'v3': 'v3_3l', 'v4': 'v4_3l', 'v5': 'v5_2l'}.get(cat['mod']), 0))
                     for m, rs in models.items()}

            canonical = [m for m in stats if m != 'FDON (3L, original)']
            order = sorted(canonical, key=lambda m: stats[m]['mse_mean'])
            rank = {m: i + 1 for i, m in enumerate(order)}
            best = stats[order[0]]['mse_mean']
            t_lstm = stats.get('LSTM', {}).get('train_time_mean', float('nan'))
            t_gru = stats.get('GRU', {}).get('train_time_mean', float('nan'))
            p_lstm = stats.get('LSTM', {}).get('n_params', float('nan'))

            for m, s in stats.items():
                def ratio(a, b):
                    return a / b if (b and not math.isnan(b) and b > 0 and not math.isnan(a)) else float('nan')
                row = dict(
                    exp_key=key, group=cat['group'], experiment=cat['name'], dataset=ds,
                    split=SPLIT_INFO[cat['split']][0], data_source=DATA_INFO.get(ds, ds),
                    lookback=cat['lb'], horizon=cat['hz'], label_len=cat['label'],
                    model=m, fdon_variant=('2L (unified)' if (cat['new'] and m == 'FDON') else
                                           '3L (original)' if m == 'FDON (3L, original)' else
                                           '2L' if cat['layers'] == 2 else '3L (kept)' if m == 'FDON' else 'baseline'),
                    src_csv=cat['src'], new_csv=(f"results_fdon_2l/{cat['new']}.csv" if cat['new'] else ''),
                    rank_mse=rank.get(m, ''), gap_to_best_pct=100 * (s['mse_mean'] - best) / best if best else '',
                    speedup_vs_lstm=ratio(t_lstm, s['train_time_mean']),
                    speedup_vs_gru=ratio(t_gru, s['train_time_mean']),
                    param_ratio_vs_lstm=ratio(s['n_params'], p_lstm),
                    mse_x_time=s['mse_mean'] * s['train_time_mean'],
                    note=cat['note'],
                )
                for k, v in s.items():
                    row[k] = v
                unified.append(row)

            tables[key] = dict(cat=cat, stats=stats, rank=rank, order=order,
                               canonical=canonical, best=best,
                               n_models=len(canonical),
                               new=(cat['new'] is not None))

            if cat['new'] and 'FDON (3L, original)' in stats and 'FDON' in stats:
                o, nw = stats['FDON (3L, original)'], stats['FDON']
                comparison.append(dict(
                    exp_key=key, experiment=cat['name'], dataset=ds,
                    rerun_id=cat['new'], n_seeds=nw['n_seeds'],
                    mse_3l=o['mse_mean'], mse_2l=nw['mse_mean'],
                    mse_delta_pct=100 * (nw['mse_mean'] - o['mse_mean']) / o['mse_mean'],
                    nrmse_3l=o['nrmse_mean'], nrmse_2l=nw['nrmse_mean'],
                    nrmse_delta_pct=100 * (nw['nrmse_mean'] - o['nrmse_mean']) / o['nrmse_mean'],
                    params_3l=o['n_params'], params_2l=nw['n_params'],
                    params_delta_pct=100 * (nw['n_params'] - o['n_params']) / o['n_params'],
                    time_3l=o['train_time_mean'], time_2l=nw['train_time_mean'],
                    time_delta_pct=100 * (nw['train_time_mean'] - o['train_time_mean']) / o['train_time_mean'],
                    epoch_time_3l=o['epoch_time_mean'], epoch_time_2l=nw['epoch_time_mean'],
                    epochs_3l=o['epochs_mean'], epochs_2l=nw['epochs_mean'],
                    rank_3l=rank_with_old_fdon(stats, canonical),
                    rank_2l=rank.get('FDON', ''),
                    std_basis=nw['std_basis']))
    return unified, raw, comparison, tables


def rank_with_old_fdon(stats, canonical):
    """FDON's rank if the original 3-layer result were used instead of the 2L one."""
    merged = {m: stats[m]['mse_mean'] for m in canonical}
    merged['FDON'] = stats['FDON (3L, original)']['mse_mean']
    order = sorted(merged, key=merged.get)
    return order.index('FDON') + 1


# --------------------------------------------------------------------------
FIELDS = ['exp_key', 'group', 'experiment', 'dataset', 'split', 'data_source',
          'lookback', 'horizon', 'label_len', 'model', 'fdon_variant',
          'n_seeds', 'std_basis', 'n_params', 'mse_mean', 'mse_std',
          'mse_within_std', 'nrmse_mean', 'nrmse_std', 'nrmse_within_std',
          'mse_overall_mean', 'mse_overall_std', 'nrmse_overall_mean', 'nrmse_overall_std',
          'train_time_mean', 'train_time_std', 'epochs_mean', 'epochs_std',
          'epoch_time_mean', 'epoch_time_std', 'best_val_mean', 'best_val_std',
          'rank_mse', 'gap_to_best_pct', 'speedup_vs_lstm', 'speedup_vs_gru',
          'param_ratio_vs_lstm', 'mse_x_time', 'src_csv', 'new_csv', 'note']


def shape_line(s):
    if not s or 'n_train' not in s:
        return '未记录'
    n = '多轨迹/多受试者拼接' if s['n_series'] < 0 else f"序列长度 n={s['n_series']:,}"
    return (f"{n}；train/val/test 窗口数 = {s['n_train']:,} / "
            f"{s['n_val']:,} / {s['n_test']:,}")


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or sorted(set().union(*(r.keys() for r in rows)))
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def make_tables(tables):
    shapes_path = os.path.join(OUT, 'split_shapes.json')
    shapes = json.load(open(shapes_path, encoding='utf-8')) if os.path.exists(shapes_path) else {}
    lines = ['# 全量结果表（mean ± std）', '',
             '> 自动由 `aggregate_unified.py` 生成。所有跑过的模型都列出；'
             '标记 `FDON (3L, original)` 的行是重跑前的 3 层结果（保留用于对照，不参与排名）。',
             '> **std 口径**：`seed` = 跨种子的标准差；`window` = 单种子实验里测试窗口之间的标准差。'
             '两列 `within_std` 始终是窗口内标准差（跨种子时取各种子的均值）。', '']
    for key in sorted(tables):
        t = tables[key]
        cat = t['cat']
        lines += [f"## {key} — {cat['name']}", '',
                  f"- 数据：{data_desc(key, key.split('/')[-1])}",
                  f"- 划分：{SPLIT_INFO[cat['split']][0]} — {SPLIT_INFO[cat['split']][1]}",
                  f"- 样本量：{shape_line(shapes.get(key))}",
                  f"- 窗口：lookback={cat['lb']} / label={cat['label']} / horizon={cat['hz']}；"
                  f"训练超参：Adam lr=1e-3, batch=128, max_epochs=300, patience=20, "
                  f"ReduceLROnPlateau(factor=0.5, patience=10), 以 val MSE 选最优 checkpoint",
                  f"- 种子：{', '.join(map(str, cat['seeds']))}；模型数：{t['n_models']}；"
                  f"FDON 配置：{'旧实现（非 wrapped，2 层）' if cat['mod'] == 'old' else ('**2 层（本次重跑）**' if cat['new'] else ('2 层' if cat['layers'] == 2 else '3 层（保留）'))}",
                  '']
        if cat['note']:
            lines += [f"> 注：{cat['note']}", '']
        lines += ['| 模型 | 参数量 | MSE mean±std | NRMSE mean±std | 单窗口内 std (MSE / NRMSE) | 名次 | 距最优 MSE |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for m in sorted(t['stats'], key=lambda x: (t['rank'].get(x, 99), x)):
            s = t['stats'][m]
            rk = t['rank'].get(m, '—')
            gap = (f"{100*(s['mse_mean']-t['best'])/t['best']:+.1f}%" if m in t['rank'] else '—')
            pn_disp = f"{s['n_params']:,}" if s['n_params'] else '未记录'
            lines.append(f"| {m} | {pn_disp} | {fmt(s['mse_mean'], s['mse_std'])} | "
                         f"{fmt(s['nrmse_mean'], s['nrmse_std'])} | "
                         f"{s['mse_within_std']:.4f} / {s['nrmse_within_std']:.4f} | {rk} | {gap} |")
        lines += ['', '| 模型 | 训练耗时 s mean±std | epochs mean±std | 单 epoch s mean±std | '
                  'vs LSTM 加速 | vs GRU 加速 | 参数/LSTM | MSE×耗时 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for m in sorted(t['stats'], key=lambda x: (t['rank'].get(x, 99), x)):
            s = t['stats'][m]
            u = next((r for r in UNIFIED if r['exp_key'] == key and r['model'] == m), {})
            sp1 = u.get('speedup_vs_lstm', float('nan'))
            sp2 = u.get('speedup_vs_gru', float('nan'))
            pr = u.get('param_ratio_vs_lstm', float('nan'))
            lines.append(f"| {m} | {fmt(s['train_time_mean'], s['train_time_std'], 2)} | "
                         f"{fmt(s['epochs_mean'], s['epochs_std'], 1)} | "
                         f"{fmt(s['epoch_time_mean'], s['epoch_time_std'], 4)} | "
                         f"{fmt(sp1, None, 2)}× | {fmt(sp2, None, 2)}× | "
                         f"{(fmt(pr, None, 2) if pr else '—')} | "
                         f"{s['mse_mean']*s['train_time_mean']:.3f} |")
        lines += ['']
    return '\n'.join(lines)


if __name__ == '__main__':
    UNIFIED, RAW, COMP, TABLES = build()
    write_csv(os.path.join(OUT, 'all_results_unified.csv'), UNIFIED, FIELDS)
    write_csv(os.path.join(OUT, 'all_raw_rows.csv'), RAW)
    write_csv(os.path.join(OUT, 'fdon_2l_vs_3l.csv'), COMP)
    with open(os.path.join(OUT, 'report_tables.md'), 'w', encoding='utf-8') as f:
        f.write(make_tables(TABLES))

    # headline summary
    sel = [c for c in COMP if c['exp_key']]
    summary = dict(
        n_experiments=len(TABLES), n_reruns=len(sel),
        n_fdon_jobs=sum(c['n_seeds'] for c in sel),
        mse_delta_pct_mean=float(np.mean([c['mse_delta_pct'] for c in sel])),
        mse_delta_pct_median=float(np.median([c['mse_delta_pct'] for c in sel])),
        mse_improved=sum(1 for c in sel if c['mse_delta_pct'] < 0),
        rank_improved=sum(1 for c in sel if c['rank_2l'] and c['rank_3l'] and c['rank_2l'] < c['rank_3l']),
        rank_same=sum(1 for c in sel if c['rank_2l'] == c['rank_3l']),
        rank_worse=sum(1 for c in sel if c['rank_2l'] and c['rank_3l'] and c['rank_2l'] > c['rank_3l']),
        params_delta_pct_mean=float(np.mean([c['params_delta_pct'] for c in sel])),
        time_delta_pct_mean=float(np.mean([c['time_delta_pct'] for c in sel])),
    )
    with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('rows:', len(UNIFIED), 'raw:', len(RAW), 'comparisons:', len(COMP))
