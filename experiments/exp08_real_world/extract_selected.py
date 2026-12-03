# -*- coding: utf-8 -*-
"""Extract four selected experiments from the full result table and rebuild a clean report.

Source : E:/教研科研/26文章FastDON-wraped/任务5_全量结果表_统一2层.md
Targets: A1/traffic, B5/sunspot_zs, B6/laser_zs, B8/eeg_zs
Rule   : drop every row whose model label is 'FDON (3L, original)'.
Values are copied verbatim from the source; no recomputation of measurements.
B8/eeg_zs was added on 2026-11-10 at the user's request (4th group).
"""
import csv
import os
import re

SRC = r'E:/教研科研/26文章FastDON-wraped/任务5_全量结果表_统一2层.md'
OUT_DIR = r'E:/教研科研/26文章FastDON-wraped'
OUT_MD = os.path.join(OUT_DIR, '任务5_节选_A1traffic_B5sunspot_B6laser.md')
OUT_CSV = os.path.join(OUT_DIR, '任务5_节选_三组合并表.csv')

KEYS = ['A1/traffic', 'B5/sunspot_zs', 'B6/laser_zs', 'B8/eeg_zs']
TITLES = {
    'A1/traffic': 'A1/traffic — 7 数据集·时间顺序·8 模型·seed2025',
    'B5/sunspot_zs': 'B5/sunspot_zs — 太阳黑子跨周期 zero-shot（8 模型）',
    'B6/laser_zs': 'B6/laser_zs — 激光块交错 zero-shot（8 模型）',
    'B8/eeg_zs': 'B8/eeg_zs — EEG 块交错 zero-shot（8 模型）',
}
SHORT = {'A1/traffic': 'A1 / traffic', 'B5/sunspot_zs': 'B5 / sunspot_zs',
         'B6/laser_zs': 'B6 / laser_zs', 'B8/eeg_zs': 'B8 / eeg_zs'}
DROP = 'FDON (3L, original)'


def parse_sections(text):
    parts = re.split(r'(?m)^## ', text)
    out = {}
    for p in parts[1:]:
        head, _, body = p.partition('\n')
        key = head.split(' — ')[0].strip()
        out[key] = (head.strip(), body.strip('\n'))
    return out


def parse_block(block):
    bullets, tables = [], []
    cur = None
    for line in block.splitlines():
        if line.startswith('- '):
            bullets.append(line)
        elif line.startswith('|'):
            if cur is None:
                cur = []
            cur.append(line)
        else:
            if cur:
                tables.append(cur)
                cur = None
    if cur:
        tables.append(cur)
    return bullets, tables


def rows_of(table):
    res = []
    for line in table:
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if not cells or cells[0] in ('模型',) or set(cells[0]) <= set('-: '):
            continue
        res.append(cells)
    return res


def main():
    with open(SRC, encoding='utf-8') as f:
        text = f.read()
    sec = parse_sections(text)

    data = {}
    for k in KEYS:
        head, body = sec[k]
        bullets, tables = parse_block(body)
        assert len(tables) == 2, (k, len(tables))
        acc = [r for r in rows_of(tables[0]) if r[0] != DROP]
        eff = [r for r in rows_of(tables[1]) if r[0] != DROP]
        eff_map = {r[0]: r for r in eff}
        joined = []
        for r in acc:
            e = eff_map.get(r[0])
            assert e is not None, (k, r[0], 'missing in efficiency table')
            joined.append(r + e[1:])
        data[k] = dict(head=head, bullets=bullets, rows=joined,
                       n_dropped=len(rows_of(tables[0])) - len(acc))

    L = []
    A = L.append
    A('# 任务5 真实数据 · 四组节选整理')
    A('')
    A('> 来源：`任务5_全量结果表_统一2层.md`（自动由 `aggregate_unified.py` 生成）。')
    A('> 范围：`A1/traffic`、`B5/sunspot_zs`、`B6/laser_zs`、`B8/eeg_zs`'
      '（B8 为 2026-11-10 补充；文件名沿用首次生成时的命名，未改动）。')
    A('> **已剔除** `FDON (3L, original)` 对照行（B5、B6、B8 各 1 行；A1 本来就没有）。'
      '该行原本就不参与排名，剔除后名次不变，表中均为 8 个正式模型。')
    A('> **std 口径**：四组都是单种子 seed2025，因此 MSE / NRMSE 的 ± 是'
      '**测试窗口之间的标准差**；训练耗时 / epochs / 单 epoch 耗时的 ± 0.00 '
      '表示没有跨种子重复，不是「零方差」。')
    A('> 所有数值为原表原样搬运，未重算、未修改。')
    A('')
    A('---')
    A('')
    A('## 1. 四组实验一览（数据生成 / 划分 / 窗口）')
    A('')
    A('| exp_key | 数据来源 | 划分方式 | 序列长度 n | train / val / test 窗口 | lookback / label / horizon | 种子 | FDON 配置 |')
    A('|---|---|---|---:|---|---|---|---|')
    meta = [
        ('A1/traffic', 'traffic.csv 第 0 号道路占有率传感器（小时级）',
         '时间顺序 70/10/20；仅训练段拟合 z-score', '17,544', '12,185 / 1,708 / 3,462',
         '48 / 16 / 48', '2025', '2 层 · 65,513（原配置）'),
        ('B5/sunspot_zs', 'climate/sunspot_monthly.npy 月太阳黑子数，2505 月（SILSO V2.0 重算 / 日值月平均口径）',
         '跨周期 zero-shot，block=132 月≈1 太阳周期；偶数块 train/val、奇数块 test；仅 train 块拟合标准化',
         '2,505', '680 / 85 / 765', '24 / 12 / 24', '2025',
         '**2 层 · 50,105（本次重跑）**'),
        ('B6/laser_zs', 'Santa Fe 激光序列（同 B1/B2/B3 数据源）',
         '块交错 zero-shot，block=400 点；偶数块 train/val、奇数块 test；仅 train 块拟合标准化',
         '10,093', '4,236 / 353 / 4,236', '24 / 12 / 24', '2025',
         '**2 层 · 50,105（本次重跑）**'),
        ('B8/eeg_zs', 'PhysioNet EEGMMIDB S001R01 静息睁眼段 Cz 通道（160 Hz、9760 点，4 阶 Butterworth 1–45 Hz 零相位带通），同 B7 数据源',
         '块交错 zero-shot，block=400 点；偶数块 train/val、奇数块 test；仅 train 块拟合标准化',
         '9,760', '3,883 / 353 / 4,236', '24 / 12 / 24', '2025',
         '**2 层 · 50,105（本次重跑）**'),
    ]
    for m in meta:
        A('| ' + ' | '.join(m) + ' |')
    A('')
    A('训练协议（四组相同）：Adam lr=1e-3，batch=128，max_epochs=300，patience=20，'
      'ReduceLROnPlateau(factor=0.5, patience=10)，按 val MSE 选最优 checkpoint；'
      '窗口在各段/块内逐点滑动、不跨段/块混洗。')
    A('')
    A('模型结构口径：8 个模型 = FDON（wrapped DeepONet，branch/trunk 2 隐藏层×128）、'
      'LSTM、GRU、TCN、NBEATS、iTransformer、TimeXer、TimesNet；'
      '四组 FDON 均为统一的 2 层版本，参数量随 lookback 变化（48 窗 65,513；24 窗 50,105）。')
    A('')
    A('---')
    A('')

    wide_header = ('| 模型 | 参数量 | MSE mean±std | NRMSE mean±std | 单窗口内 std (MSE/NRMSE) | '
                   '名次 | 距最优 MSE | 训练耗时 s | epochs | 单 epoch s | '
                   'vs LSTM 加速 | vs GRU 加速 | 参数/LSTM | MSE×耗时 |')
    wide_sep = ('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')

    for i, k in enumerate(KEYS, start=2):
        d = data[k]
        A(f'## {i}. {SHORT[k]}')
        A('')
        A(f'### {i}.1 实验口径')
        A('')
        for b in d['bullets']:
            A(b)
        A('')
        note = '该组原本无 3L 对照行' if k == 'A1/traffic' else '3L 对照行已剔除'
        A(f'### {i}.2 全部 8 模型结果（{note}）')
        A('')
        A(wide_header)
        A(wide_sep)
        for r in d['rows']:
            # r = [model, params, mse, nrmse, winstd, rank, gap,
            #      time, epochs, epoch_s, sp_lstm, sp_gru, pr_lstm, msextime]
            A('| ' + ' | '.join(r) + ' |')
        A('')

    A('---')
    A('')
    SEC_CMP = len(KEYS) + 2      # 4 groups -> section 6
    SEC_CSV = len(KEYS) + 3      # 4 groups -> section 7

    # ---- evidence for cross-experiment statements (computed from the tables) ----
    def shortk(k):
        return SHORT[k].split(' / ')[0]

    def pnum(s):
        return s.split(' ±')[0].strip()

    fd_rows = {k: next(r for r in data[k]['rows'] if r[0] == 'FDON') for k in KEYS}
    rank_map = {}
    for k in KEYS:
        for r in data[k]['rows']:
            rank_map.setdefault(r[0], []).append(int(r[5]))
    always_top3 = [m for m, rs in rank_map.items()
                   if len(rs) == len(KEYS) and all(x <= 3 for x in rs)]
    b5_sorted = sorted(data['B5/sunspot_zs']['rows'], key=lambda r: int(r[5]))
    faster_by_exp = {}
    for k in KEYS:
        t_fd = float(pnum(fd_rows[k][7]))
        faster_by_exp[k] = [r[0] for r in data[k]['rows']
                            if float(pnum(r[7])) < t_fd]
    best_xt = {k: min(data[k]['rows'], key=lambda r: float(r[13])) for k in KEYS}
    b8 = {r[0]: r for r in data['B8/eeg_zs']['rows']}

    A(f'## {SEC_CMP}. 四组横向对比：FDON 表现')
    A('')
    A('| 实验 | FDON 参数量 | FDON MSE | 名次 / 8 | 该组最优模型 (MSE) | 距最优 | '
      'FDON 训练耗时 s | vs LSTM 加速 | vs GRU 加速 | 参数/LSTM | MSE×耗时 |')
    A('|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|')
    for k in KEYS:
        rows = data[k]['rows']
        fd = next(r for r in rows if r[0] == 'FDON')
        best = min(rows, key=lambda r: int(r[5]))
        A(f"| {SHORT[k]} | {fd[1]} | {fd[2]} | {fd[5]} | {best[0]} ({best[2].split(' ±')[0]}) | "
          f"{fd[6]} | {fd[7].split(' ±')[0]} | {fd[10]} | {fd[11]} | {fd[12]} | {fd[13]} |")
    A('')
    A('要点（基于上表逐项自动算出，不作外推）：')
    A('')
    A(f'- **精度**：FDON 名次 ' +
      '、'.join(f'{shortk(k)} 第 {fd_rows[k][5]}' for k in KEYS) +
      f'；{len(KEYS)} 组全部进前三的模型只有 **{", ".join(always_top3)}**'
      f'（共 {len(always_top3)} 个）。B5 领先第 2 名 {b5_sorted[1][0]} 仅 '
      f'{b5_sorted[1][6].lstrip("+")}，B8 距最优 {fd_rows["B8/eeg_zs"][6]}，'
      f'A1 {fd_rows["A1/traffic"][6]}，B6 {fd_rows["B6/laser_zs"][6]}。')
    A('- **参数**：24 窗 50,105、48 窗 65,513，约为 LSTM 的 0.37–0.49 倍；'
      '三个 24 窗实验里 FDON 都是参数最少的模型，但 **48 窗的 A1 不是**'
      '（FDON 65,513 > iTransformer 59,352、NBEATS 62,640、TimeXer 63,248、TCN 65,264）。')
    A('- **训练成本**：FDON 相对 LSTM 加速 ' +
      ' / '.join(f'{fd_rows[k][10]}（{shortk(k)}）' for k in KEYS) +
      '；相对 GRU 加速 ' +
      ' / '.join(f'{fd_rows[k][11]}（{shortk(k)}）' for k in KEYS) + '。')
    A('- **谁比 FDON 更快**：' +
      '；'.join(f'{shortk(k)}：{", ".join(faster_by_exp[k]) if faster_by_exp[k] else "无"}'
               for k in KEYS) +
      f'。B8 里 FDON（{pnum(b8["FDON"][7])} s）已快于 NBEATS（{pnum(b8["NBEATS"][7])} s），'
      f'仅慢于 TCN（{pnum(b8["TCN"][7])} s）；但前 3 组 NBEATS / TCN 都更快，'
      '所以「全面效率最优」依旧不能写。')
    A('- **精度-成本积 (MSE×耗时)**：FDON 为 ' +
      ' / '.join(f'{fd_rows[k][13]}（{shortk(k)}）' for k in KEYS) +
      '；各组该项最优为 ' +
      '、'.join(f'{shortk(k)} {best_xt[k][0]} {best_xt[k][13]}' for k in KEYS) +
      '，FDON 在四组都不是第一。')
    A('')
    A(f'### {SEC_CMP}.1 口径与限制（写进论文前必须保留）')
    A('')
    A(f'1. **单种子**：四组都只有 seed2025，MSE/NRMSE 的 ± 是窗口间离散度，'
      '不能当跨种子不确定性，也不能据此做显著性判断。'
      '同数据集的多种子证据见 C1/C2/C3/C4（10 种子）。')
    A('2. **两条不同的太阳黑子序列**：`B5/sunspot_zs` 用 `climate/sunspot_monthly.npy`'
      '（2505 月，SILSO V2.0 重算 / 日值月平均），`A1/sunspot` 用 '
      '`SN_m_tot_V2.0.csv`（3319 月，旧版标定），两者 `np.allclose` 为 False。'
      '「跨周期 FDON 第 1」只对前者成立，不能与 A1 的太阳黑子结果混谈。')
    A('3. **窗口不可横向合并**：A1 是 48/16/48、B5/B6/B8 是 24/12/24，且划分方式不同'
      '（时间顺序 vs zero-shot 块交错），MSE 绝对值不可跨组直接比较或求平均。')
    A('4. **B5/B6/B8 的 FDON 是重跑的 2 层版本**；原 3 层结果'
      '（MSE 0.2385 / 0.0250 / 0.8553）已按要求剔除，'
      '如需 2L/3L 配对结论见 `任务5_真实数据_统一2层FDON_全量整理.md`。')
    A('5. **同名实验提醒**：本次按 exp_key 精确取 `A1/traffic`、`B5/sunspot_zs`、'
      '`B6/laser_zs`、`B8/eeg_zs`；另有 `B4/sunspot`（月值时间顺序）、'
      '`C1/sunspot_zs`（10 种子）、`B1/B2/B3/laser`（48/36/24 时间顺序）、'
      '`C2/laser_zs`（10 种子）、`B7/eeg`（单受试者时间顺序）、'
      '`B9/eeg_cross`（跨受试者）、`C3/eeg_zs` 与 `C4/eeg_cross`（10 种子），均未纳入本表。')
    A('6. **文件命名**：`任务5_节选_A1traffic_B5sunspot_B6laser.md` 与 '
      '`任务5_节选_三组合并表.csv` 沿用首次生成时的文件名；'
      '本版已含 4 组，若需改名请同步修改 `extract_selected.py` 的 OUT_MD / OUT_CSV。')
    A('')
    A('---')
    A('')
    A(f'## {SEC_CSV}. 机器可读合并表')
    A('')
    A(f'同目录 `任务5_节选_三组合并表.csv`：{len(KEYS)} 组 × 8 模型 = '
      f'{len(KEYS) * 8} 行（文件名沿用首次生成时的「三组」，内容已扩至四组），'
      '列为 exp_key / model / n_params / mse_mean / mse_std / nrmse_mean / nrmse_std / '
      'window_std_mse / window_std_nrmse / rank / gap_to_best_pct / train_time_s / '
      'epochs / epoch_time_s / speedup_vs_lstm / speedup_vs_gru / params_ratio_lstm / mse_x_time。')
    A('')
    A('> 生成脚本：`F:/PythonProject_DON/case3_realworld/recompare_real/extract_selected.py`，'
      '仅做抽取、过滤与重排，不改数值。')

    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    fields = ['exp_key', 'model', 'n_params', 'mse_mean', 'mse_std',
              'nrmse_mean', 'nrmse_std', 'window_std_mse', 'window_std_nrmse',
              'rank', 'gap_to_best_pct', 'train_time_s', 'epochs', 'epoch_time_s',
              'speedup_vs_lstm', 'speedup_vs_gru', 'params_ratio_lstm', 'mse_x_time']

    def split_pm(s):
        a, _, b = s.partition(' ± ')
        return a, b

    def plain(s):
        return s.split(' ±')[0].strip()

    def num(s):
        return s.replace(',', '').replace('%', '').replace('×', '').replace('+', '')

    with open(OUT_CSV, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for k in KEYS:
            for r in data[k]['rows']:
                mse_m, mse_s = split_pm(r[2])
                nrm_m, nrm_s = split_pm(r[3])
                wm, wn = r[4].split(' / ')
                w.writerow([k, r[0], num(r[1]), num(mse_m), mse_s,
                            num(nrm_m), nrm_s, wm, wn, r[5], num(r[6]),
                            num(plain(r[7])), num(plain(r[8])), num(plain(r[9])),
                            num(r[10]), num(r[11]), r[12], r[13]])

    for k in KEYS:
        print(k, 'rows =', len(data[k]['rows']),
              'dropped =', data[k]['n_dropped'])
    print('MD  ->', OUT_MD)
    print('CSV ->', OUT_CSV)


if __name__ == '__main__':
    main()
