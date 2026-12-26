# -*- coding: utf-8 -*-
"""
H2 检验：跨频段的【非线性关系】是否携带额外判别信息？（DEAP 32 被试）

科学假设
--------
H2: 判别信息存在于频段之间的非线性关系（比值、乘积、交互）中，
    而不只是各频段能量的线性叠加。

检验方式
--------
同一分类器（逻辑回归，标准化后），比较两种特征集：
  L  = 5 频段 × 32 通道 的对数功率                       (160 维，线性)
  NL = L + 两两频段的【对数比值】+【乘积】               (800 维，含显式非线性)

用【通道平均版】做对照（Lc=5 维, NLc=5+10+10=25 维），验证是否需要空间细节。

协议
----
试次级 K 折交叉验证（同一试次的 15 个片段不跨训练/测试），多种子重复，
统计单位是【被试】（n=32），被试级配对检验。

用法
----
    python experiments/h2_nonlinear_bands.py --seeds 3 --folds 5
"""

import argparse
import glob
import json
import os
import sys
import time

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 50)}
PAIRS = [(i, j) for i in range(5) for j in range(5) if i < j]


def band_powers(data, fs):
    """data: (n_trial, n_seg, 1, n_ch, T) -> (n_trial, n_seg, n_ch, 5) 对数功率"""
    n_trial, n_seg, _, n_ch, T = data.shape
    x = data.reshape(-1, n_ch, T).astype(np.float32)
    P = np.abs(np.fft.rfft(x, axis=-1)) ** 2          # (N, C, F)
    freqs = np.fft.rfftfreq(T, 1.0 / fs)
    out = np.zeros((x.shape[0], n_ch, 5), dtype=np.float32)
    for bi, (lo, hi) in enumerate(BANDS.values()):
        m = (freqs >= lo) & (freqs < hi)
        out[:, :, bi] = np.log(P[:, :, m].mean(-1) + 1e-12)
    return out.reshape(n_trial, n_seg, n_ch, 5)


def build(f5, kind):
    """f5: (N, C, 5) -> 特征矩阵"""
    N, C, _ = f5.shape
    lin = f5.reshape(N, C * 5)
    if kind == 'L':
        return lin
    ratios = np.stack([f5[:, :, i] - f5[:, :, j] for i, j in PAIRS], axis=-1)   # (N,C,10)
    prods = np.stack([f5[:, :, i] * f5[:, :, j] for i, j in PAIRS], axis=-1)
    extra = np.concatenate([ratios, prods], axis=-1).reshape(N, C * 20)
    return np.concatenate([lin, extra], axis=1)


def build_chanavg(f5, kind):
    """先对通道取平均，再构造非线性特征（对照：避免空间维膨胀）"""
    m = f5.mean(1)                                     # (N,5)
    if kind == 'Lc':
        return m
    ratios = np.stack([m[:, i] - m[:, j] for i, j in PAIRS], axis=-1)
    prods = np.stack([m[:, i] * m[:, j] for i, j in PAIRS], axis=-1)
    extra = np.concatenate([ratios, prods], axis=1)
    return np.concatenate([m, extra], axis=1)


def cv_subject(f5, y, trials, n_trial, kind, seeds, folds, chanavg=False):
    X = build_chanavg(f5, kind) if chanavg else build(f5, kind)
    accs = []
    for s in seeds:
        kf = KFold(n_splits=folds, shuffle=True, random_state=s)
        pred = np.zeros(len(y), dtype=int)
        for tr, te in kf.split(np.arange(n_trial)):
            m_tr = np.isin(trials, tr)
            m_te = np.isin(trials, te)
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, solver='lbfgs'))
            clf.fit(X[m_tr], y[m_tr])
            pred[m_te] = clf.predict(X[m_te])
        accs.append(accuracy_score(y, pred))
    return float(np.mean(accs)), float(np.std(accs))


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data_eeg_DEAP_A')
    ap.add_argument('--raw', default='data_raw_DEAP/data_preprocessed_python')
    ap.add_argument('--seeds', type=int, default=3, help='每被试重复多少次折划分')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--label', default='balanced', choices=['balanced', 'fixed'],
                    help='balanced=按被试中位数二分（20/20）；fixed=仓库原用的阈值 5')
    ap.add_argument('--out', default='experiments/results/h2_deap.json')
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 个被试（调试用）')
    args = ap.parse_args()

    fs = glob.glob(os.path.join(args.raw, '*.dat'))
    fs = sorted(fs)
    files = sorted(glob.glob(os.path.join(args.data, 'sub*.hdf')),
                   key=lambda x: int(''.join(c for c in os.path.basename(x) if c.isdigit())))
    if args.limit:
        files = files[:args.limit]
    print(f'被试数 {len(files)} | 折数 {args.folds} | 种子 {args.seeds} | 标签 {args.label}')

    import pickle
    results = []
    t0 = time.time()
    for i, f in enumerate(files):
        with h5py.File(f, 'r') as h:
            data = np.array(h['data'])
            old = np.array(h['label'])
        n_trial, n_seg = data.shape[0], data.shape[1]
        fs_hz = 128
        # 标签
        if args.label == 'balanced':
            with open(fs[i], 'rb') as fh:
                lab = pickle.load(fh, encoding='latin1')['labels'][:, 1]
            y_trial = (lab > np.median(lab)).astype(int)
        else:
            y_trial = old[:, 0].astype(int)
        y = np.repeat(y_trial, n_seg)
        trials = np.repeat(np.arange(n_trial), n_seg)

        f5 = band_powers(data, fs_hz).reshape(n_trial * n_seg, data.shape[3], 5)

        row = dict(subject=i, n_trial=int(n_trial))
        for kind, chanavg in [('L', False), ('NL', False), ('Lc', True), ('NLc', True)]:
            m, sd = cv_subject(f5, y, trials, n_trial, kind, range(args.seeds),
                               args.folds, chanavg)
            row[kind] = m
            row[kind + '_std'] = sd
        results.append(row)
        print(f'  sub{i:2d}: L={row["L"]*100:5.2f}  NL={row["NL"]*100:5.2f} '
              f'(Δ={100*(row["NL"]-row["L"]):+5.2f})  |  '
              f'Lc={row["Lc"]*100:5.2f}  NLc={row["NLc"]*100:5.2f} '
              f'(Δ={100*(row["NLc"]-row["Lc"]):+5.2f})   [{time.time()-t0:.0f}s]', flush=True)

    # ---- 被试级配对统计 ----
    from scipy import stats
    L = np.array([r['L'] for r in results]) * 100
    NL = np.array([r['NL'] for r in results]) * 100
    Lc = np.array([r['Lc'] for r in results]) * 100
    NLc = np.array([r['NLc'] for r in results]) * 100

    print('\n' + '=' * 74)
    print(f'被试级配对统计（n={len(results)}）')
    print('=' * 74)
    print(f'{"特征集":>28} | {"ACC":>13} | {"相对线性":>10} | {"p":>8} | {"更好/更差":>10}')
    print('-' * 82)
    for name, X, base in [('① L  通道级 5 频段功率 (160)', L, L),
                          ('② NL 通道级 + 比值/乘积 (800)', NL, L),
                          ('③ Lc 通道平均 5 频段 (5)', Lc, Lc),
                          ('④ NLc 通道平均 + 比值/乘积 (25)', NLc, Lc)]:
        d = X - base
        p = stats.ttest_rel(X, base).pvalue if not np.allclose(X, base) else float('nan')
        w = int((d > 0).sum()); l = int((d < 0).sum())
        print(f'{name:>28} | {X.mean():6.2f} ± {X.std():5.2f} | {d.mean():+9.2f} | {p:8.4f} | {w:>4}/{l:<4}')

    payload = dict(protocol=dict(seeds=args.seeds, folds=args.folds, label=args.label,
                                 n_subjects=len(results)),
                   per_subject=results,
                   summary=dict(
                       L_mean=float(L.mean()), L_std=float(L.std()),
                       NL_mean=float(NL.mean()), NL_std=float(NL.std()),
                       Lc_mean=float(Lc.mean()), Lc_std=float(Lc.std()),
                       NLc_mean=float(NLc.mean()), NLc_std=float(NLc.std()),
                       delta_NL=float((NL - L).mean()),
                       delta_NL_p=float(stats.ttest_rel(NL, L).pvalue),
                       delta_NLc=float((NLc - Lc).mean()),
                       delta_NLc_p=float(stats.ttest_rel(NLc, Lc).pvalue),
                       wins_NL=int((NL - L > 0).sum()), losses_NL=int((NL - L < 0).sum()),
                   ))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    print(f'\n已保存 -> {args.out}   总耗时 {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
