#!/usr/bin/env python
"""Side-by-side comparison of source/receiver inversions (common term, source and receiver series, quake steps with empirical-null z).
Usage: python -I scripts/fig_srcrcv_compare.py <out_png> <label1>=<dir1> <label2>=<dir2> ..."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out = sys.argv[1]; runs = [a.split('=', 1) for a in sys.argv[2:]]
Q = {'Petrolia': pd.Timestamp('2021-12-20T20:10'), 'Ferndale': pd.Timestamp('2022-12-20T10:34'), 'M7': pd.Timestamp('2024-12-05T18:44')}
fig, ax = plt.subplots(4, len(runs), figsize=(8 * len(runs), 15), squeeze=False)
for c, (lab, D) in enumerate(runs):
    C = pd.read_csv(f'{D}/common.csv', parse_dates=['date']); S = pd.read_csv(f'{D}/source_series.csv', parse_dates=['date']).set_index('date')
    R = pd.read_csv(f'{D}/receiver_series.csv', parse_dates=['date']).set_index('date')
    def mask_flat(T):   # unsampled stretches are smooth/damped fill: hide runs where the term barely changes
        d = T.diff().abs(); flat = (d < 2e-3) & (d.shift(-1) < 2e-3)
        return T.where(~flat.rolling(3, center=True, min_periods=1).max().astype(bool))
    S, R = mask_flat(S), mask_flat(R)
    SN = pd.read_csv(f'{D}/source_steps_empirical_null.csv'); RN = pd.read_csv(f'{D}/receiver_steps_empirical_null.csv')
    eb = np.maximum(C.C_err_jk, C.get('C_err_mc', C.C_err_jk))
    a = ax[0, c]; a.fill_between(C.date, C.C - 2 * eb, C.C + 2 * eb, color='0.85'); a.plot(C.date, C.C, 'k.-', ms=3); a.set_title(f'{lab}: common term', fontsize=10)
    a = ax[1, c]
    for f in S.columns: a.plot(S.index, S[f], lw=0.6, alpha=0.7)
    a.set_title('source (deep) terms, one line per family', fontsize=10)
    a = ax[2, c]
    for s in R.columns: a.plot(R.index, R[s], lw=0.6, alpha=0.7)
    a.set_title('receiver (shallow) terms, one line per station', fontsize=10)
    for a in ax[:3, c]:
        a.axhline(0, color='k', lw=0.4); a.grid(alpha=0.3); a.set_ylabel('dv/v (%)')
        for q in Q.values(): a.axvline(q, color='tab:red', ls='--', lw=0.8)
    a = ax[3, c]; x0 = 0
    for k in Q:
        zs, zr = SN[f'z_{k}'].dropna(), RN[f'z_{k}'].dropna()
        a.scatter(np.full(len(zs), x0) + np.random.default_rng(1).uniform(-0.15, 0.15, len(zs)), zs.clip(-6, 6), s=14, c='tab:purple', zorder=3, label='source (deep)' if k == 'Petrolia' else None)
        a.scatter(np.full(len(zr), x0 + 0.45) + np.random.default_rng(2).uniform(-0.15, 0.15, len(zr)), zr.clip(-6, 6), s=14, c='tab:orange', zorder=3, label='receiver (shallow)' if k == 'Petrolia' else None)
        x0 += 1.3
    a.axhspan(-2, 2, color='0.9', zorder=0); a.set_xticks([0.22, 1.52, 2.82]); a.set_xticklabels(list(Q)); a.set_ylabel('step z (empirical null), clipped ±6')
    a.legend(fontsize=8); a.set_title('quake steps per family / station; grey = |z| < 2', fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=100); print(out)
