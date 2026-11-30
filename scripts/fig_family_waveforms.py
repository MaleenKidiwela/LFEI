#!/usr/bin/env python3
"""Waveforms of one repeater family at selected stations: P window (Z) and S window (horizontal with larger S energy),
2-8 Hz, traces stacked by date (oldest at top), normalised. Alignment: one shift per event = median over the shown
stations of the P-window cross-correlation lag to the first event (so S-P changes would remain visible). Label = date,
magnitude, CC with the first event (P | S).
Usage: python -I scripts/fig_family_waveforms.py <fam_col> <family> [STA ...]  -> figures/family_<fam_col>_<family>_waveforms.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
R = '/home/seismic/LFE'; A = f'{R}/data/sci/repeaters_2008_2026'
col, fam = sys.argv[1], int(sys.argv[2])
STA = sys.argv[3:] or ['NC.KCT', 'NC.KMPB', 'PB.B045', 'NC.KMR']
SR = 100.0
C = pd.read_csv(f'{A}/clusters.csv'); C['idx'] = np.arange(len(C))
ev = C[C[col] == fam].sort_values('Time')
M = np.load(f'{A}/arrays/meta.npz')
scale = M['scale']; sidx = {s: k for k, s in enumerate(M['sta'])}
cal = pd.read_parquet(f'{R}/data/sci/repeater_delays/calib.parquet')
c90 = ev.fixed_90.mode().iloc[0]
sos = butter(4, (2, 8), btype='band', fs=SR, output='sos')


def get(s):
    X = np.load(f'{A}/arrays/{s}.npy', mmap_mode='r')[ev.idx.values].astype(np.float32)
    X *= scale[ev.idx.values, sidx[s]][:, None, None]
    ok = (np.isfinite(X).mean(2) > 0.98) & (np.nanmax(np.abs(X), 2) > 0)
    X = np.nan_to_num(X)
    return sosfiltfilt(sos, X, axis=-1), ok


def xlag(a, b, maxlag):
    n = len(a); best, bl = -2, 0
    for L in range(-maxlag, maxlag + 1):
        x = a[max(0, L):n + min(0, L)]; y = b[max(0, -L):n + min(0, -L)]
        c = np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y) + 1e-30)
        if c > best: best, bl = c, L
    return bl, best


W, picks = {}, {}
for s in STA:
    W[s] = get(s)
    q = cal[(cal.cluster90 == c90) & (cal.sta == s)]
    picks[s] = (float(q.P_pick.iloc[0]), float(q.S_pick.iloc[0])) if len(q) else None
# per-event shift: median P lag over stations (vs first event with data)
lags = np.full((len(ev), len(STA)), np.nan)
for m, s in enumerate(STA):
    X, ok = W[s]
    if picks[s] is None: continue
    p0 = int((picks[s][0] - 0.5) * SR); p1 = int((picks[s][0] + 1.5) * SR)
    r = np.flatnonzero(ok[:, 0])[0]
    for k in np.flatnonzero(ok[:, 0]):
        lags[k, m] = xlag(X[r, 0, p0:p1], X[k, 0, p0:p1], 100)[0]
sh = np.nan_to_num(np.round(np.nanmedian(lags, 1))).astype(int)
fig, ax = plt.subplots(2, len(STA), figsize=(4 * len(STA), 11), sharey=True)
for m, s in enumerate(STA):
    X, ok = W[s]
    if picks[s] is None: continue
    hc = 1 + int(np.argmax([np.abs(X[ok[:, c], c]).sum() if ok[:, c].any() else 0 for c in (1, 2)]))
    for row, (ph, comp, w0, w1) in enumerate((('P', 0, -0.5, 1.5), ('S', hc, -0.5, 2.5))):
        a = ax[row, m]; t0 = picks[s][row]
        i0 = int((t0 + w0 - 1.0) * SR); i1 = int((t0 + w1 + 1.0) * SR)
        tt = np.arange(i0, i1) / SR - t0
        ref = None
        for k in range(len(ev)):
            if not ok[k, comp]: continue
            y = X[k, comp, i0 - sh[k]:i1 - sh[k]]
            if ref is None: ref = y
            j0, j1 = int(1.0 * SR), int((1.0 + w1 - w0) * SR)
            cc = np.dot(ref[j0:j1], y[j0:j1]) / np.sqrt(np.dot(ref[j0:j1], ref[j0:j1]) * np.dot(y[j0:j1], y[j0:j1]) + 1e-30)
            a.plot(tt, k + 0.45 * y / (np.abs(y).max() + 1e-30), color='k', lw=0.6)
            a.annotate(f'{cc:.2f}', (tt[-1], k), fontsize=6, ha='left', va='center', annotation_clip=False)
        a.axvspan(w0, w1, color='#d1495b', alpha=0.08)
        a.set_title(f'{s} {ph} ({"ZNE"[comp]})', fontsize=9); a.set_xlabel(f's after {ph} pick')
ax[0, 0].set_yticks(range(len(ev)))
ax[0, 0].set_yticklabels([f'{t[:10]} M{mg}' for t, mg in zip(ev.Time, ev.Magnitude)], fontsize=7)
ax[1, 0].set_yticklabels([f'{t[:10]} M{mg}' for t, mg in zip(ev.Time, ev.Magnitude)], fontsize=7)
ax[0, 0].set_ylim(len(ev) - 0.3, -0.7)
fig.suptitle(f'Family {col} {fam}: {len(ev)} events, 2-8 Hz; shaded = measurement window; number = CC with first event in window',
             fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/family_{col}_{fam}_waveforms.png', dpi=110)
print('shifts (samples):', sh.tolist())
