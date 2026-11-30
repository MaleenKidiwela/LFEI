#!/usr/bin/env python
"""Correlation-function-like time-lapse image for one Shelly family: rows = time-bin stacks (oldest at top), columns = time after S,
one panel per station (best channel by median cc), with the station's dv/v (joint coda fit) beside it; red lines = mainshocks.
Usage: python -I scripts/fig_shelly_timelapse_image.py <F> [BINS=30] [NSTA=8]"""
import sys, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = int(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv) > 2 else 30; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins{B}_ALL.npz'); sr = float(Z['fs'])
dates = pd.to_datetime(Z['dates'], format='mixed'); Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
summ = []
for f in glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins{B}_ALL_tau1-5_joint_*_summary.json'):
    j = json.load(open(f)); summ.append(j)
summ = sorted(summ, key=lambda j: -j['median_cc'])[:NS]
fig, axs = plt.subplots(1, 2 * len(summ), figsize=(3.2 * len(summ), 10), gridspec_kw=dict(width_ratios=[3, 1] * len(summ), wspace=0.08))
for i, j in enumerate(summ):
    sta = j['station']; ch = [c for c in j['chans'] if c[-1] in 'EN'] or j['chans']
    c = max(ch, key=lambda c: (Z[c + '_n'] >= 7).sum())   # one channel (horizontal preferred)
    X = Z[c].astype(float); ok = Z[c + '_n'] >= 7; S = float(Z[f'S_{sta}']); t = np.arange(X.shape[1]) / sr
    w = (t >= S - 3) & (t <= S + 8)
    A = X[:, w] / (np.abs(X[:, w]).max(1, keepdims=True) + 1e-20); A[~ok] = np.nan
    a = axs[2 * i]; a.imshow(A, aspect='auto', cmap='seismic', vmin=-1, vmax=1, extent=[-3, 8, len(A) - 0.5, -0.5], interpolation='nearest')
    ref = np.nanmean(np.where(ok[:, None], X / (X.std(1, keepdims=True) + 1e-20), np.nan), 0)[w]; ref /= np.abs(ref).max()
    a.plot(t[w] - S, -0.06 * len(A) + 0.05 * len(A) * ref, 'k-', lw=0.5, clip_on=False)
    a.axvspan(1, 5, color='yellow', alpha=0.12); YL = (len(A) - 0.5, -0.13 * len(A)); a.set_ylim(*YL)
    for q in Q:
        r = np.searchsorted(dates.values, np.datetime64(q)); a.axhline(r - 0.5, color='r', lw=0.8)
    tk = np.linspace(0, len(A) - 1, 9).astype(int)
    a.set_yticks(tk); a.set_yticklabels([str(dates[k].date()) for k in tk] if i == 0 else [], fontsize=7)
    a.set_title(f'{sta} {c.split("_")[1]}  cc {j["median_cc"]:.2f}', fontsize=8); a.set_xlabel('time after S (s)', fontsize=7); a.tick_params(labelsize=7)
    D = pd.read_csv(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins{B}_ALL_tau1-5_joint_{sta}.csv', parse_dates=['date'])
    b = axs[2 * i + 1]; b.plot(D.dvv_joint_pct, np.arange(len(D)), 'k.-', ms=2, lw=0.5); b.set_ylim(*YL)
    b.axvline(0, color='0.6', lw=0.5); b.set_xlim(-1, 1); b.set_yticks([]); b.set_xlabel('dv/v %', fontsize=7); b.tick_params(labelsize=7)
    for q in Q:
        r = np.searchsorted(dates.values, np.datetime64(q)); b.axhline(r - 0.5, color='r', lw=0.8)
fig.suptitle(f'Shelly family {F}: {B}-day stacks of isolated LFEs (2-8 Hz), one channel per station, rows oldest at top; yellow = dv/v window S+1..S+5 s; '
             f'black = all-time stack; red = 2021, 2022, M7 2024; right of each panel = dv/v (joint shift+stretch, channels combined)', fontsize=9)
out = f'figures/shelly{F:02d}_timelapse_bins{B}.png'; fig.savefig(out, dpi=110, bbox_inches='tight'); print(out)
