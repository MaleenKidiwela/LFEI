#!/usr/bin/env python
"""Per-station coda window QC for one Shelly family: all-time stack envelope (log) per station (channels summed after normalising),
S peak, coda START (first time after the S peak where the all-time envelope < FRAC x peak) and coda END (median over the bin stacks of
the time the stack envelope falls to 2x pre-event noise); grey = envelopes of individual bin stacks.
Usage: python -I scripts/fig_shelly_coda_windows.py <F> [BINS=60] [FRAC=0.5]"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import hilbert
F = int(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv) > 2 else 60; FR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins{B}_ALL.npz'); sr = float(Z['fs'])
chans = sorted(k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n') and not k.startswith('S_'))
stas = sorted({c.split('_')[0] for c in chans}); tt = np.arange(Z[chans[0]].shape[1]) / sr; noise = (tt > 1) & (tt < 9)
env = lambda x: np.convolve(np.abs(hilbert(x)), np.ones(int(sr / 2)) / (sr / 2), mode='same')
rows = []; nc = 6; nr = int(np.ceil(len(stas) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(18, 2.6 * nr), sharex=True); axs = axs.ravel()
for a, sta in zip(axs, stas):
    S = float(Z[f'S_{sta}']); t = tt - S; cs = [c for c in chans if c.startswith(sta + '_') and (Z[c + '_n'] >= 7).sum() >= 10]
    if not cs: a.axis('off'); continue
    # all-time: sum over channels of (envelope of channel all-time stack / its noise level)
    E_all = 0; Eb = []
    for c in cs:
        X = Z[c].astype(float); ok = Z[c + '_n'] >= 7; X = X[ok] / (X[ok].std(1, keepdims=True) + 1e-20)
        x = X.mean(0); E_all = E_all + env(x) / np.sqrt(np.mean(x[noise] ** 2))
        Eb.append(np.array([env(xi) / np.sqrt(np.mean(xi[noise] ** 2)) for xi in X]))
    E_all /= len(cs); Eb = np.mean([e[:min(len(e) for e in Eb)] for e in Eb], 0)   # bins x time, channel-averaged SNR envelope
    pk = np.argmax(np.where((t > -1) & (t < 6), E_all, 0)); tpk = t[pk]
    st = np.where((t > tpk) & (E_all < FR * E_all[pk]))[0]; t_start = t[st[0]] if len(st) else np.nan
    ends = []
    for e in Eb:
        a_ = np.where((t > tpk) & (e < 2.0))[0]; ends.append(t[a_[0]] if len(a_) else t[-1])
    t_end = float(np.median(ends)); L = t_end - t_start
    rows.append(dict(sta=sta, chans=','.join(c.split('_')[1] for c in cs), S_peak=tpk, coda_start=t_start, coda_end_bin=t_end,
                     window=L, peak_snr_alltime=E_all[pk], usable=bool(L >= 2.0)))
    for e in Eb[::max(1, len(Eb) // 30)]: a.semilogy(t, e, color='0.75', lw=0.4)
    a.semilogy(t, E_all, 'k', lw=1); a.axhline(2, color='g', ls=':', lw=0.8)
    a.axvline(tpk, color='b', lw=0.8); a.axvspan(t_start, t_end, color='orange' if L >= 2 else 'red', alpha=0.25)
    a.set_xlim(-4, 16); a.set_ylim(0.5, max(5, E_all.max() * 1.5))
    a.set_title(f'{sta}: S pk {tpk:+.1f}, coda {t_start:.1f}-{t_end:.1f} s ({L:.1f} s)', fontsize=8); a.tick_params(labelsize=7)
for a in axs[len(stas):]: a.axis('off')
fig.suptitle(f'Shelly family {F}: envelope / noise (log) vs time after S pick; black = all-time stack, grey = {B}-day stacks; blue = S peak; '
             f'shaded = coda window (start: all-time envelope < {FR:g} x peak; end: median {B}-day stack reaches 2x noise; red = < 2 s)', fontsize=9)
for a in axs[-nc:]: a.set_xlabel('time after S pick (s)', fontsize=8)
fig.tight_layout(); out = f'figures/shelly{F:02d}_coda_windows_bins{B}.png'; fig.savefig(out, dpi=100); print(out)
R = pd.DataFrame(rows); R.to_csv(f'data/sci/ducellier/timelapse/coda_windows_shelly{F:02d}_bins{B}.csv', index=False)
print(R.round(1).to_string(index=False)); print('usable (>=2 s):', R.usable.sum(), 'of', len(R))
