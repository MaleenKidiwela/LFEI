#!/usr/bin/env python
"""Per-station template waveform for one Shelly family (data/templates/fam<F>_templates.h5 'stack', 2-8 Hz, best-SNR channel per
station) with the P and S picks (data/locations/fam<F>_3d_picks.csv), the all-time mean of the bin stacks, a typical single bin
stack, and a FIXED-LENGTH window starting at S + START (same length L at every station).
Usage: python -I scripts/fig_shelly_template_windows.py <F> [BINS=60] [START=1] [L=4]"""
import sys, h5py
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import hilbert
F = int(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ST0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; L = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
T = h5py.File(f'data/templates/fam{F}_templates.h5', 'r'); sr = float(T.attrs['sr']); pre = float(T.attrs['pre'])
pk = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv').set_index('sta')
Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins{B}_ALL.npz')
by = {}
for cid in T:
    net, sta, loc, cha = cid.split('.'); ns = f'{net}.{sta}'
    if ns not in pk.index or not np.isfinite(pk.loc[ns, 'S_final']): continue
    if sta not in by or T[cid].attrs['snr'] > T[by[sta]].attrs['snr']: by[sta] = cid
stas = sorted(by, key=lambda s: pk.loc[f"{by[s].split('.')[0]}.{s}", 'S_final'])
nc = 4; nr = int(np.ceil(len(stas) / nc)); fig, axs = plt.subplots(nr, nc, figsize=(18, 1.9 * nr), sharex=True); axs = axs.ravel()
for a, sta in zip(axs, stas):
    cid = by[sta]; ns = '.'.join(cid.split('.')[:2]); S = pk.loc[ns, 'S_final']; P = pk.loc[ns, 'P']
    y = T[cid]['stack'][:].astype(float); t = np.arange(len(y)) / sr + pre - S          # time after S pick
    e = np.abs(hilbert(y)); m = np.abs(y).max()
    a.plot(t, y / m, 'k', lw=0.7, label='template'); a.plot(t, e / m, color='tab:red', lw=0.6, alpha=0.7)
    key = f"{sta}_{cid.split('.')[3]}"
    if key in Z.files:
        X = Z[key].astype(float); ok = Z[key + '_n'] >= 7; X = X[ok] / (X[ok].std(1, keepdims=True) + 1e-20)
        tz = np.arange(X.shape[1]) / float(Z['fs']) + pre - S
        a.plot(tz, X[len(X) // 2] / np.abs(X[len(X) // 2]).max() - 2.2, color='0.5', lw=0.5, label=f'one {B}-d stack')
    if np.isfinite(P): a.axvline(P - S, color='tab:green', lw=1, label='P pick')
    a.axvline(0, color='tab:blue', lw=1, label='S pick'); a.axvspan(ST0, ST0 + L, color='orange', alpha=0.2)
    a.set_xlim(-12, 20); a.set_ylim(-3.4, 1.1); a.set_yticks([])
    a.set_title(f'{cid}  S_final {S:.1f} s  SNR {T[cid].attrs["snr"]:.0f}', fontsize=8); a.tick_params(labelsize=7)
for a in axs[len(stas):]: a.axis('off')
axs[0].legend(fontsize=6, loc='lower left', ncol=2)
for a in axs[-nc:]: a.set_xlabel('time after S pick (s)', fontsize=8)
fig.suptitle(f'Shelly family {F}: template (black) + envelope (red), one {B}-day stack (grey, below), P (green) / S (blue) picks; '
             f'orange = fixed window S+{ST0:g} to S+{ST0 + L:g} s (same {L:g} s length everywhere); sorted by S time', fontsize=9)
fig.tight_layout(); out = f'figures/shelly{F:02d}_templates_window_S{ST0:g}_L{L:g}.png'; fig.savefig(out, dpi=100); print(out)
