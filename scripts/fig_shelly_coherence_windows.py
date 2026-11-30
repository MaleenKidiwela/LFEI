#!/usr/bin/env python
"""Where do phases repeat across time? For each station (best channel) of one Shelly family: in sliding windows (WIN s, step 0.25 s)
the median over bin stacks of cc(bin stack, all-time stack) vs time after the S pick (no shifting/stretching; the 2-8 Hz stacks
are compared as recorded). Plotted under the template. Coherent coda = cc stays high after the S packet.
Usage: python -I scripts/fig_shelly_coherence_windows.py <F> [BINS=60] [WIN=1.0] [THR=0.5]"""
import sys, h5py
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F = int(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv) > 2 else 60; W = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
THR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
WIN_A, WIN_B = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (None, None)   # optional dv/v window to show
T = h5py.File(f'data/templates/fam{F}_templates.h5', 'r'); pre = float(T.attrs['pre'])
pk = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv').set_index('sta')
Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins{B}_ALL.npz'); sr = float(Z['fs'])
chans = sorted(k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n') and not k.startswith('S_'))
centers = np.arange(-2, 20.01, 0.25); hw = int(W * sr / 2); rows = []; prof = {}
for c in chans:
    sta = c.split('_')[0]; ok = Z[c + '_n'] >= 7
    if ok.sum() < 10: continue
    X = Z[c].astype(float)[ok]; X = X / (X.std(1, keepdims=True) + 1e-20); R = X.mean(0); S = float(Z[f'S_{sta}'])
    t = np.arange(X.shape[1]) / sr - S; cc = []
    for tc in centers:
        i = np.argmin(np.abs(t - tc)); a = X[:, i - hw:i + hw]; r = R[i - hw:i + hw]
        a = a - a.mean(1, keepdims=True); r = r - r.mean()
        cc.append(np.median(a @ r / (np.linalg.norm(a, axis=1) * np.linalg.norm(r) + 1e-20)))
    prof[c] = np.array(cc)
# one channel per station: the one with the highest median cc over 0-6 s
best = {}
for c, p in prof.items():
    s = c.split('_')[0]; v = np.nanmean(p[(centers >= 0) & (centers <= 6)])
    if s not in best or v > best[s][1]: best[s] = (c, v)
stas = sorted(best, key=lambda s: float(Z[f'S_{s}']))
nc = 4; nr = int(np.ceil(len(stas) / nc)); fig, axs = plt.subplots(nr, nc, figsize=(18, 1.9 * nr), sharex=True); axs = axs.ravel()
for a, s in zip(axs, stas):
    c = best[s][0]; p = prof[c]
    # template for this channel if present
    cid = [k for k in T if k.split('.')[1] == s and k.split('.')[3] == c.split('_')[1]]
    if cid:
        y = T[cid[0]]['stack'][:].astype(float); ns = '.'.join(cid[0].split('.')[:2]); S = pk.loc[ns, 'S_final']
        ty = np.arange(len(y)) / sr + pre - S; a.plot(ty, 0.5 + 0.45 * y / np.abs(y).max(), 'k', lw=0.6)
    a.plot(centers, p, 'tab:blue', lw=1.2); a.axhline(THR, color='tab:red', ls=':', lw=0.8); a.axvline(0, color='0.5', lw=0.6)
    after = centers[(centers > 0.5)]; pa = p[centers > 0.5]
    # last time (after S) where the coherence is still >= THR continuously from the S packet
    ext = after[np.argmax(pa < THR)] if (pa < THR).any() else after[-1]
    a.axvspan(0, ext, color='tab:blue', alpha=0.08)
    if WIN_A is not None:
        a.axvspan(WIN_A, WIN_B, color='orange', alpha=0.3); mw = np.nanmean(p[(centers >= WIN_A) & (centers <= WIN_B)])
    rows.append(dict(sta=s, chan=c, cc_0_3=np.nanmean(p[(centers >= 0) & (centers <= 3)]), cc_3_6=np.nanmean(p[(centers >= 3) & (centers <= 6)]),
                     cc_6_10=np.nanmean(p[(centers >= 6) & (centers <= 10)]), coherent_until=ext))
    a.set_xlim(-2, 20); a.set_ylim(-0.1, 1.0); a.set_title(f'{c}: coherent to S+{ext:.1f} s' + (f'; mean cc in window {mw:.2f}' if WIN_A is not None else ''), fontsize=8); a.tick_params(labelsize=7)
for a in axs[len(stas):]: a.axis('off')
for a in axs[-nc:]: a.set_xlabel('time after S pick (s)', fontsize=8)
fig.suptitle(f'Shelly family {F}: do phases repeat across time? blue = median cc of {B}-day stacks with the all-time stack in sliding {W:g}-s windows; '
             f'black = template; blue shade = continuously above {THR:g} after S' + (f'; orange = dv/v window S+{WIN_A:g}..S+{WIN_B:g} s' if WIN_A is not None else ''), fontsize=9)
fig.tight_layout(); out = f'figures/shelly{F:02d}_coherence_bins{B}_w{W:g}' + (f'_win{WIN_A:g}-{WIN_B:g}' if WIN_A is not None else '') + '.png'; fig.savefig(out, dpi=100); print(out)
Rr = pd.DataFrame(rows); Rr.to_csv(f'data/sci/ducellier/timelapse/coherence_shelly{F:02d}_bins{B}.csv', index=False)
print(Rr.round(2).to_string(index=False)); print(Rr[['cc_0_3', 'cc_3_6', 'cc_6_10', 'coherent_until']].median().round(2))
