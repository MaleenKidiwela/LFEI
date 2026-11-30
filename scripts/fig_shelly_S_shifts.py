#!/usr/bin/env python
"""S-wave timing shift (aligned run: lag of each 60-day stack's S packet vs the all-time stack, +ve = later) per Shelly family:
thin lines = each station (channels averaged), thick = median over stations (= the part common to the family's paths:
catalogue timing + source-side), red dashed = mainshocks.
Usage: python -I scripts/fig_shelly_S_shifts.py [BINS=60] [tag=tau3-7]"""
import sys, glob, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = sys.argv[1] if len(sys.argv) > 1 else '60'; TAG = sys.argv[2] if len(sys.argv) > 2 else 'tau3-7'
Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
fams = sorted({int(re.search(r'shelly(\d+)_', f).group(1)) for f in glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly*_bins{B}_ALL_{TAG}_[A-Z0-9]*.csv')})
nc = 5; nr = int(np.ceil(len(fams) / nc)); fig, axs = plt.subplots(nr, nc, figsize=(20, 2.6 * nr), sharex=True, sharey=True); axs = axs.ravel()
rows = []
for a, F in zip(axs, fams):
    st = {}
    for f in glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins{B}_ALL_{TAG}_[A-Z0-9]*.csv'):
        s = re.search(rf'{TAG}_([A-Z0-9]+)\.csv$', f).group(1); D = pd.read_csv(f, parse_dates=['date']).set_index('date')
        c = [x for x in D.columns if x.endswith('_Sshift_ms')]
        if c: st[s] = D[c].mean(axis=1)
    if not st: a.axis('off'); continue
    T = pd.DataFrame(st); T = T - T.median()          # each station relative to its own median
    for s in T.columns: a.plot(T.index, T[s], lw=0.5, alpha=0.5)
    med = T.median(1); a.plot(med.index, med, 'k', lw=1.6)
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.8)
    a.axhline(0, color='0.5', lw=0.4); a.grid(alpha=0.3); a.set_ylim(-25, 25)
    a.set_title(f'family {F}: {T.shape[1]} stations; median sd {med.std():.1f} ms', fontsize=8)
    rows.append(dict(family=F, n_sta=T.shape[1], median_sd_ms=med.std(), station_sd_ms=float(np.nanmedian(T.std()))))
for a in axs[len(fams):]: a.axis('off')
for a in axs[::nc]: a.set_ylabel('S shift (ms)', fontsize=8)
fig.suptitle(f'S-wave timing shift of each {B}-day stack vs the all-time stack (aligned run, +ve = later); thin = stations, thick = median over stations; red = 2021, 2022, M7 2024', fontsize=10)
fig.tight_layout(); out = f'figures/shelly_S_shifts_bins{B}_{TAG}.png'; fig.savefig(out, dpi=100); print(out)
print(pd.DataFrame(rows).round(1).to_string(index=False))
