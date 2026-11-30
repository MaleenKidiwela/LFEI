#!/usr/bin/env python
"""Plot the template waveforms (per station-channel) of one Ducellier family, as used in our matched-filter scan.
Templates are the authors' pickles, loaded with the whitelist unpickler (sci_ducellier_safe_pickle.load).
Usage: python -I scripts/fig_ducellier_templates.py <template_id>"""
import sys, glob, os
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sci_ducellier_safe_pickle import load as safe_load
import sci_ducellier_mf as MF
tpl = sys.argv[1]
fam = MF.families(); row = fam[fam.template == tpl].iloc[0]
stas = row.stations.split(',')
T = MF.load_templates(tpl, stas)
keys = sorted(T, key=lambda k: (k.split('_')[0], k.split('_')[1][-1]))
fig, ax = plt.subplots(figsize=(11, 0.33 * len(keys) + 1.5))
for n, k in enumerate(keys):
    tr, ang = T[k]
    x = tr.data.astype(float); x = x / (np.abs(x).max() + 1e-20)
    t = np.arange(len(x)) / tr.stats.sampling_rate
    ax.plot(t, -n + 0.45 * x, 'k-', lw=0.7)
    ax.text(-0.5, -n, k.replace('_', ' '), ha='right', va='center', fontsize=7, family='monospace')
ax.set_yticks([]); ax.set_xlabel(f'time in template window (s); sampling {tr.stats.sampling_rate:g} Hz')
ax.set_xlim(-6, t[-1] + 0.5)
fs = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str}).set_index('template')
info = fs.loc[tpl] if tpl in fs.index else None
ttl = f'Ducellier family {info.fam if info is not None else "?"}: template {tpl}, {len(keys)} channels on {len(stas)} stations, threshold {row.thr_perm}'
if info is not None: ttl += f'\n{info.lat:.2f}N {info.lon:.2f}E, {info.depth:.1f} km; {int(info.n)} catalogue detections 2004-2011'
ax.set_title(ttl, fontsize=9); fig.tight_layout()
out = f'figures/ducellier_template_{tpl}.png'; fig.savefig(out, dpi=130); print(out, len(keys), 'channels; npts', len(x), 'sr', tr.stats.sampling_rate, 'filter/meta:', {k: v for k, v in tr.stats.items() if k in ('network', 'station', 'channel', 'starttime')})

# ---- S (and P) arrival estimate: envelope peak per channel vs predicted travel time with one fitted origin offset
from scipy.signal import hilbert
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
ST = pd.read_csv(f"{REPO}/data/Ducellier/stations_permanent.txt", sep=r"\s+", header=None,
                 names=["station", "network", "channels", "location", "server", "lat", "lon", "on", "off", "dt"]).drop_duplicates("station").set_index("station")
VP, VS = 6.2, 3.6   # simple average crustal velocities for a ~35 km source (rough)
rows = []
for k in keys:
    tr, ang = T[k]; sta = k.split('_')[0]
    x = tr.data.astype(float); env = np.abs(hilbert(x)); env = np.convolve(env, np.ones(11) / 11, mode='same')
    tpk = np.argmax(env) / tr.stats.sampling_rate
    la, lo = ST.loc[sta, ['lat', 'lon']]
    r = np.hypot(111.2 * (la - info.lat), 111.2 * np.cos(np.radians(info.lat)) * (lo - info.lon)); hyp = np.hypot(r, info.depth)
    rows.append(dict(ch=k, sta=sta, epi_km=r, tS=hyp / VS, tP=hyp / VP, t_envmax=tpk, peak_ratio=env.max() / np.median(env)))
A = pd.DataFrame(rows)
good = A.peak_ratio > 3   # channels with a clear envelope peak
t0 = float(np.median(A.t_envmax[good] - A.tS[good]))   # window time of origin
A['S_pred'] = A.tS + t0; A['P_pred'] = A.tP + t0; A['resid'] = A.t_envmax - A.S_pred
print(f'fitted origin offset t0 = {t0:.2f} s (window time of origin); channels with clear peak: {good.sum()}/{len(A)}')
print(A[['ch', 'epi_km', 'P_pred', 'S_pred', 't_envmax', 'resid', 'peak_ratio']].round(2).to_string(index=False))
fig2, ax2 = plt.subplots(figsize=(11, 0.33 * len(keys) + 1.5))
for n, k in enumerate(keys):
    tr, ang = T[k]; x = tr.data.astype(float); x = x / (np.abs(x).max() + 1e-20); t = np.arange(len(x)) / tr.stats.sampling_rate
    ax2.plot(t, -n + 0.45 * x, 'k-', lw=0.7)
    a = A[A.ch == k].iloc[0]
    ax2.plot([a.S_pred] * 2, [-n - 0.45, -n + 0.45], 'r-', lw=2); ax2.plot([a.P_pred] * 2, [-n - 0.45, -n + 0.45], 'b-', lw=1.5)
    ax2.plot(a.t_envmax, -n, 'o', mfc='none', mec='orange', ms=7)
    ax2.text(-0.5, -n, f"{k.replace('_', ' ')} {a.epi_km:.0f} km", ha='right', va='center', fontsize=7, family='monospace')
ax2.set_yticks([]); ax2.set_xlim(-9, 40.5); ax2.set_xlabel('time in template window (s)')
ax2.set_title(f'Family {info.fam} template {tpl}: blue = predicted P, red = predicted S (Vp {VP}, Vs {VS} km/s, origin at {t0:.1f} s fitted), '
              f'orange = envelope maximum', fontsize=8.5)
fig2.tight_layout(); fig2.savefig(f'figures/ducellier_template_{tpl}_SP.png', dpi=130)
