#!/usr/bin/env python
"""P repeatability across time: for every Shelly family and vertical channel, median (over 60-day stacks) of the max cc (within +-0.1 s)
between the stack and the all-time stack in the P window [P-0.5, P+1.5] s (P pick from data/locations/fam<F>_3d_picks.csv). Combined with
pick consistency (S-P within 0.5 s of the S-P vs distance line, p_ratio >= 3). Also a time-lapse image of the P window for family 23.
Usage: python -I scripts/sci_shelly_P_coherence.py"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sh = pd.read_csv('data/families/shelly_family_locations.csv').set_index('idnum'); stc = pd.read_csv('data/stations/candidate_channels_65km_2008_2026.csv').drop_duplicates('sta').set_index('sta')
rows = []
for F in range(1, 28):
    Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins60_ALL.npz'); sr = float(Z['fs']); pk = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv')
    pk['s2'] = pk.sta.str.split('.').str[1]; pk = pk.set_index('s2'); ML = int(0.1 * sr)
    for c in [k for k in Z.files if k.endswith('Z') and not k.endswith('_n') and not k.startswith('S_')]:
        s = c.split('_')[0]
        if s not in pk.index or not np.isfinite(pk.loc[s, 'P']) or s not in stc.index: continue
        ok = Z[c + '_n'] >= 7
        if ok.sum() < 10: continue
        X = Z[c].astype(float)[ok]; X = X / (X.std(1, keepdims=True) + 1e-20); R = X.mean(0)
        P = pk.loc[s, 'P'] + 15.0; i0, i1 = int((P - 0.5) * sr), int((P + 1.5) * sr)
        if i0 - ML < 0: continue
        r = R[i0:i1] - R[i0:i1].mean(); r /= np.linalg.norm(r) + 1e-20; ccs = []
        for x in X:
            best = max(np.dot((lambda a: (a - a.mean()) / (np.linalg.norm(a - a.mean()) + 1e-20))(x[i0 + L:i1 + L]), r) for L in range(-ML, ML + 1))
            ccs.append(best)
        la, lo, z = sh.loc[F, 'lat'], sh.loc[F, 'lon'], sh.loc[F, 'depth_km']
        D = np.sqrt(((stc.loc[s, 'lat'] - la) * 111.2) ** 2 + ((stc.loc[s, 'lon'] - lo) * 111.2 * np.cos(np.radians(la))) ** 2 + z ** 2)
        rows.append(dict(family=F, chan=c, sta=s, D=D, SmP=pk.loc[s, 'S_final'] - pk.loc[s, 'P'], p_ratio=pk.loc[s, 'p_ratio'], P_cc=float(np.median(ccs)), nbins=int(ok.sum())))
    print(F, flush=True)
T = pd.DataFrame(rows); fit = np.polyfit(T.D, T.SmP, 1); T['SmP_resid'] = T.SmP - np.polyval(fit, T.D)
T['pick_ok'] = (T.SmP_resid.abs() <= 0.5) & (T.p_ratio >= 3)
T.to_csv('data/sci/ducellier/timelapse/P_coherence_bins60.csv', index=False)
print(f'{len(T)} vertical channels with a P pick; P_cc median {T.P_cc.median():.2f}')
for thr in (0.5, 0.6, 0.7):
    k = T[(T.P_cc >= thr) & T.pick_ok]; print(f'  pick_ok & P_cc>={thr}: {len(k)} channels; families with >=3 such stations: {(k.groupby("family").sta.nunique() >= 3).sum()}; median stations/family {k.groupby("family").sta.nunique().median()}')
print(T[T.family == 23].sort_values('P_cc', ascending=False)[['chan', 'D', 'SmP_resid', 'p_ratio', 'P_cc', 'pick_ok']].round(2).to_string(index=False))
# time-lapse image of the P window, family 23, top 8 channels by P_cc
Z = np.load('data/sci/ducellier/timelapse/stacks_shelly23_min0_G10_bins60_ALL.npz'); sr = float(Z['fs']); dates = pd.to_datetime(Z['dates'], format='mixed')
pk = pd.read_csv('data/locations/fam23_3d_picks.csv'); pk['s2'] = pk.sta.str.split('.').str[1]; pk = pk.set_index('s2')
top = T[T.family == 23].sort_values('P_cc', ascending=False).head(8)
fig, axs = plt.subplots(1, len(top), figsize=(2.6 * len(top), 9), sharey=True)
for a, r in zip(axs, top.itertuples()):
    X = Z[r.chan].astype(float); ok = Z[r.chan + '_n'] >= 7; P = pk.loc[r.sta, 'P'] + 15.0; t = np.arange(X.shape[1]) / sr - P
    w = (t >= -2) & (t <= 4); A = X[:, w] / (np.abs(X[:, w]).max(1, keepdims=True) + 1e-20); A[~ok] = np.nan
    a.imshow(A, aspect='auto', cmap='seismic', vmin=-1, vmax=1, extent=[-2, 4, len(A) - 0.5, -0.5], interpolation='nearest'); a.axvspan(-0.5, 1.5, color='yellow', alpha=0.15)
    a.set_title(f'{r.chan}\nP cc {r.P_cc:.2f}, S-P resid {r.SmP_resid:+.1f} s', fontsize=8); a.set_xlabel('time after P pick (s)', fontsize=8)
    for q in ('2021-12-20', '2022-12-20', '2024-12-05'): a.axhline(np.searchsorted(dates.values, np.datetime64(q)) - 0.5, color='r', lw=0.8)
tk = np.linspace(0, len(dates) - 1, 9).astype(int); axs[0].set_yticks(tk); axs[0].set_yticklabels([str(dates[k].date()) for k in tk], fontsize=7)
fig.suptitle('Family 23: P window on vertical channels, 60-day stacks (rows oldest at top); yellow = P window P-0.5..P+1.5 s; red = quakes', fontsize=10)
fig.tight_layout(); fig.savefig('figures/shelly23_P_timelapse_bins60.png', dpi=100); print('figures/shelly23_P_timelapse_bins60.png')
