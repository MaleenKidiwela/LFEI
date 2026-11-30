#!/usr/bin/env python3
"""Method figure: align two events of a family on P, then see how S moves relative to P.
Row of stations (sorted by azimuth): top = P (Z) overlay after one constant shift (median P delay = origin-time
difference); bottom = S (best horizontal) with the SAME shift -> any S offset is the change in S-P.
Right: leftover P and S (ms) vs azimuth, with the prediction of a best-fit source shift (origin time + dx,dy,dz from
the 3-D model gradients, stations flagged as bad excluded).
Usage: python -I scripts/fig_p_align_s_check.py <idxA> <idxB> [--bad NET.STA ...]
-> figures/p_align_s_check_<dateA>_<dateB>.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
R = '/home/seismic/LFE'; A = f'{R}/data/sci/repeaters_2008_2026'
args = sys.argv[1:]
bad = args[args.index('--bad') + 1:] if '--bad' in args else []
ia, ib = int(args[0]), int(args[1])
SR, PRE = 100.0, 10.0
C = pd.read_csv(f'{A}/clusters.csv'); ea, eb = C.loc[ia], C.loc[ib]
M = np.load(f'{A}/arrays/meta.npz'); stas = list(M['sta'])
T = np.load(f'{A}/tt3d.npz', allow_pickle=True)
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
st['az'] = np.degrees(np.arctan2((st.lon - ea.Longitude) * np.cos(np.radians(ea.Latitude)), st.lat - ea.Latitude)) % 360
st['hypo'] = np.hypot(np.hypot((st.lat - ea.Latitude) * 111.2, (st.lon - ea.Longitude) * 111.2 * np.cos(np.radians(ea.Latitude))), ea.depth)
i, j, sgn = (ia, ib, 1) if ia < ib else (ib, ia, -1)
D = pd.read_parquet(f'{R}/data/sci/repeater_delays/direct.parquet', filters=[('i', '==', i), ('j', '==', j), ('band', '==', '2-8')])
D = D[~D.edge & (D.cc >= 0.9)]; D['d'] = sgn * D.delay_ms
P = D[(D.phase == 'P') & (D.comp == 0)].set_index('sta').d
S = D[(D.phase == 'S') & (D.comp > 0)].groupby('sta').d.median()
o = P.drop(bad, errors='ignore').median()
# best-fit source shift (P and S, bad stations excluded)
rows, dat = [], []
for ph, X, g in (('P', P, T['gp']), ('S', S, T['gs'])):
    for s, v in X.items():
        if s in bad: continue
        rows.append(np.r_[1.0, g[ia, stas.index(s)]]); dat.append(v)
m, *_ = np.linalg.lstsq(np.array(rows), np.array(dat), rcond=None)
pred = lambda s, g: m[0] + g[ia, stas.index(s)] @ m[1:]
sos = butter(4, (2, 8), btype='band', fs=SR, output='sos')
show = [s for s in st.loc[[s for s in P.index]].sort_values('az').index]
fig = plt.figure(figsize=(17, 8.5))
n = len(show); W = 0.62 / n
t = np.arange(7000) / SR - PRE
for k, s in enumerate(show):
    Xa = sosfiltfilt(sos, np.nan_to_num(np.load(f'{A}/arrays/{s}.npy', mmap_mode='r')[ia].astype(np.float32)), axis=-1)
    Xb = sosfiltfilt(sos, np.nan_to_num(np.load(f'{A}/arrays/{s}.npy', mmap_mode='r')[ib].astype(np.float32)), axis=-1)
    hc = 1 + int(np.argmax([np.abs(Xa[1]).max(), np.abs(Xa[2]).max()])) if Xa.shape[0] == 3 else 0
    for r_, (ph, comp, tt0, X) in enumerate((('P', 0, T['tp'][ia, stas.index(s)], P), ('S', hc, T['ts'][ia, stas.index(s)], S))):
        ax = fig.add_axes([0.04 + k * W, 0.52 - r_ * 0.46, W * 0.92, 0.35])
        q = (t > tt0 - 0.3) & (t < tt0 + 0.7)
        ya = Xa[comp, q]; yb = np.interp(t[q] + o / 1000, t, Xb[comp])
        ax.plot((t[q] - tt0) * 1000, ya / np.abs(ya).max(), 'k', lw=1.2, label=ea.Time[:10])
        ax.plot((t[q] - tt0) * 1000, yb / np.abs(yb).max(), color='#d1495b', lw=1.2, label=f'{eb.Time[:10]} shifted {-o:+.0f} ms')
        txt = f'{X[s] - o:+.0f} ms' if s in X.index else 'no CC>=0.9'
        ax.set_title(f'{s.split(".")[1]} {ph} ({"ZNE"[comp]})  az {st.az[s]:.0f}°, {st.hypo[s]:.0f} km\nleftover {txt}' + ('  [bad sta]' if s in bad else ''),
                     fontsize=8, color='0.5' if s in bad else 'k')
        ax.set_yticks([]); ax.set_xlabel('ms', fontsize=7); ax.tick_params(labelsize=7)
        if k == 0 and r_ == 0: ax.legend(fontsize=7, loc='lower left')
        if k == 0: ax.set_ylabel(f'{ph} wave', fontsize=10)
c = fig.add_axes([0.72, 0.12, 0.26, 0.76])
for s in show:
    for ph, X, g, col, mk in (('P', P, T['gp'], '#1f6fb4', 'o'), ('S', S, T['gs'], '#d1495b', 's')):
        if s not in X.index: continue
        c.plot(st.az[s], X[s] - o, mk, color=col, ms=8, mfc=('none' if s in bad else col))
        c.plot(st.az[s], pred(s, g) - o, 'x', color=col, ms=9, mew=2)
    c.annotate(s.split('.')[1], (st.az[s], P[s] - o), fontsize=7, xytext=(4, 3), textcoords='offset points')
c.plot([], [], 'o', color='#1f6fb4', label='P measured'); c.plot([], [], 's', color='#d1495b', label='S measured (= change in S-P)')
c.plot([], [], 'kx', label=f'predicted by source shift {m[1]:.0f} m E, {m[2]:.0f} m N, {m[3]:.0f} m down')
c.plot([], [], 'o', mfc='none', color='0.4', label='excluded (bad station)')
c.axhline(0, color='k', lw=0.6); c.set_xlabel('station azimuth from family (deg)'); c.set_ylabel(f'leftover after aligning on P ({-o:+.0f} ms) [ms]')
c.legend(fontsize=7, loc='lower left'); c.set_title('leftovers vs azimuth: pattern = source location,\nnot travel-time change', fontsize=9)
fig.suptitle(f'Align on P, then check S: {ea.Time[:10]} M{ea.Magnitude} (black) vs {eb.Time[:10]} M{eb.Magnitude} (red), 2-8 Hz, 0 = predicted arrival',
             fontsize=11, y=0.99)
fig.savefig(f'{R}/figures/p_align_s_check_{ea.Time[:10]}_{eb.Time[:10]}.png', dpi=110)
print('o', round(o, 1), 'fit', m.round(1))
