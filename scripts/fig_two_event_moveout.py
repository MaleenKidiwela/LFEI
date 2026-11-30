#!/usr/bin/env python3
"""Overlay the moveout of two events of a repeater family and measure the change.
Left: record section, Z 2-8 Hz, both events origin-aligned (catalog origin = 0), sorted by hypocentral distance.
Middle: zoom on P (Z) and S (best horizontal) at each station, event B shifted by the median P delay (one constant =
origin-time difference) so that remaining station-to-station differences are visible; label = measured P and S delay
minus that constant (ms).
Right: measured P and S delay (B minus A, ms; direct.parquet, 2-8 Hz) vs hypocentral distance and vs azimuth.
Usage: python -I scripts/fig_two_event_moveout.py <idxA> <idxB> -> figures/moveout_<dateA>_<dateB>.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
R = '/home/seismic/LFE'; A = f'{R}/data/sci/repeaters_2008_2026'
ia, ib = int(sys.argv[1]), int(sys.argv[2])
SR, PRE = 100.0, 10.0
C = pd.read_csv(f'{A}/clusters.csv')
ea, eb = C.loc[ia], C.loc[ib]
M = np.load(f'{A}/arrays/meta.npz'); stas = list(M['sta']); scale = M['scale']
T = np.load(f'{A}/tt3d.npz', allow_pickle=True)
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
lat0, lon0, z0 = ea.Latitude, ea.Longitude, ea.depth
st['hypo'] = np.hypot(np.hypot((st.lat - lat0) * 111.2, (st.lon - lon0) * 111.2 * np.cos(np.radians(lat0))), z0)
st['az'] = np.degrees(np.arctan2((st.lon - lon0) * np.cos(np.radians(lat0)), st.lat - lat0)) % 360
i, j, sgn = (ia, ib, 1) if ia < ib else (ib, ia, -1)
D = pd.read_parquet(f'{R}/data/sci/repeater_delays/direct.parquet', filters=[('i', '==', i), ('j', '==', j), ('band', '==', '2-8')])
D = D[~D.edge]; D['d'] = sgn * D.delay_ms
P = D[(D.phase == 'P') & (D.comp == 0)].set_index('sta')[['d', 'cc']]
S = D[(D.phase == 'S') & (D.comp > 0) & (D.cc >= 0.9)].groupby('sta').d.median()
Scc = D[(D.phase == 'S') & (D.comp > 0)].groupby('sta').cc.max()
good = P[P.cc >= 0.9]
o = good.d.median()
sos = butter(4, (2, 8), btype='band', fs=SR, output='sos')


def wav(e, s):
    X = np.load(f'{A}/arrays/{s}.npy', mmap_mode='r')[e].astype(np.float32)
    if np.isfinite(X).mean() < 0.98 or np.nanmax(np.abs(X)) == 0: return None
    return sosfiltfilt(sos, np.nan_to_num(X), axis=-1)


rows = []
for s in stas:
    wa, wb = wav(ia, s), wav(ib, s)
    if wa is None or wb is None: continue
    rows.append((s, wa, wb))
rows.sort(key=lambda r: st.hypo[r[0]])
t = np.arange(rows[0][1].shape[1]) / SR - PRE
fig = plt.figure(figsize=(18, 11))
a = fig.add_axes([0.07, 0.06, 0.33, 0.88]); bP = fig.add_axes([0.44, 0.06, 0.13, 0.88]); bS = fig.add_axes([0.58, 0.06, 0.13, 0.88])
cA, cB = 'k', '#d1495b'
lab = []
for k, (s, wa, wb) in enumerate(rows):
    w = (t > 0) & (t < 40)
    a.plot(t[w], k + 0.45 * wa[0, w] / np.abs(wa[0, w]).max(), color=cA, lw=0.4)
    a.plot(t[w], k + 0.45 * wb[0, w] / np.abs(wb[0, w]).max(), color=cB, lw=0.4, alpha=0.8)
    tp, ts = T['tp'][ia, stas.index(s)], T['ts'][ia, stas.index(s)]
    sh = int(round(o / 1000 * SR))
    hc = 1 + int(np.argmax([np.abs(wa[1]).max(), np.abs(wa[2]).max()])) if wa.shape[0] > 1 and np.abs(wa[1:]).max() > 0 else 0
    for ax_, ph, tt0, comp, w0, w1 in ((bP, 'P', tp, 0, -0.5, 1.0), (bS, 'S', ts, hc, -0.7, 1.5)):
        q = (t > tt0 + w0) & (t < tt0 + w1)
        ya = wa[comp, q]; yb = wb[comp, np.flatnonzero(q) + sh] if comp < wb.shape[0] else None
        ax_.plot(t[q] - tt0, k + 0.45 * ya / (np.abs(ya).max() + 1e-12), color=cA, lw=0.6)
        if yb is not None: ax_.plot(t[q] - tt0, k + 0.45 * yb / (np.abs(yb).max() + 1e-12), color=cB, lw=0.6)
        if ph == 'P' and s in P.index:
            ax_.annotate(f'{P.d[s] - o:+.0f} (cc {P.cc[s]:.2f})', (w1, k), fontsize=6, va='center', annotation_clip=False)
        if ph == 'S':
            txt = f'{S[s] - o:+.0f}' if s in S.index else (f'cc {Scc[s]:.2f}' if s in Scc.index else '')
            ax_.annotate(txt, (w1, k), fontsize=6, va='center', annotation_clip=False)
    lab.append(f'{s.split(".")[1]} {st.hypo[s]:.0f} km az {st.az[s]:.0f}')
for ax_ in (a, bP, bS):
    ax_.set_ylim(len(rows) - 0.4, -0.6); ax_.set_yticks(range(len(rows)))
a.set_yticklabels(lab, fontsize=7); bP.set_yticklabels([]); bS.set_yticklabels([])
a.set_xlim(0, 40); a.set_xlabel('s after catalog origin time')
a.set_title(f'black {ea.Time[:10]} M{ea.Magnitude}, red {eb.Time[:10]} M{eb.Magnitude}: Z 2-8 Hz, origin-aligned', fontsize=9)
bP.set_title(f'P (Z), red shifted by {o:+.0f} ms\nlabel: P change - {o:.0f} ms', fontsize=8); bP.set_xlabel('s after predicted P')
bS.set_title(f'S (horizontal), same shift\nlabel: S change - {o:.0f} ms', fontsize=8); bS.set_xlabel('s after predicted S')
c1 = fig.add_axes([0.76, 0.56, 0.22, 0.36]); c2 = fig.add_axes([0.76, 0.08, 0.22, 0.36])
Pg = good.join(st, how='left'); Sg = S.rename('d').to_frame().join(st, how='left')
for c, xv, xl in ((c1, 'hypo', 'hypocentral distance (km)'), (c2, 'az', 'azimuth (deg)')):
    c.plot(Pg[xv], Pg.d - o, 'o', color='#1f6fb4', ms=5, label='P')
    c.plot(Sg[xv], Sg.d - o, 's', color='#d1495b', ms=5, label='S')
    for s in Pg.index:
        if abs(Pg.d[s] - o) > 5: c.annotate(s.split('.')[1], (Pg[xv][s], Pg.d[s] - o), fontsize=6)
    c.axhline(0, color='k', lw=0.5); c.set_xlabel(xl); c.set_ylabel(f'delay change - {o:.0f} ms (ms)')
c1.legend(fontsize=8); c1.set_title(f'measured changes (CC >= 0.9): P {len(Pg)} stations, S {len(Sg)}', fontsize=9)
fig.savefig(f'{R}/figures/moveout_{ea.Time[:10]}_{eb.Time[:10]}.png', dpi=110)
print(f'origin-time difference (median P delay) {o:.1f} ms')
out = pd.DataFrame({'hypo': st.hypo, 'az': st.az, 'P': P.d - o, 'Pcc': P.cc, 'S': S - o}).dropna(subset=['P']).sort_values('hypo')
print(out.round(1).to_string())
