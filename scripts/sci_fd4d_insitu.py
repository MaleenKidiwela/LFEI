#!/usr/bin/env python3
"""Ferndale Vp/Vs, step D (plans/ferndale_timelapse_vpvs_plan_v2.md): in-situ Vp/Vs (Lin & Shearer 2007) per source box x epoch.
For event pairs within 2 km (hypoDD relocations) in the same box and epoch, at stations with P and S picks for both events (>= 4):
dtP_k = tP_i,k - tP_j,k, dtS_k likewise; demeaned over stations (removes the origin-time difference). Vp/Vs = slope of dtS vs dtP over
all pairs and stations, robust total least squares (iteratively reweighted, Huber on orthogonal residuals). Uncertainty: bootstrap
over events (pairs rebuilt). Picks: NCEDC catalogue picks (data/sci/ferndale_hypodd/run/pick_table.csv), <= 100 km.
Outputs data/sci/ferndale_4d/insitu_vpvs.csv."""
import sys, numpy as np, pandas as pd
from itertools import combinations
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())   # xy()
EP = [('E1a', '2014-01-01', '2019-01-01'), ('E1b', '2019-01-01', '2021-12-20 20:10'), ('E2', '2021-12-20 20:10', '2022-12-20 10:34'),
      ('E3a', '2022-12-20 10:34', '2023-01-19 10:34'), ('E3b', '2023-01-19 10:34', '2024-12-05 18:44'), ('E5', '2024-12-05 18:44', '2027-01-01')]
BLK = {'slip_patch': dict(x=(0, 16), y=(-2, 2), z=(14, 22)), 'interseismic_box': dict(x=(5, 10), y=(-7, -4), z=(17, 20)),
       'fortuna_box': dict(x=(26, 31), y=(-2, 2), z=(16, 20)), 'deep_band': dict(x=(-15, 20), y=(-12, -3), z=(22, 28)),
       'hypocentre_west': dict(x=(-6, 3), y=(-2, 2), z=(15, 21))}
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19]); R['x'], R['y'] = xy(R.lat, R.lon)
R['ep'] = None
for n, a, b in EP:
    R.loc[(R.t >= a) & (R.t < b), 'ep'] = n
pk = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run/pick_table.csv', usecols=['event_id', 'code', 'phase', 'pick_time', 'dist_km', 'w'])
pk = pk[pk.dist_km <= 100]; pk['ta'] = pd.to_datetime(pk.pick_time).astype('int64') / 1e9
T = pk.pivot_table(index=['event_id', 'code'], columns='phase', values='ta', aggfunc='first').dropna()     # events x stations with P and S
T = T.reset_index(); TP = T.pivot(index='event_id', columns='code', values='P'); TS = T.pivot(index='event_id', columns='code', values='S')
E3 = {r.id: np.array([(r.lon - EPI[1]) * KX, (r.lat - EPI[0]) * KY, r.depth]) for r in R.itertuples()}


def pairs_points(ids):
    ids = [i for i in ids if i in TP.index]; X, Y, W = [], [], []
    for i, j in combinations(ids, 2):
        if np.linalg.norm(E3[i] - E3[j]) > 2.0:
            continue
        m = TP.loc[i].notna() & TP.loc[j].notna() & TS.loc[i].notna() & TS.loc[j].notna()
        if m.sum() < 4:
            continue
        dp = (TP.loc[i, m] - TP.loc[j, m]).values; ds = (TS.loc[i, m] - TS.loc[j, m]).values
        dp, ds = dp - dp.mean(), ds - ds.mean()
        ok = (np.abs(dp) < 1.0) & (np.abs(ds) < 1.5); X.append(dp[ok]); Y.append(ds[ok])
    if not X:
        return np.array([]), np.array([])
    return np.concatenate(X), np.concatenate(Y)


def rtls(x, y, it=20):
    """robust total least squares slope through the origin (data are demeaned)"""
    w = np.ones_like(x)
    for _ in range(it):
        C = np.cov(np.c_[x, y].T, aweights=w, bias=True) + np.outer([x @ w, y @ w], [x @ w, y @ w]) * 0
        M = np.array([[np.sum(w * x * x), np.sum(w * x * y)], [np.sum(w * x * y), np.sum(w * y * y)]])
        ev, V = np.linalg.eigh(M); v = V[:, 1]; k = v[1] / v[0]
        r = (y - k * x) / np.sqrt(1 + k * k); s = 1.4826 * np.median(np.abs(r)) + 1e-6; c = 1.5 * s
        w = np.where(np.abs(r) <= c, 1.0, c / np.abs(r))
    return k


rng = np.random.default_rng(0); rows = []
for b, c in BLK.items():
    inb = R[R.x.between(*c['x']) & R.y.between(*c['y']) & R.depth.between(*c['z'])]
    for ep in ['E1'] + [e[0] for e in EP]:
        g = inb[inb.ep.isin(['E1a', 'E1b'])] if ep == 'E1' else inb[inb.ep == ep]
        ids = g.id.tolist()
        if len(ids) < 5:
            rows.append((b, ep, len(ids), 0, np.nan, np.nan, np.nan)); continue
        x, y = pairs_points(ids)
        if len(x) < 30:
            rows.append((b, ep, len(ids), len(x), np.nan, np.nan, np.nan)); continue
        k = rtls(x, y); bs = []
        for _ in range(200):
            xb, yb = pairs_points(list(rng.choice(ids, len(ids))))
            if len(xb) >= 30:
                bs.append(rtls(xb, yb))
        rows.append((b, ep, len(ids), len(x), k, np.percentile(bs, 2.5) if bs else np.nan, np.percentile(bs, 97.5) if bs else np.nan))
        print(f'{b:18s} {ep:4s} events {len(ids):4d} points {len(x):6d}  Vp/Vs {k:.3f}  [{rows[-1][5]:.3f}, {rows[-1][6]:.3f}]', flush=True)
Q = pd.DataFrame(rows, columns=['block', 'epoch', 'n_events', 'n_points', 'vpvs', 'lo95', 'hi95'])
Q.to_csv(f'{R0}/data/sci/ferndale_4d/insitu_vpvs.csv', index=False)
