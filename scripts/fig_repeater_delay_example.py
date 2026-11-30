#!/usr/bin/env python3
"""Example: one long-lived offshore repeater family, event delays vs time at 4 stations (P, S direct 2-8 Hz after removing
per-pair source shift (dx,dy,dz,dt0) with Furlong 3-D gradients; coda dv/v), with nearby-quake dates (PGV >= 1 cm/s at
>= 5 stations). Exploratory sanity figure (plan step 5d), not the inversion.
Event delays from pair values by closure least squares (tau_j - tau_i = d_ij, sum tau = 0, Huber IRLS).
Output figures/repeater_delay_example.png  [+ cluster id via argv[1]]"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = '/home/seismic/LFE'
D = f'{R}/data/sci/repeater_delays'


def huber_ls(A, y, it=8):
    w = np.ones(len(y))
    for _ in range(it):
        m = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        r = y - A @ m
        s = 1.4826 * np.median(np.abs(r)) + 1e-3
        w = np.sqrt(np.minimum(1, 1.5 * s / np.maximum(np.abs(r), 1e-9)))
    return m, r


def closure(pairs, val, n):
    """pairs (i,j) local indices; returns tau (n,), NaN for unconnected events."""
    A = np.zeros((len(pairs) + 1, n))
    A[np.arange(len(pairs)), pairs[:, 1]] = 1
    A[np.arange(len(pairs)), pairs[:, 0]] = -1
    A[-1] = 1
    m, _ = huber_ls(A, np.r_[val, 0])
    used = np.zeros(n, bool); used[pairs.ravel()] = True
    m[~used] = np.nan
    return m


def main():
    C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
    C['t'] = pd.to_datetime(C.Time)
    C = C.sort_values('t').reset_index(drop=True)          # catalog order = array index
    d = pd.read_parquet(f'{D}/direct.parquet')
    d = d[(d.cc >= 0.9) & (~d.edge) & (d.band == '2-8')]
    if len(sys.argv) > 1:
        cid = int(sys.argv[1])
    else:   # longest-lived offshore fixed_95 family with the most events
        g = C[C.fixed_95 >= 0].groupby('fixed_95').agg(n=('t', 'size'), span=('t', lambda x: (x.max() - x.min()).days / 365.25),
                                                      lon=('Longitude', 'median'))
        g = g[(g.lon < -124.3) & (g.span > 12)]
        cid = g.sort_values('n').index[-1]
    ev = np.flatnonzero(C.fixed_95.values == cid)
    loc = {e: k for k, e in enumerate(ev)}
    q = d[d.i.isin(ev) & d.j.isin(ev)].copy()
    T = np.load(f'{R}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True)   # our own file
    col = {s: k for k, s in enumerate(T['sta'])}
    k = q.sta.map(col).values
    q[['gx', 'gy', 'gz']] = np.where((q.phase == 'P').values[:, None], T['gp'][q.i.values, k], T['gs'][q.i.values, k])
    out = []
    for _, p in q.groupby(['i', 'j']):
        if p.sta.nunique() < 5:
            continue
        m, r = huber_ls(np.c_[p[['gx', 'gy', 'gz']].values, np.ones(len(p))], p.delay_ms.values)
        out.append(p.assign(r=r))
    q = pd.concat(out)
    co = pd.read_parquet(f'{D}/coda_fit.parquet')
    co = co[co.i.isin(ev) & co.j.isin(ev)]
    # 4 stations with most pairs (P+S)
    stas = q.groupby('sta').size().sort_values().index[-4:][::-1]
    qk = pd.read_csv(f'{R}/data/sci/quake_steps/quake_candidates.csv')
    qk = qk[qk.n_sta_pgv_ge_1 >= 5]
    qt = pd.to_datetime(qk.time).dt.tz_localize(None)
    t = C.t.values[ev]
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    cols = plt.cm.tab10.colors
    for a, (ph, lab) in zip(ax, [('P', 'P delay (ms), source-corrected'), ('S', 'S delay (ms), source-corrected'),
                                 ('coda', 'coda dv/v (%)')]):
        for c_, s in enumerate(stas):
            if ph == 'coda':
                x = co[co.sta == s].groupby(['i', 'j']).dvv_pct.median().reset_index()
                v = x.dvv_pct.values
            else:
                x = q[(q.sta == s) & (q.phase == ph)].groupby(['i', 'j']).r.median().reset_index()
                v = x.r.values
            if len(x) < 3:
                continue
            pr = np.c_[x.i.map(loc).values, x.j.map(loc).values]
            tau = closure(pr, v, len(ev))
            ok = np.isfinite(tau)
            a.plot(t[ok], tau[ok] + 0 * c_, 'o-', ms=4, lw=0.8, color=cols[c_], label=f'{s} ({len(x)} pairs)')
        for tq in qt:
            a.axvline(tq, color='0.6', lw=0.8, ls='--', zorder=0)
        a.axhline(0, color='k', lw=0.5)
        a.set_ylabel(lab)
        a.legend(fontsize=7, ncol=4, loc='upper left')
    r0 = C.iloc[ev[0]]
    ax[0].set_title(f'Repeater family fixed_95 #{cid}: {len(ev)} events {str(t[0])[:4]}-{str(t[-1])[:4]}, '
                    f'{r0.Latitude:.3f}N {r0.Longitude:.3f}E, {np.median(C.depth.values[ev]):.1f} km; '
                    'dashed = PGV>=1 cm/s at >=5 stations', fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{R}/figures/repeater_delay_example.png', dpi=150)
    for s in stas:
        x = q[q.sta == s]
        print(s, 'P/S resid MAD ms', x[x.phase == 'P'].r.abs().median().round(2), x[x.phase == 'S'].r.abs().median().round(2))
    print('cluster', cid, len(ev), 'events')


if __name__ == '__main__':
    main()
