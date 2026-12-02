#!/usr/bin/env python
"""(2026-12-01) Measured PGV over time at each station <= 30 km from the 2014 Fortuna swarm, one row per station,
from data/sci/pgv_2014/pgv_measured.csv (scripts/sci_pgv_2014.py). One point per catalogue earthquake (and teleseism) per station;
the lower envelope is the selection floor / catalogue completeness, not quiet ground.
Surface stations: larger horizontal; B045: borehole (~218 m) horizontal; KCR: vertical only.
Up-triangles = clipped (lower bound); faint down-triangles = below noise (upper bound); diamonds = teleseisms (0.01-1 Hz).
Stations BJES, KNEE, RBOW were not installed in 2013-15. Output figures/fortuna2014_pgv_timeseries.png
(2026-12-01: --ep 2014|2016|2022 for the three figure windows -> figures/pgv_timeseries_{EP}.png)"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
EP = sys.argv[sys.argv.index('--ep') + 1] if '--ep' in sys.argv else '2014'
P = pd.read_csv(f'{R0}/data/sci/pgv_{EP}/pgv_measured.csv')
P['t'] = pd.to_datetime(P.time).dt.tz_localize(None)
last = P.t.max()
# windows, centres and event lines as fig_paper_fortuna2014.py --ep
CFG = {'2014': dict(T=('2013-09-01', '2015-03-01'), C=(40.586, -124.086), name='the 2014 Fortuna swarm',
                    L=[('2014-03-02', 'swarm starts', '#5e3c99', ':'), ('2014-03-10 05:18', 'offshore M6.8', '#c0392b', '--')]),
       '2016': dict(T=('2015-05-22', '2016-11-22'), C=(40.50, -124.30), name='the 2015-16 swarm',
                    L=[('2015-12-19', 'swarm starts', '#5e3c99', ':'), ('2016-02-20', 'main burst', '#c0392b', '--')]),
       '2022': dict(T=('2022-03-20', '2023-09-20'), C=(40.525, -124.423), name='the 2022 M6.4 epicentre',
                    L=[('2022-12-20 10:34', 'M6.4', '#c0392b', '--')])}[EP]
COLS = ['#d95f02', '#7570b3', '#1b9e77', '#e7298a', '#66a61e', '#a6761d', '#1f78b4']
inv_xy = pd.read_csv(f'{R0}/data/sci/repeater_stations/final_stations.csv').set_index('station')
kx = 111.195 * np.cos(np.radians(40.5))
BHD = {'B045': 218, 'B046': 188, 'B047': 175, 'B932': 412}   # sensor depth (m), NCEDC channel metadata
STY = []
for k, sid in enumerate(dict.fromkeys(P.sta)):
    la, lo = inv_xy.lat[sid], inv_xy.lon[sid]
    d = np.hypot((lo - CFG['C'][1]) * kx, (la - CFG['C'][0]) * 111.195)
    s_ = sid.split('.')[1]
    lab = f'{s_}, {d:.0f} km' + (f'\n(borehole {BHD[s_]} m)' if sid.startswith('PB.') else '\n(vertical only)' if s_ in ('KCR', 'KCO') else '')
    STY.append((sid, '#444444' if sid.startswith('PB.') else '#999999' if s_ in ('KCR', 'KCO') else COLS[k % 7], lab, d))
STY.sort(key=lambda x: (x[0].startswith('PB.') or x[0].split('.')[1] in ('KCR', 'KCO'), x[3]))
fig, axs = plt.subplots(len(STY), 1, figsize=(13, 2 * len(STY)), sharex=True, gridspec_kw=dict(hspace=0.08))
for ax, (sid, c, lab, _) in zip(axs, STY):
    q = P[(P.sta == sid) & P.pgv.notna()]
    ok = q[q.status == 'ok']; ub = q[q.status.str.startswith('upper')]; lb = q[q.status.str.startswith('lower')]  # noqa: E702
    tele = ok.kind == 'tele'
    ax.scatter(ok.t[~tele], ok.pgv[~tele], s=14, color=c, alpha=0.85, lw=0, zorder=3)
    ax.scatter(ok.t[tele], ok.pgv[tele], s=26, marker='D', facecolor='none', edgecolor=c, lw=0.9, zorder=3)
    ax.scatter(ub.t, ub.pgv, s=9, marker='v', facecolor='none', edgecolor=c, lw=0.5, alpha=0.45, zorder=2)
    ax.scatter(lb.t, lb.pgv, s=45, marker='^', facecolor=c, edgecolor='k', lw=0.6, zorder=4)
    done = []                                    # label only the largest event within 30 days (no overlapping labels)
    for _, e in q[q.pgv >= 0.5].sort_values('pgv', ascending=False).iterrows():
        if any(abs((e.t - t0).days) < 30 for t0 in done):
            continue
        done.append(e.t)
        ax.annotate(f'M{e.mag:.1f}\n{e.pgv:.1f} cm/s', (e.t, e.pgv), xytext=(4, -2), textcoords='offset points', fontsize=7.5,
                    va='top', color='k')
    # shade spans > 45 days with no measurement (station not installed or no continuous data at NCEDC)
    tt = np.sort(np.concatenate(([pd.Timestamp(CFG['T'][0])], q.t.values, [min(last, pd.Timestamp(CFG['T'][1]))])))
    for g0, g1 in zip(tt[:-1], tt[1:]):
        if (g1 - g0) > np.timedelta64(45, 'D'):
            ax.axvspan(g0, g1, color='0.9', zorder=0)
            ax.text(g0 + (g1 - g0) / 2, 3e-3, 'no data', ha='center', fontsize=9, color='0.45')
    ax.set_yscale('log'); ax.set_ylim(1e-5, 200)
    ax.set_yticks([1e-4, 1e-2, 1, 100]); ax.set_yticklabels(['0.0001', '0.01', '1', '100'])
    ax.text(0.005, 0.93, lab, transform=ax.transAxes, fontsize=10, fontweight='bold', color=c, va='top')
    for t_, _, c_, ls_ in CFG['L']:
        ax.axvline(pd.Timestamp(t_), color=c_, ls=ls_, lw=1.2)
    ax.grid(axis='y', color='#e6e6e6', lw=0.7)
    if last < pd.Timestamp(CFG['T'][1]) - pd.Timedelta(days=3):
        ax.axvspan(last, pd.Timestamp(CFG['T'][1]), color='0.93', zorder=0)
for j, (t_, lab_, c_, _) in enumerate(CFG['L']):
    axs[0].text(pd.Timestamp(t_), 1.04, (' ' + lab_) if j == len(CFG['L']) - 1 else (lab_ + ' '), transform=axs[0].get_xaxis_transform(),
                ha='left' if j == len(CFG['L']) - 1 else 'right', fontsize=9, color=c_)
if last < pd.Timestamp(CFG['T'][1]) - pd.Timedelta(days=3):
    axs[len(axs) // 2].text(last + pd.Timedelta(days=10), 1e-3, f'still downloading\n(done to {last:%d %b %Y})', fontsize=10, color='0.4')
axs[len(axs) // 2].set_ylabel('PGV (cm/s), one point per earthquake')
axs[-1].set_xlim(pd.Timestamp(CFG['T'][0]), pd.Timestamp(CFG['T'][1]))
T_ = [pd.Timestamp(x) for x in CFG['T']]
fig.suptitle(f"Measured peak ground velocity at the stations ≤ 30 km from {CFG['name']}, {T_[0]:%b %Y} – {T_[1]:%b %Y}", fontsize=13, fontweight='bold', y=0.93)
fig.text(0.5, 0.905, 'dots = earthquakes, diamonds = distant large quakes, ▲ = clipped (at least this), faint ▽ = below noise',
         ha='center', fontsize=9, color='0.35')
fig.savefig(f'{R0}/figures/pgv_timeseries_{EP}.png', dpi=200, bbox_inches='tight')
