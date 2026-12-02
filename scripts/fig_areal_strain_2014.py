#!/usr/bin/env python
"""(2026-12-01, user: 'areal strain behaviour changed around 2014') Quick look.
(a) GNSS areal strain of every triangle (data/sci/gnss/areal_strain_triangles.csv.gz, scripts/sci_gnss_areal_strain.py),
    60-day median, 2008-2013 linear trend removed (so a rate change after 2014 shows as a bend), triangles with P168 in colour.
(b) month-scale variability (sd of the 60-day median about a 1-yr running mean) per triangle, 2008-2013 vs 2014-2021.
(c) east/north positions of P168 and two neighbours, 2008-2013 trend removed, 60-day median.
Output figures/areal_strain_2014.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
D = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True) * 1e9
G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
G['t'] = pd.to_datetime(G.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
T0, T1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2013-12-31')
QK = [('2010-01-10', 'M6.5'), ('2014-03-10', 'M6.8'), ('2016-12-08', 'M6.6'), ('2021-12-20', 'M6.2'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]


def detr(s):
    s = s.dropna()
    tt = (s.index - T0).days.values / 365.25
    m = (s.index >= T0) & (s.index <= T1)
    return s - np.polyval(np.polyfit(tt[m], s.values[m], 1), tt)


fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 2, width_ratios=[3.2, 1], height_ratios=[1.4, 1, 1], hspace=0.3, wspace=0.18)
a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[1, 0], sharex=a1); a4 = fig.add_subplot(gs[2, 0], sharex=a1)  # noqa: E702
cols = iter(['#d95f02', '#e7298a', '#7570b3', '#1b9e77', '#a6761d'])
var = []
for k in D.columns:
    r = detr(D[k]).rolling('60D', min_periods=30).median()
    p168 = 'P168' in k
    a1.plot(r.index, r.values, color=next(cols) if p168 else '0.7', lw=1.3 if p168 else 0.7, zorder=3 if p168 else 2,
            label=k if p168 else None)
    hp = r - r.rolling('365D', min_periods=180, center=True).mean()
    var.append((k, hp[T0:T1].std(), hp['2014-04-01':'2021-12-01'].std(), p168))
a1.plot([], [], color='0.7', label='other triangles')
a1.set_ylim(-1500, 900)
a1.set_ylabel('areal strain (nanostrain)\n2008-13 trend removed, 60-day median')
a1.legend(loc='lower left', fontsize=8.5, ncol=2)
a1.set_title('(a) Areal strain of every GNSS triangle: a rate change after 2014 would bend away from 0', loc='left', fontsize=11)
for k, s0, s1, p in var:
    a2.plot([0, 1], [s0, s1], '-o', color='#d95f02' if p else '0.6', lw=1.4 if p else 0.8, ms=4)
    if p:
        a2.text(1.05, s1, k, fontsize=7.5, va='center', color='#d95f02')
a2.set_xticks([0, 1]); a2.set_xticklabels(['2008-13', '2014-21']); a2.set_xlim(-0.2, 1.9)  # noqa: E702
a2.set_ylabel('month-scale variability (nanostrain, sd)')
a2.set_title('(b) Wiggles before vs after 2014', loc='left', fontsize=11)
for ax, c in ((a3, 'e'), (a4, 'n')):
    for s, col in (('P168', '#d95f02'), ('P167', '#1b9e77'), ('P160', '#7570b3')):
        g = G[G.sta == s].set_index('t')[c]
        r = detr(g).rolling('60D', min_periods=30).median()
        ax.plot(r.index, r.values, color=col, lw=1, label=s)
    ax.set_ylabel(f'{"east" if c == "e" else "north"} (mm)\n2008-13 trend removed')
    ax.set_ylim(-25, 25)
    ax.legend(loc='lower left', fontsize=8.5, ncol=3)
a3.set_title('(c) Station positions: P168 and two neighbours', loc='left', fontsize=11)
for ax in (a1, a3, a4):
    for d_, l_ in QK:
        ax.axvline(pd.Timestamp(d_), color='#c0392b', ls='--', lw=0.7)
        if ax is a1:
            ax.text(pd.Timestamp(d_), 0.985, l_, transform=ax.get_xaxis_transform(), color='#c0392b', fontsize=8.5, ha='center', va='top')
    ax.axvline(pd.Timestamp('2014-03-02'), color='#5e3c99', ls=':', lw=1.2)
    ax.axhline(0, color='k', lw=0.5)
    ax.grid(color='0.93')
a1.text(pd.Timestamp('2014-03-02'), 0.9, 'Fortuna swarm ', transform=a1.get_xaxis_transform(), color='#5e3c99', fontsize=8.5, ha='right')
a4.set_xlim(pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-15'))
fig.suptitle('Did areal strain change around 2014? (GNSS, first look)', fontsize=13, fontweight='bold', y=0.93)
fig.savefig(f'{R0}/figures/areal_strain_2014.png', dpi=160, bbox_inches='tight')
for k, s0, s1, p in var:
    print(f'{k:16s} {s0:5.0f} -> {s1:5.0f}')
