#!/usr/bin/env python3
"""Arrival-time changes within one repeater family, relative to its first event, from cross-correlation
(data/sci/repeater_delays/direct.parquet, 2-8 Hz, CC >= 0.9, not at search edge):
  P delay (Z), S delay (median of horizontals), and S-P = S delay - P delay (origin-time error cancels).
Top: P delay (dominated by catalog origin-time error, same at all stations). Bottom: S-P per station.
Usage: python -I scripts/fig_family_arrivals.py <fam_col> <family>  -> figures/family_<fam_col>_<family>_arrivals.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
col, fam = sys.argv[1], int(sys.argv[2])
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['idx'] = np.arange(len(C)); C['t'] = pd.to_datetime(C.Time)
ev = C[C[col] == fam].sort_values('t'); i0 = ev.idx.iloc[0]
D = pd.read_parquet(f'{R}/data/sci/repeater_delays/direct.parquet',
                    filters=[('i', '==', int(i0)), ('band', '==', '2-8')])
D = D[D.j.isin(ev.idx) & (D.cc >= 0.9) & ~D.edge]
P = D[(D.phase == 'P') & (D.comp == 0)].set_index(['j', 'sta']).delay_ms
S = D[(D.phase == 'S') & (D.comp > 0)].groupby(['j', 'sta']).delay_ms.median()
T = pd.DataFrame(dict(P=P, S=S)).dropna()
T['SP'] = T.S - T.P
T = T.reset_index().merge(ev[['idx', 't']], left_on='j', right_on='idx')
nst = T.groupby('sta').size().sort_values(ascending=False)
top = nst[nst >= 8].index[:10]
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
cm = plt.get_cmap('tab10')
for k, s in enumerate(top):
    g = T[T.sta == s].sort_values('t')
    a.plot(g.t, g.P, 'o-', color=cm(k), ms=4, lw=0.8, label=s)
    b.plot(g.t, g.SP, 'o-', color=cm(k), ms=4, lw=0.8, label=s)
a.set_ylabel('P arrival change vs first event (ms)\n(includes catalog origin-time error)')
b.set_ylabel('S-P change vs first event (ms)\n(origin time cancels)'); b.set_ylim(-20, 20)
b.axhline(0, color='k', lw=0.6)
for x in ('2010-01-10', '2014-03-10', '2019-06-23'):
    for ax in (a, b): ax.axvline(pd.Timestamp(x), color='r', ls='--', lw=0.7)
a.legend(fontsize=7, ncol=5); a.set_title(f'Family {col} {fam} ({len(ev)} events): arrival changes relative to {ev.Time.iloc[0][:10]}', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/family_{col}_{fam}_arrivals.png', dpi=110)
m = T[T.sta.isin(top)]
print('per event: P delay median over stations (ms), spread across stations (MAD), S-P median and MAD over stations:')
print(m.groupby('t').agg(P_med=('P', 'median'), P_mad=('P', lambda v: np.median(np.abs(v - v.median()))),
                         SP_med=('SP', 'median'), SP_mad=('SP', lambda v: np.median(np.abs(v - v.median()))), n=('P', 'size')).round(1).to_string())
print('S-P overall: median |S-P| per station-event', round(m.SP.abs().median(), 1), 'ms; 90 %', round(m.SP.abs().quantile(0.9), 1), 'ms')
