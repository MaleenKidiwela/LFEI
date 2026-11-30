#!/usr/bin/env python3
"""Origin-time correction for one repeater family, shown step by step.
Reference = family event with the most stations (CC >= 0.9, 2-8 Hz, not at search edge). For each other event:
P delay (Z) and S delay (median horizontals) relative to the reference at every station (direct.parquet; sign flipped
when the reference is the later event). Origin-time correction per event = median P delay over stations.
Left: raw P delays; middle: P minus origin correction; right: S minus origin correction.
Usage: python -I scripts/fig_family_corrected.py <fam_col> <family> -> figures/family_<fam_col>_<family>_corrected.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
col, fam = sys.argv[1], int(sys.argv[2])
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['idx'] = np.arange(len(C)); C['t'] = pd.to_datetime(C.Time)
ev = C[C[col] == fam].sort_values('t')
ids = [int(x) for x in ev.idx]
D = pd.read_parquet(f'{R}/data/sci/repeater_delays/direct.parquet', filters=[('i', 'in', ids), ('band', '==', '2-8')])
D = D[D.j.isin(ids) & (D.cc >= 0.9) & ~D.edge]
P = D[(D.phase == 'P') & (D.comp == 0)][['i', 'j', 'sta', 'delay_ms']]
S = D[(D.phase == 'S') & (D.comp > 0)].groupby(['i', 'j', 'sta'], as_index=False).delay_ms.median()
cnt = pd.concat([P.assign(e=P.i), P.assign(e=P.j)]).groupby('e').sta.nunique()
ref = int(cnt.idxmax())


def rel(X):
    a = X[X.i == ref].assign(e=lambda x: x.j, d=lambda x: x.delay_ms)
    b = X[X.j == ref].assign(e=lambda x: x.i, d=lambda x: -x.delay_ms)
    return pd.concat([a, b])[['e', 'sta', 'd']]


Pr, Sr = rel(P), rel(S)
o = Pr.groupby('e').d.median().rename('o')                 # origin-time correction per event
Pr = Pr.join(o, on='e'); Sr = Sr.join(o, on='e')
Pr['c'] = Pr.d - Pr.o; Sr['c'] = Sr.d - Sr.o
tm = ev.set_index('idx').t
for X in (Pr, Sr): X['t'] = tm.reindex(X.e).values
top = Pr.groupby('sta').size().sort_values(ascending=False)
top = top[top >= 8].index[:12]
fig, ax = plt.subplots(1, 3, figsize=(16, 6), sharex=True)
cm = plt.get_cmap('tab20')
for k, s in enumerate(top):
    for a, X, v in ((ax[0], Pr, 'd'), (ax[1], Pr, 'c'), (ax[2], Sr, 'c')):
        g = X[X.sta == s].sort_values('t')
        a.plot(g.t, g[v], 'o-', color=cm(k), ms=3.5, lw=0.7, label=s.split('.')[1])
ax[0].set_ylabel('ms relative to reference event'); ax[0].set_title('1. raw P arrival change (all stations move together)', fontsize=9)
ax[1].set_title('2. P after subtracting each event\'s origin-time error', fontsize=9)
ax[2].set_title('3. S after subtracting the same origin-time error', fontsize=9)
for a in ax[1:]: a.set_ylim(-30, 30); a.axhline(0, color='k', lw=0.5)
for a in ax:
    a.axvline(tm[ref], color='0.5', lw=3, alpha=0.4)
    for x in ('2010-01-10', '2014-03-10', '2019-06-23'): a.axvline(pd.Timestamp(x), color='r', ls='--', lw=0.7)
ax[1].legend(fontsize=7, ncol=3)
fig.suptitle(f'Family {col} {fam}: reference event {str(tm[ref])[:10]} (grey bar), {len(top)} stations; red dashed = 2010, 2014, 2019 quakes', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/family_{col}_{fam}_corrected.png', dpi=110)
print('reference', str(tm[ref])[:10], 'stations', cnt.max())
print(pd.DataFrame({'date': [str(tm[e])[:10] for e in o.index], 'origin_corr_ms': o.round(1).values,
                    'n_sta': Pr.groupby('e').size().reindex(o.index).values,
                    'P_after_MAD_ms': Pr.groupby('e').c.apply(lambda v: np.median(np.abs(v))).reindex(o.index).round(1).values,
                    'S_after_median_ms': Sr.groupby('e').c.median().reindex(o.index).round(1).values,
                    'S_after_MAD_ms': Sr.groupby('e').c.apply(lambda v: np.median(np.abs(v - v.median()))).reindex(o.index).round(1).values}).sort_values('date').to_string(index=False))
