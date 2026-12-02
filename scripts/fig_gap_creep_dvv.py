#!/usr/bin/env python
"""Draft figure (user 2026-11-30): gap (west of 124.70 W) vs creeping zone (east), no depth split, early coda S+4..S+16 s, 2-4 Hz.
(a) drop across the 2024 M7.0: family median dv/v of pairs with one event before and one < 1 yr after, vs family longitude;
(b) map of the split; (c) every post-M7.0 event pair (median over stations) vs log10(t2'/t1') with the median per-family slope;
(d) each family's own curve for families with >= 3 post-M7.0 events (relative to its first post-M7.0 event).
Data: data/sci/gap_dvv/early_coda_rows.parquet (scripts/sci_gap_early_coda.py, exploratory, not Fable-reviewed),
data/sci/gap_dvv/recovery_pairs_split12470.csv. Output figures/paper/fig_gap_creep_dvv_draft.png/pdf"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; sys.path.insert(0, f'{R}/scripts'); import sci_gap_dvv as g, paperfig as P
P.style(); GC, CC = '#D55E00', '#0072B2'; CUT = -124.70
X = pd.read_parquet(f'{R}/data/sci/gap_dvv/early_coda_rows.parquet'); X = X[X.win == 'E']
C = g.load_cat(); C = C[C.fixed_90 >= 0]; A = C.groupby('fixed_90').agg(lon=('Longitude', 'median'), lat=('Latitude', 'median'))
X['side'] = np.where(X.fam.map(A.lon) < CUT, 'gap', 'creep')
S = X[(X.ti < g.T7) & (X.tj > g.T7) & (X.tj <= g.T7 + 1)]; d = S.groupby('fam').agg(dvv=('dvv', 'median'), side=('side', 'first')).join(A)
Pp = pd.read_csv(f'{R}/data/sci/gap_dvv/recovery_pairs_split12470.csv'); Pp['d1'] = (Pp.ti - g.T7) * 365.25; Pp['d2'] = (Pp.tj - g.T7) * 365.25
fs = Pp.groupby('fam').apply(lambda q: float(np.sum(q.dvv * q.x) / np.sum(q.x ** 2)), include_groups=False); side = Pp.groupby('fam').side.first()
fig = plt.figure(figsize=(7.5, 6.4)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], hspace=0.42, wspace=0.32)
# (a) drop
ax = fig.add_subplot(gs[0, 0])
for sd, c in (('gap', GC), ('creep', CC)):
    q = d[d.side == sd]; ax.scatter(q.lon, q.dvv, s=13, c=c, lw=0, alpha=0.85)
    ax.hlines(q.dvv.median(), q.lon.min(), q.lon.max(), color=c, lw=2)
    ax.text(q.lon.mean(), 0.075, f'{q.dvv.median():+.3f} %\n{(q.dvv < 0).sum()} of {len(q)} families drop', color=c, ha='center', fontsize=6)
ax.axvline(CUT, color='k', lw=0.8, ls='--'); ax.axhline(0, color='0.5', lw=0.5, ls=':'); ax.set_ylim(-0.3, 0.11)
ax.set_xticks([-125.0,-124.8,-124.6,-124.4]); ax.set_xlabel('Family longitude'); ax.set_ylabel('dv/v across the M7.0 (%)\n(event before → event < 1 yr after)')
ax.set_title('a  Drop across the M7.0', loc='left', fontsize=8)
# (b) map
ax = fig.add_subplot(gs[0, 1]); cst = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv'); [ax.plot(q.lon, q.lat, color='0.6', lw=0.5) for _, q in cst.groupby('seg')]
ff = g.sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
ax.scatter(ff.lon, ff.lat, s=10, marker='s', facecolor='none', edgecolor='0.55', lw=0.5)
fu = A.loc[sorted(set(d.index) | set(fs.index))]; ax.scatter(fu.lon, fu.lat, s=8, c=np.where(fu.lon < CUT, GC, CC), lw=0)
ax.axvline(CUT, color='k', lw=0.8, ls='--'); ax.scatter(-125.022, 40.374, marker='*', s=70, color='gold', edgecolor='k', lw=0.4, zorder=5)
ax.text(-125.15, 40.55, 'gap', color=GC, fontsize=7); ax.text(-124.68, 40.55, 'creeping zone', color=CC, fontsize=7)
ax.set_xlim(-125.2, -124.3); ax.set_ylim(40.15, 40.6); ax.set_aspect(1 / np.cos(np.radians(40.4))); ax.tick_params(labelsize=6)
ax.set_title('b  Families used, split at 124.70 W (squares = M7.0 slip)', loc='left', fontsize=8)
# (c) dv/v through time after the M7.0, relative to before it (scripts/sci_gap_early_coda_curves.py)
ax = fig.add_subplot(gs[1, 0]); Z = np.load(f'{R}/data/sci/gap_dvv/early_coda_curves_split12470.npz'); Nd = Z['N']
Q = pd.read_csv(f'{R}/data/sci/gap_dvv/early_coda_curve_pairs.csv')
for sd, c, nm in (('creep', CC, 'creeping zone'), ('gap', GC, 'gap')):
    q = Q[(Q.side == sd) & Q.span]; ax.scatter(q.d2, q.dvv, s=5, c=c, alpha=0.35, lw=0)
    ax.fill_between(Nd, Z[sd + '_lo'], Z[sd + '_hi'], color=c, alpha=0.2, lw=0)
    nq = Q[Q.side == sd]; ax.plot(Nd, Z[sd + '_v'], color=c, lw=2, label=f'{nm}: {nq.fam.nunique()} families, {len(nq)} pairs')
ax.axhline(0, color='0.3', lw=0.6, ls='--'); ax.text(2.2, 0.012, 'level before the M7.0', fontsize=6, color='0.3')
ax.set_xscale('log'); ax.set_xlim(2, 800); ax.set_ylim(-0.32, 0.1); ax.set_xlabel('Days after the M7.0')
ax.set_ylabel('dv/v relative to before the M7.0 (%)'); ax.legend(fontsize=5.8, loc='lower right', frameon=False)
ax.set_title('c  Drop and recovery through time', loc='left', fontsize=8)
# (d) family curves
ax = fig.add_subplot(gs[1, 1]); k = {'gap': 0, 'creep': 0}
for f, q in Pp.groupby('fam'):
    i0 = q.loc[q.ti.idxmin(), 'i']; c = q[q.i == i0].sort_values('tj')
    if len(c) < 2: continue
    k[side[f]] += 1; ax.plot(np.r_[c.d1.iloc[0], c.d2.values], np.r_[0, c.dvv.values], '-o', color=GC if side[f] == 'gap' else CC, ms=2.3, lw=0.8, alpha=0.8)
ax.set_xscale('log'); ax.axhline(0, color='0.5', lw=0.5, ls=':'); ax.set_xlabel('Days after the M7.0'); ax.set_ylabel('dv/v relative to the family’s\nfirst post-M7.0 event (%)')
ax.set_title(f'd  Families with ≥ 3 post-M7.0 events (gap {k["gap"]}, creep {k["creep"]})', loc='left', fontsize=8)
fig.text(0.01, 0.005, 'Early coda S+4 to S+16 s, 2–4 Hz; dv/v per pair = median over stations (typically ~30). Drop gap − creep (any time after): −0.044 % [−0.076, −0.015], label-swap P 0.05; '
         'recovery gap − creep +0.055 % per tenfold [+0.026, +0.087], P 0.002.\n(c) curves fitted to all pairs (event before → after, and both after), linear in log time; band = 90 % family bootstrap; dots = single pairs across the M7.0.', fontsize=5.6, va='bottom')
fig.savefig(f'{R}/figures/paper/fig_gap_creep_dvv_draft.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{R}/figures/paper/fig_gap_creep_dvv_draft.pdf', bbox_inches='tight')
