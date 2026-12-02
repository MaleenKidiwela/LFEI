#!/usr/bin/env python3
"""DRAFT figure for scripts/sci_fd_vpvs_straddle.py: same-family repeater pairs that straddle the 2022 M6.4.
  (a) map (fault coordinates, true scale): the straddling families (events before: open; after: filled), the fault zone
      used for X (|y| <= 3 km), the 2022 slip box, and the strong-motion and BK.JCC / NC.KHMB stations.
  (b) S-P step common to the stations across the M6.4 (ms): pooled per product, per family (families with >= 5 pairs),
      the no-quake pseudo step before the M6.4, and the healing prediction at the later events (relative to 90-365 d).
  (c) change along the S path inside the fault zone (% Vp/Vs at fixed Vp; crossing rays minus the rest), pooled per product
      and per family, with the healing prediction.
Usage: ~/anaconda3/envs/lfe/bin/python -I scripts/fig_fd_vpvs_straddle.py
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_insitu_cc as IS                                        # noqa: E402

D = f'{ROOT}/data/sci/ferndale_vpvs_rep'
INK, MUTED, BAND, HUE, HUE2 = '#1f2328', '#6b7280', '#e5e7eb', '#1f5fa8', '#c2410c'
T64 = pd.Timestamp('2022-12-20 10:34')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
F = pd.read_csv(f'{D}/straddle_fits.csv')
SP = pd.read_csv(f'{D}/straddle_support.csv')
J = json.load(open(f'{D}/straddle.json'))
xy = IS.fault_xy()
R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv').set_index('id')
R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)
R['t'] = pd.to_datetime(R.time.str[:19])
C = pd.read_csv(f'{ROOT}/data/sci/repeaters_2008_2026/clusters.csv').set_index('EventID')
R['f'] = C.fixed_90.reindex(R.index).values

fig = plt.figure(figsize=(13, 13))
gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1.2, 1.2], hspace=0.55)
am = fig.add_subplot(gs[0])
am.scatter(R.fx, R.fy, s=2, color='#e5e7eb', lw=0)
cm = plt.get_cmap('tab10')
for i, fm in enumerate(J['families']):
    g = R[R.f == fm]
    pre, post = g[g.t < T64], g[g.t >= T64]
    am.scatter(pre.fx, pre.fy, s=30, facecolor='none', edgecolor=cm(i), lw=1.2)
    am.scatter(post.fx, post.fy, s=30, color=cm(i), lw=0, label=str(fm))
am.axhspan(-3, 3, xmin=0, xmax=1, color=BAND, zorder=0)
am.plot([0, 16, 16, 0, 0], [-2, -2, 2, 2, -2], color=INK, lw=1)
am.axhline(0, color=INK, lw=0.5, ls=':')
am.set_xlim(-15, 40)
am.set_ylim(-14, 10)
am.set_aspect('equal')
am.set_xlabel('along the M6.4 fault, km')
am.set_ylabel('across, km')
am.legend(fontsize=7, frameon=False, ncol=4, loc='upper left', title='family (open: before, filled: after the M6.4)', title_fontsize=7)
am.set_title('(a) Families with members before and after the M6.4\n    (grey band: fault zone |y| <= 3 km used for X; box: 2022 slip)', loc='left', fontsize=9.5)


def forest(ax, col, unit, pred):
    rows = []
    lab = {'hn_NE_major': 'pooled, main (strong motion incl.)', 'hn_NE_strict': 'pooled, strict eras', 'NE_noHN': 'pooled, strong motion left out',
           'main_sameera_cc07': 'pooled, 56 stations same era'}
    model = 'step' if col == 'A' else 'cross'
    for p, l in lab.items():
        r = F[(F['product'] == p) & (F.famset == 'fixed_90') & F.fam.isna() & (F.model == model)]
        if len(r):
            rows.append((l, r.iloc[0][f'{col}_est'], r.iloc[0][f'{col}_noise'], f'{int(r.iloc[0].n_pairs)} pairs', HUE if p == 'hn_NE_major' else INK))
    for fs in ('fixed_95', 'allM'):
        r = F[(F['product'] == 'hn_NE_major') & (F.famset == fs) & F.fam.isna() & (F.model == model)]
        if len(r):
            rows.append((f'pooled, {fs} families', r.iloc[0][f'{col}_est'], r.iloc[0][f'{col}_noise'], f'{int(r.iloc[0].n_pairs)} pairs', INK))
    for r in F[F.fam.notna() & (F.model == model) & F[f'{col}_est'].notna()].itertuples():
        s = SP.set_index('fam').loc[int(r.fam)]
        rows.append((f'family {int(r.fam)} (x {s.x:.0f}, y {s.y:.0f} km)', getattr(r, f'{col}_est'), getattr(r, f'{col}_noise'), f'{int(r.n_pairs)} pairs', MUTED))
    if col == 'A':
        r = F[(F['product'] == 'hn_NE_major') & (F.famset == 'fixed_90') & F.fam.isna() & (F.model == 'noquake')]
        if len(r):
            rows.append(('no-quake: pseudo step before the M6.4', r.iloc[0].P_est, r.iloc[0].P_noise, f'{int(r.iloc[0].n_pairs)} pairs', MUTED))
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.axvline(pred, color=HUE2, lw=1.2, ls='--')
    y = len(rows)
    ys, ls = [], []
    for l, e, s, n, c in rows:
        ax.plot([e - 2 * s, e + 2 * s], [y, y], color=c, lw=0.8)
        ax.plot([e - s, e + s], [y, y], color=c, lw=3, solid_capstyle='round')
        ax.plot([e], [y], 'o', color=c, mec='white', ms=7, zorder=5)
        ax.text(1.02, y, f'{e:+.2f} ± {s:.2f} {unit}, {n}', transform=ax.get_yaxis_transform(), va='center', fontsize=7, color=MUTED)
        ys.append(y)
        ls.append(l)
        y -= 1
    ax.set_yticks(ys)
    ax.set_yticklabels(ls, fontsize=7.5)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)


ab = fig.add_subplot(gs[1])
forest(ab, 'A', 'ms', J['heal_pred_ms'])
ab.set_xlim(-12, 12)
ab.set_xlabel('S-P step common to the stations across the M6.4, ms (positive = S-P larger after; dashed = healing prediction at the later events)')
ab.set_title('(b) Step at the source patches (south of the fault)', loc='left', fontsize=9.5)
ac = fig.add_subplot(gs[2])
forest(ac, 'XS', '%', J['heal_pred_pct'])
ac.set_xlim(-3, 3)
ac.set_xlabel('change along the S path in the fault zone, % Vp/Vs at fixed Vp (crossing rays minus the rest; dashed = healing prediction)')
ac.set_title('(c) Through the fault zone', loc='left', fontsize=9.5)
m = F[(F['product'] == 'hn_NE_major') & (F.famset == 'fixed_90') & F.fam.isna()]
ms_, mc_ = m[m.model == 'step'].iloc[0], m[m.model == 'cross'].iloc[0]
fig.suptitle(f'Same-family repeater pairs across the M6.4 (7 families, 26 straddling pairs): common step {ms_.A_est:+.1f} ± {ms_.A_noise:.1f} ms, '
             f'fault-zone term {mc_.XS_est:+.2f} ± {mc_.XS_noise:.2f} %: no change resolved (DRAFT)', x=0.01, ha='left', fontsize=11, y=1.04)
fig.savefig(f'{ROOT}/figures/fd_vpvs_straddle.png', dpi=140, bbox_inches='tight')
print('written figures/fd_vpvs_straddle.png')
