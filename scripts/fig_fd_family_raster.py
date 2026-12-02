"""Repeating families near the 2022 M6.4 Ferndale fault as a raster: y = family (ordered EAST at top -> WEST at bottom along the
fault), x = time; one marker per repeat (user 2026-12-01). Same family set as scripts/fig_fd_family_counts.py (fixed_90, >= 3 events,
x -15..45, y -10..8, 12-28 km; cc-v2 positions where relocated). Colour: on the fault / south / north. -> figures/fd_family_raster.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
PF.style()
C = pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv'); C = C[C.fixed_90 >= 0].copy()
C['t'] = pd.to_datetime(C.Time.astype(str).str[:19])
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv').set_index('id')
C['lat'] = C.EventID.map(R.lat).fillna(C.Latitude); C['lon'] = C.EventID.map(R.lon).fillna(C.Longitude)
C['z'] = C.EventID.map(R.depth).fillna(C.depth); C['x'], C['y'] = xy(C.lat.values, C.lon.values)
F = C.groupby('fixed_90').agg(n=('t', 'size'), x=('x', 'median'), y=('y', 'median'), z=('z', 'median'))
F = F[F.x.between(-15, 45) & F.y.between(-10, 8) & F.z.between(12, 28) & (F.n >= 3)].sort_values('x', ascending=False)
COL = lambda y: '#D55E00' if abs(y) <= 3 else ('#0072B2' if y < -3 else '#009E73')
fig, ax = plt.subplots(figsize=(16, 0.32 * len(F) + 2.5))
for i, (fam, r) in enumerate(F.iterrows()):
    tt = C.t[C.fixed_90 == fam]; m = C.Magnitude[C.fixed_90 == fam]
    ax.axhline(i, color='#f0f0f0', lw=0.8, zorder=0)
    ax.scatter(tt, np.full(len(tt), i), s=12 + 25 * np.clip(m - 1, 0, 3), color=COL(r.y), edgecolor='k', lw=0.4, zorder=3)
ax.set_yticks(range(len(F))); ax.set_yticklabels([f'{fam}  x {r.x:+.1f}' for fam, r in F.iterrows()], fontsize=9)
for tl, (fam, r) in zip(ax.get_yticklabels(), F.iterrows()):
    tl.set_color(COL(r.y))
ax.set_ylim(len(F) - 0.5, -0.5)
for d, lab, c in ((pd.Timestamp('2014-03-10'), '2014 M6.8', '0.5'), (pd.Timestamp('2021-12-20'), 'Petrolia doublet', '0.5'),
                  (pd.Timestamp('2022-12-20 10:34'), 'M6.4', '#c0392b'), (pd.Timestamp('2024-12-05'), 'M7.0', '#c0392b')):
    ax.axvline(d, color=c, ls='--', lw=1.2); ax.text(d, -0.9, lab, color=c, ha='right' if 'doublet' in lab else ('left' if lab == 'M6.4' else 'center'), va='bottom', fontsize=11)
ax.set_xlim(pd.Timestamp('2008-01-01'), pd.Timestamp('2026-12-01')); ax.set_xlabel('time')
ax.set_ylabel('repeating family (fixed_90), ordered by distance along the fault: EAST (top) → WEST (bottom)')
ax.legend(handles=[Line2D([], [], ls='', marker='o', mfc=c, mec='k', ms=8, label=l) for c, l in
                   (('#D55E00', 'on the fault (|y| ≤ 3 km)'), ('#0072B2', 'south of the fault (y < −3 km)'), ('#009E73', 'north (y > 3 km)'))]
          + [Line2D([], [], ls='', marker='o', mfc='w', mec='k', ms=s, label=l) for s, l in ((5, 'M ≤ 1'), (9, 'M 2.5'))],
          loc='lower left', fontsize=10.5, framealpha=0.9)
ax.set_title(f'Repeating earthquakes near the 2022 M6.4 Ferndale fault: {len(F)} families (≥ 3 events), one row per family', loc='left',
             fontsize=15, fontweight='bold', pad=22)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_family_raster')
