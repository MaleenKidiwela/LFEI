"""Cumulative repeat count of each repeating family near the 2022 M6.4 Ferndale fault on ONE time axis (user 2026-12-01):
(a) summed cumulative counts per group (Fortuna end x >= 25 km on the fault, rest of the fault, south side);
(b) ridgeline: one row per family ordered EAST (top) -> WEST (bottom); in each row the family's cumulative count rises from 0 to its
total (normalised to the row height; total written at the right). Same family set as scripts/fig_fd_family_counts.py.
-> figures/fd_family_ridge.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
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
t0, t1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-12-01')
EV = ((pd.Timestamp('2014-03-10'), '2014 M6.8', '0.5'), (pd.Timestamp('2021-12-20'), 'Petrolia doublet', '0.5'),
      (pd.Timestamp('2022-12-20 10:34'), 'M6.4', '#c0392b'), (pd.Timestamp('2024-12-05'), 'M7.0', '#c0392b'))
fig, (a0, ax) = plt.subplots(2, 1, figsize=(16, 0.3 * len(F) + 6), sharex=True, gridspec_kw=dict(height_ratios=[4, 0.3 * len(F)], hspace=0.05))
# (a) group sums
grp = {'Fortuna end (on the fault, x ≥ 25 km)': (F.y.abs() <= 3) & (F.x >= 25), 'rest of the fault (on, x < 25 km)': (F.y.abs() <= 3) & (F.x < 25),
       'south of the fault': F.y < -3}
for (lab, m), c, ls in zip(grp.items(), ('#7f2704', '#D55E00', '#0072B2'), ('-', '-', '-')):
    tt = np.sort(C.t[C.fixed_90.isin(F.index[m])].values)
    a0.step(np.r_[np.datetime64(t0), tt, np.datetime64(t1)], np.r_[0, np.arange(1, len(tt) + 1), len(tt)], where='post', color=c, lw=2.5,
            label=f'{lab}: {int(m.sum())} families, {len(tt)} events')
a0.set_ylabel('cumulative\nrepeats'); a0.legend(loc='upper left', fontsize=11); a0.grid(color='#eeeeee')
a0.set_title(f'Repeating families near the 2022 M6.4 Ferndale fault: cumulative counts on one time axis ({len(F)} families, ≥ 3 events)',
             loc='left', fontsize=15, fontweight='bold', pad=20)
# (b) ridgeline
H = 0.85
for i, (fam, r) in enumerate(F.iterrows()):
    tt = np.sort(C.t[C.fixed_90 == fam].values); n = len(tt); base = i
    xs = np.r_[np.datetime64(t0), tt, np.datetime64(t1)]; ys = np.r_[0, np.arange(1, n + 1), n] / n * H
    ax.fill_between(xs, base, base - ys, step='post', color=COL(r.y), alpha=0.35, lw=0)
    ax.step(xs, base - ys, where='post', color=COL(r.y), lw=1.4)
    ax.text(t1, base - H / 2, f' {n}', va='center', fontsize=9, color=COL(r.y))
ax.set_yticks(np.arange(len(F)) - H / 2); ax.set_yticklabels([f'{fam}  x {r.x:+.1f}' for fam, r in F.iterrows()], fontsize=9)
for tl, (fam, r) in zip(ax.get_yticklabels(), F.iterrows()):
    tl.set_color(COL(r.y))
ax.set_ylim(len(F) - 0.5, -1.05)
for a in (a0, ax):
    for d, lab, c in EV:
        a.axvline(d, color=c, ls='--', lw=1.1)
for d, lab, c in EV:
    a0.text(d, a0.get_ylim()[1], lab, color=c, ha='right' if 'doublet' in lab else ('left' if lab == 'M6.4' else 'center'), va='bottom', fontsize=11)
ax.set_xlim(t0, t1); ax.set_xlabel('time')
ax.set_ylabel('family, EAST (top) → WEST (bottom); each row: cumulative count 0 → total (number at right)')
ax.set_xlabel('time      (orange = on the fault, |y| ≤ 3 km;  blue = south;  green = north)')
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_family_ridge')
