"""Cumulative repeat count per repeating family near the 2022 M6.4 Ferndale fault, one panel per family, ordered EAST -> WEST
along the fault (user 2026-12-01). Families: data/sci/repeaters_2008_2026/clusters.csv fixed_90 (same set as the repeater Vp/Vs
analysis), >= 3 events, family median position within x -15..45 km, y -10..8 km, 12-28 km depth (fault coordinates of
scripts/poster_ferndale_fault_slip.py; positions from the cc hypoDD relocation run_cc_v2_main where the event is relocated, else
catalogue). Colour: on the fault (|y| <= 3 km), south (y < -3), north (y > 3). Lines: 2014 M6.8, Petrolia doublet, M6.4, M7.0.
-> figures/fd_family_counts.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
PF.style()
C = pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv'); C = C[C.fixed_90 >= 0].copy()
C['t'] = pd.to_datetime(C.Time.astype(str).str[:19])
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv').set_index('id')
C['lat'] = C.EventID.map(R.lat).fillna(C.Latitude); C['lon'] = C.EventID.map(R.lon).fillna(C.Longitude)
C['z'] = C.EventID.map(R.depth).fillna(C.depth); C['x'], C['y'] = xy(C.lat.values, C.lon.values)
F = C.groupby('fixed_90').agg(n=('t', 'size'), x=('x', 'median'), y=('y', 'median'), z=('z', 'median'), t0=('t', 'min'))
F = F[F.x.between(-15, 45) & F.y.between(-10, 8) & F.z.between(12, 28) & (F.n >= 3)].sort_values('x', ascending=False)
COL = lambda y: '#D55E00' if abs(y) <= 3 else ('#0072B2' if y < -3 else '#009E73')
EV = [(pd.Timestamp('2014-03-10'), 'M6.8'), (pd.Timestamp('2021-12-20'), 'doublet'), (pd.Timestamp('2022-12-20'), 'M6.4'), (pd.Timestamp('2024-12-05'), 'M7.0')]
nc = 5; nr = int(np.ceil(len(F) / nc))
fig, A = plt.subplots(nr, nc, figsize=(22, 1.55 * nr + 1.5), sharex=True, gridspec_kw=dict(hspace=0.55, wspace=0.18))
A = A.ravel(); t0, t1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-12-01')
for k, (fam, r) in enumerate(F.iterrows()):
    ax = A[k]; tt = np.sort(C.t[C.fixed_90 == fam].values)
    ax.step(np.r_[np.datetime64(t0), tt, np.datetime64(t1)], np.r_[0, np.arange(1, len(tt) + 1), len(tt)], where='post', color=COL(r.y), lw=2)
    ax.plot(tt, np.arange(1, len(tt) + 1), 'o', ms=3, color=COL(r.y))
    for d, lab in EV:
        ax.axvline(d, color='#c0392b' if lab in ('M6.4', 'M7.0') else '0.6', lw=0.8, ls='--')
    ax.set_xlim(t0, t1); ax.set_ylim(0, len(tt) * 1.15 + 0.5)
    ax.set_title(f'fam {fam}: x {r.x:+.1f} km, y {r.y:+.1f}, {r.z:.0f} km, n {int(r.n)}', fontsize=10.5, loc='left', color=COL(r.y))
    ax.tick_params(labelsize=9); ax.xaxis.set_major_locator(mdates.YearLocator(4)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
for ax in A[len(F):]:
    ax.axis('off')
fig.subplots_adjust(top=1 - 1.1 / (1.55 * nr + 1.5))
fig.suptitle(f'Repeating-earthquake families near the 2022 M6.4 Ferndale fault: cumulative count, ordered EAST (top left) → WEST (bottom right); '
             f'{len(F)} families (fixed_90, ≥ 3 events)', fontsize=16, fontweight='bold', y=1 - 0.25 / (1.55 * nr + 1.5))
fig.text(0.5, 1 - 0.6 / (1.55 * nr + 1.5), 'colour: orange = on the fault (|y| ≤ 3 km), blue = south of it (interseismic side), green = north.  x = along the fault from the M6.4 '
         'epicentre (+ ENE); dashed: 2014 M6.8, 2021 Petrolia doublet (grey), 2022 M6.4, 2024 M7.0 (red)', ha='center', fontsize=12, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_family_counts')
print(len(F), 'families; on', int((F.y.abs() <= 3).sum()), 'south', int((F.y < -3).sum()), 'north', int((F.y > 3).sum()))
