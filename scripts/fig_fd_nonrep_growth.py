"""How the NON-repeating earthquakes on and beside the 2022 M6.4 Ferndale fault accumulate in time, by position along the fault
(user 2026-12-01). Events: cc hypoDD relocation run_cc_v2_main (2014-01..2026-11, ComCat M >= 1.5 selection of scripts/hdd_select.py),
minus every event that belongs to a fixed_90 repeating family (data/sci/repeaters_2008_2026/clusters.csv).
Fault coordinates of scripts/poster_ferndale_fault_slip.py (x along strike from the M6.4 epicentre, + ENE; y across, + NNW).
Bands: on the fault |y| <= 3 km, south -8 <= y < -3, north 3 < y <= 8. Along-strike bins of 5 km, x -15..45.
(a) summed cumulative count per band; (b) one ridgeline per band: each row = 5-km x bin (EAST top), cumulative count 0 -> total
(row-normalised, total at right). -> figures/fd_nonrep_growth.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
PF.style()
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19])
R['x'], R['y'] = xy(R.lat.values, R.lon.values)
C = pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv'); rep_ids = set(C.EventID[C.fixed_90 >= 0])
R['rep'] = R.id.isin(rep_ids)
N = R[~R.rep & R.x.between(-15, 45) & R.y.between(-8, 8)].copy()
BANDS = [('on the fault  (|y| ≤ 3 km)', N.y.abs() <= 3, '#D55E00'), ('south  (−8 ≤ y < −3 km)', N.y < -3, '#0072B2'),
         ('north  (3 < y ≤ 8 km)', N.y > 3, '#009E73')]
XB = np.arange(45, -15, -5)  # bin left edges, EAST first
t0, t1 = pd.Timestamp('2014-01-01'), pd.Timestamp('2026-12-01')
EV = ((pd.Timestamp('2014-03-10'), '2014 M6.8', '0.5'), (pd.Timestamp('2021-12-20'), 'Petrolia doublet', '0.5'),
      (pd.Timestamp('2022-12-20 10:34'), 'M6.4', '#c0392b'), (pd.Timestamp('2024-12-05'), 'M7.0', '#c0392b'))
fig = plt.figure(figsize=(22, 15)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.4], hspace=0.12, wspace=0.12)
a0 = fig.add_subplot(gs[0, :])
for lab, m, c in BANDS:
    tt = np.sort(N.t[m].values)
    a0.step(np.r_[np.datetime64(t0), tt, np.datetime64(t1)], np.r_[0, np.arange(1, len(tt) + 1), len(tt)], where='post', color=c, lw=2.5,
            label=f'{lab}: {len(tt)} events')
a0.set_yscale('symlog', linthresh=10); a0.set_ylabel('cumulative count\n(log above 10)'); a0.legend(loc='upper left', fontsize=12)
a0.set_xlim(t0, t1); a0.grid(color='#eeeeee')
a0.set_title(f'Non-repeating earthquakes on and beside the 2022 M6.4 Ferndale fault, 2014–2026 (cc hypoDD; {int(R.rep.sum())} repeating-family events removed)',
             loc='left', fontsize=16, fontweight='bold', pad=24)
H = 0.85
for k, (lab, m, c) in enumerate(BANDS):
    ax = fig.add_subplot(gs[1, k], sharex=a0)
    for i, xl in enumerate(XB[1:]):
        tt = np.sort(N.t[m & (N.x >= xl) & (N.x < xl + 5)].values); n = len(tt)
        ax.axhline(i, color='#eeeeee', lw=0.8, zorder=0)
        if n:
            xs = np.r_[np.datetime64(t0), tt, np.datetime64(t1)]; ys = np.r_[0, np.arange(1, n + 1), n] / n * H
            ax.fill_between(xs, i, i - ys, step='post', color=c, alpha=0.35, lw=0); ax.step(xs, i - ys, where='post', color=c, lw=1.5)
        ax.text(t1, i - H / 2, f' {n}', va='center', fontsize=11, color=c if n else '0.6')
    ax.set_ylim(len(XB) - 1.5, -1.05); ax.set_yticks(np.arange(len(XB) - 1) - H / 2)
    ax.set_yticklabels([f'{xl:+d} to {xl + 5:+d}' for xl in XB[1:]] if k == 0 else [], fontsize=11)
    if k == 0:
        ax.set_ylabel('along-fault bin x (km, from the M6.4 epicentre)\nEAST (top) → WEST (bottom)')
    ax.set_title(lab, loc='left', fontsize=14, fontweight='bold', color=c)
    for d, l, cc in EV:
        ax.axvline(d, color=cc, ls='--', lw=1)
    ax.set_xlabel('time')
for d, l, cc in EV:
    a0.axvline(d, color=cc, ls='--', lw=1.1); a0.text(d, a0.get_ylim()[1], l, color=cc, ha='right' if 'doublet' in l else 'center', va='bottom', fontsize=11)
fig.text(0.5, 0.035, 'Each row: cumulative count of that 5-km bin, scaled 0 → its own total (number at right). Slip of the 2022 M6.4 at x ≈ 0–31 km; '
         'Fortuna 2014 patch x ≈ 26–31 km on the fault. Catalogue M ≥ 1.5; detection may change with the network.', ha='center', fontsize=12, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_nonrep_growth')
tab = pd.DataFrame({lab.split('  ')[0]: [int((m & (N.x >= xl) & (N.x < xl + 5)).sum()) for xl in XB[1:]] for lab, m, c in BANDS}, index=[f'{xl:+d}..{xl + 5:+d}' for xl in XB[1:]])
for p, (a, b) in {'2014-15.8': ('2014', '2015-09-01'), '15.9-22.12': ('2015-09-01', '2022-12-20 10:34'), 'M6.4-M7.0': ('2022-12-20 10:34', '2024-12-05 18:44'), 'after M7.0': ('2024-12-05 18:44', '2027')}.items():
    w = N.t.between(pd.Timestamp(a), pd.Timestamp(b))
    tab[f'on {p}'] = [int((w & (N.y.abs() <= 3) & (N.x >= xl) & (N.x < xl + 5)).sum()) for xl in XB[1:]]
    tab[f'S {p}'] = [int((w & (N.y < -3) & (N.x >= xl) & (N.x < xl + 5)).sum()) for xl in XB[1:]]
print(len(N), 'non-repeating events;', int(R.rep.sum()), 'repeaters removed'); print(tab.to_string())
