"""Small multiples by time window (user 2026-12-01: continuous time gradient hard to read): whole hypoDD-relocated catalogue
(run_main, 1162 events, no grouping). Each row = one window: its events coloured, all other events light grey; left map rotated to
the fault (x along, y across), right along-fault section, true scale. -> figures/hdd_time_windows.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'
YMAX = float(sys.argv[1]) if len(sys.argv) > 1 else None      # optional: only events within +-YMAX km of the fault (user: 7)
sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())
PF.style()
D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); D['x'], D['y'] = xy(D.lat, D.lon)
D['t'] = pd.to_datetime(D.time.str[:19])
if YMAX:
    D = D[D.y.abs() <= YMAX]
W = [('2014-01-01', '2015-09-01', 'Jan 2014 – Aug 2015', 'incl. the 2014 Fortuna swarm', '#009E73'),
     ('2015-09-01', '2021-12-20 20:10', 'Sep 2015 – 20 Dec 2021', 'interseismic, incl. the 2015–16 swarm', '#0072B2'),
     ('2021-12-20 20:10', '2022-12-20 10:34', '20 Dec 2021 – 20 Dec 2022', 'Petrolia doublet to the M6.4', '#CC79A7'),
     ('2022-12-20 10:34', '2024-12-05 18:44', '20 Dec 2022 – 5 Dec 2024', 'M6.4 and aftershocks, to the M7.0', '#D55E00'),
     ('2024-12-05 18:44', '2027-01-01', '5 Dec 2024 – Nov 2026', 'after the M7.0', '#E69F00')]
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
sz = lambda m: 6 + 5 * np.clip(m, 0.5, 4.7) ** 2
HR = 2 * YMAX if YMAX else 20
fig, A = plt.subplots(len(W), 2, figsize=(23, (3.75 - 0.08 * (20 - HR)) * len(W)), gridspec_kw=dict(wspace=0.06, hspace=0.36))
for i, (a, b, lab, desc, c) in enumerate(W):
    s = D[(D.t >= a) & (D.t < b)]; o = D.drop(s.index)
    am, ax = A[i]
    for _, g in coast.groupby('seg'):
        cx, cy = xy(g.lat.values, g.lon.values); am.plot(cx, cy, color=PF.COAST, lw=1, zorder=1)
    am.axhline(0, color='#E69F00', lw=2.5, alpha=.45, zorder=1)
    am.scatter(o.x, o.y, s=sz(o.mag) * .6, c='#dcdcdc', lw=0, zorder=2)
    ax.scatter(o.x, o.depth, s=sz(o.mag) * .6, c='#dcdcdc', lw=0, zorder=2)
    am.scatter(s.x, s.y, s=sz(s.mag), c=c, lw=.5, edgecolor='k', alpha=.9, zorder=3)
    ax.scatter(s.x, s.depth, s=sz(s.mag), c=c, lw=.5, edgecolor='k', alpha=.9, zorder=3)
    for q, zz in ((am, 0), (ax, 17.6)):
        q.plot(0, zz, '*', ms=20, mfc='white' if i < 3 else PF.STAR, mec=PF.INK, mew=1.2, zorder=5)
    am.set_xlim(-15, 50); am.set_ylim((-YMAX, YMAX) if YMAX else (-12, 8)); am.set_aspect('equal'); ax.set_xlim(-15, 50); ax.set_ylim(30, 12); ax.set_aspect('equal')
    for q in (am, ax):
        q.grid(color='#f0f0f0', lw=.8)
    am.set_ylabel('across fault (km)'); ax.set_ylabel('depth (km)')
    am.text(0, 1.05, f'{"abcde"[i]}. {lab}:  {desc}  ({len(s)} events)', transform=am.transAxes, fontsize=18, fontweight='bold', color=c, va='bottom')
    if i == len(W) - 1:
        am.set_xlabel('along fault (km, ENE →)'); ax.set_xlabel('along fault (km, ENE →)')
fig.suptitle(f'Ferndale fault earthquakes by time window (hypoDD relocated, {len(D):,} events' + (f' within ±{YMAX:g} km of the fault)' if YMAX else ')'), fontsize=23, fontweight='bold', y=0.958)
fig.text(0.5, 0.928, 'Left: map view rotated to the fault (NNW up, orange line = fault trace).  Right: along-fault section' + (f' (events within ±{YMAX:g} km).' if YMAX else ', all distances from the fault.') + '  '
         'Grey = events at all other times; star = M6.4 hypocentre.', ha='center', fontsize=14.5, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'hdd_time_windows' + (f'_y{YMAX:g}' if YMAX else ''))
print({w[2]: int(((D.t >= w[0]) & (D.t < w[1])).sum()) for w in W})
