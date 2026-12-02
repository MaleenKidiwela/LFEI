"""Quick look (user 2026-12-01): relocated earthquakes in fault coordinates, (a) map rotated to the fault, (b) along-fault section,
coloured by time. Usage: fig_hdd_other_time.py [other|all]. other: the 390 pre-M6.4 background events (viridis) ->
figures/hdd_other_time_alongfault.png; all: the whole relocated catalogue 2014-2026, green-pink-yellow (user) ->
figures/hdd_all_time_alongfault.png. Data data/sci/ferndale_hypodd/run_main/reloc.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; MODE = sys.argv[1] if len(sys.argv) > 1 else 'other'
YMAX = float(sys.argv[2]) if len(sys.argv) > 2 else None      # optional: keep only events within +-YMAX km of the fault (user: 7)
sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())
PF.style()
D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); D['x'], D['y'] = xy(D.lat, D.lon)
t = pd.to_datetime(D.time.str[:19]); D['yr'] = t.dt.year + (t.dt.dayofyear - 0.5) / 365.25
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
SEG = None
if YMAX:
    D = D[D.y.abs() <= YMAX]
if MODE == 'events':                                    # user: gradient changes linked to major events
    G = D.sort_values('yr')
    EV = [pd.Timestamp('2014-01-01'), pd.Timestamp('2021-12-20 20:10'), pd.Timestamp('2022-12-20 10:34'), pd.Timestamp('2024-12-05 18:44'),
          pd.Timestamp('2026-12-01')]
    COLS = [('#00441b', '#c7e9c0'), ('#7a0177', '#fcc5c0'), ('#a63603', '#fdd0a2'), ('#9a7400', '#fff3a0')]   # dark at each event, fading with time
    tt = pd.to_datetime(G.time.str[:19])
    k = np.clip(np.searchsorted(np.array(EV[1:-1], dtype='datetime64[ns]'), tt.values, side='right'), 0, 3)
    lo = np.array([EV[i] for i in k], dtype='datetime64[ns]'); hi = np.array([EV[i + 1] for i in k], dtype='datetime64[ns]')
    G = G.assign(u=k + (tt.values - lo) / (hi - lo))
    from matplotlib.colors import ListedColormap  # noqa: E402
    seg = [LinearSegmentedColormap.from_list(f's{i}', c)(np.linspace(0, 1, 64)) for i, c in enumerate(COLS)]
    CM = ListedColormap(np.vstack(seg)); V0, V1 = 0, 4; SEG = EV
    TIT = f'All relocated earthquakes, Jan 2014 – Nov 2026, {len(G)} events, hypoDD'; OUTN = 'hdd_all_time_events'
elif MODE == 'all':
    G = D.sort_values('yr'); CM = LinearSegmentedColormap.from_list('ppy', ['#006d2c', '#e7298a', '#ffd92f']); V0, V1 = 2014, 2027
    TIT = f'All relocated earthquakes, Jan 2014 – Nov 2026, {len(G)} events, hypoDD'; OUTN = 'hdd_all_time_alongfault'
else:
    G = D[D.grp == 'other'].sort_values('yr'); CM = 'viridis'; V0, V1 = 2014, 2023
    TIT = f'Background earthquakes before the M6.4: Jan 2014 – Dec 2022, {len(G)} events, hypoDD relocated'; OUTN = 'hdd_other_time_alongfault'
HR = 2 * YMAX if YMAX else 20
fig, (am, ax) = plt.subplots(2, 1, figsize=(20, 11.6 - 0.26 * (20 - HR)), sharex=True, gridspec_kw=dict(height_ratios=[HR, 18], hspace=0.12))
kw = dict(c=G.u if MODE == 'events' else G.yr, cmap=CM, vmin=V0, vmax=V1, s=10 + 6 * np.clip(G.mag, 0.5, 4.7) ** 2, lw=0.4, edgecolor='k', alpha=.9)
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
for _, g in coast.groupby('seg'):
    cx, cy = xy(g.lat.values, g.lon.values); am.plot(cx, cy, color=PF.COAST, lw=1.2, zorder=1)
am.axhline(0, color='#E69F00', lw=3, alpha=.55, zorder=1)
am.text(49.5, 0.3, 'fault trace (M6.4 aftershocks)', ha='right', va='bottom', fontsize=12, color='#b35806')
am.scatter(G.x, G.y, **kw, zorder=3)
am.plot(0, 0, '*', ms=26, mfc=PF.STAR, mec=PF.INK, mew=1.2, zorder=5)
am.set_xlim(-15, 50); am.set_ylim((-YMAX, YMAX) if YMAX else (-12, 8)); am.set_aspect('equal'); am.grid(color='#ececec', lw=.8)
am.set_ylabel('across fault (km, NNW ↑)')
am.set_title(f'(a) Map view (rotated to the fault). {TIT}',
             loc='left', fontsize=16, fontweight='bold')
sc = ax.scatter(G.x, G.depth, **kw)
ax.plot(0, 17.6, '*', ms=26, mfc=PF.STAR, mec=PF.INK, mew=1.2, zorder=5)
ax.text(0.6, 16.9, 'M6.4 (2022)', ha='left', va='bottom', fontsize=13, fontweight='bold')
ax.set_xlim(-15, 50); ax.set_ylim(30, 12); ax.set_aspect('equal'); ax.grid(color='#ececec', lw=.8)
ax.set_xlabel('distance along the fault (km, ENE →)'); ax.set_ylabel('depth (km)')
ax.set_title(f'(b) Along-fault section (events within ±{YMAX:g} km of the fault)' if YMAX else '(b) Along-fault section (all distances from the fault)', loc='left', fontsize=16, fontweight='bold')
cb = fig.colorbar(sc, ax=[am, ax], fraction=0.025 if MODE == 'events' else 0.02, pad=0.06, shrink=0.75 if MODE == 'events' else 0.6); cb.ax.yaxis.set_ticks_position('left'); cb.ax.yaxis.set_label_position('left'); cb.set_label('time (year)')
if MODE == 'events':
    cb.set_ticks([]); cb.set_label('')
    labs = ['Jan 2014', 'Petrolia doublet\n20 Dec 2021', 'M6.4\n20 Dec 2022', 'M7.0\n5 Dec 2024', 'Nov 2026']
    for i, lab in enumerate(labs):
        cb.ax.axhline(i, color='k', lw=1.5 if 0 < i < 4 else 0)
        cb.ax.text(1.25, i, lab, transform=cb.ax.get_yaxis_transform(), ha='left', va='center', fontsize=12, fontweight='bold' if 0 < i < 4 else None)
    for yv in range(2015, 2022):                       # year ticks inside the long interseismic segment
        u = (pd.Timestamp(f'{yv}-01-01') - SEG[0]) / (SEG[1] - SEG[0])
        cb.ax.plot([-0.25, 0], [u, u], color='k', lw=1, clip_on=False, transform=cb.ax.get_yaxis_transform())
        cb.ax.text(-0.35, u, str(yv), transform=cb.ax.get_yaxis_transform(), ha='right', va='center', fontsize=11)
    for i, nm in enumerate(['2014 → doublet', 'doublet → M6.4', 'M6.4 → M7.0', 'after M7.0']):
        cb.ax.text(0.5, i + 0.5, nm, rotation=90, ha='center', va='center', fontsize=10.5, color=PF.INK)
if MODE == 'all':
    for yv, lab in ((2014.3, 'Fortuna swarm'), (2021.97, 'Petrolia doublet'), (2022.97, 'M6.4'), (2024.97, 'M7.0')):
        cb.ax.axhline(yv, color='k', lw=1.5); cb.ax.text(1.0, yv, '— ' + lab, transform=cb.ax.get_yaxis_transform(), ha='left', va='center', fontsize=11.5)
PF.OUT = f'{R0}/figures'; PF.save(fig, OUTN + (f'_y{YMAX:g}' if YMAX else ''))
