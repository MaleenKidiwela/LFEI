"""Poster figure: hypoDD relocation of the Ferndale-fault earthquakes 2014-2026 (user 2026-12-01: 'make this poster quality').
Message: relocation collapses the 2022 M6.4 aftershocks onto a vertical plane; the 2014 Fortuna swarm lies ON that plane, the
interseismic clusters (user's term: all 2014-2022 swarm-patch events incl. the 2015-16 swarm) lie 5.7 km SOUTH of it. Catalogue (left) vs relocated (right), true-scale sections.
Data: data/sci/ferndale_hypodd/run_main/reloc.csv (scripts/hdd_run.py, after Fable plan + code reviews), robustness numbers from
data/sci/ferndale_hypodd/checks_metrics.csv (scripts/hdd_checks.py). Style scripts/posterfig.py -> poster/ferndale_hypodd_relocation.{pdf,png}."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
exec(src[:src.index('Ev = pd.read_csv')], globals())          # fitted trace (az 72.3), EPI, xy()
PF.style()

D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv')
import re  # noqa: E402
NDT = int(re.search(r'# dtimes total =\s+(\d+)', open(f'{R0}/data/sci/ferndale_hypodd/run_main/hypoDD.stdout').read()).group(1))
M = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/checks_metrics.csv').set_index('run')
var = M.drop(index=['main', 'chk_istart1'])
D['x0'], D['y0'] = xy(D.latitude, D.longitude); D['x1'], D['y1'] = xy(D.lat, D.lon)
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')

D['grp'] = D.grp.replace({'patch (other years)': 'interseismic', '2015-16 swarm': 'interseismic'})   # user: one group, 'interseismic clusters'
GR = [('other', '#a6a6a6', 'other earthquakes'),
      ('interseismic', '#0072B2', 'interseismic clusters south of the fault, 2014–2022'),
      ('M6.4 + aftershocks', '#D55E00', '2022 M6.4 and aftershocks'),
      ('Fortuna 2014', '#5e3c99', '2014 Fortuna swarm')]
sz = lambda m: 3 + 3.2 * np.clip(m, 0.5, 4.5) ** 2
T64 = (EPI[0], EPI[1])
L = lambda x, y: (EPI[1] + (O[0] + x * U[0] + y * V[0]) / KX, EPI[0] + (O[1] + x * U[1] + y * V[1]) / KY)

fig = plt.figure(figsize=(24, 17.2))
gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.56, 0.66], hspace=0.20, wspace=0.10, left=0.05, right=0.985, top=0.885, bottom=0.03)
fig.text(0.5, 0.985, 'Relocating the Ferndale fault earthquakes, 2014–2026', ha='center', va='top', fontsize=34, fontweight='bold')
fig.text(0.5, 0.950, f'hypoDD double-difference relocation of {len(D):,} NCSN earthquakes from {NDT:,} '
         'catalogue P and S differential times (NCEDC picks, 1-D model of Furlong et al. 2024)', ha='center', va='top', fontsize=17, color=PF.MUTED)

XS = [(3, 13, 'beside the main M6.4 slip', 'x = 3–13 km'), (22, 35, 'Fortuna end of the fault', 'x = 22–35 km')]
for k, (lab, la, lo, z, xx, yy) in enumerate([('NCSN catalogue', 'latitude', 'longitude', 'depth_cat', 'x0', 'y0'),
                                             ('hypoDD relocated', 'lat', 'lon', 'depth', 'x1', 'y1')]):
    am = fig.add_subplot(gs[0, k]); ax = fig.add_subplot(gs[1, k])
    for _, g in coast.groupby('seg'):
        am.plot(g.lon, g.lat, color=PF.COAST, lw=1.2, zorder=1)
    xs = np.array([-15, 50]); am.plot(*L(xs, 0 * xs), color='#E69F00', lw=3, alpha=.55, zorder=1, solid_capstyle='round')
    for (a, b, _, short), ls in zip(XS, ('-', '-')):                       # cross-section boxes
        bx = np.array([[a, -12], [b, -12], [b, 8], [a, 8], [a, -12]])
        am.plot(*L(bx[:, 0], bx[:, 1]), color=PF.INK, lw=1.2, ls=(0, (5, 3)), zorder=4)
        tx, ty = L(np.array([(a + b) / 2]), np.array([8.8]))
        am.text(tx[0], ty[0], short, ha='center', va='bottom', fontsize=12, color=PF.INK, rotation=72.3 - 90 + 90 - 72.3 + 17.7)
    for g, c, _ in GR:
        s = D[D.grp == g]
        am.scatter(s[lo], s[la], s=sz(s.mag), c=c, alpha=.75, lw=0, zorder=3 if g != 'other' else 2)
        ax.scatter(s[xx], s[z], s=sz(s.mag), c=c, alpha=.75, lw=0, zorder=3 if g != 'other' else 2)
    am.plot(EPI[1], EPI[0], '*', ms=30, mfc=PF.STAR, mec=PF.INK, mew=1.2, zorder=6)
    am.set_xlim(-124.62, -123.80); am.set_ylim(40.37, 40.74); am.set_aspect(1 / np.cos(np.radians(40.55)))
    am.xaxis.set_major_formatter(lambda x, p: f'{-x:.1f}°W'); am.yaxis.set_major_formatter(lambda y, p: f'{y:.1f}°N')
    am.set_xticks([-124.5, -124.2, -123.9]); am.set_yticks([40.4, 40.5, 40.6, 40.7])
    am.set_title(f'({"ab"[k]}) {lab}: map', loc='left', fontsize=20, fontweight='bold')
    ax.set_xlim(-15, 50); ax.set_ylim(30, 12); ax.set_aspect('equal')
    ax.set_xlabel('distance along the fault (km, ENE →)'); ax.set_ylabel('depth (km)')
    ax.set_title(f'({"cd"[k]}) {lab}: along-fault section (all events, true scale)', loc='left', fontsize=20, fontweight='bold')
    ax.plot(0, D.loc[D.mag.idxmax(), z], '*', ms=26, mfc=PF.STAR, mec=PF.INK, mew=1.2, zorder=6)
    for a, b, _, _ in XS:
        ax.axvspan(a, b, color='#f2f2f2', zorder=0, lw=0)
    ax.grid(color='#ececec', lw=.8)
am0 = fig.axes[0]
am0.text(-124.43, 40.545, '2022 M6.4', fontsize=15, fontweight='bold', ha='center', va='bottom')
fig.legend(handles=[Line2D([], [], ls='', marker='o', ms=13, mfc=c, mec='none', label=f'{t} ({(D.grp == g).sum()})') for g, c, t in GR[::-1]]
           + [Line2D([], [], color='#E69F00', lw=3, alpha=.55, label='fault trace (fit to the aftershocks)'),
              Line2D([], [], color=PF.INK, lw=1.2, ls=(0, (5, 3)), label='cross-section boxes (e–h)'),
              Line2D([], [], ls='', marker='*', ms=20, mfc=PF.STAR, mec=PF.INK, label='M6.4 hypocentre')],
           loc='upper center', bbox_to_anchor=(0.5, 0.928), ncol=8, fontsize=13.5, handletextpad=0.3, columnspacing=1.0)

# row 3: four cross sections + text
g3 = gs[2, :].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.55], wspace=0.16)
num = iter('efgh')
for j, (a, b, name, short) in enumerate(XS):
    for k, (lab, z, yy, xx) in enumerate([('catalogue', 'depth_cat', 'y0', 'x0'), ('relocated', 'depth', 'y1', 'x1')]):
        ac = fig.add_subplot(g3[0, 2 * j + k])
        ac.axvline(0, color='#E69F00', lw=3, alpha=.55, zorder=1)
        for g, c, _ in GR:
            q = D[(D.grp == g) & D[xx].between(a, b)]
            ac.scatter(q[yy], q[z], s=sz(q.mag), c=c, alpha=.8, lw=0, zorder=3 if g != 'other' else 2)
        ac.set_xlim(-11, 7); ac.set_ylim(30, 12); ac.set_aspect('equal'); ac.grid(color='#ececec', lw=.8)
        ac.set_xlabel('across fault (km, NNW →)')
        if j == 0 and k == 0: ac.set_ylabel('depth (km)')
        ac.set_title(f'({next(num)}) {short}, {lab}', loc='left', fontsize=17, fontweight='bold')
        if k == 1 and j == 0:
            ac.annotate('interseismic\nclusters, 5.7 km\nsouth of the plane', xy=(-5.0, 18.0), xytext=(-10.5, 13.2), fontsize=14, color='#0072B2',
                        fontweight='bold', arrowprops=dict(arrowstyle='-', color='#0072B2', lw=1.5), va='top')
            ac.annotate('M6.4 aftershocks:\nvertical plane,\n0.7 km thick', xy=(0.2, 20.5), xytext=(-10.5, 25.3), fontsize=14, color='#D55E00',
                        fontweight='bold', arrowprops=dict(arrowstyle='-', color='#D55E00', lw=1.5), va='top')
        if k == 1 and j == 1:
            ac.annotate('Fortuna swarm\non the plane\n(0.1 km off)', xy=(-0.6, 18.3), xytext=(-10.5, 13.2), fontsize=14, color='#5e3c99',
                        fontweight='bold', arrowprops=dict(arrowstyle='-', color='#5e3c99', lw=1.5), va='top')
        if j == 0 or k == 1:
            ac.set_yticklabels([]) if not (j == 0 and k == 0) else None
at = fig.add_subplot(g3[0, 4]); at.axis('off')
r = lambda c: (var[c].min(), var[c].max())
ISR = (5.7, 5.9)                                       # median offset of the merged group over the 28 re-runs (5.71-5.86 km)
txt = [('What the relocation shows', None),
       ('The 2022 M6.4 aftershocks collapse onto one vertical plane (dip 89°), 0.7 km thick, '
        '16–20 km deep, along the whole 30 km that slipped.', 'b'),
       ('The 2014 Fortuna swarm sits on that plane (0.1 km off), at the ENE end of the 2022 rupture: '
        'the swarm was on the fault that broke 8 years later.', 'b'),
       (f'The interseismic clusters (Nov 2014 – Dec 2022, {(D.grp == "interseismic").sum()} events, incl. the 2015–16 swarm and the '
        '2021–22 swarm that began right after the Dec 2021 Petrolia doublet) lie 5.7 km south of the plane (80 % within 4.3–6.4 km), '
        'at the same depth (18–20 km): beside the fault, not on it.', 'b'),
       ('How robust', None),
       (f'28 re-runs (Vp/Vs 1.73 and 1.85, P only, stations to 150 km, only the 60 stations present before and after 2019, '
        f'start locations moved ±3 km in depth or ±1 km sideways, each of the 20 most-used stations left out): '
        f'plane thickness {r("plane_width")[0]:.2f}–{r("plane_width")[1]:.2f} km, dip {r("plane_dip")[0]:.0f}–{r("plane_dip")[1]:.0f}°, '
        f'interseismic clusters {ISR[0]:.1f}–{ISR[1]:.1f} km south, Fortuna {-r("fo_off_plane")[1]:.1f}–{-r("fo_off_plane")[0]:.1f} km off the plane. '
        'These test stability, not resolution: the true thickness of the plane may be smaller.', 'b')]
import textwrap  # noqa: E402
rend = fig.canvas.get_renderer(); yy = 1.04; H = at.get_window_extent(rend).height
for t, kind in txt:                                     # stack blocks by their rendered height
    if kind is None:
        h = at.text(0, yy, t, fontsize=20, fontweight='bold', va='top', transform=at.transAxes)
    else:
        h = at.text(0, yy, textwrap.fill(t, 52), fontsize=14.5, va='top', transform=at.transAxes, linespacing=1.25)
    yy -= h.get_window_extent(rend).height / H + (0.025 if kind is None else 0.045)
PF.save(fig, 'ferndale_hypodd_relocation')
