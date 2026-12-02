#!/usr/bin/env python
"""(2026-12-01, user: 'make a poster figure on the method of separation + some writing')
Method panel for the LFE coda dv/v source/receiver separation (run srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200;
scripts/sci_ducellier_src_rcv_inversion.py; numbers from logs/srcrcv_shelly60_tau37_align_mc200.log and NOTES 2026-11-26/27).
(a) real geometry: the 306 family-station paths used (map view) from the run's input files (same filters as the inversion);
(b) schematic cross-section (true depth scale) of how a deep or a shallow change is seen;
(c) toy example of the decomposition on a family x station grid (illustrative numbers);
text: idea, model, measurement, solution, checks, result.
Output poster/lfe_separation_method.{pdf,png}.  Usage: python -I scripts/poster_lfe_separation_method.py"""
import glob
import re
import sys

import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PF.style()
plt.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Nimbus Sans', 'mathtext.it': 'Nimbus Sans:italic',
                     'mathtext.bf': 'Nimbus Sans:bold'})
D = f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200'
ST = pd.read_csv(f'{D}/source_terms.csv', dtype={'fam': str}).set_index('fam')
RT = pd.read_csv(f'{D}/receiver_terms.csv').set_index('sta')
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
DEEP, SHAL, COMM, INK, GREY = '#5e3c99', '#b35806', '#4d4d4d', PF.INK, '#bdbdbd'

# paths used (same filters as the inversion: finite, |dv/v| < 1.9 %, >= 5 bins per path, families/stations in the final solution)
paths = []
for f in glob.glob(f'{R0}/data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv'):
    m = re.search(r'shelly(\d+)_.*_tau3-7_([A-Z0-9]+)\.csv$', f)
    if not m or m.group(1) not in ST.index or m.group(2) not in RT.index:
        continue
    q = pd.read_csv(f, usecols=['dvv_joint_pct', 'err_joint_pct'])
    if (np.isfinite(q.dvv_joint_pct) & np.isfinite(q.err_joint_pct) & (q.dvv_joint_pct.abs() < 1.9)).sum() >= 5:
        paths.append(m.groups())
# (10, BRIC) and (17, BRIC) are in today's input files but not in the run (receiver_terms n_fam for BRIC is 2 lower): drop them
paths = [p_ for p_ in paths if p_ not in {('10', 'BRIC'), ('17', 'BRIC')}]
cf = pd.Series([p_[0] for p_ in paths]).value_counts(); cs = pd.Series([p_[1] for p_ in paths]).value_counts()
assert (cf.reindex(ST.index).fillna(0) == ST.n_sta).all() and (cs.reindex(RT.index).fillna(0) == RT.n_fam).all()
print(len(paths), 'paths (match the run: families n_sta and stations n_fam)')

fig = plt.figure(figsize=(24, 15))
gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 1.6, 1.0], height_ratios=[1.0, 0.78], wspace=0.10, hspace=0.22,
                      left=0.035, right=0.985, top=0.90, bottom=0.05)

# ---------------- (a) real paths, map view
am = fig.add_subplot(gs[0, 0])
for _, g in coast.groupby('seg'):
    am.plot(g.lon, g.lat, '-', color=PF.COAST, lw=1.0, zorder=1)
for fm, sta in paths:
    am.plot([ST.lon[fm], RT.lon[sta]], [ST.lat[fm], RT.lat[sta]], '-', color=GREY, lw=0.6, alpha=0.6, zorder=2)
am.scatter(RT.lon, RT.lat, marker='^', s=200, c='white', edgecolor=SHAL, lw=2.0, zorder=4)
am.scatter(ST.lon, ST.lat, marker='*', s=300, c=DEEP, edgecolor='white', lw=0.6, zorder=5)
am.set_xlim(-124.45, -122.85); am.set_ylim(39.42, 40.68); am.set_aspect(1 / np.cos(np.radians(40.05)))
am.xaxis.set_major_formatter(lambda x, p: f'{-x:.1f}°W'); am.yaxis.set_major_formatter(lambda y, p: f'{y:.1f}°N')
am.set_xticks([-124.2, -123.6, -123.0]); am.set_yticks([39.5, 40.0, 40.5]); am.tick_params(labelsize=12)
am.set_title(f'(a) The network: {len(paths)} family–station paths', loc='left', fontsize=19, fontweight='bold')
am.legend(handles=[Line2D([], [], ls='', marker='*', ms=18, mfc=DEEP, mec='white', label=f'LFE family ({len(ST)}), 22–29 km deep'),
                   Line2D([], [], ls='', marker='^', ms=13, mfc='white', mec=SHAL, mew=2, label=f'station ({len(RT)})'),
                   Line2D([], [], color=GREY, lw=2, label='path with a dv/v series')],
          loc='lower left', fontsize=13, frameon=True, framealpha=0.95)

# ---------------- (b) schematic cross-section, true depth scale
ax = fig.add_subplot(gs[0, 1])
xs = np.array([4, 16, 30, 44, 70, 84])                      # stations (km along a W-E profile)
xf = np.array([52, 58, 64])                                 # three families
zf = np.array([26.0, 27.5, 24.0])
ax.axhspan(-0.5, 0, color='#f2e6d9', zorder=0)
ax.fill_between([0, 90], 0, 32, color='#fafafa', zorder=0)
ax.plot([0, 90], [21.0, 30.5], '--', color='#7a7a7a', lw=1.5, zorder=1)
ax.text(2, 20.2, 'plate interface (schematic)', fontsize=12, color='#7a7a7a', rotation=-6)
kS, jD = 1, 1                                               # highlighted station and family
for j in range(3):
    for k in range(len(xs)):
        col, lw, z = GREY, 1.2, 2
        if k == kS:
            col, lw, z = SHAL, 2.6, 3
        if j == jD:
            col, lw, z = DEEP, 2.6, 3
        ax.plot([xf[j], xs[k]], [zf[j], 0], '-', color=col, lw=lw, zorder=z, alpha=0.95)
ax.add_patch(Ellipse((xs[kS], 1.3), 9, 2.6, fc=SHAL, alpha=0.30, ec=SHAL, lw=1.5, zorder=4))
ax.add_patch(Ellipse((xf[jD], zf[jD]), 10, 4.0, fc=DEEP, alpha=0.25, ec=DEEP, lw=1.5, zorder=4))
ax.scatter(xs, np.zeros_like(xs) - 0.05, marker='^', s=260, c='white', edgecolor=SHAL, lw=2, zorder=6, clip_on=False)
ax.scatter(xf, zf, marker='*', s=520, c=DEEP, edgecolor='white', lw=0.8, zorder=6)
ax.text(xs[kS] + 5.2, 1.6, 'shallow\nchange', fontsize=13, color=SHAL, fontweight='bold', va='center', ha='left', linespacing=1.0)
ax.text(xf[jD], 31.6, 'deep change', fontsize=13, color=DEEP, fontweight='bold', va='center', ha='center')
for k, x_ in enumerate(xs):
    ax.text(x_, -1.7, f'S{k + 1}', ha='center', va='bottom', fontsize=13, fontweight='bold', color=SHAL)
for j, (x_, z_) in enumerate(zip(xf, zf)):
    ax.text(x_ + (2.2 if j != 0 else -2.2), z_ + 0.4, f'F{j + 1}', ha='left' if j != 0 else 'right', va='top', fontsize=13,
            fontweight='bold', color=DEEP)
ax.legend(handles=[Line2D([], [], color=SHAL, lw=3, label='every path to S2 crosses the shallow change under S2  →  shallow term $r_{\\mathrm{S2}}$'),
                   Line2D([], [], color=DEEP, lw=3, label='every path from F2 crosses the deep change near F2  →  deep term $s_{\\mathrm{F2}}$'),
                   Line2D([], [], color=GREY, lw=3, label='a change along all paths  →  common term $C$')],
          loc='upper center', bbox_to_anchor=(0.5, -0.17), fontsize=13.5, frameon=False, handlelength=2.2)
ax.set_xlim(0, 90); ax.set_ylim(33.5, -3.0); ax.set_aspect('equal')
ax.set_xlabel('distance (km)', fontsize=13); ax.set_ylabel('depth (km)', fontsize=13); ax.tick_params(labelsize=12)
ax.set_title('(b) Why the paths separate deep from shallow (true depth scale)', loc='left', fontsize=19, fontweight='bold')

# ---------------- (c) toy decomposition on a family x station grid
gsc = gs[1, :2].subgridspec(1, 7, width_ratios=[1, 0.22, 1, 0.22, 1, 0.22, 1], wspace=0.05)
nf, ns = 4, 6
rng = np.random.default_rng(3)
Cm = np.full((nf, ns), -0.06)
Sm = np.zeros((nf, ns)); Sm[1, :] = -0.05; Sm[2, :] = 0.02; Sm -= Sm.mean(0)
Rm = np.zeros((nf, ns)); Rm[:, 1] = -0.10; Rm[:, 4] = 0.04; Rm -= Rm.mean(1, keepdims=True)
Dm = Cm + Sm + Rm + rng.normal(0, 0.012, (nf, ns))
cmap = plt.get_cmap('RdBu'); norm = plt.Normalize(-0.15, 0.15)
mats = [(Dm, 'measured\n$\\mathrm{d}v/v\\,(j,k)$', INK), (Cm, 'common\n$C$', COMM), (Sm, 'deep  $s_j$\n(one value per row)', DEEP),
        (Rm, 'shallow  $r_k$\n(one value per column)', SHAL)]
ops = ['=', '+', '+']
for i, (M, ttl, col) in enumerate(mats):
    a = fig.add_subplot(gsc[0, 2 * i])
    a.imshow(M, cmap=cmap, norm=norm, aspect='equal')
    a.set_xticks(range(ns)); a.set_xticklabels([f'S{k + 1}' for k in range(ns)], fontsize=11)
    a.set_yticks(range(nf)); a.set_yticklabels([f'F{j + 1}' for j in range(nf)], fontsize=11)
    a.set_xticks(np.arange(-0.5, ns), minor=True); a.set_yticks(np.arange(-0.5, nf), minor=True)
    a.grid(which='minor', color='white', lw=2); a.tick_params(which='minor', length=0)
    a.set_title(ttl, fontsize=15, fontweight='bold', color=col)
    for s_ in a.spines.values():
        s_.set_edgecolor(col); s_.set_linewidth(2.5)
    if i == 0:
        a.text(-0.12, 1.42, '(c) One time bin, toy numbers: the grid is split into one constant, one value per row and one per column',
               transform=a.transAxes, fontsize=19, fontweight='bold', va='bottom')
    if i < 3:
        o = fig.add_subplot(gsc[0, 2 * i + 1]); o.axis('off')
        o.text(0.5, 0.5, ops[i], ha='center', va='center', fontsize=44, fontweight='bold', color=INK)
cax = fig.add_axes([0.10, 0.065, 0.45, 0.018])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation='horizontal', extend='both')
cb.set_label('dv/v (%)   red = slower', fontsize=13); cb.ax.tick_params(labelsize=11)
fig.text(0.56, 0.07, '+ path offsets $o_{jk}$\n+ noise $\\varepsilon$', fontsize=13, color=PF.MUTED, va='center')

# ---------------- text column
at = fig.add_subplot(gs[:, 2]); at.axis('off')
at.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle='round,pad=0.0,rounding_size=0.02', transform=at.transAxes,
                            fc='#f7f7f7', ec='#d0d0d0', lw=1.5, zorder=0))
# blocks: ('p', paragraph) wrapped text; ('eq', mathtext) centred display equation; ('def', [(symbol, meaning)]) aligned list
blocks = [
    ('Idea', INK, [('p', 'Each LFE family is a repeating source on the plate interface, recorded at many stations; each station '
                         'records many families. A change near one family moves every path from it; a change under one station '
                         'moves every path to it.')]),
    ('Model', INK, [('eq', r'$\mathrm{d}v/v\,(j,k,t) = C(t) + s_j(t) + r_k(t) + o_{jk} + \varepsilon$'),
                    ('def', [(r'$j,\ k$', 'LFE family, station'), (r'$C(t)$', 'common to all paths'),
                             (r'$s_j(t)$', 'deep: near family $j$'), (r'$r_k(t)$', 'shallow: under station $k$'),
                             (r'$o_{jk}$', 'constant offset of each path'), (r'$\varepsilon$', 'noise')]),
                    ('p', r'In each bin the $s_j$ sum to zero over families and the $r_k$ over stations, so a change at all '
                          r'families and stations at once goes into $C$; $C$ cannot be split into "all deep" and "all shallow".')]),
    ('Measurement', INK, [('p', 'LFE stacks in 60-day bins, coda S+3 to S+7 s, aligned on S, stretched against a reference: '
                                '17,670 dv/v values on 306 paths (25 families × 26 stations), 115 bins, 2008–2026.')]),
    ('Solution', INK, [('p', 'Weighted least squares with robust (Huber) weights; smoothing in time chosen by cross-validation. '
                             'Errors from Monte Carlo noise solves and jackknife (leave one family or station out). '
                             r'Planted 0.5 % steps come back at ×0.94 in $C$, ×0.73 in $s_j$, ×0.70 in $r_k$.')]),
    ('Result', DEEP, [('p', r'Common drops at the quakes: 2021 −0.017 ± 0.008 %, 2022 −0.052 ± 0.008 %, 2024 M7 −0.059 ± 0.007 %. '
                            r'Deep terms $s_j$: no family-specific step at any quake (median −0.003 to +0.005 %, mixed signs). '
                            r'The quake drops sit in $C$ and in a few station terms $r_k$.')]),
]
import textwrap  # noqa: E402
rend = fig.canvas.get_renderer()
def place(y, txt, x=0.05, **kw):               # place a text and return the y (axes coords) just below it
    t_ = at.text(x, y, txt, transform=at.transAxes, va='top', **kw)
    return t_.get_window_extent(rend).transformed(at.transAxes.inverted()).y0
def nb(t):                                     # keep numbers and units together
    return t.replace(' %', ' %').replace('± ', '± ').replace(' ±', ' ±')
y = 0.975
for head, col, items in blocks:
    y = place(y, head, fontsize=20, fontweight='bold', color=col) - 0.008
    for kind, body in items:
        if kind == 'p':
            y = place(y, textwrap.fill(nb(body), 50), fontsize=14.5, color=INK, linespacing=1.25) - 0.010
        elif kind == 'eq':
            y = place(y - 0.002, body, x=0.5, ha='center', fontsize=19, color=INK) - 0.012
        else:
            for sym, mean in body:
                y1 = place(y, sym, x=0.08, fontsize=15.5, color=INK)
                y2 = place(y, mean, x=0.27, fontsize=14.5, color=INK)
                y = min(y1, y2) - 0.004
            y -= 0.006
    y -= 0.018
print(f'text column ends at y = {y:.3f} (axes coords; must be > 0)')

fig.suptitle('Separating deep from shallow changes with LFE families', fontsize=30, fontweight='bold', y=0.975)
PF.save(fig, 'lfe_separation_method')
