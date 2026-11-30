#!/usr/bin/env python
"""Publication Figure 1: repeating families within 15 km of each rupture's hypocentre (ML 5.65 and Mw 6.2 of 2021-12-20, M6.4 of
2022-12-20). Data: web/dynamics/data/loading.json (scripts/make_dynamics_loading.py), M >= 5 from ComCat (sci_slip_history.load_comcat).
Per row: (a) true-scale depth section toward the active families; (b) every repeat in the final two years, families nearest first;
(c) repeats per 12 months ending on the rupture's anniversary since 2013, the final year highlighted (replaces the running 12-month
count, which the user found hard to read, 2026-11-30)."""
import sys, json, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = '/home/seismic/LFE'
L = json.load(open(f'{R}/web/dynamics/data/loading.json')); H = L['hyp']; TD, T64 = L['TD'], L['T64']
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
Q = sh.load_comcat(); Q = Q[Q.mag >= 5.0]
KX = 111.2 * np.cos(np.radians(40.4))
ROWS = [('S', TD, 'ML 5.65, 2021-12-20, 16.5 km'), ('D', TD, 'Mw 6.2, 2021-12-20, 27.0 km'), ('M64', T64, 'M6.4, 2022-12-20, 17.9 km')]


def ydate(y):
    return pd.Timestamp('1970-01-01') + pd.to_timedelta((np.asarray(y) - 1970) * 365.25, unit='D')


P.style()
fig = plt.figure(figsize=(P.COL2, 7.4))
gs = fig.add_gridspec(3, 3, width_ratios=[1.0, 1.05, 0.95], wspace=0.42, hspace=0.62, left=0.07, right=0.99, top=0.97, bottom=0.095)
for k, (key, t, title) in enumerate(ROWS):
    P0 = H[key]; V = L['volumes'][key]; fams = V['fams']
    rep = lambda f, a, b: [e for e in f['ev'] if e[2] > 0 and a <= e[0] < b]
    for f in fams: f['nA'] = len(rep(f, t - 1, t)); f['born'] = t - 1 <= f['first'] < t
    act = [f for f in fams if f['nA'] > 0]
    cen = (np.mean([f['lat'] for f in act]), np.mean([f['lon'] for f in act]))
    az = np.arctan2((cen[1] - P0[1]) * KX, (cen[0] - P0[0]) * 111.2); ux, uy = np.sin(az), np.cos(az)
    prj = lambda la, lo: ((lo - P0[1]) * KX) * ux + ((la - P0[0]) * 111.2) * uy
    # M >= 5 (not the ruptures) within 15 km (3-D) in the two years before
    q = Q[(Q.yr >= t - 2) & (Q.yr < t - 1e-4)].copy()
    q['d3'] = np.sqrt(((q.longitude - P0[1]) * KX) ** 2 + ((q.latitude - P0[0]) * 111.2) ** 2 + (q.depth - P0[2]) ** 2); q = q[q.d3 <= 15]

    # (a) depth section, true scale
    ax = fig.add_subplot(gs[k, 0]); ax.set_aspect('equal')
    th = np.linspace(0, 2 * np.pi, 200); ax.plot(15 * np.cos(th), P0[2] + 15 * np.sin(th), color=P.QUIET, lw=0.5, ls=(0, (2, 2)))
    quiet = [f for f in fams if f['nA'] == 0]
    ax.scatter([prj(f['lat'], f['lon']) for f in quiet], [f['depth'] for f in quiet], s=5, facecolor='none', edgecolor=P.QUIET, lw=0.5, zorder=2)
    for f in sorted(act, key=lambda f: f['nA']):
        c = P.BLUE[min(f['nA'], 3) - 1]
        ax.scatter(prj(f['lat'], f['lon']), f['depth'], s=16, color=c, edgecolor=P.INK if f['born'] else 'white', lw=0.9 if f['born'] else 0.4, zorder=3)
    near = min(act, key=lambda f: f['d3']); xn = prj(near['lat'], near['lon'])
    ax.plot([0, xn], [P0[2], near['depth']], color=P.INK, lw=0.7, zorder=4)
    lx, ly = xn / 2, (P0[2] + near['depth']) / 2
    if abs(xn) < 5: ax.text(lx - 1.2, ly, f"{near['d3']:.1f} km", ha='right', va='center', fontsize=6.5)
    else: ax.text(lx, ly - 1.0, f"{near['d3']:.1f} km", ha='center', va='bottom', fontsize=6.5)
    ax.scatter(0, P0[2], marker='*', s=110, color=P.RED, edgecolor='white', lw=0.4, zorder=5)
    for r in q.itertuples():
        ax.scatter(prj(r.latitude, r.longitude), r.depth, marker='*', s=55, facecolor='white', edgecolor=P.M5, lw=0.8, zorder=5)
        ax.text(prj(r.latitude, r.longitude) + 0.6, r.depth + 1.9, f'M{r.mag:.1f}', fontsize=6, color=P.M5, va='center', ha='left')
    ax.set_xlim(-16.5, 16.5); ax.set_ylim(P0[2] + 16.5, P0[2] - 16.5)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15]); ax.set_ylabel('Depth (km)')
    ax.set_xlabel('Distance toward active families (km)')
    ax.set_title(title, loc='left', fontweight='bold', pad=3)
    P.letter(ax, 'adg'[k], x=-0.2)

    # (b) raster of repeats, final two years
    ax = fig.add_subplot(gs[k, 1])
    rows = sorted(act, key=lambda f: f['d3'])
    ax.axvspan(ydate(t - 1), ydate(t), color='#eef3f8', lw=0)
    for i, f in enumerate(rows):
        for e in f['ev']:
            if t - 2 <= e[0] <= t + 0.1:
                ax.plot([ydate(e[0])] * 2, [i + 0.12, i + 0.88], color=(P.INK if f['born'] else P.BLUE[2]) if e[2] > 0 else P.QUIET, lw=1.3, solid_capstyle='butt')
    for r in q.itertuples():
        ax.axvline(ydate(r.yr), color=P.M5, lw=0.6, ls=(0, (2, 2)))
        tr = plt.matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
        ax.scatter(ydate(r.yr), 1.035, marker='*', s=38, facecolor='white', edgecolor=P.M5, lw=0.7, clip_on=False, zorder=5, transform=tr)
        ax.text(ydate(r.yr) + pd.Timedelta(days=14), 1.035, f'M{r.mag:.1f}', fontsize=6, color=P.M5, ha='left', va='center', transform=tr)
    if key == 'M64':
        ax.axvline(ydate(TD), color=P.RED, lw=0.6, ls=(0, (2, 2))); ax.text(ydate(TD) - pd.Timedelta(days=8), 1.035, 'doublet', fontsize=6, color=P.RED, ha='right', va='center', transform=plt.matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes))
    ax.axvline(ydate(t), color=P.RED, lw=1.0)
    ax.set_ylim(len(rows), 0); ax.set_xlim(ydate(t - 2), ydate(t + 0.08))
    ax.set_yticks(np.arange(len(rows)) + 0.5); ax.set_yticklabels([f"F{f['fam']}" for f in rows], fontsize=5.5 if len(rows) > 12 else 6)
    ax.tick_params(axis='y', length=0)
    ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m'))
    ax.set_title(f'Repeats of the {len(rows)} families active in the final year', loc='left', pad=14)
    P.letter(ax, 'beh'[k], x=-0.16 if len(rows) > 12 else -0.12)

    # (c) repeats per 12 months ending on the anniversary
    ax = fig.add_subplot(gs[k, 2])
    ends = np.arange(t, 2013.999, -1.0)[::-1]
    cnt = np.array([sum(len(rep(f, e - 1, e)) for f in fams) for e in ends])
    lab = [f'{int(round(e - 1))}' for e in ends]
    cols = [P.QUIET] * (len(cnt) - 1) + [P.RED]
    ax.bar(range(len(cnt)), cnt, color=cols, width=0.75)
    ax.text(len(cnt) - 1, cnt[-1] + max(cnt) * 0.03, str(cnt[-1]), ha='center', va='bottom', fontsize=6.5, color=P.RED, fontweight='bold')
    ax.axhline(cnt[:-1].max(), color=P.MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.text(len(cnt) - 1.55, cnt[:-1].max() + max(cnt) * 0.03, f'highest earlier: {cnt[:-1].max()}', fontsize=6, color=P.MUTED, va='bottom', ha='right')
    ax.set_xticks(range(len(cnt))); ax.set_xticklabels([f"'{l[-2:]}" for l in lab], fontsize=6)
    if key == 'M64':      # user 2026-11-30: the same spot had a swarm with repeats in Dec 2015 - Mar 2016 (F2702, F2716)
        i16 = lab.index('2016')
        ax.annotate('swarm at the same spot,\nDec 2015 – Mar 2016', xy=(i16, cnt[i16] + 0.05), xytext=(i16 - 0.4, cnt[i16] + 2.0),
                    fontsize=6, color=P.INK, ha='left', va='bottom', arrowprops=dict(arrowstyle='-', color=P.INK, lw=0.5, shrinkA=1, shrinkB=1))
    ax.set_ylim(0, max(cnt) * 1.22); ax.set_ylabel('Repeats per year')
    ax.set_xlabel(f'Year ending on {pd.Timestamp(ydate(t)).strftime("%d %b")}')
    ax.set_title('All families within 15 km', loc='left', pad=3)
    P.letter(ax, 'cfi'[k], x=-0.2)

h = [Line2D([], [], marker='*', ls='', ms=8, color=P.RED, label='rupture hypocentre'),
     Line2D([], [], marker='o', ls='', ms=4, color=P.BLUE[0], label='1 repeat in final year'),
     Line2D([], [], marker='o', ls='', ms=4, color=P.BLUE[1], label='2 repeats'),
     Line2D([], [], marker='o', ls='', ms=4, color=P.BLUE[2], label='≥ 3 repeats'),
     Line2D([], [], marker='o', ls='', ms=4, color=P.BLUE[1], mec=P.INK, mew=0.9, label='family new that year'),
     Line2D([], [], marker='o', ls='', ms=3, mfc='none', mec=P.QUIET, label='quiet family'),
     Line2D([], [], marker='*', ls='', ms=6, mfc='white', mec=P.M5, label='M ≥ 5 in the 2 years before')]
h2 = [Line2D([], [], marker='|', ls='', ms=7, mew=1.4, color=P.BLUE[2], label='repeat of an older family'),
      Line2D([], [], marker='|', ls='', ms=7, mew=1.4, color=P.INK, label='repeat of a family new in the final year'),
      Line2D([], [], marker='|', ls='', ms=7, mew=1.4, color=P.QUIET, label='first event of a family'),
      Line2D([], [], color=P.RED, lw=1.0, label='rupture'), plt.Rectangle((0, 0), 1, 1, color='#eef3f8', label='final year')]
fig.legend(handles=h, loc='lower center', ncol=7, bbox_to_anchor=(0.5, 0.008), columnspacing=1.0, handletextpad=0.3)
fig.legend(handles=h2, loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.016), columnspacing=1.2, handletextpad=0.4)
P.save(fig, 'fig01_families_near_hypocentres')
