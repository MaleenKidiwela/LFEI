#!/usr/bin/env python
"""Publication Figure 4: in the slab between the two hypocentres, M5 events came first. Matplotlib version of the page's D3 charts
'seq' (drawM4('seq', 2016, 2022.2)) and 'uD' (drawUser for the three deep atlas families, 2021.45-2022.05) in web/dynamics/index.html.
Data: web/dynamics/data/before.json (m4: [t, M, depth, km from S-D line, id]), user.json (D families), geo.json (TD).
(a) every M >= 4 within 15 km of the S-D line, 2016-2022.2, stem height = magnitude, colour = depth class; the M3.98 foreshock
5.75 h before the doublet as a dashed stem (drawn just left of the doublet, as on the page). (b) the three deep families (28-31 km),
one row each, with the M5.12 of 2021-07-18 and its M >= 4 aftershocks (depth > 25 km) and the doublet."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

R = '/home/seismic/LFE/web/dynamics/data'
B = json.load(open(f'{R}/before.json')); U = json.load(open(f'{R}/user.json')); G = json.load(open(f'{R}/geo.json'))
TD = G['TD']
DCOL = [P.OK['orange'], P.OK['green'], P.OK['purple'], P.OK['blue']]
DLAB = ['depth < 10 km', '10–17.5 km', '17.5–25 km', '> 25 km']
dcls = lambda z: DCOL[0 if z < 10 else 1 if z < 17.5 else 2 if z < 25 else 3]
DBL = {'nc71127029': 'ML 5.65', 'nc73666231': 'Mw 6.2'}
M51 = 2021.5442


def yd(y):
    return pd.Timestamp('1970-01-01') + pd.to_timedelta((np.asarray(y) - 1970) * 365.25, unit='D')


P.style()
fig = plt.figure(figsize=(P.COL2, 3.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 0.75], hspace=0.62, left=0.1, right=0.985, top=0.95, bottom=0.2)

# (a) M >= 4 within 15 km of the S-D line, 2016-2022.2
ax = fig.add_subplot(gs[0]); T0, T1 = 2016, 2022.2
ev = sorted([e for e in B['m4'] if T0 <= e[0] <= T1], key=lambda e: e[1])
for e in ev:
    dbl = e[4] in DBL
    ax.plot([yd(e[0])] * 2, [3.8, e[1]], color=P.RED if dbl else dcls(e[2]), lw=1.5 if e[1] >= 5 else 1.0, solid_capstyle='butt', zorder=3)
    if e[1] >= 5:
        if dbl: ax.scatter(yd(e[0]), e[1], marker='*', s=55, color=P.RED, edgecolor='white', lw=0.3, zorder=5)
        else: ax.scatter(yd(e[0]), e[1], marker='*', s=48, facecolor='white', edgecolor=P.M5, lw=0.8, zorder=5)
for e in ev:
    if e[1] >= 5:
        dbl = e[4] in DBL
        left = dbl or abs(e[0] - TD) < 1
        dx = pd.Timedelta(days=-24 if left else 24)
        ax.text(yd(e[0]) + dx, e[1], DBL.get(e[4], f'M{e[1]:.1f}'), fontsize=6.5, ha='right' if left else 'left', va='center',
                color=P.RED if dbl else P.M5)
tf = TD - 5.75 / 24 / 365.25
ax.plot([yd(tf) - pd.Timedelta(days=6)] * 2, [3.8, 3.98], color=DCOL[2], lw=1.6, ls=(0, (1.5, 1.2)), zorder=4)
ax.axvspan(yd(2021.45), yd(2022.05), color='#eef3f8', lw=0, zorder=0)
ax.text(yd(2021.75), 6.62, 'panel (b)', fontsize=6, color=P.MUTED, ha='center', va='bottom')
ax.set_xlim(pd.Timestamp('2016-01-01'), yd(T1)); ax.set_ylim(3.8, 6.6); ax.set_yticks([4, 5, 6]); ax.set_ylabel('Magnitude')
ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_title('M ≥ 4 within 15 km of the line from the ML 5.65 to the Mw 6.2 hypocentre', loc='left', pad=9, fontsize=7)
P.letter(ax, 'a', x=-0.06, y=1.06)

# (b) the three deep families
ax = fig.add_subplot(gs[1]); T0, T1 = 2021.45, 2022.05
fams = sorted(U['D'], key=lambda f: f['ev'][0][0])
af = [e for e in B['m4'] if 2021.5 < e[0] < 2022.05 and e[2] > 25 and e[4] not in DBL and abs(e[0] - M51) > 1e-3]
tr = ax.get_xaxis_transform()
for e in af:
    ax.axvline(yd(e[0]), color=P.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
ax.axvline(yd(M51), color=P.M5, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.scatter(yd(M51), 1.06, marker='*', s=48, facecolor='white', edgecolor=P.M5, lw=0.8, transform=tr, clip_on=False, zorder=5)
ax.text(yd(M51) - pd.Timedelta(days=2.5), 1.06, 'M5.12', fontsize=6.5, color=P.M5, ha='right', va='center', transform=tr)
for e in af:
    near = abs(e[0] - M51) < 0.02
    ax.text(yd(e[0]) + pd.Timedelta(days=1.5), 1.06 if not near else 1.06, f'M{e[1]:.2f}', fontsize=6, color=P.MUTED,
            ha='left', va='center', transform=tr)
ax.axvline(yd(TD), color=P.RED, lw=0.9, zorder=1)
ax.scatter(yd(TD), 1.06, marker='*', s=55, color=P.RED, edgecolor='white', lw=0.3, transform=tr, clip_on=False, zorder=5)
ax.text(yd(TD) - pd.Timedelta(days=2.5), 1.06, 'doublet', fontsize=6.5, color=P.RED, ha='right', va='center', transform=tr)
for i, f in enumerate(fams):
    ax.axhline(i, color=P.GRID, lw=0.5, zorder=0)
    for e in f['ev']:
        if T0 <= e[0] <= T1:
            c = dcls(e[2]); first = e[3] <= 0
            ax.scatter(yd(e[0]), i, marker='D', s=16, facecolor='white' if first else c, edgecolor=c, lw=0.8 if first else 0.3, zorder=3)
ax.set_yticks(range(len(fams))); ax.set_yticklabels([f"F{f['fam']}  {f['depth']:.1f} km" for f in fams], fontsize=6.5)
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.set_ylim(len(fams) - 0.5, -0.5)
ax.set_xlim(yd(T0), yd(T1))
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax.set_xlabel('Month (2021–2022)')
ax.set_title('Three deep families selected in the atlas (28–31 km)', loc='left', pad=12, fontsize=7)
P.letter(ax, 'b', x=-0.06, y=1.2)

h1 = [Line2D([], [], color=c, lw=1.2, label=l) for c, l in zip(DCOL, DLAB)]
h1 += [Line2D([], [], color=DCOL[2], lw=1.2, ls=(0, (1.5, 1.2)), label='M3.98 foreshock, 5.7 h before the doublet (a)')]
h2 = [Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.3, label='rupture'),
      Line2D([], [], marker='*', ls='', ms=6.5, mfc='white', mec=P.M5, mew=0.8, label='other M ≥ 5'),
      Line2D([], [], color=P.MUTED, lw=0.6, ls=(0, (2, 2)), label='M ≥ 4 aftershock of the M5.12 (b)'),
      Line2D([], [], marker='D', ls='', ms=3.4, color=DCOL[3], label='repeat (b)'),
      Line2D([], [], marker='D', ls='', ms=3.4, mfc='white', mec=DCOL[3], mew=0.8, label='first event of a family (b)')]
kw = dict(loc='lower center', fontsize=6.3, columnspacing=1.2, handletextpad=0.4)
fig.legend(handles=h1, bbox_to_anchor=(0.54, 0.045), ncol=len(h1), **kw)
fig.legend(handles=h2, bbox_to_anchor=(0.54, 0.0), ncol=len(h2), **kw)
print('aftershocks marked:', [(round(e[0], 4), e[1], e[2]) for e in af])
P.save(fig, 'fig04_slab_m5')
