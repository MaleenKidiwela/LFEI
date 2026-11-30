#!/usr/bin/env python
"""Publication Figure 2: repeating families in the creeping patch beside the ML 5.65 (patch S) switched back on in 2017.
Matplotlib version of the page's D3 charts uS, raster, rate and m4strip (web/dynamics/index.html, drawUser / drawRaster / drawRate /
drawM4). Data: web/dynamics/data/user.json (atlas selection U.S), before.json (families, fixed_sets, m4), geo.json (TD, T64).
Stacked panels on one shared time axis (2008 to 2026.9): (a) the 15 atlas-selected families, one row each, diamonds per event
coloured by event depth class (open = first event of the family); (b) all 64 families of patch S with events since 2012, the 15
selected in colour (family depth class), the others grey; (c) repeats per 100 family-years for fixed family sets; (d) M >= 4 within
15 km of the S-D line, stem height = magnitude."""
import sys, json
import numpy as np
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R = '/home/seismic/LFE/web/dynamics/data'
B = json.load(open(f'{R}/before.json')); U = json.load(open(f'{R}/user.json')); G = json.load(open(f'{R}/geo.json'))
TD, T64 = G['TD'], G['T64']
# depth classes as on the page (< 10, 10-17.5, 17.5-25, > 25 km), Okabe-Ito colours
DCOL = [P.OK['orange'], P.OK['green'], P.OK['purple'], P.OK['blue']]
DLAB = ['depth < 10 km', '10–17.5 km', '17.5–25 km', '> 25 km']
dcls = lambda z: DCOL[0 if z < 10 else 1 if z < 17.5 else 2 if z < 25 else 3]
DBL = {'nc71127029': 'ML 5.65', 'nc73666231': 'Mw 6.2'}
X0, X1 = 2008, 2026.9
BAND = '#eef3f8'

P.style()
users = sorted(U['S'], key=lambda f: f['ev'][0][0]); USERS = {f['fam'] for f in users}
fams = [f for f in B['families'] if any(e[0] >= 2012 for e in f['ev'])]
fig = plt.figure(figsize=(P.COL2, 6.6))
gs = fig.add_gridspec(4, 1, height_ratios=[len(users) * 0.14, len(fams) * 0.034, 1.25, 0.8], hspace=0.16,
                      left=0.115, right=0.985, top=0.955, bottom=0.115)
axs = [fig.add_subplot(gs[i]) for i in range(4)]
for ax in axs[1:]: ax.sharex(axs[0])


def marks(ax, labels=False):
    ax.axvspan(2015, 2017, color=BAND, lw=0, zorder=0)
    for t, c, lw in ((TD, P.RED, 0.9), (T64, P.RED, 0.9)):
        ax.axvline(t, color=c, lw=lw, zorder=1)
    if labels:
        tr = ax.get_xaxis_transform()
        ax.text(2016, 1.01, '2015–16', ha='center', va='bottom', fontsize=6.5, color=P.MUTED, transform=tr)
        ax.text(TD - 0.06, 1.01, 'doublet', ha='right', va='bottom', fontsize=6.5, color=P.RED, transform=tr)
        ax.text(T64 + 0.06, 1.01, 'M6.4', ha='left', va='bottom', fontsize=6.5, color=P.RED, transform=tr)


# (a) the 15 atlas-selected families
ax = axs[0]; marks(ax, labels=True)
for i, f in enumerate(users):
    ax.axhline(i, color=P.GRID, lw=0.5, zorder=1)
    for e in f['ev']:
        if X0 <= e[0] <= X1:
            c = dcls(e[2]); first = e[3] <= 0
            ax.scatter(e[0], i, marker='D', s=11, facecolor='white' if first else c, edgecolor=c, lw=0.7 if first else 0.3, zorder=3)
ax.set_yticks(range(len(users))); ax.set_yticklabels([f"F{f['fam']}  {f['depth']:.1f} km" for f in users], fontsize=6)
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_ylim(len(users) - 0.4, -0.6)
ax.set_title('15 families selected in the atlas (window 2016-12-16 to 2021-12-20)', loc='left', pad=11, fontsize=7)
P.letter(ax, 'a', x=-0.105, y=1.06)

# (b) all 64 families of patch S
ax = axs[1]; marks(ax)
for i, f in enumerate(fams):
    sel = f['fam'] in USERS
    for e in f['ev']:
        if e[0] >= X0:
            ax.plot([e[0]] * 2, [i + 0.1, i + 0.9], color=dcls(f['depth']) if sel else P.QUIET, lw=1.4 if sel else 1.0,
                    solid_capstyle='butt', zorder=3 if sel else 2)
ax.set_ylim(len(fams), 0); ax.set_yticks([0, 20, 40, 64]); ax.set_ylabel('Family (row)')
ax.set_title(f'All {len(fams)} families of the Petrolia creeping patch (selected in colour)', loc='left', pad=2, fontsize=7)
P.letter(ax, 'b', x=-0.105, y=1.0)

# (c) repeats per 100 family-years, fixed family sets
ax = axs[2]; marks(ax)
for v in (25, 50, 75, 100): ax.axhline(v, color=P.GRID, lw=0.5, zorder=0)
thin_n = []
for s in B['fixed_sets']:
    xs, ys = [], []
    for b in s['bins']: xs += [b[0], b[1]]; ys += [min(b[3], 100)] * 2
    main = s['set'] == 2015
    ax.plot(xs, ys, color=P.INK if main else P.QUIET, lw=1.5 if main else 0.8, zorder=4 if main else 3)
    if main: nmain = s['nfam']
    else: thin_n.append((s['set'], s['nfam']))
ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100]); ax.set_ylabel('Repeats per\n100 family-years')
ax.set_title('Repeat rate of fixed family sets', loc='left', pad=2, fontsize=7)
P.letter(ax, 'c', x=-0.105, y=1.0)
h_rate = [Line2D([], [], color=P.INK, lw=1.5, label=f'families with ≥ 2 events before 2015 (n = {nmain})'),
          Line2D([], [], color=P.QUIET, lw=0.8, label='sets defined before ' + ', '.join(str(a) for a, _ in thin_n) +
                 ' (n = ' + ', '.join(str(n) for _, n in thin_n) + ')')]

# (d) M >= 4 within 15 km of the S-D line
ax = axs[3]; marks(ax)
ev = [e for e in B['m4'] if X0 <= e[0] <= X1]
for e in sorted(ev, key=lambda e: e[1]):
    dbl = e[4] in DBL
    ax.plot([e[0]] * 2, [3.8, e[1]], color=P.RED if dbl else dcls(e[2]), lw=1.4 if e[1] >= 5 else 0.9, solid_capstyle='butt', zorder=3)
    if e[1] >= 5:
        if dbl: ax.scatter(e[0], e[1], marker='*', s=40, color=P.RED, edgecolor='white', lw=0.3, zorder=5)
        else: ax.scatter(e[0], e[1], marker='*', s=34, facecolor='white', edgecolor=P.M5, lw=0.7, zorder=5)
for e in ev:
    if e[1] >= 5:
        dbl = e[4] in DBL
        lab = DBL.get(e[4], f'M{e[1]:.1f}')
        left = dbl or e[0] > 2020
        ax.text(e[0] + (-0.12 if left else 0.12), e[1], lab, fontsize=6, ha='right' if left else 'left', va='center',
                color=P.RED if dbl else P.M5)
ax.set_ylim(3.8, 6.5); ax.set_yticks([4, 5, 6]); ax.set_ylabel('Magnitude')
ax.set_title('M ≥ 4 within 15 km of the line from the ML 5.65 to the Mw 6.2 hypocentre', loc='left', pad=2, fontsize=7)
P.letter(ax, 'd', x=-0.105, y=1.0)

ax.set_xlim(X0, X1); ax.set_xticks(range(2008, 2027, 2)); ax.set_xlabel('Year')
for a in axs[:-1]: a.tick_params(axis='x', labelbottom=False)

h1 = [Line2D([], [], marker='D', ls='', ms=3.2, color=c, label=l) for c, l in zip(DCOL, DLAB)]
h1 += [Line2D([], [], marker='D', ls='', ms=3.2, mfc='white', mec=P.MUTED, mew=0.7, label='first event of a family (a)'),
       Line2D([], [], color=P.QUIET, lw=1.0, label='family not selected (b)')]
h_rate[0].set_label(h_rate[0].get_label() + ' (c)'); h_rate[1].set_label(h_rate[1].get_label() + ' (c)')
h2 = [Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.3, label='rupture'),
      Line2D([], [], marker='*', ls='', ms=6.5, mfc='white', mec=P.M5, mew=0.7, label='other M ≥ 5'),
      Patch(color=BAND, label='2015–16')] + h_rate
kw = dict(loc='lower center', fontsize=6.3, columnspacing=1.2, handletextpad=0.4)
fig.legend(handles=h1, bbox_to_anchor=(0.55, 0.026), ncol=len(h1), **kw)
fig.legend(handles=h2, bbox_to_anchor=(0.55, 0.0), ncol=len(h2), **kw)
P.save(fig, 'fig02_patchS_repeaters')
