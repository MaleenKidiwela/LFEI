#!/usr/bin/env python
"""Publication Figure 3: creep rate of patch S from repeating earthquakes (Nadeau & Johnson, 1998), right axis the 3 MPa crack model
(about 13x lower). Matplotlib version of the page's D3 chart 'creep' (web/dynamics/index.html, drawCreep). Data: web/dynamics/data/
before.json (creep: per family set, bins [t0, t1, n_repeats, NJ mm/yr, crack mm/yr, cumulative]), geo.json (TD)."""
import sys, json
import numpy as np
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = '/home/seismic/LFE/web/dynamics/data'
B = json.load(open(f'{R}/before.json')); G = json.load(open(f'{R}/geo.json')); TD = G['TD']
YMAX = 110

P.style()
fig, ax = plt.subplots(figsize=(P.COL1, 2.45))
fig.subplots_adjust(left=0.13, right=0.86, top=0.95, bottom=0.29)
for v in range(20, 101, 20): ax.axhline(v, color=P.GRID, lw=0.5, zorder=0)
thin = []
for s in B['creep']:
    xs, ys = [], []
    for b in s['bins']: xs += [b[0], b[1]]; ys += [min(b[3], YMAX)] * 2
    main = s['set'] == 2015
    ax.plot(xs, ys, color=P.INK if main else P.QUIET, lw=1.5 if main else 0.8, zorder=4 if main else 3)
    if main: nmain = s['nfam']
    else: thin.append((s['set'], s['nfam']))
ax.axvline(TD, color=P.RED, lw=0.9, zorder=2)
ax.text(TD + 0.12, YMAX - 2, 'doublet', color=P.RED, fontsize=6.5, ha='left', va='top')
ax.annotate('30–40 mm/yr', xy=(2018.6, 30.6), xytext=(2017.6, 66), fontsize=6.5, ha='center', va='bottom', color=P.INK,
            arrowprops=dict(arrowstyle='-', color=P.INK, lw=0.5, shrinkA=1, shrinkB=1))
for x, y, t in ((2015.9, 20, '5–16'), (TD + 0.5, 13, '9')):
    ax.text(x, y, t, ha='center', va='bottom', fontsize=6.5, color=P.INK)
ax.set_xlim(2012, 2026.9); ax.set_ylim(0, YMAX); ax.set_xticks(range(2012, 2027, 2))
ax.set_xlabel('Year'); ax.set_ylabel('Creep rate (mm/yr)\nNadeau & Johnson')
c = next(s for s in B['creep'] if s['set'] == 2015)
rat = float(np.median([b[4] / b[3] for b in c['bins'] if b[3] > 0]))
ax2 = ax.secondary_yaxis('right', functions=(lambda y: y * rat, lambda y: y / rat))
ax2.set_ylabel('Creep rate (mm/yr)\n3 MPa crack model'); ax2.spines['right'].set_visible(True)
print(f'crack / NJ median ratio {rat:.4f} (1/{1 / rat:.1f})')
h = [Line2D([], [], color=P.INK, lw=1.5, label=f'families with ≥ 2 events before 2015 (n = {nmain})'),
     Line2D([], [], color=P.QUIET, lw=0.8, label='family sets defined before ' + ', '.join(str(a) for a, _ in thin) + ' (n = ' + ', '.join(str(n) for _, n in thin) + ')')]
fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=6.3)
P.save(fig, 'fig03_creep')
