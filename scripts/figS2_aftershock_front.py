"""Supporting Figure S2 of the 'Dynamics before large earthquake rupture' manuscript: how the doublet's aftershock zone filled.
Reproduces the page's D3 chart 'front' (web/dynamics/index.html, drawFront) in matplotlib from web/dynamics/data/after.json and geo.json,
same selections: catalog events (M >= 2) from 0.03 d after the doublet to the 2022 M6.4, epicentral distance from their own (nearer)
hypocentre (lon x 85.0 km, lat x 111.2 km), drawn at 40 km if farther; background-removed median distance per time bin (bins with significant
excess, P < 0.01) with 90 % bootstrap interval; shaded band = synthetic recovery test without migration (5-95 %)."""
import sys, json
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import paperfig as P

P.style()
D = '/home/seismic/LFE/web/dynamics/data'
A = json.load(open(f'{D}/after.json')); G = json.load(open(f'{D}/geo.json'))
T64, H = G['T64'], G['hyp']
COL = {'S': P.OK['orange'], 'D': P.OK['blue']}
NAME = {'S': 'nearer the ML 5.65 (ML 5.65 side)', 'D': 'nearer the Mw 6.2 (Mw 6.2 side)'}

fig, ax = plt.subplots(figsize=(P.COL1, 2.9))
fig.subplots_adjust(left=0.13, right=0.98, top=0.90, bottom=0.29)


def dist(e):
    h = H[e[6]]
    return np.hypot((e[3] - h[1]) * 85.0, (e[2] - h[0]) * 111.2)


ev = [e for e in A['events'] if e[1] >= 0.03 and e[0] < T64 and e[5] >= 2.0]
for cl in ('S', 'D'):
    sub = [e for e in ev if e[6] == cl]
    ax.scatter([e[1] for e in sub], [min(40, dist(e)) for e in sub], s=[5 if e[5] >= 3 else 2.2 for e in sub],
               color=COL[cl], alpha=0.45, lw=0, zorder=2)
SV = A['summary']['front_synthetic_vs_observed']['rows']
for f in A['front']:
    c = COL[f['cluster']]
    mid = lambda r: np.sqrt(r[0] * r[1])
    sigrows = [r for r in f['rows'] if r[11] is not None and r[11] < 0.01 and r[6] is not None]
    sig = {r[0] for r in sigrows}
    sv = []
    for s in SV:
        if s[0] == f['cluster'] and s[3] is not None and s[1] in sig:
            rr = next(r for r in f['rows'] if r[0] == s[1]); sv.append((mid(rr), min(40, s[3]), min(40, s[4])))
    sv = np.array(sv)
    ax.fill_between(sv[:, 0], sv[:, 1], sv[:, 2], color=c, alpha=0.13, lw=0, zorder=1)
    pts = np.array([(mid(r), r[6], np.nan if r[7] is None else r[7], np.nan if r[8] is None else r[8]) for r in sigrows])
    for p in pts:
        if not np.isnan(p[2]):
            ax.plot([p[0], p[0]], [p[2], p[3]], color=c, lw=0.9, zorder=4)
    ax.plot(pts[:, 0], pts[:, 1], color=c, lw=1.5, marker='o', ms=3.3, mec='white', mew=0.4, zorder=5)
for d, lab, ha in ((30, 'ML 5.65 side back to\nbackground after ~30 d', 'right'), (200, 'Mw 6.2 side\nafter ~200 d', 'right')):
    ax.axvline(d, color=P.MUTED, ls=(0, (2, 3)), lw=0.7, zorder=0)
    ax.text(d * (0.93 if ha == 'right' else 1.07), 41.0, lab, ha=ha, va='bottom', fontsize=6, color=P.MUTED, clip_on=False)
ax.set_xscale('log'); ax.set_xlim(0.03, 400); ax.set_ylim(0, 40.5)
ax.set_xticks([0.1, 1, 10, 30, 100, 364]); ax.set_xticklabels(['0.1 d', '1 d', '10 d', '30 d', '100 d', '1 yr'])
ax.set_xticks([], minor=True)
ax.set_yticks([0, 10, 20, 30, 40])
ax.set_xlabel('Time after the doublet'); ax.set_ylabel('Distance from own hypocentre (km)')

h = [Line2D([], [], color=COL['S'], marker='o', ms=3, lw=1.3, label=NAME['S']),
     Line2D([], [], color=COL['D'], marker='o', ms=3, lw=1.3, label=NAME['D']),
     Line2D([], [], color=P.INK, marker='o', ms=3, lw=1.3, label='median, background removed (90 % interval)'),
     Line2D([], [], color=P.QUIET, marker='o', ls='', ms=2, label='earthquake, M ≥ 2 (larger: M ≥ 3)'),
     Patch(color=P.QUIET, alpha=0.4, label='synthetic test, no migration (5–95 %)')]
fig.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(0.53, 0.0), columnspacing=0.9, handletextpad=0.4, fontsize=6)
P.save(fig, 'figS2_aftershock_front')

allev = [e for e in A['events'] if e[1] >= 0 and e[0] < T64 and e[5] >= 2.0]
print('events shown', len(ev), '| in first 0.03 d (not shown):', sum(e[1] < 0.03 for e in allev), '| drawn at 40 km:', sum(dist(e) > 40 for e in ev))
for f in A['front']:
    print(f['cluster'], [(r[0], r[1], r[6], r[11]) for r in f['rows'] if r[11] is not None and r[11] < 0.01 and r[6] is not None])
