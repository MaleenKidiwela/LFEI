#!/usr/bin/env python
"""Publication Figure 11: the M7.0 profile under the strict (0.95) and looser (0.90) linking rules (two columns). Same data and
selections as the page draft scripts/fig_m7_profile_rules.py: (a) USGS finite-fault slip, depth mean; (b) share of pre-M7.0 M >= 2.9
earthquakes within 10 km of the trace that were repeaters, strict (filled circles, data/sci/m7_locked) vs looser (open squares,
data/sci/m7_locked_90), each catalogue on its own rule, segments with >= 5 events, east-catalogue W1 dropped (that catalogue covers only
125.2-125.1 W of it); (c) every family event (clusters.csv fixed_90 / west_90, clusters with >= 2 members within the 10 km band) by
longitude and time, strict-rule families filled. Frame shared with Figure 10 (fig10_11_m7_common.py)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import fig10_11_m7_common as C

R = C.R; sh = C.sh
P95 = pd.read_csv(f'{R}/data/sci/m7_locked/profile_M2.9.csv'); P90 = pd.read_csv(f'{R}/data/sci/m7_locked_90/profile_M2.9.csv')
ev = []
for d, c95, c90, run in (('repeaters_2008_2026', 'fixed_95', 'fixed_90', 'east'), ('repeaters_west', 'west_95', 'west_90', 'west')):
    c = pd.read_csv(f'{R}/data/sci/{d}/clusters.csv'); c['yr'] = sh.dyr(c.Time); c['run'] = run
    c = c[c.Latitude.between(40.25, 40.5) & c.Longitude.between(-125.55, -124.3)]; c = c[C.dtr(c.Latitude, c.Longitude) <= 10]
    for col in (c95, c90):
        n = c[c[col] >= 0].groupby(col).size(); c[col + '_ok'] = c[col].isin(n[n >= 2].index)
    c['strict'] = c[c95 + '_ok']; c['loose'] = c[c90 + '_ok']; ev.append(c[['run', 'Longitude', 'yr', 'strict', 'loose']])
ev = pd.concat(ev)

P.style()
fig = plt.figure(figsize=(P.COL2, 156 * P.MM))
gs = fig.add_gridspec(3, 1, height_ratios=[0.75, 1.15, 2.1], hspace=0.16, left=0.085, right=0.99, top=0.975, bottom=0.155)
ax = [fig.add_subplot(gs[i]) for i in range(3)]

C.slip_panel(ax[0]); P.letter(ax[0], 'a', x=-0.045)

C.frame(ax[1]); C.seam(ax[1])
keep = lambda r: r.n_events >= 5 and not (r.run == 'old' and r.seg == 'W1')
C.share(ax[1], [(P95, 'old', 'strict', keep), (P90, 'old', 'loose', keep), (P95, 'west', 'strict', keep), (P90, 'west', 'loose', keep)])
ax[1].set_title('Before the M7.0: share of earthquakes that were repeaters, per segment, under each linking rule', loc='left', pad=3)
ax[1].tick_params(labelbottom=False); P.letter(ax[1], 'b', x=-0.045)

a = ax[2]; C.frame(a); C.seam(a)
pre = ev[ev.yr < C.T7]; post = ev[ev.yr >= C.T7]
L = pre[pre.loose & ~pre.strict]; Sx = pre[pre.strict]; pl = post[post.loose]
a.scatter(Sx.Longitude, Sx.yr, s=3.5, color=C.BEFORE, lw=0, zorder=3)
a.scatter(L.Longitude, L.yr, s=5, facecolor='white', edgecolor=C.BEFORE, lw=0.5, zorder=3)
a.scatter(pl.Longitude, pl.yr, s=3.5, color=C.AFTER, lw=0, zorder=3)
a.axhline(C.T7, color=P.RED, lw=1.0, zorder=2)
a.set_ylim(2008, 2027.2); a.set_yticks(range(2008, 2027, 2)); a.set_ylabel('Year'); a.set_xlabel('Longitude')
a.plot([-124.43, -124.43 + 5 / C.K], [2008.7] * 2, color=P.INK, lw=1.5, solid_capstyle='butt', zorder=5)
a.text(-124.43 + 2.5 / C.K, 2009.0, '5 km ≈ location scatter', ha='center', va='bottom', fontsize=6, zorder=6,
       bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
a.set_title('Every family event within 10 km of the fault trace (both catalogues, each event once per catalogue)', loc='left', pad=3)
P.letter(a, 'c', x=-0.045)

h = [Line2D([], [], marker='o', ls='', ms=3.5, color=P.MUTED, label='strict rule (0.95)'),
     Line2D([], [], marker='s', ls='', ms=3.2, mfc='white', mec=P.MUTED, mew=0.9, label='looser rule (0.90)'),
     Line2D([], [], color=C.EAST, lw=1.5, label='east catalogue'),
     Line2D([], [], color=C.WEST, lw=1.5, label='west catalogue'),
     Line2D([], [], marker='o', ls='', ms=2.5, color=C.BEFORE, label='before the M7.0, family under both rules'),
     Line2D([], [], marker='o', ls='', ms=2.8, mfc='white', mec=C.BEFORE, mew=0.5, label='before, family only under the looser rule'),
     Line2D([], [], marker='o', ls='', ms=2.5, color=C.AFTER, label='after the M7.0 (looser rule)')]
cm = C.common_handles()
fig.legend(handles=h[:4] + [cm[2]], loc='lower center', ncol=5, bbox_to_anchor=(0.53, 0.06), columnspacing=1.4, handletextpad=0.4)
fig.legend(handles=h[4:], loc='lower center', ncol=3, bbox_to_anchor=(0.53, 0.03), columnspacing=1.4, handletextpad=0.3)
fig.legend(handles=cm[:2], loc='lower center', ncol=2, bbox_to_anchor=(0.53, 0.0), columnspacing=1.6, handletextpad=0.4)
P.save(fig, 'fig11_m7_rules')
