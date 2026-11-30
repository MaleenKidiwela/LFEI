#!/usr/bin/env python
"""Publication Figure 10: the 2024-12-05 M7.0 along the Mendocino fault (two columns). Same data and selections as the page draft
scripts/fig_m7_profile.py: (a) USGS finite-fault slip, depth mean per 0.01 deg of longitude; (b) share of M >= 2.9 earthquakes within
10 km of the trace that were repeaters before the M7.0, per segment, each catalogue on its own (strict) rule, segments with >= 5 events,
95 % intervals (data/sci/m7_locked/profile_M2.9.csv, E7_detectability.csv); (c) every repeat (events.csv, version allM, within 10 km
of the trace) by longitude and time. Frame shared with Figure 11 (fig10_11_m7_common.py)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import fig10_11_m7_common as C

R = C.R
PR = pd.read_csv(f'{R}/data/sci/m7_locked/profile_M2.9.csv'); X = pd.read_csv(f'{R}/data/sci/m7_locked/E7_detectability.csv')
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[(E.version == 'allM') & E.Latitude.between(40.25, 40.5) & E.Longitude.between(-125.55, -124.3)]
E = E[C.dtr(E.Latitude, E.Longitude) <= 10]

P.style()
fig = plt.figure(figsize=(P.COL2, 150 * P.MM))
gs = fig.add_gridspec(3, 1, height_ratios=[0.75, 1.15, 2.1], hspace=0.16, left=0.085, right=0.99, top=0.975, bottom=0.13)
ax = [fig.add_subplot(gs[i]) for i in range(3)]

# (a) slip
C.slip_panel(ax[0]); P.letter(ax[0], 'a', x=-0.045)

# (b) repeater share, strict rule
C.frame(ax[1]); C.seam(ax[1])
keep = lambda r: r.n_events >= 5
C.share(ax[1], [(PR, 'old', 'strict', keep), (PR, 'west', 'strict', keep)])
xe = X[(X.run == 'old') & X.seg.isin(['R_hyp', 'R_peak', 'R_fade'])]
ax[1].text(-124.985, 0.535, f'Slipped stretch, east catalogue: 0 of {int(xe.n_events.sum())} at M ≥ 2.9;\n'
           f'about {xe.expected_if_like_creeping_strip.sum():.0f} expected if like the creeping zone\n(same magnitudes and station coverage).\n'
           'M 2.5–2.9: 7 % vs 32 %', ha='left', va='top', fontsize=6, color=P.INK, linespacing=1.25)
ax[1].set_title('Before the M7.0: share of earthquakes that were repeaters, per segment', loc='left', pad=3)
ax[1].tick_params(labelbottom=False); P.letter(ax[1], 'b', x=-0.045)

# (c) every repeat through time
a = ax[2]; C.frame(a, shade=True); C.seam(a)
pre = E[E.yr < C.T7]; post = E[E.yr >= C.T7]
a.scatter(pre.Longitude, pre.yr, s=3.5, color=C.BEFORE, lw=0, zorder=3)
a.scatter(post.Longitude, post.yr, s=3.5, color=C.AFTER, lw=0, zorder=3)
b24 = pre[(pre.yr >= 2024.28) & (pre.yr < 2024.42) & (pre.Longitude < -125.0)]
a.scatter(b24.Longitude, b24.yr, s=26, facecolor='none', edgecolor=P.INK, lw=0.7, zorder=4)
f6 = E[E.fam == 6107].sort_values('yr').iloc[0]
a.scatter([f6.Longitude], [f6.yr], marker='D', s=20, facecolor='white', edgecolor=P.INK, lw=0.9, zorder=5)
a.annotate('F6107, 12 h before', (f6.Longitude, f6.yr), (f6.Longitude + 0.05, f6.yr - 2.2), fontsize=6, ha='left', va='center',
           arrowprops=dict(arrowstyle='-', lw=0.5, color=P.INK, shrinkA=1, shrinkB=3))
a.axhline(C.T7, color=P.RED, lw=1.0, zorder=2)
a.set_ylim(2008, 2027.2); a.set_yticks(range(2008, 2027, 2)); a.set_ylabel('Year')
a.set_xlabel('Longitude')
a.plot([-124.43, -124.43 + 5 / C.K], [2008.7] * 2, color=P.INK, lw=1.5, solid_capstyle='butt', zorder=5)
a.text(-124.43 + 2.5 / C.K, 2009.0, '5 km ≈ location scatter', ha='center', va='bottom', fontsize=6, zorder=6,
       bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
a.set_title('Every repeat within 10 km of the fault trace', loc='left', pad=3)
P.letter(a, 'c', x=-0.045)

h = [Line2D([], [], color=C.EAST, lw=1.5, label='east catalogue'),
     Line2D([], [], color=C.WEST, lw=1.5, label='west catalogue'),
     Line2D([], [], marker='o', ls='', ms=2.5, color=C.BEFORE, label='repeat before the M7.0'),
     Line2D([], [], marker='o', ls='', ms=2.5, color=C.AFTER, label='repeat after the M7.0'),
     Line2D([], [], marker='o', ls='', ms=5, mfc='none', mec=P.INK, mew=0.7, label='Apr–Jun 2024 west-side burst'),
     Line2D([], [], marker='D', ls='', ms=3.5, mfc='white', mec=P.INK, mew=0.9, label='first event of family F6107')]
fig.legend(handles=h, loc='lower center', ncol=6, bbox_to_anchor=(0.53, 0.03), columnspacing=1.2, handletextpad=0.3)
fig.legend(handles=C.common_handles(), loc='lower center', ncol=3, bbox_to_anchor=(0.53, 0.0), columnspacing=1.6, handletextpad=0.4)
P.save(fig, 'fig10_m7_profile')
