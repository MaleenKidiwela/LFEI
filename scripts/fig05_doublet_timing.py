#!/usr/bin/env python
"""Publication Figure 5: the 2021-12-20 doublet in time and distance. Matplotlib version of the page's D3 chart 'rup'
(web/dynamics/index.html, drawRupture): 3-D distance from the first (ML 5.65) hypocentre against time; the Mw 6.2 started 11.0 s
after and 31.5 km away (apparent speed 2.9 km/s); P (6.5 km/s) and S (3.8 km/s) waves from the first hypocentre. The S-wave arrival
at the second hypocentre (31.5 / 3.8 = 8.3 s, 2.7 s before the Mw 6.2; numbers from the page text) is marked."""
import sys
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt

DT, DR = 11.0, 31.5          # s, km (page: Mw 6.2 at +11.0 s, 31.5 km in 3-D)
VP, VS = 6.5, 3.8            # km/s
XM, YM = 16, 40

P.style()
fig, ax = plt.subplots(figsize=(P.COL1, 2.3))
fig.subplots_adjust(left=0.12, right=0.97, top=0.96, bottom=0.18)
for v, lab in ((VP, 'P waves, 6.5 km/s'), (VS, 'S waves, 3.8 km/s')):
    t1 = min(XM, YM / v)
    ax.plot([0, t1], [0, t1 * v], color=P.QUIET, lw=1.0, zorder=1)
    left = v == VP
    ax.text(t1 + (-0.3 if left else 0.3), YM - 0.5, lab, color=P.MUTED, fontsize=6.5, ha='right' if left else 'left', va='top')
ts = DR / VS
ax.plot([ts, DT], [DR, DR], color=P.MUTED, lw=0.6, ls=(0, (1.5, 1.5)), zorder=2)
ax.text(10.05, DR + 0.7, f'{DT - ts:.1f} s', fontsize=6.5, ha='center', va='bottom')
ax.plot([ts], [DR], marker='o', ms=2.5, color=P.MUTED, zorder=3)
ax.text(ts + 0.2, DR - 0.9, f'{ts:.1f} s', fontsize=6.5, color=P.MUTED, ha='left', va='top')
ax.plot([0, DT], [0, DR], color=P.RED, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax.scatter([0], [0], marker='*', s=90, color=P.RED, edgecolor='white', lw=0.4, zorder=5, clip_on=False)
ax.scatter([DT], [DR], marker='*', s=130, color=P.RED, edgecolor='white', lw=0.4, zorder=5)
ax.text(0.6, 0.6, 'ML 5.65, 20:10:20.3 UTC', fontsize=6.5, ha='left', va='bottom')
ax.text(DT + 0.6, DR - 0.6, f'Mw 6.2\n+{DT:.1f} s, {DR:.1f} km\n({DR / DT:.1f} km/s)', fontsize=6.5, ha='left', va='top')
ax.set_xlim(0, XM); ax.set_ylim(0, YM)
ax.set_xticks(range(0, 17, 2)); ax.set_yticks(range(0, 41, 10))
ax.set_xlabel('Time after the ML 5.65 origin (s)'); ax.set_ylabel('3-D distance from the\nML 5.65 hypocentre (km)')
P.save(fig, 'fig05_doublet_timing')
