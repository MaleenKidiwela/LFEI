"""Figure 7 of the 'Dynamics before large earthquake rupture' manuscript: repeating families near where the 2022 M6.4 would start.
Reproduces the page's D3 charts uM, raster2 and map2 (web/dynamics/index.html) in matplotlib, same data and selections:
 (a) the families selected in the atlas near the future M6.4 hypocentre (user.json M64), 2015 to 2023.1;
 (b) the families active between the doublet and the M6.4 (after.json repeaters), 2017-2024, grouped by region;
 (c) their map with M >= 2 earthquakes between the doublet and the M6.4.
Symbols follow Figure 1: blue tick = repeat of a family that existed before, black tick = repeat of a family new after the doublet,
grey tick = first event of a family; rupture = red star."""
import sys, json
sys.path.insert(0, "/home/seismic/LFE/scripts")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Ellipse
import paperfig as P

P.style()
D = '/home/seismic/LFE/web/dynamics/data'
G = json.load(open(f'{D}/geo.json')); A = json.load(open(f'{D}/after.json')); U = json.load(open(f'{D}/user.json'))
TD, T64, H = G['TD'], G['T64'], G['hyp']
FIRST = '#9a9a9a'


def dec(y, m, d):
    import datetime as dt
    t = dt.datetime(y, m, d); t0 = dt.datetime(y, 1, 1); t1 = dt.datetime(y + 1, 1, 1)
    return y + (t - t0).total_seconds() / (t1 - t0).total_seconds()


fig = plt.figure(figsize=(P.COL2, 5.15))
gs = fig.add_gridspec(2, 2, height_ratios=[0.62, 2.0], width_ratios=[1.45, 1.0], hspace=0.30, wspace=0.18,
                      left=0.14, right=0.99, top=0.96, bottom=0.10)

# ---------------- (a) atlas families near the future M6.4 hypocentre (chart uM)
ax = fig.add_subplot(gs[0, :])
t0, t1 = 2015, 2023.1
fams = sorted(U['M64'], key=lambda f: f['ev'][0][0])
sw0, sw1 = dec(2015, 12, 19), dec(2016, 3, 11)
ax.axvspan(sw0, sw1, color='#eef3f8', lw=0, zorder=0)
ax.text(sw1 + 0.06, 2.0, 'swarm at the same spot with families\nF2702 and F2716 (Dec 2015 – Mar 2016; Fig. 1i)', ha='left', va='center', fontsize=6, color=P.MUTED)
for i, f in enumerate(fams):
    born_after = f['ev'][0][0] > TD
    for j, e in enumerate(f['ev']):
        if not (t0 <= e[0] <= t1):
            continue
        c = FIRST if j == 0 else (P.INK if born_after else P.BLUE[2])
        ax.plot([e[0], e[0]], [i - 0.32, i + 0.32], color=c, lw=1.4, solid_capstyle='butt')
for t, lab in ((TD, 'doublet'), (T64, 'M6.4')):
    ax.axvline(t, color=P.RED, lw=0.9, zorder=1)
    ax.text(t, -0.62, lab, color=P.RED, ha='center', va='bottom', fontsize=6.5)
ax.set_ylim(len(fams) - 0.5, -0.5)
ax.set_yticks(range(len(fams))); ax.set_yticklabels([f"F{f['fam']} ({f['depth']:.1f} km)" for f in fams])
ax.tick_params(axis='y', length=0)
ax.set_xlim(t0, t1); ax.set_xticks(range(2015, 2024)); ax.set_xticklabels([str(y) for y in range(2015, 2024)])
ax.spines['left'].set_visible(False)
ax.set_title('Families selected near the future M6.4 hypocentre', loc='left', pad=9)
P.letter(ax, 'a', x=-0.035, y=1.08)

# ---------------- (b) families active between the doublet and the M6.4 (chart raster2)
ax = fig.add_subplot(gs[1, 0])
order = ['M6.4 zone', 'D (Mw 6.2) zone', 'S patch', 'S (ML 5.65) zone', 'other']
names = {'M6.4 zone': 'M6.4 zone', 'D (Mw 6.2) zone': 'Mw 6.2 zone', 'S patch': 'Petrolia creeping patch',
         'S (ML 5.65) zone': 'ML 5.65 zone', 'other': 'other'}
reps = sorted(A['repeaters'], key=lambda f: (order.index(f['region']), f['first']))
x0, x1 = 2017, 2024
prev, starts = None, []
for i, f in enumerate(reps):
    if f['region'] != prev:
        starts.append((i, f['region'])); prev = f['region']
    for t in f['times']:
        if not (x0 <= t <= x1):
            continue
        c = FIRST if abs(t - f['first']) < 1e-6 else (P.INK if f['new'] else P.BLUE[2])
        ax.plot([t, t], [i - 0.38, i + 0.38], color=c, lw=1.3, solid_capstyle='butt')
n = len(reps)
bounds = [s for s, _ in starts] + [n]
for k, (s, reg) in enumerate(starts):
    if s > 0:
        ax.axhline(s - 0.5, color=P.QUIET, lw=0.5)
    ax.text(-0.015, 1 - ((s + bounds[k + 1]) / 2) / n, f'{names[reg]} ({bounds[k + 1] - s})', va='center', ha='right', fontsize=6.5, color=P.INK,
            transform=ax.transAxes)
for t, lab in ((TD, 'doublet'), (T64, 'M6.4')):
    ax.axvline(t, color=P.RED, lw=0.9, zorder=1)
    ax.text(t, -0.9, lab, color=P.RED, ha='center', va='bottom', fontsize=6.5)
ax.set_xlim(x0, x1); ax.set_ylim(n - 0.5, -0.5)
ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xticks(range(2017, 2025))
ax.set_title(f'All {n} families active between the doublet and the M6.4', loc='left', pad=12)
P.letter(ax, 'b', x=-0.13, y=1.025)

# ---------------- (c) map (chart map2)
ax = fig.add_subplot(gs[1, 1])
lo0, lo1, la0, la1 = -124.75, -124.15, 40.22, 40.6
k = np.cos(np.radians(40.4))
ax.set_aspect(1 / k)
cx, cy = np.array(G['coast']).T
ax.plot(cx, cy, color=P.MUTED, lw=0.9, zorder=1)
ev = [e for e in A['events'] if e[1] >= 0 and e[0] < T64 and e[5] >= 2]
ax.scatter([e[3] for e in ev], [e[2] for e in ev], s=2.5, color=P.QUIET, alpha=0.6, lw=0, zorder=2)
r15 = 15 / 111.2
ax.add_patch(Ellipse((H['M64'][1], H['M64'][0]), 2 * r15 / k, 2 * r15, fill=False, ec=P.RED, ls=(0, (3, 2.5)), lw=0.7, zorder=3, clip_on=True))
ax.text(lo0 + 0.01, la0 + 0.008, 'dashed: 15 km from\nthe M6.4 hypocentre', ha='left', va='bottom', fontsize=6, color=P.RED)
for f in sorted(reps, key=lambda f: f['new']):
    ax.scatter(f['lon'], f['lat'], s=14, color=P.INK if f['new'] else P.BLUE[2], edgecolor='white', lw=0.4, zorder=4)
for key, lab, filled, dx, dy, ha in (('S', 'ML 5.65', True, 0, 0.024, 'center'), ('D', 'Mw 6.2', True, 0.0, -0.022, 'center'),
                                     ('M64', 'M6.4\n(a year later)', False, -0.022, 0.0, 'right')):
    la, lo = H[key][0], H[key][1]
    ax.scatter(lo, la, marker='*', s=95, facecolor=P.RED if filled else 'white', edgecolor=P.RED if not filled else 'white',
               lw=0.9 if not filled else 0.4, zorder=6)
    ax.text(lo + dx, la + dy, lab, ha=ha, va='center' if dy == 0 else ('top' if dy < 0 else 'bottom'), fontsize=6.5, color=P.INK, zorder=6)
# 10 km scale bar
sb0 = lo1 - 0.03 - 10 / (111.2 * k)
ax.plot([sb0, lo1 - 0.03], [la0 + 0.02, la0 + 0.02], color=P.INK, lw=1.5)
ax.text((sb0 + lo1 - 0.03) / 2, la0 + 0.027, '10 km', ha='center', va='bottom', fontsize=6)
ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1)
ax.set_xticks([-124.7, -124.5, -124.3]); ax.set_xticklabels(['124.7°W', '124.5°W', '124.3°W'])
ax.set_yticks([40.3, 40.4, 40.5, 40.6]); ax.set_yticklabels(['40.3°N', '40.4°N', '40.5°N', '40.6°N'])
for s in ('top', 'right'):
    ax.spines[s].set_visible(True)
ax.set_title('Map of the same families', loc='left', pad=12)
P.letter(ax, 'c', x=-0.13, y=1.025)

h = [Line2D([], [], marker='|', ls='', ms=7, mew=1.4, color=P.BLUE[2], label='repeat of a family that existed before the doublet'),
     Line2D([], [], marker='|', ls='', ms=7, mew=1.4, color=P.INK, label='repeat of a family new after the doublet'),
     Line2D([], [], marker='|', ls='', ms=7, mew=1.4, color=FIRST, label='first event of a family'),
     Line2D([], [], color=P.RED, lw=0.9, label='rupture')]
h2 = [Line2D([], [], marker='o', ls='', ms=4, color=P.BLUE[2], label='family that existed before'),
      Line2D([], [], marker='o', ls='', ms=4, color=P.INK, label='family new after the doublet'),
      Line2D([], [], marker='o', ls='', ms=2.5, color=P.QUIET, label='M ≥ 2 earthquake, doublet to M6.4'),
      Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.4, label='rupture hypocentre'),
      Line2D([], [], marker='*', ls='', ms=7, mfc='white', mec=P.RED, mew=0.8, label='M6.4 hypocentre (a year later)')]
fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.032), columnspacing=1.2, handletextpad=0.4)
fig.legend(handles=h2, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handletextpad=0.3)
P.save(fig, 'fig07_m64_families')

# numbers for the caption check
born = [(f['fam'], round((f['ev'][0][0] - TD) * 365.25)) for f in fams if f['ev'][0][0] > TD]
print('atlas families born after doublet (days):', born, '| older:', [f['fam'] for f in fams if f['ev'][0][0] <= TD])
print('last repeat before M6.4 (days before):', round((T64 - max(e[0] for f in fams for e in f['ev'] if e[0] < T64)) * 365.25))
print('raster2 families:', n, 'new:', sum(f['new'] for f in reps), 'existed:', sum(not f['new'] for f in reps))
