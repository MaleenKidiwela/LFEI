"""Figure 8 of the 'Dynamics before large earthquake rupture' manuscript: after each rupture, a fixed aftershock zone, then delayed
sequences farther out. Reproduces the page's D3 charts radc/radd/radr (web/dynamics/index.html, drawRad) in matplotlib from
web/dynamics/data/radiate.json, same selections. Row 1: 2021-12-20 doublet (distance to the nearer hypocentre); row 2: 2022-12-20 M6.4
(distance to its mapped rupture, USGS finite-fault model).
 left:   cumulative count of ordinary earthquakes (M >= 2, within 40 km, repeaters excluded) in the first 90 days vs the normal rate;
 middle: distance vs log time after the rupture (in-jump coloured, after-jump pale, background synthetic grey, repeats as diamonds,
         background-removed median distance with 90 % interval);
 right:  repeats observed vs expected from the normal rate."""
import sys, json
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import paperfig as P

P.style()
D = '/home/seismic/LFE/web/dynamics/data'
RA = json.load(open(f'{D}/radiate.json')); G = json.load(open(f'{D}/geo.json'))
TD, T64 = G['TD'], G['T64']
JUMP = '#eef3f8'
EQ = P.OK['orange']; EQ_PALE = '#f5d9a0'


def fmtP(p):
    return 'n/a' if p is None else ('< 0.001' if p < 0.001 else (f'{p:.3f}' if p < 0.01 else f'{p:.2f}'))


fig = plt.figure(figsize=(P.COL2, 5.3))
gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.35, 0.95], wspace=0.34, hspace=0.5, left=0.065, right=0.99, top=0.95, bottom=0.155)
rows = [('doublet', '2021-12-20 doublet', 'Distance from nearer\nhypocentre (km)'),
        ('M6.4', '2022-12-20 M6.4', 'Distance from M6.4\nrupture (km)')]
caps = []
for i, (c, title, ylab) in enumerate(rows):
    R = RA[c]; jEnd = R['jump']['end_d']; bgNon = next(b for b in R['bg'] if b['cls'] == 'non')
    non = [e for e in R['ev'] if e[0] == 'non']
    Lend = (T64 - TD) * 365.25 if c == 'doublet' else 365.25

    # ---- left: cumulative count
    ax = fig.add_subplot(gs[i, 0]); T = 90
    ts = np.sort([e[1] for e in non if e[1] <= T])
    ax.axvspan(0, min(jEnd, T), color=JUMP, lw=0, zorder=0)
    ax.step(np.r_[0, ts, T], np.r_[0, np.arange(1, len(ts) + 1), len(ts)], where='post', color=P.INK, lw=1.2, zorder=3)
    ax.plot([0, T], [0, bgNon['n_per_yr'] * T / 365.25], color=P.MUTED, ls=(0, (4, 3)), lw=0.8)
    ax.text(T - 1, bgNon['n_per_yr'] * T / 365.25 + 0.03 * len(ts), 'normal rate', ha='right', va='bottom', fontsize=6, color=P.MUTED)
    ax.set_xlim(0, T); ax.set_ylim(0, max(len(ts), bgNon['n_per_yr'] * T / 365.25) * 1.12)
    ax.set_xticks([0, 30, 60, 90])
    J = R['jump']
    ax.text(min(jEnd, T) / 2, 0.06 * ax.get_ylim()[1], f"jump\n{jEnd} d", ha='center', va='bottom', fontsize=6, color=P.INK)
    ax.text(0.97, 0.42, f"{J['n_events']} earthquakes in the jump;\n~{round(J['expected_background'])} ({round(J['background_fraction'] * 100)} %) background",
            transform=ax.transAxes, ha='right', va='top', fontsize=6, color=P.INK)
    ax.set_xlabel('Time after rupture (days)'); ax.set_ylabel('Cumulative number')
    ax.set_title(title, loc='left', fontweight='bold', pad=4)
    P.letter(ax, 'ad'[i], x=-0.25)

    # ---- middle: distance vs log time
    ax = fig.add_subplot(gs[i, 1])
    ax.axvspan(0.01, jEnd, color=JUMP, lw=0, zorder=0)
    bg = [e for e in R['ev'] if e[0] == 'bg_non']
    ax.scatter([max(0.01, e[1]) for e in bg], [min(40, e[2]) for e in bg], s=3, color=P.QUIET, alpha=0.55, lw=0, zorder=1)
    aft = [e for e in non if e[1] >= jEnd]; inj = [e for e in non if e[1] < jEnd]
    ax.scatter([e[1] for e in aft], [min(40, e[2]) for e in aft], s=4, color=EQ_PALE, lw=0, zorder=2)
    ax.scatter([e[1] for e in inj], [min(40, e[2]) for e in inj], s=4.5, color=EQ, alpha=0.85, lw=0, zorder=3)
    for cls, fc, ec in (('rep_existing', P.BLUE[2], P.BLUE[2]), ('rep_new', 'white', P.INK)):
        r = [e for e in R['ev'] if e[0] == cls]
        ax.scatter([e[1] for e in r], [min(40, e[2]) for e in r], marker='D', s=13, facecolor=fc, edgecolor=ec, lw=0.7, zorder=8)
    pts = [(np.sqrt(max(b['a_d'], 0.01) * b['b_d']), b['excess_d50'], b['lo90'], b['hi90']) for b in R['bins'] if b['in_jump'] and b['excess_d50'] is not None]
    px = [p[0] for p in pts]; py = [p[1] for p in pts]
    for p in pts:
        if p[2] is not None:
            ax.plot([p[0], p[0]], [p[2], p[3]], color=P.INK, lw=0.8, zorder=9)
    ax.plot(px, py, color=P.INK, lw=1.4, marker='o', ms=3, zorder=9)
    for n_, v_ in R['rup'].items():
        ax.axhline(v_, color=P.RED, ls=(0, (1.5, 2)), lw=0.8, zorder=4)
        ax.text(0.0115, v_ + 0.4, f'{n_} half-length {v_:.1f} km', ha='left', va='bottom', fontsize=5.5, color=P.RED, zorder=7,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.4))
    ax.axhline(bgNon['median_d'], color=P.MUTED, ls=(0, (5, 3)), lw=0.8, zorder=4)
    ax.text(0.0115, bgNon['median_d'] + 0.5, f"background median {bgNon['median_d']:.0f} km", ha='left', va='bottom', fontsize=6, color=P.MUTED, zorder=7)
    sy = R['synth'][0]
    ax.text(0.0115, 39, f"Spearman ρ = {sy['rho_obs']:.2f} over the jump\n(fixed zone: {sy['rho_null_median']:.2f}; P = {fmtP(sy['P'])})",
            ha='left', va='top', fontsize=6, color=P.INK, zorder=7)
    ax.set_xscale('log'); ax.set_xlim(0.01, Lend); ax.set_ylim(0, 40.5)
    ax.set_xticks([0.01, 0.1, 1, 10, 100]); ax.set_xticklabels(['14 min', '2 h', '1 d', '10 d', '100 d'])
    ax.minorticks_off(); ax.set_xticks([], minor=True)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel('Time after rupture'); ax.set_ylabel(ylab)
    ax.set_title('Distance against time', loc='left', pad=4)
    P.letter(ax, 'be'[i], x=-0.16)

    # ---- right: repeats observed vs expected
    ax = fig.add_subplot(gs[i, 2])
    labs = ['0–10 d', '10–100 d', '100 d–1 yr']; bw = 0.36
    reps = R['reps']
    for r in reps:
        k = [rr for rr in reps if rr['cls'] == r['cls']].index(r)
        xc = k + (-bw / 2 - 0.02 if r['cls'] == 'rep_existing' else bw / 2 + 0.02)
        ax.bar(xc, r['n_events'], width=bw, color=P.BLUE[2] if r['cls'] == 'rep_existing' else 'white',
               edgecolor=P.BLUE[2] if r['cls'] == 'rep_existing' else P.INK, lw=0.8, zorder=2)
        ax.plot([xc - bw / 2 - 0.05, xc + bw / 2 + 0.05], [r['expected']] * 2, color=P.OK['verm'], lw=1.6, solid_capstyle='butt', zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs)
    ymax = max(max(r['n_events'], r['expected']) for r in reps) * 1.15
    ax.set_ylim(0, ymax); ax.set_xlim(-0.6, 2.6)
    ax.set_xlabel('Time after rupture'); ax.set_ylabel('Number of repeats')
    ax.set_title('Repeats against the normal rate', loc='left', pad=4)
    P.letter(ax, 'cf'[i], x=-0.22)

    f = lambda cls, k: [r for r in reps if r['cls'] == cls][k]
    caps.append(f"{c}: Jump: {J['n_events']} earthquakes in the first {jEnd} days, of which about {round(J['expected_background'])} "
                f"({round(J['background_fraction'] * 100)} %) would have happened anyway. Spearman {sy['rho_obs']:.2f}; synthetic {sy['rho_null_median']:.2f}, "
                f"P = {fmtP(sy['P'])}. Repeats of existing families: {f('rep_existing', 0)['n_events']} in the first 10 days vs {f('rep_existing', 0)['expected']} expected "
                f"(P {fmtP(f('rep_existing', 0)['P_ge'])}); later {f('rep_existing', 1)['n_events']} vs {f('rep_existing', 1)['expected']}, {f('rep_existing', 2)['n_events']} vs {f('rep_existing', 2)['expected']}. "
                f"New families: {f('rep_new', 0)['n_families']} / {f('rep_new', 1)['n_families']} / {f('rep_new', 2)['n_families']} vs "
                f"{f('rep_new', 0)['expected_families']} / {f('rep_new', 1)['expected_families']} / {f('rep_new', 2)['expected_families']} expected; "
                f"new-family repeats {f('rep_new', 0)['n_events']} / {f('rep_new', 1)['n_events']} / {f('rep_new', 2)['n_events']} vs "
                f"{f('rep_new', 0)['expected']} / {f('rep_new', 1)['expected']} / {f('rep_new', 2)['expected']}. "
                f"In-jump binned median distances: " + ', '.join(f'{p[1]:.1f}' for p in pts))

h = [Patch(color=JUMP, label='jump'),
     Line2D([], [], marker='o', ls='', ms=3, color=EQ, label='earthquake in the jump'),
     Line2D([], [], marker='o', ls='', ms=3, color=EQ_PALE, label='earthquake after the jump'),
     Line2D([], [], marker='o', ls='', ms=3, color=P.QUIET, label='background (quiet years, random times)'),
     Line2D([], [], color=P.INK, marker='o', ms=3, lw=1.2, label='median distance, background removed (90 %)')]
h2 = [Line2D([], [], marker='D', ls='', ms=3.5, color=P.BLUE[2], label='repeat of a family that existed before'),
      Line2D([], [], marker='D', ls='', ms=3.5, mfc='white', mec=P.INK, label='repeat of a new family'),
      Line2D([], [], color=P.MUTED, ls=(0, (4, 3)), lw=0.8, label='normal rate / background median'),
      Line2D([], [], color=P.RED, ls=(0, (1.5, 2)), lw=0.8, label='rupture half-length'),
      Line2D([], [], color=P.OK['verm'], lw=1.6, label='expected repeats')]
fig.legend(handles=h, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.032), columnspacing=1.0, handletextpad=0.4)
fig.legend(handles=h2, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handletextpad=0.4)
P.save(fig, 'fig08_aftershock_spread')
for s in caps:
    print(s)
print('pushed', RA['pushed'])
