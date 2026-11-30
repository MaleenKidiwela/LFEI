"""Shared along-strike frame for publication Figures 10 and 11 (2024 M7.0 profile; strict vs looser linking rule), so the two
figures read as a pair: same longitude axis, segment boundaries and shading, region labels, slip panel, hypocentre and seam markers.
Data and selections copied unchanged from scripts/fig_m7_profile.py and scripts/fig_m7_profile_rules.py."""
import importlib.util
import numpy as np, pandas as pd
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
T7 = float(sh.dyr(['2024-12-05T18:44:21.11'])[0]); HYP = -125.0217
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp')
top = ff[ff.z == ff.z.min()].sort_values('lon'); K = 111.2 * np.cos(np.radians(40.37))
dtr = lambda la, lo: np.sqrt((((np.asarray(lo)[:, None] - top.lon.values[None]) * K) ** 2 + ((np.asarray(la)[:, None] - top.lat.values[None]) * 111.2) ** 2)).min(1)

XL = (-125.55, -124.3)
SEGS = [('W1', -125.30, -125.10), ('R_hyp', -125.10, -124.95), ('R_peak', -124.95, -124.75), ('R_fade', -124.75, -124.65),
        ('E_creep', -124.65, -124.45), ('E2', -124.45, -124.30)]
SEAM = -125.2
EAST, WEST = P.OK['blue'], P.OK['orange']          # the two repeater catalogues
BEFORE, AFTER = P.BLUE[2], P.OK['green']           # repeats before / after the M7.0
REG = [(-125.30, -125.10, 'west flank', '#fbf1dc'), (-125.10, -124.65, 'slipped stretch', '#f8e6e3'), (-124.65, -124.45, 'creeping zone', '#e3eef7')]
YL_SHARE = (0, 0.56)


def lonfmt(ax):
    ax.set_xlim(*XL); ax.set_xticks(np.arange(-125.5, -124.29, 0.1))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{-x:.1f}° W'))


def frame(ax, shade=True):
    """Region shading, segment boundaries, hypocentre longitude, catalogue seam."""
    for a, b, _, c in REG:
        if shade: ax.axvspan(a, b, color=c, lw=0, zorder=0)
    for _, a, b in SEGS:
        for x in (a, b): ax.axvline(x, color='#d9d9d9', lw=0.4, zorder=0.5)
    ax.axvline(HYP, color=P.INK, lw=0.6, ls=(0, (4, 2)), zorder=1)
    lonfmt(ax)


def seam(ax):
    ax.axvline(SEAM, color=P.MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)


def slip_panel(ax):
    g = ff.groupby(ff.lon.round(2)).slip_m.mean()
    frame(ax)
    ax.fill_between(g.index, 0, g.values, color=P.RED, alpha=0.8, step='mid', lw=0, zorder=2)
    ax.set_ylim(0, 1.55); ax.set_yticks([0, 0.5, 1.0]); ax.set_ylabel('Slip (m)')
    for a, b, lab, _ in REG:
        ax.text((a + b) / 2, 1.5, lab, ha='center', va='top', fontsize=6.5, color=P.INK)
    ax.scatter([HYP], [1.55], marker='*', s=70, color=P.RED, edgecolor='white', lw=0.4, zorder=6, clip_on=False)
    ax.text(HYP - 0.012, 1.36, 'hypocentre', ha='right', va='center', fontsize=6, color=P.INK)
    ax.set_title('M7.0 slip, depth mean (USGS finite-fault model)', loc='left', pad=3)
    ax.tick_params(labelbottom=False)


TXT = {EAST: '#005a8c', WEST: '#9a6700'}           # darker text versions of the catalogue colours (contrast on white)
STEP = 0.04                                         # spacing of points inside a segment (degrees)


def share(ax, items):
    """items: list of (table, run, rule, keep) with rule 'strict' (filled circle) or 'loose' (open square); keep(row) -> bool.
    Inside each segment the west catalogue sits left of the east one, the strict rule left of the looser one."""
    rows = []
    for T, run, rule, keep in items:
        for r in T[T.run == run].itertuples():
            if keep(r): rows.append((r, run, rule))
    for seg, a, b in SEGS:
        here = [x for x in rows if x[0].seg == seg]
        here.sort(key=lambda x: (x[1] != 'west', x[2] != 'strict'))
        for i, (r, run, rule) in enumerate(here):
            xm = (a + b) / 2 + (i - (len(here) - 1) / 2) * STEP
            col = WEST if run == 'west' else EAST
            ax.plot([xm, xm], [max(r.lo95, 0), r.hi95], color=col, lw=0.8, zorder=3, solid_capstyle='butt')
            ax.scatter([xm], [r.frac], marker='o' if rule == 'strict' else 's', s=16 if rule == 'strict' else 14,
                       facecolor=col if rule == 'strict' else 'white', edgecolor=col, lw=0.9, zorder=4, clip_on=False)
            ax.text(xm, r.hi95 + 0.012, f'{int(r.n_rep)}/{int(r.n_events)}', ha='center', va='bottom', fontsize=5.5, color=TXT[col], zorder=5)
    ax.set_ylim(*YL_SHARE); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel('Repeater share of\nM ≥ 2.9 earthquakes')


def common_handles():
    return [Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.3, label='M7.0 hypocentre (dashed: its longitude)'),
            Line2D([], [], color=P.RED, lw=1.0, label='M7.0 origin time'),
            Line2D([], [], color=P.MUTED, lw=0.6, ls=(0, (1, 1.5)), label='seam of the two catalogues')]
