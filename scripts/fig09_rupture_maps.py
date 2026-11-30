#!/usr/bin/env python
"""Publication Figure 9: maps of each rupture's sequence, 14 min to 30 days. Same data, selections and windows as
scripts/fig_rupture_maps.py (page image web/dynamics/data/rupture_maps.png): data/sci/radiate/events.csv (earthquakes inside the jump,
non-repeaters and repeats, M >= 2, within 40 km), M >= 4.5 events of each sequence (ComCat, hard-coded as in the source script), USGS
finite-fault slip model of the 2022 M6.4 (subfaults >= 20 % of peak). One row per rupture, one map per time window, earlier windows grey.
Restyled with scripts/paperfig.py (190 mm, 7 pt, one shared legend)."""
import sys, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
ev = pd.read_csv(f'{R}/data/sci/radiate/events.csv'); ev = ev[ev.cls.isin(['non', 'rep_existing', 'rep_new'])]
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
W = [(0.01, 0.1, '14 min – 2.4 hours'), (0.1, 1, '2.4 hours – 1 day'), (1, 10, '1 – 10 days'), (10, 30, '10 – 30 days')]
CASES = [('doublet', '2021-12-20 doublet', [('ML 5.65', 40.297833, -124.626), ('Mw 6.2', 40.3901667, -124.298)], (-124.95, -124.05, 40.17, 40.62)),
         ('M6.4', '2022-12-20 M6.4', [('M6.4', 40.525, -124.423)], (-124.62, -123.80, 40.33, 40.80))]
k = np.cos(np.radians(40.45))
# M >= 4.5 within 40 km during the 30-day jumps (ComCat), days after the mainshock origin (as in scripts/fig_rupture_maps.py)
BIG = {'doublet': [('M4.84, +3 min', 0.0022, 40.350, -124.899, 19.9, 4.84), ('M4.58, day 16', 16.27, 40.385, -124.864, 12.6, 4.58)],
       'M6.4': [('M4.92, +5 min', 0.0032, 40.5228, -124.1882, 26.6, 4.92), ('M5.35, 2023-01-01 (day 12.3)', 12.33, 40.409, -123.971, 30.6, 5.35)]}

HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
EQ = P.OK['orange']; REP = P.BLUE[2]; OLDC = '#cccccc'


def lonfmt(v): return f'{-v:.1f}°W'
def latfmt(v): return f'{v:.1f}°N'


P.style()
MM = P.MM
LM, GAP, RM = 14.0, 2.2, 0.5
wmm = (190 - LM - RM - 3 * GAP) / 4
hs = [wmm * (la1 - la0) / ((lo1 - lo0) * k) for _, _, _, (lo0, lo1, la0, la1) in CASES]
HEAD, XT, LEG = 7.5, 6.5, 10.5           # header above each row, x tick labels below each row, legend (mm)
H = LEG + sum(hs) + 2 * (HEAD + XT)
fig = plt.figure(figsize=(P.COL2, H * MM))
yb = [LEG + XT + hs[1] + HEAD + XT, LEG + XT]          # bottom of row 0 and row 1 (mm)
for r, (case, title, hyps, (lo0, lo1, la0, la1)) in enumerate(CASES):
    e = ev[ev.case == case]
    fig.text(2.0 / 190, (yb[r] + hs[r] / 2) / H, title, rotation=90, ha='left', va='center', fontsize=7, fontweight='bold')
    for c, (a, b, lab) in enumerate(W):
        ax = fig.add_axes([(LM + c * (wmm + GAP)) / 190, yb[r] / H, wmm / 190, hs[r] / H])
        ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1); ax.set_aspect(1 / k)
        for s in ax.spines.values(): s.set_visible(True)
        ax.plot(sh.COAST[:, 1], sh.COAST[:, 0], color=P.MUTED, lw=0.6, zorder=1)
        if case == 'M6.4':
            for _, f in ff.iterrows():
                ax.add_patch(Rectangle((f.lon - 1.25 / (111.2 * k), f.lat - 1.25 / 111.2), 2.5 / (111.2 * k), 2.5 / 111.2, color=P.RED,
                                       alpha=0.10 + 0.25 * f.slip_m / ff.slip_m.max(), lw=0, zorder=0))
        old = e[e.dt_d < a]
        ax.scatter(old.lon, old.lat, s=1.5, color=OLDC, lw=0, zorder=2)
        cur = e[(e.dt_d >= a) & (e.dt_d < b)]
        nonc = cur[cur.cls == 'non']
        big = nonc.mag >= 4
        ax.scatter(nonc.lon, nonc.lat, s=np.where(big, 14, np.where(nonc.mag >= 3, 5, 2.2)), color=EQ, edgecolor=np.where(big, P.INK, 'none'),
                   lw=0.5, zorder=3)
        rp = cur[cur.cls != 'non']
        ax.scatter(rp.lon, rp.lat, marker='D', s=12, facecolor=np.where(rp.cls == 'rep_existing', REP, 'white'), edgecolor=P.INK, lw=0.6, zorder=4)
        # M >= 4.5 events of the sequence, labelled in the window they occur (the two in the first minutes in the first window)
        for n, t, la, lo, z, m in BIG[case]:
            if (c == 0 and t < b) or (a <= t < b):
                if m >= 5: ax.scatter(lo, la, marker='*', s=55, facecolor='white', edgecolor=P.M5, lw=0.8, zorder=6)
                else: ax.scatter(lo, la, marker='*', s=55, color=EQ, edgecolor=P.INK, lw=0.5, zorder=6)
                right = lo > lo1 - 0.25
                ax.text(lo + (-0.014 if right else 0.014), la - 0.012, n, fontsize=6, zorder=7, ha='right' if right else 'left', va='top',
                        color=P.M5 if m >= 5 else P.INK, path_effects=HALO)
            elif t < a:
                ax.scatter(lo, la, marker='*', s=30, color=OLDC, edgecolor='#999999', lw=0.4, zorder=5)
        for n, la, lo in hyps:
            ax.scatter(lo, la, marker='*', s=70, color=P.RED, edgecolor='white', lw=0.4, zorder=6)
            if c == 0:
                below = n == 'ML 5.65'           # keeps clear of the M4.84 label
                ax.text(lo + 0.014, la + (-0.012 if below else 0.012), n, fontsize=6, ha='left', va='top' if below else 'bottom', zorder=8,
                        path_effects=HALO)
        x1 = lo1 - 0.03; x0 = x1 - 10 / (111.2 * k)
        ax.plot([x0, x1], [la0 + 0.02] * 2, color=P.INK, lw=1.2, solid_capstyle='butt', zorder=9)
        ax.text((x0 + x1) / 2, la0 + 0.028, '10 km', ha='center', va='bottom', fontsize=6, zorder=9)
        xt = np.arange(-124.8 if case == 'doublet' else -124.5, lo1 + 1e-9, 0.3); ax.set_xticks(xt); ax.set_xticklabels([lonfmt(v) for v in xt])
        yt = np.arange(np.ceil(la0 / 0.1 - 1e-9) * 0.1, la1 + 1e-9, 0.1); ax.set_yticks(yt); ax.set_yticklabels([latfmt(v) for v in yt] if c == 0 else [])
        lt = ax.text(0, 1.012 + 3.3 / hs[r], f'({"abcdefgh"[4 * r + c]})', transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')
        ax.annotate(lab, xy=(1, 0), xycoords=lt, xytext=(3, 0), textcoords='offset points', fontsize=7, fontweight='bold', va='bottom', ha='left')
        ax.text(0, 1.012, f'{len(nonc)} earthquakes, {len(rp)} repeat' + ('' if len(rp) == 1 else 's'), transform=ax.transAxes, fontsize=6.5,
                color=P.MUTED, ha='left', va='bottom')

L = dict(eq=Line2D([], [], marker='o', ls='', ms=2.2, color=EQ, mec='none', label='earthquake M ≥ 2 in this window'),
         m4=Line2D([], [], marker='o', ls='', ms=4.2, color=EQ, mec=P.INK, mew=0.5, label='earthquake M ≥ 4'),
         old=Line2D([], [], marker='o', ls='', ms=2.0, color=OLDC, mec='none', label='earlier windows'),
         rex=Line2D([], [], marker='D', ls='', ms=3.3, mfc=REP, mec=P.INK, mew=0.6, label='repeat, family existed before'),
         rnw=Line2D([], [], marker='D', ls='', ms=3.3, mfc='white', mec=P.INK, mew=0.6, label='repeat, new family'),
         hy=Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.4, label='rupture hypocentre'),
         b45=Line2D([], [], marker='*', ls='', ms=6, color=EQ, mec=P.INK, mew=0.5, label='M 4.5–5 of the sequence (labelled)'),
         b5=Line2D([], [], marker='*', ls='', ms=6, mfc='white', mec=P.M5, mew=0.8, label='M ≥ 5 of the sequence (labelled)'),
         sl=Rectangle((0, 0), 1, 1, color=P.RED, alpha=0.3, lw=0, label='M6.4 slip (≥ 20 % of peak)'))
order = ['eq', 'rex', 'hy', 'm4', 'rnw', 'b45', 'old', 'sl', 'b5']        # column-major fill, 3 columns
fig.legend(handles=[L[x] for x in order], loc='lower left', ncol=3, bbox_to_anchor=(LM / 190, 0.2 / H), columnspacing=1.5, handletextpad=0.3,
           borderaxespad=0)
P.save(fig, 'fig09_rupture_maps')
