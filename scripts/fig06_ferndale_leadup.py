#!/usr/bin/env python
"""Publication Figure 6: leading up to the 2022-12-20 Ferndale M6.4. The year from the 2021 doublet to the M6.4 in four 3-month windows.
Same data, selections and windows as scripts/fig_ferndale_leadup.py (page image web/dynamics/data/ferndale_leadup.png): ordinary
earthquakes M >= 2 (ComCat, family events removed), repeats from data/sci/slip_history/events.csv (allM; open = family born after the
doublet), the four nearest active families (F4725, F4815, F4749, F4878) ringed, per-window event counts of those four and of F4676, and
the USGS slip model of the M6.4 (subfaults >= 20 % of peak). Restyled with scripts/paperfig.py (190 mm, 7 pt, one shared legend)."""
import sys, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle
import matplotlib.patheffects as pe

R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
TD = float(sh.dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(sh.dyr(['2022-12-20T10:34:24.77'])[0]); D = 1 / 365.25
LO0, LO1, LA0, LA1 = -124.72, -123.95, 40.25, 40.72; k = np.cos(np.radians(40.5))
USER = [4725, 4815, 4749, 4878]          # the families nearest the Ferndale hypocentre active in the year before (10.3-11.0 km)
BOX = USER + [4676]                       # next nearest active one (16.7 km, 25 km deep)
C = sh.load_comcat(); C = C[(C.mag >= 2.0) & C.latitude.between(LA0, LA1) & C.longitude.between(LO0, LO1)]
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
tf = E.groupby('fam').yr.min(); C = C[~C.id.isin(set('nc' + E.EventID.astype(str)))]
F = pd.read_csv(f'{R}/data/sci/slip_history/families.csv').set_index('fam')
E = E[E.Latitude.between(LA0, LA1) & E.Longitude.between(LO0, LO1)].copy(); E['new'] = E.fam.map(tf) >= TD
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
W = [(TD, TD + 90 * D, 'Doublet to +3 months'), (TD + 90 * D, TD + 180 * D, '+3 to +6 months'), (TD + 180 * D, TD + 270 * D, '+6 to +9 months'),
     (TD + 270 * D, T64, '+9 months to the M6.4')]
HYP = [('Ferndale M6.4', 40.525, -124.423, True), ('Mw 6.2', 40.3901667, -124.298, False), ('ML 5.65', 40.297833, -124.626, False)]

HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
EQ = P.OK['orange']; REP = P.BLUE[2]; HL = P.OK['green']; OLDC = '#cccccc'


def lonfmt(v): return f'{-v:.1f}°W'
def latfmt(v): return f'{v:.1f}°N'


P.style()
MM = P.MM
wmm = (190 - 10.5 - 0.5 - 3 * 2.2) / 4
hmm = wmm * (LA1 - LA0) / ((LO1 - LO0) * k)
top_mm, bot_mm = 11.5, 24.0
H = top_mm + hmm + bot_mm
fig = plt.figure(figsize=(P.COL2, H * MM))
axes = [fig.add_axes([(10.5 + c * (wmm + 2.2)) / 190, bot_mm / H, wmm / 190, hmm / H]) for c in range(4)]
cla, clo = F.loc[USER, 'Latitude'].mean(), F.loc[USER, 'Longitude'].mean()
for c, (a, b, lab) in enumerate(W):
    ax = axes[c]; ax.set_xlim(LO0, LO1); ax.set_ylim(LA0, LA1); ax.set_aspect(1 / k)
    for s in ax.spines.values(): s.set_visible(True)
    ax.plot(sh.COAST[:, 1], sh.COAST[:, 0], color=P.MUTED, lw=0.6, zorder=1)
    for _, f in ff.iterrows():
        ax.add_patch(Rectangle((f.lon - 1.25 / (111.2 * k), f.lat - 1.25 / 111.2), 2.5 / (111.2 * k), 2.5 / 111.2, color=P.RED,
                               alpha=0.05 + 0.12 * f.slip_m / ff.slip_m.max(), lw=0, zorder=0))
    old = C[(C.yr >= TD + 1e-6) & (C.yr < a)]; ax.scatter(old.longitude, old.latitude, s=1.5, color=OLDC, lw=0, zorder=2)
    cur = C[(C.yr > TD + 2e-6) & (C.yr >= a) & (C.yr < b)]
    big = cur.mag >= 4
    ax.scatter(cur.longitude, cur.latitude, s=np.where(big, 14, np.where(cur.mag >= 3, 5, 2.2)), color=EQ,
               edgecolor=np.where(big, P.INK, 'none'), lw=0.5, zorder=3)
    eo = E[(E.yr >= TD) & (E.yr < a)]; ax.scatter(eo.Longitude, eo.Latitude, marker='D', s=6, facecolor='none', edgecolor='#a6a6a6', lw=0.45, zorder=3)
    ec = E[(E.yr >= a) & (E.yr < b)]; us = ec.fam.isin(USER)
    ax.scatter(ec[~us].Longitude, ec[~us].Latitude, marker='D', s=11, facecolor=np.where(ec[~us].new, 'white', REP), edgecolor=P.INK, lw=0.6, zorder=4)
    ax.scatter(ec[us].Longitude, ec[us].Latitude, marker='D', s=16, facecolor=np.where(ec[us].new, 'white', REP), edgecolor=HL, lw=1.2, zorder=5)
    ax.add_patch(Circle((clo, cla), 3.2 / 111.2, fill=False, ec=HL, lw=0.8, ls=(0, (2.5, 1.5)), zorder=7))
    for n, la, lo, main in HYP:
        ax.scatter(lo, la, marker='*', s=70 if main else 34, color=P.RED, edgecolor='white', lw=0.4, zorder=6)
        if c == 0:
            dx, dy, ha, va = {'Ferndale M6.4': (-0.014, 0.012, 'right', 'bottom'), 'Mw 6.2': (-0.016, 0.0, 'right', 'center'),
                              'ML 5.65': (0.0, 0.032, 'center', 'bottom')}[n]
            ax.text(lo + dx, la + dy, n, fontsize=6, ha=ha, va=va, color=P.INK, zorder=8, path_effects=HALO)
    if c == 0:
        xr = clo - 3.2 / (111.2 * k)
        ax.plot([xr, -124.452], [cla, 40.448], color=HL, lw=0.5, zorder=7)
        ax.text(-124.455, 40.448, 'four nearest\nactive families\n(10–11 km)', fontsize=6, color=HL, va='center', ha='right', zorder=8,
                linespacing=1.0, path_effects=HALO)
    # events of the four ringed families and of F4676 in this window: a small table under the map
    for i, fm in enumerate(BOX):
        x = 0.1 + 0.2 * i
        ax.text(x, -0.16, f'F{fm}', transform=ax.transAxes, fontsize=5.5, ha='center', va='top', color=P.MUTED)
        ax.text(x, -0.245, f'{int((ec.fam == fm).sum())}', transform=ax.transAxes, fontsize=6.5, ha='center', va='top',
                color=HL if fm in USER else P.INK, fontweight='bold')
    if c == 0:
        ax.text(-0.03, -0.16, 'Family', transform=ax.transAxes, fontsize=5.5, ha='right', va='top', color=P.MUTED)
        ax.text(-0.03, -0.245, 'Events', transform=ax.transAxes, fontsize=6.5, ha='right', va='top', color=P.INK)
    x1 = LO1 - 0.03; x0 = x1 - 10 / (111.2 * k)
    ax.plot([x0, x1], [LA0 + 0.022] * 2, color=P.INK, lw=1.2, solid_capstyle='butt', zorder=9)
    ax.text((x0 + x1) / 2, LA0 + 0.030, '10 km', ha='center', va='bottom', fontsize=6, zorder=9)
    ax.set_xticks([-124.6, -124.4, -124.2, -124.0]); ax.set_xticklabels([lonfmt(v) for v in ax.get_xticks()])
    ax.set_yticks([40.3, 40.4, 40.5, 40.6, 40.7]); ax.set_yticklabels([latfmt(v) for v in ax.get_yticks()] if c == 0 else [])
    nu = int(us.sum())
    lt = ax.text(0, 1.085, f'({"abcd"[c]})', transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom', color=P.INK)
    ax.annotate(lab, xy=(1, 0), xycoords=lt, xytext=(3, 0), textcoords='offset points', fontsize=7, fontweight='bold', va='bottom', ha='left')
    ax.text(0, 1.012, f'{len(cur)} earthquakes, {len(ec)} repeats ({nu} ringed)', transform=ax.transAxes, fontsize=6.5, color=P.MUTED,
            ha='left', va='bottom')

L = dict(eq=Line2D([], [], marker='o', ls='', ms=2.2, color=EQ, mec='none', label='earthquake M ≥ 2 in this window'),
         m4=Line2D([], [], marker='o', ls='', ms=4.2, color=EQ, mec=P.INK, mew=0.5, label='earthquake M ≥ 4'),
         old=Line2D([], [], marker='o', ls='', ms=2.0, color=OLDC, mec='none', label='earthquake in earlier windows'),
         rex=Line2D([], [], marker='D', ls='', ms=3.3, mfc=REP, mec=P.INK, mew=0.6, label='repeat, family existed before the doublet'),
         rnw=Line2D([], [], marker='D', ls='', ms=3.3, mfc='white', mec=P.INK, mew=0.6, label='repeat, new family (born after the doublet)'),
         rol=Line2D([], [], marker='D', ls='', ms=2.6, mfc='none', mec='#a6a6a6', mew=0.5, label='repeat in earlier windows'),
         hl=Line2D([], [], marker='D', ls='', ms=3.6, mfc='white', mec=HL, mew=1.2, label='four nearest families active in the year before (ringed)'),
         hy=Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.4, label='rupture hypocentre'),
         sl=Rectangle((0, 0), 1, 1, color=P.RED, alpha=0.15, lw=0, label='where the M6.4 slipped a year later (≥ 20 % of peak)'))
order = ['eq', 'rex', 'hl', 'm4', 'rnw', 'hy', 'old', 'rol', 'sl']        # column-major fill, 3 columns
fig.legend(handles=[L[x] for x in order], loc='lower left', ncol=3, bbox_to_anchor=(10.5 / 190, 0.2 / H), columnspacing=1.5, handletextpad=0.3,
           borderaxespad=0)
P.save(fig, 'fig06_ferndale_leadup')
