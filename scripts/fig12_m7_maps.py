#!/usr/bin/env python
"""Publication Figure 12: 2024 before the 2024-12-05 M7.0 (four 3-month windows, left column) and the M7.0 sequence from 14 min to 30 days
(right column). Same data, selections and windows as scripts/fig_m7_before_after.py (page image web/dynamics/data/m7_maps.png): ordinary
earthquakes M >= 2 (ComCat, family events removed), repeats from data/sci/slip_history/events.csv (allM; open = family first seen in 2024
in the left column, after the M7.0 in the right column), M >= 4.5 events labelled, USGS slip model of the M7.0 (subfaults >= 20 % of peak;
pale on the left = where it would slip). Restyled with scripts/paperfig.py (190 mm, 7 pt, one shared legend)."""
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
TD = float(sh.dyr(['2024-01-01T00:00:00'])[0]); T64 = float(sh.dyr(['2024-12-05T18:44:21.11'])[0])      # TD = start of the 'before' year; T64 = the M7.0
LO0, LO1, LA0, LA1 = -125.60, -124.30, 40.18, 40.58; k = np.cos(np.radians(40.4))
C = sh.load_comcat(); C = C[(C.mag >= 2.0) & C.latitude.between(LA0, LA1) & C.longitude.between(LO0, LO1)]
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
tf = E.groupby('fam').yr.min(); fam_ids = set('nc' + E.EventID.astype(str))
C = C[~C.id.isin(fam_ids)]                                          # ordinary earthquakes only; repeats drawn from the family table
E = E[E.Latitude.between(LA0, LA1) & E.Longitude.between(LO0, LO1)].copy(); E['tf'] = E.fam.map(tf)
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
D = 1 / 365.25
ROWS = [('before', '2024 before the M7.0', [(TD, TD + 91 * D, 'Jan – Mar 2024'), (TD + 91 * D, TD + 182 * D, 'Apr – Jun 2024'),
                                            (TD + 182 * D, TD + 274 * D, 'Jul – Sep 2024'), (TD + 274 * D, T64, 'Oct 2024 to the M7.0')]),
        ('after', 'After the M7.0', [(T64 + 14 / 1440 * D, T64 + 0.1 * D, '14 min – 2.4 hours'), (T64 + 0.1 * D, T64 + D, '2.4 hours – 1 day'),
                                     (T64 + D, T64 + 10 * D, '1 – 10 days'), (T64 + 10 * D, T64 + 30 * D, '10 – 30 days')])]
HYP = [('M7.0', 40.374, -125.0217)]

HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
EQ = P.OK['orange']; REP = P.BLUE[2]; OLDC = '#cccccc'


def lonfmt(v): return f'{-v:.1f}°W'
def latfmt(v): return f'{v:.1f}°N'


P.style()
MM = P.MM
LM, GAP, RM = 11.0, 3.0, 0.5
wmm = (190 - LM - RM - GAP) / 2
hmm = wmm * (LA1 - LA0) / ((LO1 - LO0) * k)
HEAD, XT, LEG, COLH = 8.6, 5.5, 10.5, 4.0
H = LEG + XT + 4 * (hmm + HEAD) + COLH
fig = plt.figure(figsize=(P.COL2, H * MM))
for r, (key, rlab, wins) in enumerate(ROWS):
    t_start = wins[0][0]
    fig.text((LM + r * (wmm + GAP)) / 190, (H - 0.3) / H, rlab, ha='left', va='top', fontsize=7.5, fontweight='bold')
    for c, (a, b, lab) in enumerate(wins):
        y0 = LEG + XT + (3 - c) * (hmm + HEAD)
        ax = fig.add_axes([(LM + r * (wmm + GAP)) / 190, y0 / H, wmm / 190, hmm / H])
        ax.set_xlim(LO0, LO1); ax.set_ylim(LA0, LA1); ax.set_aspect(1 / k)
        for s in ax.spines.values(): s.set_visible(True)
        ax.plot(sh.COAST[:, 1], sh.COAST[:, 0], color=P.MUTED, lw=0.6, zorder=1)
        for _, f in ff.iterrows():
            ax.add_patch(Rectangle((f.lon - 1.5 / (111.2 * k), f.lat - 1.0 / 111.2), 3.0 / (111.2 * k), 2.0 / 111.2, color=P.RED, lw=0, zorder=0,
                                   alpha=(0.05 + 0.12 * f.slip_m / ff.slip_m.max()) if key == 'before' else (0.10 + 0.25 * f.slip_m / ff.slip_m.max())))
        old = C[(C.yr >= t_start) & (C.yr < a)]; ax.scatter(old.longitude, old.latitude, s=1.5, color=OLDC, lw=0, zorder=2)
        cur = C[(C.yr >= a) & (C.yr < b)]
        bg = cur.mag >= 4
        ax.scatter(cur.longitude, cur.latitude, s=np.where(bg, 14, np.where(cur.mag >= 3, 5, 2.2)), color=EQ, edgecolor=np.where(bg, P.INK, 'none'),
                   lw=0.5, zorder=3)
        eo = E[(E.yr >= t_start) & (E.yr < a)]; ax.scatter(eo.Longitude, eo.Latitude, marker='D', s=6, facecolor='none', edgecolor='#a6a6a6', lw=0.45, zorder=3)
        ec = E[(E.yr >= a) & (E.yr < b)].copy(); ec['new'] = ec.tf >= (TD if key == 'before' else T64)
        ax.scatter(ec.Longitude, ec.Latitude, marker='D', s=12, facecolor=np.where(ec.new, 'white', REP), edgecolor=P.INK, lw=0.6, zorder=4)
        big = pd.concat([cur[cur.mag >= 4.5], C[(C.yr > T64 + 1e-7) & (C.yr < a) & (C.mag >= 4.5)] if (key == 'after' and c == 0) else cur.iloc[:0]])
        for _, q in big.iterrows():
            if abs(q.yr - T64) < 1e-6 or abs(q.yr - TD) < 2e-6: continue      # the mainshocks themselves are drawn as hypocentres
            if q.mag >= 5: ax.scatter(q.longitude, q.latitude, marker='*', s=55, facecolor='white', edgecolor=P.M5, lw=0.8, zorder=6)
            else: ax.scatter(q.longitude, q.latitude, marker='*', s=55, color=EQ, edgecolor=P.INK, lw=0.5, zorder=6)
            dt = (q.yr - T64) * 365.25; dstr = pd.Timestamp(q.time).strftime('%Y-%m-%d')
            right = q.longitude > LO1 - 0.25
            up = q.mag >= 5                   # the M5.25 label sits above its star, clear of the M7.0 hypocentre
            ax.text(q.longitude + (-0.014 if right else 0.014), q.latitude + (0.012 if up else -0.012), f'M{q.mag:.2f}, ' + (f'+{dt * 1440:.0f} min' if 0 < dt < 1 / 24 else dstr),
                    fontsize=6, ha='right' if right else 'left', va='bottom' if up else 'top', zorder=7, color=P.M5 if q.mag >= 5 else P.INK, path_effects=HALO)
        for n, la, lo in HYP:
            ax.scatter(lo, la, marker='*', s=70, color=P.RED, edgecolor='white', lw=0.4, zorder=6)
            if c == 0: ax.text(lo + 0.014, la + 0.012, n, fontsize=6, ha='left', va='bottom', zorder=8, path_effects=HALO)
        x1 = LO1 - 0.03; x0 = x1 - 10 / (111.2 * k)
        ax.plot([x0, x1], [LA0 + 0.02] * 2, color=P.INK, lw=1.2, solid_capstyle='butt', zorder=9)
        ax.text((x0 + x1) / 2, LA0 + 0.028, '10 km', ha='center', va='bottom', fontsize=6, zorder=9)
        xt = np.arange(-125.4, LO1 + 1e-9, 0.2); ax.set_xticks(xt); ax.set_xticklabels([lonfmt(v) for v in xt] if c == 3 else [])
        yt = [40.2, 40.3, 40.4, 40.5]; ax.set_yticks(yt); ax.set_yticklabels([latfmt(v) for v in yt] if r == 0 else [])
        nn = int(ec.new.sum()); no_ = len(ec) - nn
        lt = ax.text(0, 1.012 + 3.3 / hmm, f'({"abcdefgh"[4 * r + c]})', transform=ax.transAxes, fontsize=8, fontweight='bold', ha='left', va='bottom')
        ax.annotate(lab, xy=(1, 0), xycoords=lt, xytext=(3, 0), textcoords='offset points', fontsize=7, fontweight='bold', va='bottom', ha='left')
        ax.text(0, 1.012, f'{len(cur)} earthquakes; repeats: {no_} older-family, {nn} new-family', transform=ax.transAxes, fontsize=6.5,
                color=P.MUTED, ha='left', va='bottom')

L = dict(eq=Line2D([], [], marker='o', ls='', ms=2.2, color=EQ, mec='none', label='earthquake M ≥ 2 in this window'),
         m4=Line2D([], [], marker='o', ls='', ms=4.2, color=EQ, mec=P.INK, mew=0.5, label='earthquake M ≥ 4'),
         old=Line2D([], [], marker='o', ls='', ms=2.0, color=OLDC, mec='none', label='earthquake in earlier windows'),
         rex=Line2D([], [], marker='D', ls='', ms=3.3, mfc=REP, mec=P.INK, mew=0.6, label='repeat, older family'),
         rnw=Line2D([], [], marker='D', ls='', ms=3.3, mfc='white', mec=P.INK, mew=0.6, label='repeat, new family (born in 2024 / after the M7.0)'),
         rol=Line2D([], [], marker='D', ls='', ms=2.6, mfc='none', mec='#a6a6a6', mew=0.5, label='repeat in earlier windows'),
         hy=Line2D([], [], marker='*', ls='', ms=7, color=P.RED, mec='white', mew=0.4, label='M7.0 hypocentre'),
         b45=Line2D([], [], marker='*', ls='', ms=6, color=EQ, mec=P.INK, mew=0.5, label='M 4.5–5 (labelled)'),
         b5=Line2D([], [], marker='*', ls='', ms=6, mfc='white', mec=P.M5, mew=0.8, label='M ≥ 5 (labelled)'),
         sl=Rectangle((0, 0), 1, 1, color=P.RED, alpha=0.3, lw=0, label='M7.0 slip ≥ 20 % of peak (pale: still to slip)'))
order = ['eq', 'm4', 'old', 'rex', 'rnw', 'rol', 'hy', 'sl', 'b45', 'b5']        # column-major fill, 4 columns
fig.legend(handles=[L[x] for x in order], loc='lower left', ncol=4, bbox_to_anchor=(2.0 / 190, 0.2 / H), columnspacing=1.2, handletextpad=0.3,
           borderaxespad=0)
P.save(fig, 'fig12_m7_maps')
