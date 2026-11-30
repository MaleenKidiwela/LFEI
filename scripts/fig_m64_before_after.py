#!/usr/bin/env python
"""Before and after the 2022-12-20 M6.4 (user request 2026-11-29; draft for review before the page).
Top row (before): the year from the 2021 doublet to the M6.4 in four 3-month windows; bottom row (after): the M6.4 sequence 14 min - 30 d
(same windows as figures/rupture_maps_draft.png). Earthquakes M >= 2 (ComCat) as dots coloured by window, earlier windows grey; repeats
(family events, events.csv allM) as diamonds (filled: family existed before the doublet; open: new family born after the doublet); the
M6.4 slip model (USGS, subfaults >= 20 % of peak) in red; hypocentres as open stars; M >= 4.5 events as labelled filled stars."""
import importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
TD = float(sh.dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(sh.dyr(['2022-12-20T10:34:24.77'])[0])
LO0, LO1, LA0, LA1 = -124.72, -123.80, 40.25, 40.80; k = np.cos(np.radians(40.5))
C = sh.load_comcat(); C = C[(C.mag >= 2.0) & C.latitude.between(LA0, LA1) & C.longitude.between(LO0, LO1)]
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
tf = E.groupby('fam').yr.min(); fam_ids = set('nc' + E.EventID.astype(str))
C = C[~C.id.isin(fam_ids)]                                          # ordinary earthquakes only; repeats drawn from the family table
E = E[E.Latitude.between(LA0, LA1) & E.Longitude.between(LO0, LO1)].copy(); E['tf'] = E.fam.map(tf)
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
COL = ['#c8321e', '#d9541e', '#e6a100', '#3a8fab']
D = 1 / 365.25
ROWS = [('before', 'year before the M6.4', [(TD, TD + 90 * D, 'doublet → +3 months'), (TD + 90 * D, TD + 180 * D, '3 – 6 months after the doublet'),
                                            (TD + 180 * D, TD + 270 * D, '6 – 9 months'), (TD + 270 * D, T64, '9 months → the M6.4')]),
        ('after', 'after the M6.4', [(T64 + 14 / 1440 * D, T64 + 0.1 * D, '14 min – 2.4 hours'), (T64 + 0.1 * D, T64 + D, '2.4 hours – 1 day'),
                                     (T64 + D, T64 + 10 * D, '1 – 10 days'), (T64 + 10 * D, T64 + 30 * D, '10 – 30 days')])]
HYP = [('M6.4', 40.525, -124.423), ('Mw 6.2 (2021)', 40.3901667, -124.298), ('ML 5.65 (2021)', 40.297833, -124.626)]
fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), constrained_layout=True)
for r, (key, rlab, wins) in enumerate(ROWS):
    t_start = wins[0][0]
    for c, (a, b, lab) in enumerate(wins):
        ax = axes[r, c]; ax.set_xlim(LO0, LO1); ax.set_ylim(LA0, LA1); ax.set_aspect(1 / k)
        ax.plot(sh.COAST[:, 1], sh.COAST[:, 0], color='#5b6a71', lw=1.2)
        for _, f in ff.iterrows():
            ax.add_patch(plt.Rectangle((f.lon - 1.25 / (111.2 * k), f.lat - 1.25 / 111.2), 2.5 / (111.2 * k), 2.5 / 111.2, color='#c8321e',
                                       alpha=(0.05 + 0.12 * f.slip_m / ff.slip_m.max()) if key == 'before' else (0.10 + 0.25 * f.slip_m / ff.slip_m.max()), lw=0))
        old = C[(C.yr >= t_start) & (C.yr < a)]; ax.scatter(old.longitude, old.latitude, s=5, color='#c3ccd0', zorder=2)
        cur = C[(C.yr >= a) & (C.yr < b)]
        ax.scatter(cur.longitude, cur.latitude, s=np.where(cur.mag >= 4, 60, np.where(cur.mag >= 3, 22, 9)), color=COL[c],
                   edgecolor=np.where(cur.mag >= 4, '#18242a', 'none'), zorder=3)
        eo = E[(E.yr >= t_start) & (E.yr < a)]; ax.scatter(eo.Longitude, eo.Latitude, marker='D', s=22, facecolor='none', edgecolor='#9aa6ab', lw=.8, zorder=3)
        ec = E[(E.yr >= a) & (E.yr < b)].copy(); ec['new'] = ec.tf >= (TD if key == 'before' else T64)
        ax.scatter(ec.Longitude, ec.Latitude, marker='D', s=46, facecolor=np.where(ec.new, 'white', COL[c]), edgecolor='#18242a', lw=1.2, zorder=4)
        big = pd.concat([cur[cur.mag >= 4.5], C[(C.yr > T64 + 1e-7) & (C.yr < a) & (C.mag >= 4.5)] if (key == 'after' and c == 0) else cur.iloc[:0]])
        for _, q in big.iterrows():
            if abs(q.yr - T64) < 1e-6 or abs(q.yr - TD) < 2e-6: continue      # the mainshocks themselves are drawn as hypocentres
            ax.plot(q.longitude, q.latitude, marker='*', ms=13, mfc=COL[c], mec='#18242a', mew=1.1, zorder=6)
            dt = (q.yr - (T64 if key == 'after' else TD)) * 365.25
            ax.text(q.longitude + (-0.012 if q.longitude > LO1 - 0.25 else 0.01), q.latitude - 0.03, f'M{q.mag:.2f}, ' + (f'+{dt * 1440:.0f} min' if dt < 1 / 24 else f'day {dt:.1f}'),
                    fontsize=8.5, ha='right' if q.longitude > LO1 - 0.25 else 'left', zorder=7)
        for n, la, lo in HYP:
            main = (n == 'M6.4')
            ax.plot(lo, la, marker='*', ms=16 if main else 11, mfc='none', mec='#18242a' if main else '#5b6a71', mew=1.5 if main else 1, zorder=5)
            ax.text(lo + 0.012, la + 0.012, n + (' (a year later)' if (main and key == 'before') else ''), fontsize=8.5 if main else 7.5, color='#18242a' if main else '#5b6a71', zorder=6)
        x0 = LO1 - 0.03 - 10 / (111.2 * k); ax.plot([x0, LO1 - 0.03], [LA0 + 0.02] * 2, color='#18242a', lw=2); ax.text((x0 + LO1 - 0.03) / 2, LA0 + 0.028, '10 km', ha='center', fontsize=8)
        nn = int(ec.new.sum()); no_ = len(ec) - nn
        ax.set_title(f'{rlab} · {lab}\n{len(cur)} earthquakes · repeats: {no_} older-family, {nn} new-family', fontsize=9.5, loc='left')
        ax.tick_params(labelsize=7)
        if c: ax.set_yticklabels([])
fig.text(0.01, -0.035, 'Top: the year between the 2021 doublet and the 2022 M6.4, in four 3-month windows. Bottom: the M6.4 sequence, 14 minutes to 30 days. Ordinary earthquakes M >= 2 '
         '(ComCat) coloured by window, earlier windows of the row in grey; diamonds = repeating-earthquake events (filled: family existed before the row starts; open: new family, born after the doublet in the top row '
         'and after the M6.4 in the bottom row; grey outline: earlier windows). Red squares = USGS slip model of the M6.4 (subfaults >= 20 % of peak slip; pale in the top row = where it would slip a year later). '
         'Open stars = hypocentres; filled stars = M >= 4.5 events, labelled. Routine catalogue locations (offshore errors ~1.5 km).', fontsize=8.5, wrap=True)
out = f'{R}/figures/m64_before_after_draft.png'; plt.savefig(out, dpi=140, bbox_inches='tight'); print(out)
