#!/usr/bin/env python
"""Maps of each rupture's triggered sequence in time windows (user 2026-11-29: 'maps of each rupture'; draft for review before the page).
Data: data/sci/radiate/events.csv (earthquakes inside the jump: non-repeaters and repeats, M >= 2, within 40 km), USGS finite-fault slip
model of the 2022 M6.4. One row per rupture, one map per time window; earlier windows in pale grey so the growth is visible."""
import importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
ev = pd.read_csv(f'{R}/data/sci/radiate/events.csv'); ev = ev[ev.cls.isin(['non', 'rep_existing', 'rep_new'])]
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
W = [(0.01, 0.1, '14 min – 2.4 hours'), (0.1, 1, '2.4 hours – 1 day'), (1, 10, '1 – 10 days'), (10, 30, '10 – 30 days')]
COL = ['#c8321e', '#d9541e', '#e6a100', '#3a8fab']
CASES = [('doublet', '2021-12-20 doublet', [('ML 5.65', 40.297833, -124.626), ('Mw 6.2', 40.3901667, -124.298)], (-124.95, -124.05, 40.17, 40.62)),
         ('M6.4', '2022-12-20 M6.4', [('M6.4', 40.525, -124.423)], (-124.62, -123.80, 40.33, 40.80))]
k = np.cos(np.radians(40.45))
# M >= 4.5 within 40 km during the 30-day jumps (ComCat), days after the mainshock origin
BIG = {'doublet': [('M4.84, +3 min', 0.0022, 40.350, -124.899, 19.9), ('M4.58, day 16', 16.27, 40.385, -124.864, 12.6)],
       'M6.4': [('M4.92, +5 min', 0.0032, 40.5228, -124.1882, 26.6), ('M5.35, 2023-01-01 (day 12.3)', 12.33, 40.409, -123.971, 30.6)]}
fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), constrained_layout=True)
for r, (case, title, hyps, (lo0, lo1, la0, la1)) in enumerate(CASES):
    e = ev[ev.case == case]
    for c, (a, b, lab) in enumerate(W):
        ax = axes[r, c]; ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1); ax.set_aspect(1 / k)
        ax.plot(sh.COAST[:, 1], sh.COAST[:, 0], color='#5b6a71', lw=1.2)
        if case == 'M6.4':
            for _, f in ff.iterrows():
                ax.add_patch(plt.Rectangle((f.lon - 1.25 / (111.2 * k), f.lat - 1.25 / 111.2), 2.5 / (111.2 * k), 2.5 / 111.2, color='#c8321e', alpha=0.10 + 0.25 * f.slip_m / ff.slip_m.max(), lw=0))
        old = e[e.dt_d < a]
        ax.scatter(old.lon, old.lat, s=6, color='#b9c3c7', zorder=2)
        cur = e[(e.dt_d >= a) & (e.dt_d < b)]
        nonc = cur[cur.cls == 'non']
        ax.scatter(nonc.lon, nonc.lat, s=np.where(nonc.mag >= 4, 60, np.where(nonc.mag >= 3, 22, 10)), color=COL[c], edgecolor=np.where(nonc.mag >= 4, '#18242a', 'none'), zorder=3)
        rp = cur[cur.cls != 'non']
        ax.scatter(rp.lon, rp.lat, marker='D', s=38, facecolor=np.where(rp.cls == 'rep_existing', COL[c], 'white'), edgecolor='#18242a', lw=1.1, zorder=4)
        # large events (M >= 4.5) of the sequence, labelled in the window they occur, including the first 14 minutes
        for n, t, la, lo, z in BIG[case]:
            if (c == 0 and t < b) or (a <= t < b):
                ax.plot(lo, la, marker='*', ms=13, mfc=COL[c], mec='#18242a', mew=1.1, zorder=6); ax.text(lo + (-0.012 if lo > lo1 - 0.25 else 0.01), la - 0.025, n, fontsize=8.5, zorder=7, ha='right' if lo > lo1 - 0.25 else 'left')
            elif t < a:
                ax.plot(lo, la, marker='*', ms=9, mfc='#b9c3c7', mec='#8a979d', mew=.8, zorder=5)
        for n, la, lo in hyps:
            ax.plot(lo, la, marker='*', ms=16, mfc='none', mec='#18242a', mew=1.5, zorder=5); ax.text(lo + 0.012, la + 0.012, n, fontsize=9, zorder=6)
        x0 = lo1 - 0.03 - 10 / (111.2 * k); ax.plot([x0, lo1 - 0.03], [la0 + 0.02] * 2, color='#18242a', lw=2); ax.text((x0 + lo1 - 0.03) / 2, la0 + 0.028, '10 km', ha='center', fontsize=8)
        ax.set_title(f'{title} · {lab}\n{len(nonc)} earthquakes, {len(rp)} repeat' + ('' if len(rp) == 1 else 's'), fontsize=10, loc='left')
        ax.tick_params(labelsize=7)
        if c: ax.set_yticklabels([])
fig.text(0.01, -0.03, 'Earthquakes M >= 2 inside the jump of each sequence (14 min to 30 days; the first 14 minutes are too incomplete to map), within 40 km. Colour = time window; grey = earlier windows; larger dots M >= 3, '
         'outlined M >= 4. Diamonds = repeats (filled: family existed before; open: new family). Open stars = mainshock hypocentres; filled stars = M >= 4.5 events of the sequence, labelled in their window (the two in the first minutes are shown in the first panel). Red squares (bottom) = USGS slip model of the M6.4, '
         'subfaults >= 20 % of peak slip. ComCat routine locations (offshore errors ~1.5 km).', fontsize=8.5, wrap=True)
out = f'{R}/figures/rupture_maps_draft.png'; plt.savefig(out, dpi=140, bbox_inches='tight'); print(out)
