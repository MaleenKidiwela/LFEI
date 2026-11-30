#!/usr/bin/env python
"""Leading up to the 2022-12-20 Ferndale M6.4 (user 2026-11-29): the year from the 2021 doublet to the M6.4 in four 3-month windows, with the
user's selected families (F2551, F4725, F4749, F4815, F4878) labelled. Style as figures/rupture_maps_draft.png (user: 'I love it')."""
import importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
TD = float(sh.dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(sh.dyr(['2022-12-20T10:34:24.77'])[0]); D = 1 / 365.25
LO0, LO1, LA0, LA1 = -124.72, -123.95, 40.25, 40.72; k = np.cos(np.radians(40.5))
USER = [4725, 4815, 4749, 4878]          # the families nearest the Ferndale hypocentre active in the year before (all families checked; 10.3-11.0 km)
BOX = USER + [4676]                       # next nearest active one (16.7 km, 25 km deep)
C = sh.load_comcat(); C = C[(C.mag >= 2.0) & C.latitude.between(LA0, LA1) & C.longitude.between(LO0, LO1)]
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
tf = E.groupby('fam').yr.min(); C = C[~C.id.isin(set('nc' + E.EventID.astype(str)))]
F = pd.read_csv(f'{R}/data/sci/slip_history/families.csv').set_index('fam')
E = E[E.Latitude.between(LA0, LA1) & E.Longitude.between(LO0, LO1)].copy(); E['new'] = E.fam.map(tf) >= TD
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
COL = ['#c8321e', '#d9541e', '#e6a100', '#3a8fab']
W = [(TD, TD + 90 * D, 'doublet → +3 months'), (TD + 90 * D, TD + 180 * D, '+3 → +6 months'), (TD + 180 * D, TD + 270 * D, '+6 → +9 months'), (TD + 270 * D, T64, '+9 months → Ferndale M6.4')]
HYP = [('Ferndale M6.4\n(2022-12-20)', 40.525, -124.423, True), ('Mw 6.2 (2021)', 40.3901667, -124.298, False), ('ML 5.65 (2021)', 40.297833, -124.626, False)]
fig, axes = plt.subplots(1, 4, figsize=(17, 5.4), constrained_layout=True)
for c, (a, b, lab) in enumerate(W):
    ax = axes[c]; ax.set_xlim(LO0, LO1); ax.set_ylim(LA0, LA1); ax.set_aspect(1 / k)
    ax.plot(sh.COAST[:, 1], sh.COAST[:, 0], color='#5b6a71', lw=1.2)
    for _, f in ff.iterrows():
        ax.add_patch(plt.Rectangle((f.lon - 1.25 / (111.2 * k), f.lat - 1.25 / 111.2), 2.5 / (111.2 * k), 2.5 / 111.2, color='#c8321e', alpha=0.05 + 0.12 * f.slip_m / ff.slip_m.max(), lw=0))
    old = C[(C.yr >= TD + 1e-6) & (C.yr < a)]; ax.scatter(old.longitude, old.latitude, s=5, color='#c3ccd0', zorder=2)
    cur = C[(C.yr > TD + 2e-6) & (C.yr >= a) & (C.yr < b)]
    ax.scatter(cur.longitude, cur.latitude, s=np.where(cur.mag >= 4, 55, np.where(cur.mag >= 3, 20, 8)), color=COL[c], edgecolor=np.where(cur.mag >= 4, '#18242a', 'none'), zorder=3)
    eo = E[(E.yr >= TD) & (E.yr < a)]; ax.scatter(eo.Longitude, eo.Latitude, marker='D', s=20, facecolor='none', edgecolor='#9aa6ab', lw=.8, zorder=3)
    ec = E[(E.yr >= a) & (E.yr < b)]; us = ec.fam.isin(USER)
    ax.scatter(ec[~us].Longitude, ec[~us].Latitude, marker='D', s=36, facecolor=np.where(ec[~us].new, 'white', COL[c]), edgecolor='#18242a', lw=1.0, zorder=4)
    ax.scatter(ec[us].Longitude, ec[us].Latitude, marker='D', s=80, facecolor=np.where(ec[us].new, 'white', COL[c]), edgecolor='#0f6c8a', lw=2.2, zorder=5)
    # the user's families form one tight cluster: one ring + one label, and the per-family counts for this window in a box
    cla, clo = F.loc[USER, 'Latitude'].mean(), F.loc[USER, 'Longitude'].mean()
    ax.add_patch(plt.Circle((clo, cla), 3.2 / 111.2, transform=ax.transData, fill=False, ec='#0f6c8a', lw=1.4, ls='--', zorder=7))
    ax.text(clo + 0.045, cla - 0.005, 'nearest active\nfamilies (10–11 km)', color='#0f6c8a', fontsize=8.5, zorder=8)
    lines = [f'F{f}: {int((ec.fam == f).sum())}' for f in BOX]
    ax.text(0.98, 0.97, 'events in this window\n' + '\n'.join(lines), transform=ax.transAxes, ha='right', va='top', fontsize=8, color='#0f6c8a',
            family='monospace', bbox=dict(fc='white', ec='#cdd6d9', lw=.8, boxstyle='round,pad=0.3'), zorder=9)
    for n, la, lo, main in HYP:
        ax.plot(lo, la, marker='*', ms=17 if main else 11, mfc='none', mec='#18242a' if main else '#5b6a71', mew=1.6 if main else 1, zorder=6)
        ax.text(lo - 0.012 if main else lo + 0.012, la + 0.015, n, fontsize=8.5 if main else 7.5, ha='right' if main else 'left', color='#18242a' if main else '#5b6a71', zorder=7)
    x0 = LO1 - 0.03 - 10 / (111.2 * k); ax.plot([x0, LO1 - 0.03], [LA0 + 0.02] * 2, color='#18242a', lw=2); ax.text((x0 + LO1 - 0.03) / 2, LA0 + 0.028, '10 km', ha='center', fontsize=8)
    nu = int(us.sum())
    ax.set_title(f'{lab}\n{len(cur)} earthquakes · {len(ec)} repeater events ({nu} in the nearest four)', fontsize=10, loc='left'); ax.tick_params(labelsize=7)
    if c: ax.set_yticklabels([])
fig.suptitle('Leading up to the 2022 Ferndale M6.4: the year after the 2021 doublet (all repeating families; the four nearest active ones ringed)', x=0.01, ha='left', fontsize=12)
fig.text(0.01, -0.06, 'Earthquakes M >= 2 (ComCat, not repeaters) coloured by 3-month window, earlier windows grey (doublet mainshocks not drawn). Diamonds = repeats: '
         'open = new family born after the doublet, filled = family that existed before; blue outline = the four families nearest the Ferndale hypocentre that were active in the year before it, found among all families (dashed ring; box = events of each in that window, including the first event of each family). '
         'Pale red squares = where the M6.4 slipped a year later (USGS slip model, >= 20 % of peak). Open stars = hypocentres. Routine catalogue locations.', fontsize=8.5, wrap=True)
out = f'{R}/figures/ferndale_leadup_draft.png'; plt.savefig(out, dpi=140, bbox_inches='tight'); print(out)
