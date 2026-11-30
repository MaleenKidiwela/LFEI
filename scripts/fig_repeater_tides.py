#!/usr/bin/env python
"""Draft figure: repeat rate against M2 tidal phase (user 2026-11-29). Uses the same selections as sci_repeater_tides_v2.py
(events within 80 km of 40.35 N 124.5 W, 60 d after each M >= 5.5 excluded) and its results (groups.csv).
Top: event counts per 30-degree bin of M2 phase, normalised to the mean, with Poisson errors and the fitted 1 + a cos(phi - phi0)
(amplitude from the day-block-debiased estimator, phase from the resultant). Bottom: M2 amplitude per group with the
block-shift null 95th percentile. Output figures/repeater_tides_draft.png"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; sys.path.insert(0, f'{R}/scripts')
import sci_repeater_tides_v2 as V
import sci_ducellier_tides_time as T

E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM'].rename(columns={'Latitude': 'lat', 'Longitude': 'lon', 'Magnitude': 'mag'})
E['t'] = pd.to_datetime(E.Time); E = E[V.epi(E.lat, E.lon, V.CEN) <= 80].copy()
Q = V.sh.load_comcat(); Q['t'] = pd.to_datetime(Q.time, utc=True).dt.tz_convert(None)
big = Q[(Q.mag >= 5.5) & (V.epi(Q.latitude, Q.longitude, V.CEN) <= 100)].t.values
O = Q[~Q.id.isin(E.comcat_id.dropna()) & (Q.mag >= 2.0)].rename(columns={'latitude': 'lat', 'longitude': 'lon'})
O = O[V.epi(O.lat, O.lon, V.CEN) <= 80].copy()
for D in (E, O): D['keep'] = V.excl_mask(D.t, big); D['ts'] = V.tsec(D.t)
G = pd.read_csv(f'{R}/data/sci/repeater_tides_v2/groups.csv'); G = G[(G.variant == 'excl 60 d after M5.5') & (G.const == 'M2')]

INK, MUTED, REP, ORD = '#161616', '#5a6066', '#1f5f80', '#9a9fa4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(10, 6.6), dpi=200)
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.55, wspace=0.32)
panels = [('repeaters', 'onshore E of 124.35 W', 'Onshore repeaters', REP), ('ordinary M>=2', 'onshore E of 124.35 W', 'Onshore, ordinary M ≥ 2', ORD),
          ('repeaters', 'patch S (creeping, 17.5-25 km)', 'Patch S repeaters', REP), ('repeaters', 'all', 'All repeaters', REP)]
nb = 12; edges = np.linspace(0, 360, nb + 1); mid = (edges[:-1] + edges[1:]) / 2
for k, (cat, grp, title, col) in enumerate(panels):
    D = E if cat == 'repeaters' else O; m = V.masks(D)[grp] & D.keep.values; ts = D.ts.values[m]
    ph = np.degrees(2 * np.pi * np.mod(ts / 3600.0 / T.PER_H['M2'], 1.0))
    n, _ = np.histogram(ph, edges); mu = n.mean(); r = G[(G.cat == cat) & (G.group == grp)].iloc[0]
    ax = fig.add_subplot(gs[0, k])
    ax.bar(mid, n / mu, width=360 / nb * 0.86, color=col, alpha=0.28 if cat == 'repeaters' else 0.45, edgecolor='none')
    ax.errorbar(mid, n / mu, yerr=np.sqrt(n) / mu, fmt='none', ecolor=col, elinewidth=0.9, capsize=0)
    xx = np.linspace(0, 360, 361); a = max(r.a, 0); ax.plot(xx, 1 + a * np.cos(np.radians(xx - r.phase_deg)), color=INK if a > 0 else MUTED, lw=1.4)
    ax.axhline(1, color=MUTED, lw=0.6, ls=':')
    ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_ylim(0.3, 2.15); ax.set_yticks([0.5, 1.0, 1.5])
    ax.set_title(title, fontsize=9.5, color=INK, loc='left', fontweight='bold')
    ax.text(0.02, 0.97, f'n = {int(r.n)}\nM2 amplitude {r.a:+.2f} ± {r.boot_sd:.2f}\nP = {r.p_shift:.3f}', transform=ax.transAxes, va='top', fontsize=7.8, color=INK, linespacing=1.3)
    ax.set_xlabel('M2 tidal phase (degrees)')
    if k == 0: ax.set_ylabel('rate / mean rate')

ax = fig.add_subplot(gs[1, :])
order = ['onshore E of 124.35 W', 'patch S (creeping, 17.5-25 km)', 'deep >= 20 km (report only)', 'creeping zone 124.65-124.45 W',
         'all', 'shallow < 20 km (report only)', 'Mendocino fault offshore W of 124.65 W']
lab = {'onshore E of 124.35 W': 'onshore\nE of 124.35 W', 'patch S (creeping, 17.5-25 km)': 'patch S\n(creeping)', 'deep >= 20 km (report only)': 'deep ≥ 20 km\n(report only)',
       'creeping zone 124.65-124.45 W': 'creeping zone\n124.65–124.45 W', 'all': 'all', 'shallow < 20 km (report only)': 'shallow < 20 km\n(report only)',
       'Mendocino fault offshore W of 124.65 W': 'Mendocino fault\noffshore'}
for i, g in enumerate(order):
    for dx, cat, col, mk in ((-0.14, 'repeaters', REP, 'o'), (0.14, 'ordinary M>=2', ORD, 's')):
        r = G[(G.cat == cat) & (G.group == g)]
        if not len(r): continue
        r = r.iloc[0]
        ax.add_patch(plt.Rectangle((i + dx - 0.09, 0), 0.18, r.shift_null95, color=col, alpha=0.13, lw=0))
        ax.errorbar(i + dx, r.a, yerr=r.boot_sd, fmt=mk, color=col, ms=6 if cat == 'repeaters' else 5, elinewidth=1.1,
                    mfc=col if (cat == 'repeaters' and r.p_shift < 0.01) else 'white', mew=1.4)
ax.axhline(0, color=MUTED, lw=0.7); ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[g] for g in order], fontsize=8.5)
ax.set_xlim(-0.5, len(order) - 0.5); ax.set_ylabel('M2 modulation amplitude')
ax.set_title('Tidal modulation by group: repeaters (circles) and ordinary M ≥ 2 earthquakes (squares); shaded bars = 95th percentile of the random-shift null;\nfilled circle = P < 0.01 (five groups declared in advance)',
             fontsize=8.5, color=INK, loc='left')
fig.suptitle('How repeating earthquakes at the Mendocino Triple Junction respond to the M2 tide (2008–2026, 60 days after each M ≥ 5.5 removed)',
             fontsize=10.5, color=INK, x=0.06, ha='left', y=0.985)
os.makedirs(f'{R}/figures', exist_ok=True); fig.savefig(f'{R}/figures/repeater_tides_draft.png', bbox_inches='tight', facecolor='white')
print('saved')
