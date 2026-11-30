#!/usr/bin/env python
"""Publication Figure 13: repeating earthquakes and the M2 tide (two columns). Same data, selections and results as the page draft
scripts/fig_repeater_tides.py: events within 80 km of 40.35 N 124.5 W, 60 d after each M >= 5.5 (within 100 km) removed;
results from data/sci/repeater_tides_v2/groups.csv (variant 'excl 60 d after M5.5', constituent M2).
(a-d) events per 30 deg of M2 phase / mean, Poisson errors, fitted 1 + a cos(phi - phi0) (a from the day-block-debiased estimator,
phi0 from the resultant; drawn flat when a < 0); (e) M2 amplitude per group, +- day-block bootstrap, with the block-shift null 95th
percentile. The long in-figure title of the draft moved to the caption."""
import sys
import numpy as np, pandas as pd
R = '/home/seismic/LFE'; sys.path.insert(0, f'{R}/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

REP, ORD = P.BLUE[2], '#7a7a7a'                      # repeaters / ordinary earthquakes (marks)
REPF, ORDF = P.BLUE[0], '#d4d4d4'                    # bar fills
P.style()
plt.rcParams.update({'mathtext.fontset': 'custom', 'mathtext.rm': 'Nimbus Sans', 'mathtext.it': 'Nimbus Sans:italic'})
fig = plt.figure(figsize=(P.COL2, 118 * P.MM))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.55, wspace=0.28, left=0.065, right=0.995, top=0.93, bottom=0.15)
panels = [('repeaters', 'onshore E of 124.35 W', 'Onshore, E of 124.35° W', 'repeaters'),
          ('ordinary M>=2', 'onshore E of 124.35 W', 'Onshore, E of 124.35° W', 'ordinary M ≥ 2 earthquakes'),
          ('repeaters', 'patch S (creeping, 17.5-25 km)', 'Petrolia creeping patch', 'repeaters'), ('repeaters', 'all', 'All, within 80 km', 'repeaters')]
nb = 12; edges = np.linspace(0, 360, nb + 1); mid = (edges[:-1] + edges[1:]) / 2
for k, (cat, grp, title, sub) in enumerate(panels):
    D = E if cat == 'repeaters' else O; m = V.masks(D)[grp] & D.keep.values; ts = D.ts.values[m]
    ph = np.degrees(2 * np.pi * np.mod(ts / 3600.0 / T.PER_H['M2'], 1.0))
    n, _ = np.histogram(ph, edges); mu = n.mean(); r = G[(G.cat == cat) & (G.group == grp)].iloc[0]
    assert len(ph) == int(r.n), (grp, cat, len(ph), r.n)
    ax = fig.add_subplot(gs[0, k]); rep = cat == 'repeaters'
    ax.bar(mid, n / mu, width=360 / nb * 0.82, color=REPF if rep else ORDF, edgecolor='none')
    ax.errorbar(mid, n / mu, yerr=np.sqrt(n) / mu, fmt='none', ecolor=REP if rep else ORD, elinewidth=0.7, capsize=0)
    xx = np.linspace(0, 360, 361); a = max(r.a, 0)
    ax.plot(xx, 1 + a * np.cos(np.radians(xx - r.phase_deg)), color=P.INK if a > 0 else P.MUTED, lw=1.0)
    ax.axhline(1, color=P.MUTED, lw=0.5, ls=(0, (1, 1.5)))
    ax.set_xlim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_ylim(0.3, 2.2); ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax.set_title(title, loc='left', fontweight='bold', pad=11)
    ax.text(0, 1.025, sub, transform=ax.transAxes, ha='left', va='bottom', fontsize=7, color=P.INK)
    ax.text(0.03, 0.98, f'n = {int(r.n)}\namplitude {r.a:+.2f} ± {r.boot_sd:.2f}\nP = {r.p_shift:.3f}', transform=ax.transAxes,
            va='top', ha='left', fontsize=6, color=P.INK, linespacing=1.25)
    ax.set_xlabel('M2 tidal phase (°)')
    if k == 0: ax.set_ylabel('Rate / mean rate')
    P.letter(ax, 'abcd'[k], x=-0.1 if k else -0.2, y=1.09)

ax = fig.add_subplot(gs[1, :])
order = ['onshore E of 124.35 W', 'patch S (creeping, 17.5-25 km)', 'deep >= 20 km (report only)', 'creeping zone 124.65-124.45 W',
         'all', 'shallow < 20 km (report only)', 'Mendocino fault offshore W of 124.65 W']
lab = {'onshore E of 124.35 W': 'onshore\nE of 124.35° W', 'patch S (creeping, 17.5-25 km)': 'Petrolia\ncreeping patch', 'deep >= 20 km (report only)': 'deep ≥ 20 km\n(report only)',
       'creeping zone 124.65-124.45 W': 'creeping zone\n124.65–124.45° W', 'all': 'all', 'shallow < 20 km (report only)': 'shallow < 20 km\n(report only)',
       'Mendocino fault offshore W of 124.65 W': 'Mendocino fault\noffshore'}
for i, g in enumerate(order):
    for dx, cat, col, fill, mk in ((-0.14, 'repeaters', REP, REPF, 'o'), (0.14, 'ordinary M>=2', ORD, ORDF, 's')):
        r = G[(G.cat == cat) & (G.group == g)]
        if not len(r): continue
        r = r.iloc[0]
        ax.add_patch(plt.Rectangle((i + dx - 0.09, 0), 0.18, r.shift_null95, color=fill, alpha=0.55, lw=0, zorder=1))
        ax.errorbar(i + dx, r.a, yerr=r.boot_sd, fmt=mk, color=col, ms=4.2 if mk == 'o' else 3.8, elinewidth=0.8, capsize=0, zorder=3,
                    mfc=col if (cat == 'repeaters' and r.p_shift < 0.01) else 'white', mew=0.9)
ax.axhline(0, color=P.MUTED, lw=0.5)
ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[g] for g in order]); ax.tick_params(axis='x', length=0)
ax.set_xlim(-0.5, len(order) - 0.5); ax.set_ylim(-0.32, 0.52); ax.set_yticks([-0.2, 0, 0.2, 0.4])
ax.set_ylabel('M2 modulation amplitude')
ax.set_title('M2 modulation amplitude by group', loc='left', pad=3)
P.letter(ax, 'e', x=-0.045)

h = [Line2D([], [], marker='o', ls='', ms=4.2, mfc='white', mec=REP, mew=0.9, label='repeaters'),
     Line2D([], [], marker='s', ls='', ms=3.8, mfc='white', mec=ORD, mew=0.9, label='ordinary M ≥ 2 earthquakes'),
     Line2D([], [], marker='o', ls='', ms=4.2, color=REP, label='filled: P < 0.01'),
     plt.Rectangle((0, 0), 1, 1, color=REPF, alpha=0.55, lw=0, label='95th percentile of random-shift null'),
     Line2D([], [], color=P.INK, lw=1.0, label=r'fitted 1 + a cos($\varphi - \varphi_0$)'),
     Line2D([], [], color=P.MUTED, lw=0.5, ls=(0, (1, 1.5)), label='mean rate')]
fig.legend(handles=h, loc='lower center', ncol=6, bbox_to_anchor=(0.53, 0.0), columnspacing=1.4, handletextpad=0.4)
P.save(fig, 'fig13_repeater_tides')
