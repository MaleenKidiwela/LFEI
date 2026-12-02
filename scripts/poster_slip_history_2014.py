#!/usr/bin/env python
"""(2026-12-01, user: 'slip history figure from 2014 to 2026 based on the seismicity and repeaters; repeaters mean creep?')
Built only from the slip-history product data/sci/slip_history/ (scripts/sci_slip_history.py; README.md there) and the ComCat catalogue
data/faults/cat_ext/:
(a) map: repeater families with repeats 2014-2026 (version mc), coloured by unit, sized by number of repeats; M >= 5.5 quakes;
(b) cumulative repeater slip per family (Nadeau & Johnson 1998, version mc, variant all, since 2008; 95 % family bootstrap band) for
    the two constrained units (MFZ_E_upper, MFZ_E_lower) and, thin, the units with < 3 rate families (README: anecdotal);
    epoch rates from epochs.csv (slip per family per year, mc);
(c) seismicity: time-magnitude of catalogue M >= 2.5 inside the map box.
Output poster/slip_history_2014_2026.{pdf,png}.  Usage: python -I scripts/poster_slip_history_2014.py"""
import glob
import sys
import textwrap

import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PF.style()
SH = f'{R0}/data/sci/slip_history'
T0, T1 = pd.Timestamp('2014-01-01'), pd.Timestamp('2026-11-30')
BOX = (-126.3, -123.2, 39.75, 41.05)
U = pd.read_csv(f'{SH}/unit_monthly.csv')
U = U[(U.version == 'mc') & (U.variant == 'all')].copy(); U['t'] = pd.to_datetime(U.month) + pd.Timedelta(days=14)
F = pd.read_csv(f'{SH}/families.csv')
E = pd.read_csv(f'{SH}/events.csv'); E = E[E.version == 'mc']; E['t'] = pd.to_datetime(E.Time.str[:19])
EP = pd.read_csv(f'{SH}/epochs.csv'); EP = EP[EP.version == 'mc']
C = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R0}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id').reset_index(drop=True)
C['t'] = pd.to_datetime(C.time.str[:19])
C = C[C.t.between(T0, T1) & C.longitude.between(*BOX[:2]) & C.latitude.between(*BOX[2:])].reset_index(drop=True)
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')

NAME = {'MFZ_E_upper': 'Mendocino FZ 10–17.5 km', 'MFZ_E_lower': 'Mendocino FZ 17.5–25 km', 'MFZ_E_shallow': 'Mendocino FZ < 10 km',
        'MFZ_M7': '2024 M7 zone', 'Land_N': 'onshore, Ferndale area', 'Petrolia_TJ_land': 'onshore, Petrolia',
        'Land_E': 'onshore, east', 'Gorda_offshore': 'Gorda, offshore', 'MFZ_E_deep': 'Mendocino FZ > 25 km', 'Far_west': 'far west'}
COL = {'MFZ_E_upper': '#0072B2', 'MFZ_E_lower': '#003f73', 'MFZ_E_shallow': '#56B4E9', 'MFZ_M7': '#009E73', 'Land_N': '#D55E00',
       'Petrolia_TJ_land': '#E69F00', 'Land_E': '#CC79A7', 'Gorda_offshore': '#8c8c8c', 'MFZ_E_deep': '#4d4d4d', 'Far_west': '#b3b3b3'}
GOOD = ['MFZ_E_upper', 'MFZ_E_lower']
OTHER = ['MFZ_M7', 'MFZ_E_shallow', 'Land_N', 'Petrolia_TJ_land', 'Land_E', 'Gorda_offshore']
QK = [('2014-03-10 05:18', 'M6.8', -125.134, 40.829), ('2015-01-28 21:08', 'M5.7', -124.607, 40.318),
      ('2016-12-08 14:49', 'M6.6', -126.194, 40.454), ('2019-06-23 03:53', 'M5.6', -124.300, 40.274),
      ('2021-12-20 20:10', 'M6.2 pair', -124.298, 40.390), ('2022-12-20 10:34', 'M6.4', -124.423, 40.525),
      ('2024-12-05 18:44', 'M7.0', -125.022, 40.374)]

fig = plt.figure(figsize=(23, 14))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.75], height_ratios=[1.35, 1.0], wspace=0.10, hspace=0.12,
                      left=0.045, right=0.985, top=0.885, bottom=0.06)
am = fig.add_subplot(gs[0, 0]); ab = fig.add_subplot(gs[0, 1]); ac = fig.add_subplot(gs[1, 1], sharex=ab); at = fig.add_subplot(gs[1, 0])

# (a) map
for _, g in coast.groupby('seg'):
    am.plot(g.lon, g.lat, '-', color=PF.COAST, lw=1.0, zorder=1)
rep = E[(E.rep == True) & (E.t >= T0)].groupby('fam').size()  # noqa: E712
Fm = F[F.fam.isin(rep.index)].copy(); Fm['nrep'] = Fm.fam.map(rep)
for un in GOOD + OTHER + ['MFZ_E_deep', 'Far_west']:
    g = Fm[Fm.unit == un]
    if len(g):
        am.scatter(g.Longitude, g.Latitude, s=40 + 40 * g.nrep, c=COL[un], edgecolor='white', lw=0.7, alpha=0.9,
                   zorder=4 if un in GOOD else 3)
for t, lab, lo, la in QK:
    if BOX[0] <= lo <= BOX[1]:
        am.plot(lo, la, '*', ms=22, color=PF.STAR, mec=PF.INK, mew=1.0, zorder=6)
        am.annotate(f'{t[:4]} {lab}', (lo, la), xytext=(8, 6), textcoords='offset points', fontsize=12, fontweight='bold', zorder=7)
am.set_xlim(BOX[:2]); am.set_ylim(BOX[2:]); am.set_aspect(1 / np.cos(np.radians(40.4)))
am.xaxis.set_major_formatter(lambda x, p: f'{-x:.1f}°W'); am.yaxis.set_major_formatter(lambda y, p: f'{y:.1f}°N')
am.set_xticks([-126.0, -125.0, -124.0]); am.set_yticks([40.0, 40.5, 41.0]); am.tick_params(labelsize=12)
am.set_title(f'(a) Repeating-earthquake families active 2014–2026 ({len(Fm)})', loc='left', fontsize=17, fontweight='bold')
hs = [Line2D([], [], ls='', marker='o', ms=11, mfc=COL[u], mec='white', label=NAME[u]) for u in GOOD + OTHER if (Fm.unit == u).any()]
hs += [Line2D([], [], ls='', marker='o', ms=s_, mfc='#cccccc', mec='white', label=f'{n} repeat' + ('s' if n > 1 else '')) for n, s_ in ((1, 9), (5, 17))]
am.legend(handles=hs, loc='lower left', fontsize=11, ncol=2, frameon=True, framealpha=0.95, columnspacing=0.8, handletextpad=0.3)

# (b) cumulative repeater slip per family
LAB = []
for un in OTHER:
    g = U[(U.unit == un) & U.t.between(T0, T1)]
    if g.cum_slip_per_fam_mm.notna().any():
        ab.plot(g.t, g.cum_slip_per_fam_mm, '-', color=COL[un], lw=1.8, alpha=0.75, drawstyle='steps-post', zorder=2)
        LAB.append((g.cum_slip_per_fam_mm.iloc[-1], NAME[un], COL[un], 11, 'normal'))
for un in GOOD:
    g = U[(U.unit == un) & U.t.between(T0, T1)]
    ab.fill_between(g.t, g.cum_lo95, g.cum_hi95, color=COL[un], alpha=0.10, lw=0, step='post', zorder=3)
    ab.plot(g.t, g.cum_slip_per_fam_mm, '-', color=COL[un], lw=3.4, drawstyle='steps-post', zorder=4)
    LAB.append((g.cum_slip_per_fam_mm.iloc[-1], NAME[un], COL[un], 13, 'bold'))
    rr = EP[EP.unit == un].sort_values('epoch').slip_per_fam_mm_yr.values[1:]
    rr = ' → '.join(f'{v:.0f}' for v in rr)
    ab.text(0.04, 0.80 - 0.065 * GOOD.index(un), f'{NAME[un]}: {rr} mm/yr  (2014–19 → 2019–24 → after M7)',
            transform=ab.transAxes, fontsize=13.5, color=COL[un], fontweight='bold', va='top', zorder=7,
            bbox=dict(fc='white', ec='none', alpha=0.9, pad=2))
LAB.sort(key=lambda r: r[0]); yy = []                     # end labels, pushed apart to >= 11 mm
for v, *_ in LAB:
    yy.append(max(v, yy[-1] + 11) if yy else v)
for (v, nm, col, fs, fw), y_ in zip(LAB, yy):
    ab.text(T1 + pd.Timedelta(days=25), y_, nm, fontsize=fs, color=col, va='center', fontweight=fw)
ab.set_ylabel('cumulative slip per family\nsince 2008 (mm)', fontsize=15)
ab.set_title('(b) Creep from repeating earthquakes (thick: well constrained; thin: few families)', loc='left', fontsize=17,
             fontweight='bold', pad=10)
ab.set_ylim(0, None)

# (c) seismicity
for t, lab, lo, la in QK:
    for a in (ab, ac):
        a.axvline(pd.Timestamp(t), color='#c0392b', ls=(0, (4, 2)), lw=1.2, zorder=1)
    ab.text(pd.Timestamp(t), 0.995, lab, transform=ab.get_xaxis_transform(), rotation=90, ha='right', va='top', fontsize=12,
            color='#c0392b', fontweight='bold', bbox=dict(fc='white', ec='none', alpha=0.8, pad=1), zorder=6)
c25 = C[C.mag >= 2.5]
on = c25.longitude > -124.35                      # simple split: east of 124.35 W ~ onshore / coastal
for m_, col, lab in ((~on, '#0072B2', 'offshore'), (on, '#D55E00', 'onshore')):
    g = c25[m_]
    ac.scatter(g.t, g.mag, s=4 + 3 * (g.mag - 2.4) ** 3, c=col, alpha=0.55, lw=0, label=f'{lab} ({len(g)})', zorder=2)
ac.set_ylabel('magnitude', fontsize=15); ac.set_ylim(2.4, 7.3)
ac.set_title(f'(c) Earthquakes M ≥ 2.5 in the map area (ComCat, {len(c25)})', loc='left', fontsize=17, fontweight='bold')
ac.legend(loc='upper left', fontsize=13, markerscale=0.6, frameon=True, framealpha=0.95)
for a in (ab, ac):
    a.grid(axis='y', color='#e6e6e6'); a.spines[['top', 'right']].set_visible(False)
    a.xaxis.set_major_locator(mdates.YearLocator(2)); a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    a.tick_params(labelsize=13)
plt.setp(ab.get_xticklabels(), visible=False)
ab.set_xlim(T0, T1)

# text: how repeaters measure creep
at.axis('off')
txt = [('Repeaters = creepmeters', 'A repeating earthquake is the same small patch breaking again and again. It can only reload because '
        'the fault around it creeps, so each repeat marks a slip increment set by its magnitude (Nadeau & Johnson 1998). '
        'Summed over time this gives a creep history at depth.'),
       ('Read with care', 'Relative changes are solid; the absolute scale is uncertain by ~×10 (other scaling laws). '
        'No repeat does not mean no slip. Only the two Mendocino FZ units have enough families for rates; the thin curves '
        '(fewer than 3 rate families) are anecdotal, and onshore families fire in bursts. Catalogue completeness changes '
        'after big quakes.')]
y = 0.97
rend = fig.canvas.get_renderer()
for head, body in txt:
    t_ = at.text(0.0, y, head, transform=at.transAxes, fontsize=17, fontweight='bold', va='top')
    y = t_.get_window_extent(rend).transformed(at.transAxes.inverted()).y0 - 0.02
    t_ = at.text(0.0, y, textwrap.fill(body, 62), transform=at.transAxes, fontsize=13.5, va='top', linespacing=1.3)
    y = t_.get_window_extent(rend).transformed(at.transAxes.inverted()).y0 - 0.06
print(f'text ends at {y:.2f}')

fig.suptitle('Slip history 2014–2026 from repeating earthquakes and seismicity', fontsize=28, fontweight='bold', y=0.975)
fig.text(0.5, 0.925, 'Repeating-earthquake families of the slip-history product (completeness-cut version); dashed red = M ≥ 5.5 earthquakes.',
         ha='center', fontsize=14.5, color=PF.MUTED)
PF.save(fig, 'slip_history_2014_2026')
