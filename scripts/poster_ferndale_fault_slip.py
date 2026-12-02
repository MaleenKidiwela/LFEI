#!/usr/bin/env python
"""(2026-12-01, user: slip history 2014-2026 'for just the Ferndale fault', from seismicity and repeaters (repeaters = creep))
Fault trace (user 2026-12-01: draw it from the earthquakes, not the model strike): straight line fitted to the 2022 M6.4 aftershocks
(ComCat, first 60 d, M >= 1.5, 12-28 km; start = events within 8 km of the USGS-strike line, then iterative SVD fit keeping events
within 3 km; converges to az 72.3 deg; the 2014 Fortuna swarm is 0.8 km from it vs 1.3 km from the USGS az-74 line through the epicentre);
x = 0 at the foot of the epicentre on the line; along-strike x (km, + ENE), across-strike y (+ NNW); ON the fault |y| <= 3 km, -10 <= x <= 45 km, depth 12-28 km;
'beside (south)' -10 <= y < -3 km (holds the 2015-16 and 2021-22 families).
Data: catalogue events on the fault from data/sci/ferndale2022/fault_events.csv (ComCat, M >= 1.5); repeating earthquakes and their
Nadeau & Johnson slip from data/sci/slip_history/events.csv (version allM: all magnitudes; small post-M6.4 repeats need it);
M6.4 slip from the USGS finite-fault model data/faults/ffm/nc73821036_FFM.geojson (subfault centres projected on x).
Burst repeats (< 30 d after the previous event of the family) are shown separately: they may be swarm triggering, not steady creep.
Cumulative repeater slip per family = sum of repeat slips / number of families in the zone (product convention).
Output poster/ferndale_fault_slip_2014_2026.{pdf,png}.  Usage: python -I scripts/poster_ferndale_fault_slip.py"""
import json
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
EPI = (40.525, -124.423); AZ = 74.0
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195
U = np.array([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))]); V = np.array([-U[1], U[0]])
T0, T1 = pd.Timestamp('2014-01-01'), pd.Timestamp('2026-11-30'); T64 = pd.Timestamp('2022-12-20 10:34:24')
BURST = 30 / 365.25


import glob  # noqa: E402
_C = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R0}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id').reset_index(drop=True)
_C['t'] = pd.to_datetime(_C.time.str[:19])
_A = _C[_C.t.between('2022-12-20 10:34', '2023-02-18') & _C.depth.between(12, 28) & (_C.mag >= 1.5)]
_P = np.c_[(_A.longitude - EPI[1]) * KX, (_A.latitude - EPI[0]) * KY]
_m = ((_P @ U) > -10) & ((_P @ U) < 45) & (np.abs(_P @ V) <= 8)
for _ in range(10):                                                     # iterative straight-line fit to the aftershocks
    C0 = _P[_m].mean(0); _d = np.linalg.svd(_P[_m] - C0)[2][0]; _d = _d * np.sign(_d[0])
    U = _d; V = np.array([-U[1], U[0]])
    _m = (np.abs((_P - C0) @ V) <= 3) & (((_P - C0) @ U) > -25) & (((_P - C0) @ U) < 35)
AZF = float(np.degrees(np.arctan2(U[0], U[1])))
O = C0 + ((np.zeros(2) - C0) @ U) * U                                  # foot of the epicentre on the line (x = 0)
print(f'fault trace from aftershocks: az {AZF:.1f} deg, {_m.sum()} events; epicentre {(-O) @ V:+.2f} km off the line')


def xy(lat, lon):
    e = (np.asarray(lon) - EPI[1]) * KX - O[0]; n = (np.asarray(lat) - EPI[0]) * KY - O[1]
    return e * U[0] + n * U[1], e * V[0] + n * V[1]


PATCH = (40.50, -124.30, 4.0)        # 2015-16 swarm patch (user 2026-12-01: 'take the other swarm nearby too'); 4 km radius, 12-26 km,
                                     # and > 4 km south of the plane (keeps post-M6.4 families at the edge of the fault band out)
KXP = 111.195 * np.cos(np.radians(40.6))


def in_patch(lat, lon, z):
    return (np.hypot((np.asarray(lon) - PATCH[1]) * KXP, (np.asarray(lat) - PATCH[0]) * 111.195) <= PATCH[2]) & (z >= 12) & (z <= 26)


def zone(x, y, z, lat, lon):
    inx = (x >= -10) & (x <= 45) & (z >= 12) & (z <= 28)
    base = np.where(inx & (np.abs(y) <= 3), 'on', np.where(inx & (y >= -10) & (y < -3), 'south', ''))
    return np.where(in_patch(lat, lon, z) & (np.asarray(y) < -4), 'patch', base)     # patch = > 4 km south of the plane only


Ev = pd.read_csv(f'{R0}/data/sci/ferndale2022/fault_events.csv', parse_dates=['t'])
Ev0 = Ev[Ev.t.between(T0, T1)].copy()
Ev0['x'], Ev0['y'] = xy(Ev0.latitude, Ev0.longitude)                     # re-projected on the fitted trace
Ev0['zone'] = zone(Ev0.x, Ev0.y, Ev0.depth, Ev0.latitude, Ev0.longitude)
EvP = Ev0[in_patch(Ev0.latitude, Ev0.longitude, Ev0.depth) & (Ev0.y < -4)]   # swarm-patch earthquakes
Ev = Ev0[Ev0.zone == 'on']
E = pd.read_csv(f'{R0}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM'].copy()
E['t'] = pd.to_datetime(E.Time.str[:19]); E['x'], E['y'] = xy(E.Latitude, E.Longitude); E['zone'] = zone(E.x, E.y, E.depth, E.Latitude, E.Longitude)
FZ = {z_: E[E.zone == z_].fam.unique() for z_ in ('on', 'patch', 'south')}
RP = E[(E.rep == True) & (E.zone != '')].copy()  # noqa: E712
RP['burst'] = RP.dt < BURST
ffm = json.load(open(f'{R0}/data/faults/ffm/nc73821036_FFM.geojson'))['features']
fs = np.array([q['properties']['slip'] for q in ffm]); fc = np.array([np.mean(np.array(q['geometry']['coordinates'][0])[:, :2], axis=0) for q in ffm])
fx, fy = xy(fc[:, 1], fc[:, 0])
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
C14, C64, CBE, CPA = '#5e3c99', '#D55E00', '#8c8c8c', '#0072B2'
print('families on/beside:', len(FZ['on']), len(FZ['south']), '| repeats on (2014+):', int((RP[(RP.zone == 'on')].t >= T0).sum()))

fig = plt.figure(figsize=(23, 14.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.0], height_ratios=[1.2, 1.0], wspace=0.14, hspace=0.12,
                      left=0.045, right=0.985, top=0.885, bottom=0.06)
am = fig.add_subplot(gs[0, 0]); ast = fig.add_subplot(gs[0, 1])
acu = fig.add_subplot(gs[1, 1], sharex=ast); at = fig.add_subplot(gs[1, 0])

# (a) map
for _, g in coast.groupby('seg'):
    am.plot(g.lon, g.lat, '-', color=PF.COAST, lw=1.2, zorder=1)
big = fs >= 0.25 * fs.max()
am.scatter(fc[big, 0], fc[big, 1], s=240, marker='s', c='#fdd49e', lw=0, zorder=1, label='M6.4 slip ≥ 25 % of peak')
xe = np.array([-10, 45]); lo_ = EPI[1] + (O[0] + xe * U[0]) / KX; la_ = EPI[0] + (O[1] + xe * U[1]) / KY
am.plot(lo_, la_, '-', color='#E69F00', lw=4, solid_capstyle='round', zorder=2, alpha=0.8)
for sgn in (-1, 1):                                                        # +-3 km band
    am.plot(lo_ + sgn * 3 * V[0] / KX, la_ + sgn * 3 * V[1] / KY, ':', color='#E69F00', lw=1.5, zorder=2)
e_on = Ev
am.scatter(e_on.longitude, e_on.latitude, s=4, c='#bdbdbd', lw=0, zorder=2)
am.scatter(EvP.longitude, EvP.latitude, s=6, c=CPA, alpha=0.5, lw=0, zorder=2)
th = np.linspace(0, 2 * np.pi, 200)
am.plot(PATCH[1] + PATCH[2] * np.cos(th) / KXP, PATCH[0] + PATCH[2] * np.sin(th) / 111.195, '--', color=CPA, lw=2.0, zorder=3)
am.annotate('2015–16 swarm patch', (PATCH[1] - 0.04, PATCH[0] - 0.03), xytext=(-124.60, 40.385), textcoords='data',
            ha='left', va='center', fontsize=12, color=CPA, fontweight='bold', arrowprops=dict(arrowstyle='-', color=CPA, lw=1.2))
for z_, mk in (('on', 'o'), ('south', 's'), ('patch', 'D')):
    g = E[(E.zone == z_)].groupby('fam').agg(lat=('Latitude', 'median'), lon=('Longitude', 'median'), t0=('t', 'min'))
    col = CPA if z_ == 'patch' else np.where(g.t0 >= T64, C64, np.where(g.t0.dt.year == 2014, C14, CBE))
    am.scatter(g.lon, g.lat, s=110, marker=mk, c=col, edgecolor='white', lw=0.8, zorder=4)
am.plot(EPI[1], EPI[0], '*', ms=26, color=PF.STAR, mec=PF.INK, mew=1.0, zorder=6)
am.annotate('2022 M6.4', (EPI[1], EPI[0]), xytext=(-10, 14), textcoords='offset points', ha='right', fontsize=13, fontweight='bold')
am.annotate('Fortuna\n(2014 swarm)', (-124.086, 40.586), xytext=(5, 22), textcoords='offset points', fontsize=12, color=C14, fontweight='bold')
am.set_xlim(-124.62, -123.80); am.set_ylim(40.36, 40.74); am.set_aspect(1 / np.cos(np.radians(40.55)))
am.xaxis.set_major_formatter(lambda x, p: f'{-x:.1f}°W'); am.yaxis.set_major_formatter(lambda y, p: f'{y:.1f}°N')
am.set_xticks([-124.5, -124.2, -123.9]); am.set_yticks([40.4, 40.5, 40.6, 40.7]); am.tick_params(labelsize=12)
am.set_title('(a) The Ferndale fault (traced by the 2022 aftershocks)', loc='left', fontsize=17, fontweight='bold')
am.legend(handles=[Line2D([], [], color='#E69F00', lw=4, label='fault trace (±3 km dotted)'),
                   Line2D([], [], ls='', marker='s', ms=13, mfc='#fdd49e', mec='none', label='M6.4 slip ≥ 25 % of peak'),
                   Line2D([], [], ls='', marker='o', ms=11, mfc=C14, mec='white', label='repeater family, 2014'),
                   Line2D([], [], ls='', marker='o', ms=11, mfc=C64, mec='white', label='family born after the M6.4'),
                   Line2D([], [], ls='', marker='D', ms=10, mfc=CPA, mec='white', label='family in the 2015–16 swarm patch'),
                   Line2D([], [], ls='', marker='s', ms=10, mfc=CBE, mec='white', label='other family 3–10 km south\n(squares; colour = when born)')],
          loc='lower right', fontsize=11, frameon=True, framealpha=0.95)

# (b) distance from the fault line vs time (user 2026-12-01: 'it should be distance from the yellow line')
EvA = Ev0[Ev0.x.between(-10, 45) & Ev0.depth.between(12, 28) & (Ev0.y.abs() <= 10)]
sz = lambda m: 3 + 6 * (m - 1.4) ** 2.2
ast.axhspan(-3, 3, color='#fde9c9', alpha=0.6, lw=0, zorder=0)
ast.axhline(0, color='#E69F00', lw=3, alpha=0.8, zorder=1)
oth = EvA[(EvA.zone != 'on') & (EvA.zone != 'patch')]
ast.scatter(oth.t, oth.y, s=sz(oth.mag), c='#d9d9d9', lw=0, zorder=2)
ast.scatter(Ev.t, Ev.y, s=sz(Ev.mag), c='#9e9e9e', lw=0, zorder=2)
ast.scatter(EvP.t, EvP.y, s=sz(EvP.mag), c=CPA, alpha=0.45, lw=0, zorder=2)
for z_, mk, colf in (('south', 's', lambda g: np.full(len(g), CBE)), ('patch', 'D', lambda g: np.full(len(g), CPA)),
                     ('on', 'o', lambda g: np.where(g.t >= T64, C64, C14))):
    rr = RP[(RP.zone == z_) & (RP.t >= T0)]
    for b_ in (False, True):
        g = rr[rr.burst == b_]; col = colf(g)
        ast.scatter(g.t, g.y, s=110 if z_ != 'south' else 70, marker=mk, facecolors=col if not b_ else 'none', edgecolors=col, lw=2.0,
                    zorder=4)
ye = float(xy(EPI[0], EPI[1])[1])
ast.plot(T64, ye, '*', ms=28, color=PF.STAR, mec=PF.INK, mew=1.0, zorder=6)
ast.axvline(T64, color='#c0392b', ls=(0, (4, 2)), lw=1.3, zorder=1)
ast.text(pd.Timestamp('2018-06-01'), -2.85, 'on the fault (± 3 km of the yellow line)', ha='center', va='bottom', fontsize=12.5, color='#b35806',
         fontweight='bold', zorder=5)
ast.text(pd.Timestamp('2014-03-01'), 1.2, '2014 Fortuna swarm', color=C14, fontsize=13, fontweight='bold', va='bottom')
ast.text(T64 + pd.Timedelta(days=40), 9.5, 'M6.4 and afterslip', color=C64, fontsize=13, fontweight='bold', va='top')
ast.text(pd.Timestamp('2018-06-01'), 1.6, 'no repeats on the fault 2015 – Dec 2022', color=PF.MUTED, fontsize=13.5, ha='center',
         va='bottom', fontweight='bold')
ast.text(pd.Timestamp('2016-08-01'), -8.6, '2015–16 swarm patch', color=CPA, fontsize=13, fontweight='bold', va='top')
ast.text(pd.Timestamp('2021-06-01'), -8.6, '2021–22 families', color=CPA, fontsize=13, fontweight='bold', va='top', ha='center')
ast.set_ylabel('distance from the fault line (km)\n← SSE          NNW →', fontsize=14)
ast.set_ylim(-10, 10)
ast.set_title('(b) Earthquakes and repeats: distance from the fault line', loc='left', fontsize=17, fontweight='bold')
ast.legend(handles=[Line2D([], [], ls='', marker='o', ms=7, mfc='#9e9e9e', mec='none', label=f'earthquake on the fault, M ≥ 1.5 ({len(Ev)})'),
                    Line2D([], [], ls='', marker='o', ms=7, mfc=CPA, mec='none', alpha=0.6, label=f'earthquake in the swarm patch ({len(EvP)})'),
                    Line2D([], [], ls='', marker='o', ms=7, mfc='#d9d9d9', mec='none', label='other earthquake within 10 km'),
                    Line2D([], [], ls='', marker='o', ms=11, mfc=C64, mec=C64, label='repeat on the fault'),
                    Line2D([], [], ls='', marker='D', ms=10, mfc=CPA, mec=CPA, label='repeat in the swarm patch'),
                    Line2D([], [], ls='', marker='s', ms=9, mfc=CBE, mec=CBE, label='other repeat 3–10 km south'),
                    Line2D([], [], ls='', marker='o', ms=11, mfc='none', mec=C64, mew=2, label='open = burst repeat (< 30 d)')],
          loc='upper left', fontsize=11.5, frameon=True, framealpha=0.95, ncol=2)

# (c) cumulative repeater slip per family
for z_, col, lab in (('on', C64, 'on the fault'), ('patch', CPA, '2015–16 swarm patch'), ('south', CBE, 'other, 3–10 km south')):
    nf = len(FZ[z_])
    for excl, ls, sfx in ((False, '-', ''), (True, ':', ', bursts removed')):
        g = RP[(RP.zone == z_) & (RP.t >= T0) & ~(RP.burst & excl)].sort_values('t')
        cum = g.slip_nj_cm.cumsum() / nf * 10
        tt = pd.concat([pd.Series([T0]), g.t, pd.Series([T1])]); yy = np.r_[0, cum.values, cum.values[-1] if len(cum) else 0]
        acu.step(tt, yy, where='post', color=col, lw=3.2 if not excl else 2.0, ls=ls, label=f'{lab} ({nf} families){sfx}')
cos = (fs ** 2).sum() / fs.sum() * 1000
acu.axvline(T64, color='#c0392b', ls=(0, (4, 2)), lw=1.3)
acu.text(T64 - pd.Timedelta(days=30), 0.97, f'M6.4 coseismic slip: {cos:.0f} mm slip-weighted mean,\n{fs.max() * 1000:.0f} mm peak (USGS model)',
         transform=acu.get_xaxis_transform(), ha='right', va='top', fontsize=13, color='#c0392b', fontweight='bold')
acu.set_ylabel('cumulative repeater slip\nper family since 2014 (mm)', fontsize=14)
acu.set_title('(c) Creep from repeating earthquakes on and beside the fault', loc='left', fontsize=17, fontweight='bold')
acu.legend(loc='center left', fontsize=12.5, frameon=True, framealpha=0.95)
for a in (ast, acu):
    a.grid(axis='y', color='#ececec'); a.spines[['top', 'right']].set_visible(False)
    a.xaxis.set_major_locator(mdates.YearLocator(2)); a.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); a.tick_params(labelsize=13)
plt.setp(ast.get_xticklabels(), visible=False)
ast.set_xlim(T0, T1); acu.set_ylim(0, None)

# text
at.axis('off')
blocks = [('What the repeaters say', 'On the fault plane, repeating earthquakes appear only as short bursts in the 2014 Fortuna swarm '
           '(ENE end) and as new families after the 2022 M6.4 along the whole slipped section (afterslip); none from 2015 to the M6.4. '
           'The nearby swarm patch, 6–8 km south of the plane beside the main-slip section, repeated in the 2015–16 swarm and '
           'again, faster, in 2021–22, the year before the M6.4; after the M6.4 only one family there kept repeating (to Jan 2024). '
           'The repeater creep before the M6.4 is in that patch, not on the plane itself.'),
          ('Read with care', 'Repeater slip uses Nadeau & Johnson (1998); the absolute scale is uncertain by about ×10, so compare '
           'shapes, not the size against the M6.4 slip. No repeat does not prove no slip, and small events are better detected after '
           'the M6.4. Burst repeats (< 30 d apart) may be triggered by the swarm rather than by creep (dotted curves leave them out).')]
y = 0.98; rend = fig.canvas.get_renderer()
for head, body in blocks:
    t_ = at.text(0.0, y, head, transform=at.transAxes, fontsize=17, fontweight='bold', va='top')
    y = t_.get_window_extent(rend).transformed(at.transAxes.inverted()).y0 - 0.02
    t_ = at.text(0.0, y, textwrap.fill(body, 62), transform=at.transAxes, fontsize=13.5, va='top', linespacing=1.3)
    y = t_.get_window_extent(rend).transformed(at.transAxes.inverted()).y0 - 0.06
print(f'text ends at {y:.2f}')
fig.suptitle('Slip history of the Ferndale fault, 2014–2026', fontsize=28, fontweight='bold', y=0.975)
fig.text(0.5, 0.925, f'Fault trace = straight line through the 2022 M6.4 aftershocks (azimuth {AZF:.0f}°); "on the fault" = within 3 km of it, 12–28 km deep.',
         ha='center', fontsize=14.5, color=PF.MUTED)
PF.save(fig, 'ferndale_fault_slip_2014_2026')
