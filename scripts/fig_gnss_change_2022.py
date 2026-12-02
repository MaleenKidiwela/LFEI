#!/usr/bin/env python
"""(2026-12-01, user: 'just give me the figure showing the change at 2022') One figure for the 2022 change.
(a) East position of GNSS stations, 2009-2021 trend (+ annual/semiannual) removed, 60-day median, ordered by distance
    from the 2022 M6.4 epicentre (data/sci/gnss/near_clean.csv.gz, CME removed by scripts/sci_gnss.py).
(b) Change of east velocity, Jan 2023 - Nov 2024 vs 2009-2021, against distance from the M6.4 (all near stations).
Output figures/gnss_change_2022.png."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
G['t'] = pd.to_datetime(G.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
F = (40.525, -124.423)
kx = 111.195 * np.cos(np.radians(40.5))
S['d'] = np.hypot((S.lon - F[1]) * kx, (S.lat - F[0]) * 111.195)
B0, B1 = pd.Timestamp('2009-01-01'), pd.Timestamp('2021-11-30')


def design(t):
    tt = (t - B0).days.values / 365.25
    w = 2 * np.pi * tt
    return np.c_[np.ones_like(tt), tt, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)]


def resid_and_dv(g):
    x = g.dropna()
    m = (x.index >= B0) & (x.index <= B1)
    if m.sum() < 1500:
        return None, np.nan
    c, *_ = np.linalg.lstsq(design(x.index[m]), x.values[m], rcond=None)
    r = x - design(x.index) @ c
    p = r['2023-01-19':'2024-12-04']
    if len(p) < 300:
        return r, np.nan
    tt = (p.index - p.index[0]).days.values / 365.25
    return r, np.polyfit(tt, p.values, 1)[0]


rows, ser = [], {}
for s, g in G.groupby('sta'):
    r, dv = resid_and_dv(g.set_index('t').sort_index()['e'])
    if r is None:
        continue
    ser[s] = r
    rows.append((s, S.d[s], dv))
D = pd.DataFrame(rows, columns=['sta', 'd', 'dv']).sort_values('d')

SHOW = ['P159', 'P161', 'P160', 'P158', 'P157', 'P167', 'P168', 'P166', 'P169', 'P165', 'P326', 'P327', 'P164', 'P331', 'P330']
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.3)
a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
cmap = plt.get_cmap('viridis')
OFF = 7
for k, s in enumerate(SHOW):
    r = ser[s].rolling('60D', min_periods=30).median()
    c = cmap(min(S.d[s], 110) / 120)
    a1.plot(r.index, r.values - OFF * k, color=c, lw=1.2)
    a1.text(pd.Timestamp('2016-02-01'), np.nanmedian(r['2016-01-01':'2016-12-31'].values) - OFF * k + 1.2,
            f'{s}, {S.d[s]:.0f} km', fontsize=8.5, va='bottom', color=c, fontweight='bold')
for d_, l_ in [('2021-12-20', 'M6.2'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]:
    a1.axvline(pd.Timestamp(d_), color='#c0392b', ls='--', lw=0.9)
    a1.text(pd.Timestamp(d_), 1.005, l_, transform=a1.get_xaxis_transform(), color='#c0392b', fontsize=10, ha='center', va='bottom')
a1.axvspan(pd.Timestamp('2023-01-19'), pd.Timestamp('2024-12-04'), color='#fde0c5', alpha=0.5, zorder=0)
a1.set_xlim(pd.Timestamp('2016-01-01'), pd.Timestamp('2026-11-15'))
a1.set_ylim(-OFF * len(SHOW) - 2, 12)
a1.set_yticks([])
a1.plot([pd.Timestamp('2016-06-01')] * 2, [-OFF * len(SHOW) + 2, -OFF * len(SHOW) + 7], color='k', lw=2)
a1.text(pd.Timestamp('2016-08-01'), -OFF * len(SHOW) + 4.5, '5 mm', va='center', fontsize=9)
a1.set_ylabel('east position, 2009–2021 trend removed (offset per station)')
a1.set_title('(a) Stations near Ferndale start moving west after the 2021–2022 quakes\n(nearest first; flat = same speed as 2009–2021)',
             loc='left', fontsize=11)
a1.grid(axis='x', color='0.92')
ok = D.dv.notna()
a2.scatter(D.d[ok], D.dv[ok], s=28, c=[cmap(min(d, 110) / 120) for d in D.d[ok]], edgecolor='k', lw=0.4, zorder=3)
for _, r in D[ok & (D.d < 60)].iterrows():
    a2.annotate(r.sta, (r.d, r.dv), xytext=(4, 2), textcoords='offset points', fontsize=7.5)
a2.axhline(0, color='k', lw=0.7)
a2.set_xlabel('distance from the 2022 M6.4 epicentre (km)')
a2.set_ylabel('change in east velocity, 2023–24 vs 2009–21 (mm/yr)\nnegative = faster west')
a2.set_title('(b) The change fades away from the M6.4\n(shaded window in a)', loc='left', fontsize=11)
a2.set_xlim(0, 190); a2.grid(color='0.92')  # noqa: E702
fig.suptitle('GNSS: a change in motion near Ferndale from 2022', fontsize=14, fontweight='bold', y=0.99)
fig.savefig(f'{R0}/figures/gnss_change_2022.png', dpi=170, bbox_inches='tight')
print(D[ok].head(20).round(1).to_string(index=False))
