#!/usr/bin/env python
"""(2026-12-01, user: 'I've seen some shallower repeaters along the same fault line') Quick look.
Repeating-earthquake families (data/sci/continuous_creep/creep_events_fixed_90_uniform.parquet, scripts/sci_creep.py)
within +-8 km of the 2022 M6.4 fault, in the fault frame of poster_ferndale_fault_slip.py (az 72.3), on the hypoDD-relocated
catalogue (data/sci/ferndale_hypodd/run_main/reloc.csv). Repeater depth = hypoDD depth where relocated, else NCSN catalogue.
Slab2 (data/slab/cas_slab2_dep_02.24.18.xyz) top-of-slab depth sampled along the fault line (y = 0).
Output figures/repeaters_alongfault.png."""
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
exec(src[:src.index('Ev = pd.read_csv')], globals())          # gives xy(lat, lon) -> fault frame (km)
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv')
R['x'], R['y'] = xy(R.lat, R.lon)
E = pd.read_parquet(f'{R0}/data/sci/continuous_creep/creep_events_fixed_90_uniform.parquet')
E = E.merge(R[['id', 'lat', 'lon', 'depth']], left_on='EventID', right_on='id', how='left')
E['la'] = E.lat.fillna(E.Latitude); E['lo'] = E.lon.fillna(E.Longitude); E['z'] = E.depth_y.fillna(E.depth_x)  # noqa: E702
E['reloc'] = E.lat.notna()
E['x'], E['y'] = xy(E.la, E.lo)
YM = 8
N = E[(E.y.abs() <= YM) & (E.x > -20) & (E.x < 45)].copy()
N['t'] = N.yr
# Slab2 along y=0: invert the frame numerically on a lat/lon grid
S = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'z']).dropna()
S['lon'] = S.lon - 360
S = S[(S.lat > 40.0) & (S.lat < 41.0) & (S.lon > -125) & (S.lon < -123.5)]
sx, sy = xy(S.lat.values, S.lon.values)
f = LinearNDInterpolator(np.c_[sx, sy], -S.z.values)
xs = np.linspace(-20, 45, 131)
zs = f(np.c_[xs, np.zeros_like(xs)])
print('Slab2 depth along the fault (x, km):', [(int(a), round(float(b), 1)) for a, b in zip(xs[::20], zs[::20])])
N['slab'] = f(np.c_[N.x, N.y])
N['dz'] = N.z - N.slab
fam = N.groupby('fam').agg(n=('EventID', 'size'), x=('x', 'median'), z=('z', 'median'), dz=('dz', 'median'), t0=('t', 'min'),
                           t1=('t', 'max'), reloc=('reloc', 'mean'))
print(f'{len(N)} repeater events, {len(fam)} families within +-{YM} km; relocated share {N.reloc.mean():.2f}')
print('family depth below Slab2 (km): median %.1f, shallowest %s' % (fam.dz.median(), fam.dz.nsmallest(6).round(1).to_dict()))

fig, ax = plt.subplots(figsize=(15, 6.5))
g = R[R.y.abs() <= YM]
ax.scatter(g.x, g.depth, s=3, color='0.75', lw=0, label=f'relocated earthquakes (±{YM} km of the fault)')
ax.plot(xs, zs, '-', color='#2c7fb8', lw=2.2, label='Slab2 top of slab (plate interface) along the fault')
per = [(0, 2014.0, '#1b9e77', 'before 2014'), (2014.0, 2021.9686, '#7570b3', '2014 – 2021 M6.2'),
       (2021.9686, 2022.9684, '#e7298a', '2021 M6.2 – 2022 M6.4'), (2022.9684, 2024.9284, '#d95f02', '2022 M6.4 – 2024 M7.0'),
       (2024.9284, 2100, '#a6761d', 'after 2024 M7.0')]
for a, b, c, lab in per:
    q = N[(N.t >= a) & (N.t < b)]
    ax.scatter(q.x, q.z, s=40, color=c, edgecolor='k', lw=0.5, zorder=4, marker='o', label=f'repeaters {lab} ({len(q)})')
for k, r in fam.iterrows():
    ax.plot([r.x] * 2, [r.z, r.z], alpha=0)
ax.invert_yaxis(); ax.set_ylim(32, 0); ax.set_xlim(-20, 45)  # noqa: E702
ax.axvspan(-2, 30, ymin=0, ymax=0.02, color='#d95f02')
ax.text(14, 31.3, '2022 M6.4 aftershock zone', ha='center', fontsize=9, color='#d95f02')
ax.annotate('Fortuna', (29, 14.5), fontsize=10, color='#5e3c99', fontweight='bold', ha='center')
ax.set_xlabel('distance along the 2022 fault (km, ENE →)'); ax.set_ylabel('depth (km)')  # noqa: E702
ax.set_title('Repeating earthquakes along the 2022 M6.4 fault vs the plate interface (quick look)', loc='left', fontsize=12, fontweight='bold')
ax.legend(loc='lower left', fontsize=8.5, ncol=2)
ax.grid(color='0.92')
fig.savefig(f'{R0}/figures/repeaters_alongfault.png', dpi=170, bbox_inches='tight')
