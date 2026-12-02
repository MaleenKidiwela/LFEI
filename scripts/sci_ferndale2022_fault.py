#!/usr/bin/env python
"""(2026-11-30) Part A of plans/ferndale2022_episode_plan.md (+ review plans/ferndale2022_episode_review.md, changes 6-7): earthquakes on
the 2022 Ferndale M6.4 fault 2008-2026, made visible as they move along it (user: 'with visible earthquakes moving through that fault').

Fault (fixed before plotting): vertical-ish plane along the USGS FFM strike (az 74 / 254, dip 84) through the M6.4 epicentre
(40.525 N 124.423 W). Along-strike x (km, + = ENE, 0 = epicentre), across-strike y (+ = NNW). 'On the fault': |y| <= 3 km,
-10 <= x <= 45 km, depth 12-28 km. Side strips: 'north' 3 < y <= 10 km, 'south' -10 <= y < -3 km (south strip is contaminated by
the 2021 doublet sequence -> controls use the north strip and the line's own 2008-2021 history excluding 2014).
Catalogue: ComCat extended (data/faults/cat_ext), M >= 1.5 (M >= 2.0 repeated). Repeats: data/sci/repeaters_2008_2026/clusters.csv
(fixed_95 >= 0). Families near the hypocentre (slip_history families.csv) positioned on the same axes.
Outputs: data/sci/ferndale2022/{fault_events.csv, fault_counts.csv, aftershock_front.csv}; figures/ferndale2022_fault_spacetime.png,
figures/ferndale2022_fault_windows.png."""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = '/home/seismic/LFE'
OUT = f'{R}/data/sci/ferndale2022'
os.makedirs(OUT, exist_ok=True)
EPI = (40.525, -124.423); AZ = 74.0
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195
U = np.array([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))])          # along strike (E, N)
V = np.array([-U[1], U[0]])                                               # across strike, + = NNW
T64 = pd.Timestamp('2022-12-20 10:34:24'); TD = pd.Timestamp('2021-12-20 20:10:20')
QUAKES = {'2014 M6.8': pd.Timestamp('2014-03-10 05:18'), '2021 doublet': TD, '2022 M6.4': T64, '2024 M7.0': pd.Timestamp('2024-12-05 18:44')}
FORT = (40.586, -124.086)


def xy(lat, lon):
    e = (np.asarray(lon) - EPI[1]) * KX; n = (np.asarray(lat) - EPI[0]) * KY
    return e * U[0] + n * U[1], e * V[0] + n * V[1]


def main():
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id', 'type']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time.str[:19]); C = C[(C.type == 'earthquake') & (C.t >= '2008-01-01') & (C.mag >= 1.5)].copy()
    C['x'], C['y'] = xy(C.latitude.values, C.longitude.values)
    C = C[C.x.between(-10, 45) & C.y.between(-10, 10) & C.depth.between(12, 28)].copy()
    C['zone'] = np.select([C.y.abs() <= 3, C.y > 3], ['on', 'north'], 'south')
    Rp = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv', parse_dates=['Time'])
    rep = Rp[Rp.fixed_95 >= 0]
    # match repeats to ComCat by time (<= 3 s) and position (<= 3 km)
    rt = rep.Time.values.astype('datetime64[s]').astype(np.int64)
    ct = C.t.values.astype('datetime64[s]').astype(np.int64)
    C['rep'] = False
    for i, (t, la, lo) in enumerate(zip(ct, C.latitude.values, C.longitude.values)):
        j = np.where(np.abs(rt - t) <= 3)[0]
        if len(j) and np.any(np.hypot((rep.Longitude.values[j] - lo) * KX, (rep.Latitude.values[j] - la) * KY) <= 3):
            C.iloc[i, C.columns.get_loc('rep')] = True
    C.to_csv(f'{OUT}/fault_events.csv', index=False)
    xF, yF = xy(*FORT)
    F = pd.read_csv(f'{R}/data/sci/slip_history/families.csv')
    fam = F[F.fam.isin([4725, 4815, 4749, 4878, 2702, 2716, 2551])].copy()
    fam['x'], fam['y'] = xy(fam.Latitude.values, fam.Longitude.values)
    FF = json.load(open(f'{R}/data/faults/ffm/nc73821036_FFM.geojson'))['features']
    fsl = np.array([q['properties']['slip'] for q in FF]); fxy = np.array([np.mean(np.array(q['geometry']['coordinates'][0]), axis=0) for q in FF])
    fx, fy = xy(fxy[:, 1], fxy[:, 0]); big = fsl >= 0.25 * fsl.max()
    print(f'fault axes: Fortuna swarm x {xF:.1f} km, y {yF:+.1f} km; FFM slip >= 25 %: x {fx[big].min():.1f}..{fx[big].max():.1f} km, '
          f'y {fy[big].min():+.1f}..{fy[big].max():+.1f}')
    print('families near the hypocentre (x, y km):', {int(r.fam): (round(r.x, 1), round(r.y, 1)) for r in fam.itertuples()})

    # ---- counts per window, zone, magnitude
    W = [('2008-2013', '2008-01-01', '2014-03-01'), ('2014 Fortuna swarm', '2014-03-01', '2014-09-01'),
         ('2014-09..2015-11', '2014-09-01', '2015-12-01'), ('2015-16 swarm', '2015-12-01', '2016-04-01'),
         ('2016-04..doublet', '2016-04-01', TD), ('doublet..M6.4-60 d', TD, T64 - pd.Timedelta(days=60)),
         ('60 d before M6.4', T64 - pd.Timedelta(days=60), T64), ('M6.4 0-1 d', T64, T64 + pd.Timedelta(days=1)),
         ('M6.4 1-30 d', T64 + pd.Timedelta(days=1), T64 + pd.Timedelta(days=30)), ('M6.4 30 d-1 yr', T64 + pd.Timedelta(days=30), T64 + pd.Timedelta(days=365)),
         ('after 1 yr', T64 + pd.Timedelta(days=365), pd.Timestamp('2026-11-23'))]
    rows = []
    for nm, a, b in W:
        a, b = pd.Timestamp(a), pd.Timestamp(b); yr = (b - a).days / 365.25
        for mmin in (1.5, 2.0):
            q = C[(C.t >= a) & (C.t < b) & (C.mag >= mmin)]
            rows.append(dict(window=nm, start=a.date(), end=b.date(), Mmin=mmin, on=int((q.zone == 'on').sum()), north=int((q.zone == 'north').sum()),
                             south=int((q.zone == 'south').sum()), on_per_yr=(q.zone == 'on').sum() / yr, rep_on=int(((q.zone == 'on') & q.rep).sum())))
    Ct = pd.DataFrame(rows); Ct.to_csv(f'{OUT}/fault_counts.csv', index=False)
    pd.set_option('display.width', 220)
    print(Ct[Ct.Mmin == 1.5].round(1).to_string(index=False))
    # line's own background 2008-2021 (excluding 2014 swarm window): 60-d counts on the fault
    bg = C[(C.zone == 'on') & (C.t < TD) & ~C.t.between('2014-03-01', '2014-09-01')]
    starts = pd.date_range('2008-03-01', '2021-10-01', freq='7D')
    c60 = np.array([((bg.t >= s) & (bg.t < s + pd.Timedelta(days=60))).sum() for s in starts if not (pd.Timestamp('2014-01-01') <= s <= pd.Timestamp('2014-09-01'))])
    for nm, a in (('60 d after doublet', TD), ('60 d before M6.4', T64 - pd.Timedelta(days=60))):
        n = int(((C.zone == 'on') & (C.t >= a) & (C.t < a + pd.Timedelta(days=60))).sum())
        print(f'{nm}: {n} on-fault events; background 60-d counts 2008-2021 (excl. 2014): median {np.median(c60):.0f}, 95th pct {np.percentile(c60, 95):.0f}, '
              f'{100 * np.mean(c60 >= n):.0f} % of windows >= {n}')

    # ---- aftershock front: eastward extent vs log time
    A = C[(C.zone == 'on') & (C.t > T64) & (C.t < T64 + pd.Timedelta(days=365))].copy()
    A['dt'] = (A.t - T64).dt.total_seconds() / 86400
    bins = [0.003, 0.03, 0.3, 3, 30, 365]
    def front(x, dt):
        out = []
        for a, b in zip(bins[:-1], bins[1:]):
            s = x[(dt >= a) & (dt < b)]
            out.append((np.percentile(s, 90) if len(s) >= 5 else np.nan, np.percentile(s, 10) if len(s) >= 5 else np.nan, len(s)))
        return np.array(out)
    fr = front(A.x.values, A.dt.values)
    rng = np.random.default_rng(0)
    sh = np.array([front(A.x.values, rng.permutation(A.dt.values))[:, 0] for _ in range(1000)])
    Fr = pd.DataFrame({'dt_from_d': bins[:-1], 'dt_to_d': bins[1:], 'x90_km': fr[:, 0], 'x10_km': fr[:, 1], 'n': fr[:, 2],
                       'x90_shuffled_p2.5': np.nanpercentile(sh, 2.5, axis=0), 'x90_shuffled_p97.5': np.nanpercentile(sh, 97.5, axis=0)})
    Fr.to_csv(f'{OUT}/aftershock_front.csv', index=False)
    print('M6.4 on-fault aftershocks: eastward extent (90th pct of x) by time since mainshock, vs shuffled times:')
    print(Fr.round(2).to_string(index=False))
    figures(C, fam, fx, fy, big, xF, A, Fr, fxy)


def figures(C, fam, fx, fy, big, xF, A, Fr, fxy):
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.9, 1.0], hspace=0.32, wspace=0.18)
    a1 = fig.add_subplot(gs[0, :]); a2 = fig.add_subplot(gs[1, :], sharex=a1); a3 = fig.add_subplot(gs[2, 0]); a4 = fig.add_subplot(gs[2, 1])
    for ax, zone, ttl in ((a1, 'on', 'ON the fault (within 3 km of the M6.4 plane), 12-28 km depth'),
                          (a2, 'south', 'BESIDE the fault: 3-10 km south (2015-16 swarm, 2021-22 families, doublet aftershocks)')):
        q = C[C.zone == zone].sort_values('depth')
        sc = ax.scatter(q.t, q.x, s=4 + 6 * (q.mag - 1.5) ** 2, c=q.depth, cmap='viridis_r', vmin=12, vmax=28, lw=0, alpha=0.85, zorder=3)
        r = q[q.rep]; ax.scatter(r.t, r.x, s=28, facecolor='none', edgecolor='k', lw=0.6, zorder=4)
        ax.axhspan(fx[big].min(), fx[big].max(), color='#fdd49e', alpha=0.35, lw=0, zorder=0)
        ax.axhline(xF, color='#6a3d9a', lw=0.8, ls=':', zorder=1)
        for nm, t in {'2014 M6.8': pd.Timestamp('2014-03-10'), '2021 doublet': pd.Timestamp('2021-12-20'), '2022 M6.4': pd.Timestamp('2022-12-20'), '2024 M7.0': pd.Timestamp('2024-12-05')}.items():
            ax.axvline(t, color='r', lw=0.8, ls='--', zorder=1)
            if ax is a1:
                ax.text(t, 46, nm, color='r', fontsize=8, ha='right' if nm == '2021 doublet' else 'left', va='bottom')
        ax.set_ylim(-10, 45); ax.set_ylabel('along the fault (km)\n0 = M6.4 epicentre, + = ENE'); ax.grid(alpha=0.25)
        ax.set_title(ttl, loc='left', fontsize=10, pad=14 if ax is a1 else 4)
    a1.text(pd.Timestamp('2008-03-01'), xF + 0.8, 'Fortuna swarm position', color='#6a3d9a', fontsize=8)
    a1.text(pd.Timestamp('2008-03-01'), fx[big].min() + 0.5, 'M6.4 main slip', color='#b35806', fontsize=8)
    for r in fam.itertuples():
        a2.plot(pd.Timestamp(f'{int(r.t_first_allM)}-01-01') + pd.Timedelta(days=(r.t_first_allM % 1) * 365.25), r.x, 'D', ms=5, mfc='none', mec='#d6604d', zorder=5)
    a2.plot([], [], 'D', ms=5, mfc='none', mec='#d6604d', label='first event of the 2015-22 families near the hypocentre')
    a2.scatter([], [], s=28, facecolor='none', edgecolor='k', lw=0.6, label='repeating event'); a2.legend(fontsize=8, loc='upper left')
    cb = fig.colorbar(sc, ax=[a1, a2], shrink=0.6, pad=0.01); cb.set_label('depth (km)')
    # M6.4 aftershocks vs log time
    a3.scatter(A.dt, A.x, s=6 + 6 * (A.mag - 1.5) ** 2, c=A.depth, cmap='viridis_r', vmin=12, vmax=28, lw=0)
    mid = np.sqrt(Fr.dt_from_d * Fr.dt_to_d)
    a3.plot(mid, Fr.x90_km, 'k-o', ms=4, lw=1.2, label='eastward extent (90th pct)')
    a3.fill_between(mid, Fr['x90_shuffled_p2.5'], Fr['x90_shuffled_p97.5'], color='0.6', alpha=0.3, label='same with shuffled times (95 %)')
    a3.axhline(xF, color='#6a3d9a', lw=0.8, ls=':'); a3.axhspan(fx[big].min(), fx[big].max(), color='#fdd49e', alpha=0.35, lw=0)
    a3.set_xscale('log'); a3.set_xlim(0.003, 365); a3.set_ylim(-10, 45); a3.grid(alpha=0.25)
    a3.set_xlabel('days after the M6.4'); a3.set_ylabel('along the fault (km)'); a3.legend(fontsize=8, loc='lower right')
    a3.set_title('M6.4 aftershocks on the fault: the Fortuna end (~29 km) is active from the first hour', loc='left', fontsize=10)
    # 2014 swarm zoom: along-strike vs time
    q = C[(C.zone == 'on') & C.t.between('2014-02-15', '2014-10-01')]
    a4.scatter(q.t, q.x, s=10 + 8 * (q.mag - 1.5) ** 2, c=q.depth, cmap='viridis_r', vmin=12, vmax=28, lw=0)
    a4.scatter(q[q.rep].t, q[q.rep].x, s=40, facecolor='none', edgecolor='k', lw=0.6)
    a4.axvline(pd.Timestamp('2014-03-10'), color='r', ls='--', lw=0.8); a4.text(pd.Timestamp('2014-03-12'), q.x.max() + 0.2, '2014 M6.8 (90 km W)', color='r', fontsize=8)
    a4.set_ylabel('along the fault (km)'); a4.grid(alpha=0.25)
    a4.set_title(f'2014 Fortuna swarm on the fault ({len(q)} events): position along it with time', loc='left', fontsize=10)
    fig.savefig(f'{R}/figures/ferndale2022_fault_spacetime.png', dpi=130, bbox_inches='tight')

    # ---- small-multiple maps
    W = [('before 2014', '2008-01-01', '2014-03-01'), ('2014 Fortuna swarm', '2014-03-01', '2014-09-01'), ('2015-16 swarm', '2015-12-01', '2016-04-01'),
         ('2016-04 to 2021 doublet', '2016-04-01', '2021-12-20'), ('doublet to M6.4', '2021-12-20 20:10', '2022-12-20 10:34'),
         ('M6.4, first day', '2022-12-20 10:34', '2022-12-21 10:34'), ('M6.4, 1-30 days', '2022-12-21 10:34', '2023-01-19 10:34'),
         ('M6.4, 30 days-1 year', '2023-01-19 10:34', '2023-12-20 10:34')]
    D = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id', 'type']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
    D['t'] = pd.to_datetime(D.time.str[:19]); D = D[(D.type == 'earthquake') & (D.mag >= 1.5) & D.depth.between(12, 28)]
    X0, X1, Y0, Y1 = -124.70, -123.80, 40.38, 40.72
    fig, axs = plt.subplots(2, 4, figsize=(17, 4.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.06, hspace=0.22))
    for ax, (nm, a, b) in zip(axs.ravel(), W):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        q = D[(D.t >= a) & (D.t < b) & D.longitude.between(X0, X1) & D.latitude.between(Y0, Y1)].sort_values('t')
        ax.plot(co.lon, co.lat, 'k-', lw=0.6)
        ax.scatter(fxy[big, 0], fxy[big, 1], s=30, marker='s', c='#fdd49e', lw=0, zorder=1)
        lo1 = EPI[1] + 45 * U[0] / KX; la1 = EPI[0] + 45 * U[1] / KY; lo0 = EPI[1] - 10 * U[0] / KX; la0 = EPI[0] - 10 * U[1] / KY
        ax.plot([lo0, lo1], [la0, la1], '-', color='#7570b3', lw=1, alpha=0.6, zorder=1)
        f = (q.t - a).dt.total_seconds() / max((b - a).total_seconds(), 1)
        ax.scatter(q.longitude, q.latitude, s=6 + 8 * (q.mag - 1.5) ** 2, c=f, cmap='plasma', vmin=0, vmax=1, lw=0.2, edgecolor='k', zorder=3)
        ax.plot(EPI[1], EPI[0], '*', ms=11, color='r', mec='k', mew=0.5, zorder=4)
        ax.set_title(f'{nm} ({len(q)})', fontsize=9, loc='left'); ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
        ax.set_aspect(1 / np.cos(np.radians(40.55))); ax.grid(alpha=0.25)
    sm = plt.cm.ScalarMappable(cmap='plasma'); sm.set_array([0, 1])
    cb = fig.colorbar(sm, ax=axs, shrink=0.6, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(['window start', 'window end'])
    fig.suptitle('Earthquakes (M >= 1.5, 12-28 km) on and beside the Ferndale M6.4 fault by time window; line = fault (FFM strike through the '
                 'epicentre), squares = M6.4 slip >= 25 %', fontsize=10, x=0.12, y=0.99, ha='left')
    fig.savefig(f'{R}/figures/ferndale2022_fault_windows.png', dpi=130, bbox_inches='tight')
    print('figures written')


if __name__ == '__main__':
    main()
