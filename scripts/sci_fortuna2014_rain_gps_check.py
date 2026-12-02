"""(2026-11-30, user: is the GPS too sudden for drought; is the 2014-03-09 rain record-breaking?)
(1) GPS: network-median east (near_resid, stations <= 45 km and > 45 km of Fortuna), 15-d smoothed; largest 45-d westward change
    ending in Dec 2013-Feb 2014 vs all 45-d changes 2009-2021 (same 2008-2021-11 span, M>=6 quake windows excluded).
(2) dv/v response to the other largest Eureka rain days: long-period 0.1-0.2 Hz pairs <= 30 km from the Fortuna swarm minus the
    other pairs (10-d bins), mean of the 2 bins starting at/after the rain day minus the mean of the 3 bins before; same for 2014-03-09."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_gnss as G
import sci_noise_lp_net as L
R = '/home/seismic/LFE'; FOR = (40.586, -124.086); kx = 111.195 * np.cos(np.radians(40.6))
km = lambda la, lo: np.hypot((np.asarray(lo) - FOR[1]) * kx, (np.asarray(la) - FOR[0]) * 111.195)
# (1) GPS
M = pd.read_csv(f'{G.OUT}/station_meta.csv'); M = M[M.set == 'near']
Rz = pd.read_csv(f'{G.OUT}/near_resid.csv.gz'); Rz = Rz[Rz.mjd <= G.dt2mjd('2021-11-30')]
Rz['near'] = Rz.sta.map(dict(zip(M.sta, km(M.lat, M.lon) <= 45)))
for nm, sel in (('<=45 km', True), ('>45 km', False)):
    e = Rz[Rz.near == sel].groupby('mjd').e.median()
    e = e.reindex(np.arange(e.index.min(), e.index.max() + 1)).rolling(15, center=True, min_periods=8).mean()
    ch = e - e.shift(45)
    Q = [G.dt2mjd(d) for d in ['2010-01-10', '2014-03-10', '2016-12-08']]
    ok = np.array([all(not (t - 60 <= q <= t + 8) for q in Q) for t in ch.index])
    tgt = ch[(ch.index >= G.dt2mjd('2013-12-01')) & (ch.index <= G.dt2mjd('2014-02-28'))]
    tmin = tgt.idxmin(); v = tgt.min()
    allc = ch[ok].dropna()
    print(f'GPS east {nm}: largest 45-d westward change ending Dec-Feb 2013/14 = {v:.2f} mm (ending {G.mjd2dt(tmin).date()}); '
          f'{(allc <= v).mean() * 100:.2f} % of all 45-d changes 2009-2021 are as westward (n={len(allc)}); '
          f'1st percentile {allc.quantile(0.01):.2f} mm')
    # yearly most-westward 45-d change, to see if 2013/14 is the record
    y = allc.groupby(G.mjd2dt(allc.index).year).min().round(2)
    print('   most westward 45-d change per year:', y.to_dict())
# (2) rain days and dv/v
g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE']); g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
top = g.set_index('DATE').P.sort_values(ascending=False)
E, data = L.load(); sel = L.select(E, '0.1-0.2', 'all', L.COMPS)
nb = len(next(iter(data.values()))['bin10_full_both_dvv']); bt = L.DAY0 + pd.to_timedelta(np.arange(nb) * 10, 'D')   # bin starts
CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
rows = {}
for e in sel.itertuples():
    v = data[(e.pair, e.comp, '0.1-0.2')]['bin10_full_both_dvv'].astype(float)
    rows.setdefault(e.pair, []).append(v)
P = list(rows); S = np.array([np.nanmean(np.array(rows[p]), axis=0) for p in P]) * 100
a = [p.split('_')[0] for p in P]; b = [p.split('_')[1] for p in P]
near = km((CL.lat[a].values + CL.lat[b].values) / 2, (CL.lon[a].values + CL.lon[b].values) / 2) <= 30
def resp(day):
    k = int((pd.Timestamp(day) - L.DAY0).days // 10)            # bin containing the rain day
    if k < 3 or k + 2 > nb: return np.nan, 0, 0
    nn = np.isfinite(S[near][:, k - 3:k + 2]).all(1); ff = np.isfinite(S[~near][:, k - 3:k + 2]).all(1)
    if nn.sum() < 5 or ff.sum() < 5: return np.nan, nn.sum(), ff.sum()
    dn = S[near][nn][:, k:k + 2].mean(1) - S[near][nn][:, k - 3:k].mean(1)
    df = S[~near][ff][:, k:k + 2].mean(1) - S[~near][ff][:, k - 3:k].mean(1)
    return float(np.median(dn) - np.median(df)), int(nn.sum()), int(ff.sum())
print('dv/v near-swarm minus other pairs (0.1-0.2 Hz), after minus before, for the largest rain days:')
out = []
for day, mm in top.head(15).items():
    r, n1, n2 = resp(day); out.append((day.date(), mm, r, n1, n2))
    print(f'  {day.date()} {mm:5.1f} mm -> near-minus-far change {r:+.3f} % (pairs {n1}/{n2})')
# null: same statistic at every bin date 2009-2026 (excluding +-40 d of M>=6 quakes)
Q = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'])
nl = [resp(t)[0] for t in bt[30:-3] if min(abs((t - Q).days)) > 40]
nl = np.array([x for x in nl if np.isfinite(x)])
print(f'null over all dates: median {np.median(nl):+.3f}, 5th pct {np.percentile(nl, 5):+.3f}, 1st pct {np.percentile(nl, 1):+.3f} (n={len(nl)})')
pd.DataFrame(out, columns=['day', 'rain_mm', 'near_minus_far_pct', 'n_near', 'n_far']).to_csv(f'{R}/data/sci/fortuna2014/rain_days_dvv.csv', index=False)
