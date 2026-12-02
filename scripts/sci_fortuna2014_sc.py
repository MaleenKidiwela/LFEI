"""(2026-11-30, user: 'lets continue with it all') Single-station (SC) dv/v around the 2014 Fortuna swarm (40.586N 124.086W, 17-20 km,
2014-03-02..2014-08). Per station/band (combo SC, all prods except the 0.1-1 Hz artefact band, 10-day series data/sci/noise_dvv_sc_full/sc_10day.csv):
  step = median(t0..t0+POST) - median(t0-PRE..t0), t0 = 2014-03-02; POST 30 d (onset) and 150 d (whole swarm), PRE 60 d.
  random-date null: same statistic at every 10-day date 2009-2026 with no M>=5.5 regional quake inside [t-PRE-10, t+POST+10];
  pct = % of random dates with step <= observed (small = unusual drop). Also calendar-matched (+-45 d day-of-year)."""
import numpy as np, pandas as pd
ROOT = '/home/seismic/LFE'
FOR = (40.586, -124.086); T0 = pd.Timestamp('2014-03-02')
Q = pd.to_datetime(['2010-01-10', '2010-02-04', '2014-03-10', '2015-01-28', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20',
                    '2022-12-20', '2024-12-05'])
D = pd.read_csv(f'{ROOT}/data/sci/noise_dvv_sc_full/sc_10day.csv', parse_dates=['t'])
D = D[(D.combo == 'SC') & (D.band != '0.1-1Hz')]   # 0.1-1 Hz SC = microseism artefact (NOTES 2026-11-28)
S = pd.read_csv(f'{ROOT}/data/sci/noise_is/sites.csv').set_index('site')
S.loc['KCPC'] = S.loc['KCPB']
rows = []
for (sta, band), g in D.groupby(['sta', 'band']):
    s = g.set_index('t').dvv_pct.sort_index()
    code = sta.split('.')[1]
    if code not in S.index or s[:T0].index.min() > T0 - pd.Timedelta(days=365) or s.index.max() < T0 + pd.Timedelta(days=200):
        continue
    r = 111.19 * np.hypot(S.lat[code] - FOR[0], (S.lon[code] - FOR[1]) * np.cos(np.radians(40.6)))
    for PRE, POST in [(60, 30), (60, 150)]:
        def st(t):
            a = s[(s.index >= t - pd.Timedelta(days=PRE)) & (s.index < t)]; b = s[(s.index >= t) & (s.index < t + pd.Timedelta(days=POST))]
            return b.median() - a.median() if a.count() >= PRE / 20 and b.count() >= POST / 20 else np.nan
        x = st(T0)
        nl, sea = [], []
        for t in pd.date_range('2009-01-01', '2026-06-01', freq='10D'):
            if abs((t - T0).days) < PRE + POST + 20 or any(-(POST + 10) <= (q - t).days <= PRE + 10 for q in Q) or any(0 <= (t - q).days <= PRE + 10 for q in Q):
                continue
            if any(-PRE - 10 <= (q - t).days <= POST + 10 for q in Q):
                continue
            v = st(t)
            if np.isfinite(v):
                dd = abs(t.dayofyear - T0.dayofyear); nl.append(v); sea.append(min(dd, 365 - dd) <= 45)
        nl, sea = np.array(nl), np.array(sea)
        rows.append(dict(sta=code, band=band, r_km=round(r, 1), PRE=PRE, POST=POST, step=x, n_null=len(nl),
                         pct=100 * np.mean(nl <= x), pct_seas=100 * np.mean(nl[sea] <= x) if sea.any() else np.nan,
                         z=(x - np.median(nl)) / (1.4826 * np.median(np.abs(nl - np.median(nl))))))
T = pd.DataFrame(rows).dropna(subset=['step', 'z']).sort_values(['POST', 'band', 'r_km'])
T.to_csv(f'{ROOT}/data/sci/noise_spatial/check2014/fortuna_sc_steps.csv', index=False)
pd.set_option('display.width', 250)
for POST in [30, 150]:
    t = T[T.POST == POST]
    print(f'== POST {POST} d: z by station (rows, sorted by distance from swarm) x band')
    print(t.pivot_table(index=['r_km', 'sta'], columns='band', values='z').round(1).to_string())
    for band, g in t.groupby('band'):
        n = g[g.r_km <= 30]; f = g[g.r_km > 30]
        print(f'  {band}: <=30 km median z {n.z.median():+.2f} (n={len(n)}, z<-2: {(n.z < -2).sum()}) | >30 km {f.z.median():+.2f} (n={len(f)}, z<-2: {(f.z < -2).sum()}) | corr(r,z) {np.corrcoef(g.r_km, g.z)[0, 1]:+.2f}')
