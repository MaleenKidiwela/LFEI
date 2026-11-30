#!/usr/bin/env python
"""Leave-one-station-out test of the 2016 swing (user, 2026-11-27).
Same data and steps as scripts/sci_Stiming_shortperiod.py (all-channel direct-S lags, station value per family-bin = median over channels,
drift slope removed about each station's mid-record). Swing = (wet 2015-12..2016-05) - (drought 2013-07..2015-09) of the group difference,
per family then mean over families. Each station of the two groups in a difference is dropped in turn (drift re-fitted without it is NOT
needed: drift comes from each station's own residual vs all others; kept fixed). Station-jackknife SE = sqrt((n-1)/n * sum (x_i - mean)^2)
over the leave-outs -> an error that accounts for families sharing stations.
Outputs data/sci/ducellier/timelapse_Sall/loo_2016.csv; figures/Stiming_shortperiod_loo.png"""
import glob, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D_ = 'data/sci/ducellier/timelapse_Sall'
SP = {'KBN', 'KBS', 'KCR', 'KCS', 'KFP', 'KIP', 'KJJ', 'KKP', 'KLR', 'KPR', 'KSM'}
Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
DRY, WET = ('2013-07-01', '2015-09-30'), ('2015-12-01', '2016-05-31')
rows = []
for f in glob.glob(f'{D_}/swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv'):
    m = re.search(r'shelly(\d+)_.*tau3-7_([A-Z0-9]+)\.csv$', f)
    if not m: continue
    F, key = int(m.group(1)), m.group(2); D = pd.read_csv(f, parse_dates=['date']); D['date'] = D.date.dt.normalize(); D = D.set_index('date')
    cs = [c for c in D.columns if c.endswith('_Sshift_ms')]
    if not cs: continue
    L = D[cs].where(D[cs].abs() < 190); L = L - L.median(); v = L.median(axis=1).dropna()
    for d, x in v.items(): rows.append((F, key, d, x))
A = pd.DataFrame(rows, columns=['fam', 'key', 'date', 'lag'])
A['sta'] = np.where(A.key.str.match(r'^K[A-Z]{2}\d*[ES]$') & A.key.str[:3].isin(SP), A.key.str[:3], A.key)
A['grp'] = np.select([A.sta.str.match(r'^B\d{3}$'), A.sta.isin(['KMR', 'KMPB']), A.sta.isin(SP)], ['BORE', 'FIX', 'SP'], 'OTHER')
A = A.groupby(['fam', 'sta', 'grp', 'date'], as_index=False).lag.median()
DR = pd.read_csv(f'{D_}/drift.csv').set_index('sta')       # from sci_Stiming_shortperiod.py
yr = lambda d: (d - pd.Timestamp('2008-01-01')).dt.days / 365.25
slope = DR.drift_ms_per_yr.where(DR.nbins >= 20).fillna(0); ymid = A.assign(y=yr(A.date)).groupby('sta').y.median()
A['lag_dc'] = A.lag - A.sta.map(slope).fillna(0) * (yr(A.date) - A.sta.map(ymid))
# only stations that have data in both windows matter for the swing
inwin = lambda d, w: (d >= w[0]) & (d <= w[1])


def swing(B, g1, g2, col):
    a = B[B.grp == g1].groupby(['fam', 'date'])[col].median(); b = B[B.grp == g2].groupby(['fam', 'date'])[col].median()
    j = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna().reset_index(); j['d'] = j.a - j.b
    dry = j[inwin(j.date, DRY)].groupby('fam').d.mean(); wet = j[inwin(j.date, WET)].groupby('fam').d.mean()
    s = (wet - dry).dropna(); return s.mean(), s.std() / np.sqrt(len(s)), len(s)


OUT = []
for g1, g2 in (('BORE', 'FIX'), ('BORE', 'SP'), ('SP', 'FIX')):
    for col in ('lag', 'lag_dc'):
        full, se_f, nf = swing(A, g1, g2, col)
        act = sorted(A[A.grp.isin([g1, g2]) & (inwin(A.date, DRY) | inwin(A.date, WET))].sta.unique())
        loo = {s: swing(A[A.sta != s], g1, g2, col)[0] for s in act}
        x = np.array([v for v in loo.values() if np.isfinite(v)]); n = len(x); jk = np.sqrt((n - 1) / n * np.sum((x - x.mean()) ** 2))
        OUT.append(dict(pair=f'{g1}-{g2}', kind=col, swing=full, se_families=se_f, se_station_jackknife=jk, z_jk=full / jk, nfam=nf, nsta=n,
                        loo_min=x.min(), loo_max=x.max(), most_influential=max(loo, key=lambda s: abs(loo[s] - full)),
                        **{f'drop_{s}': v for s, v in loo.items()}))
T = pd.DataFrame(OUT); T.to_csv(f'{D_}/loo_2016.csv', index=False)
print(T[['pair', 'kind', 'swing', 'se_families', 'se_station_jackknife', 'z_jk', 'nsta', 'loo_min', 'loo_max', 'most_influential']].round(2).to_string(index=False))
for r in T.itertuples():
    d = {c[5:]: getattr(r, c) for c in T.columns if c.startswith('drop_') and np.isfinite(getattr(r, c))}
    print(f'{r.pair} {r.kind}: ' + ', '.join(f'-{k} {v:+.2f}' for k, v in sorted(d.items(), key=lambda kv: kv[1])))
fig, ax = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
for a, pr in zip(ax, ('BORE-FIX', 'BORE-SP', 'SP-FIX')):
    r = T[(T.pair == pr) & (T.kind == 'lag_dc')].iloc[0]; d = {c[5:]: r[c] for c in T.columns if c.startswith('drop_') and np.isfinite(r[c])}
    ks = sorted(d, key=d.get); a.barh(range(len(ks)), [d[k] for k in ks], color=['tab:blue' if k.startswith('B') else 'tab:orange' if k in ('KMR', 'KMPB') else 'tab:green' for k in ks])
    a.set_yticks(range(len(ks))); a.set_yticklabels([f'without {k}' for k in ks], fontsize=8); a.axvline(r.swing, color='k', lw=1.2, label=f'all stations {r.swing:+.2f}')
    a.axvspan(r.swing - 2 * r.se_station_jackknife, r.swing + 2 * r.se_station_jackknife, color='0.85', zorder=0, label=f'±2 station-jackknife SE ({r.se_station_jackknife:.2f})')
    a.axvline(0, color='tab:red', lw=0.8); a.legend(fontsize=8, loc='lower right'); a.set_xlabel('wet 2016 minus drought (ms), drift-corrected')
    a.set_title({'BORE-FIX': 'boreholes − KMR/KMPB', 'BORE-SP': 'boreholes − short-period NC', 'SP-FIX': 'short-period − KMR/KMPB'}[pr], fontsize=10)
fig.suptitle('Leave-one-station-out: the 2016 swing with each station removed (blue = borehole, orange = KMR/KMPB, green = short-period)', fontsize=11)
fig.tight_layout(); fig.savefig('figures/Stiming_shortperiod_loo.png', dpi=100); print('figures/Stiming_shortperiod_loo.png')

# ---------------- per surface station: boreholes minus THAT station alone (each surface station = one independent test)
PS = []
for s in sorted(A[A.grp.isin(['FIX', 'SP'])].sta.unique()):
    for col in ('lag', 'lag_dc'):
        B = A[(A.grp == 'BORE') | (A.sta == s)].copy(); B.loc[B.sta == s, 'grp'] = 'S1'
        m, se, n = swing(B, 'BORE', 'S1', col); PS.append(dict(sta=s, grp=A[A.sta == s].grp.iloc[0], kind=col, swing=m, se_fam=se, nfam=n))
PS = pd.DataFrame(PS); PS = PS[PS.nfam >= 3]; PS.to_csv(f'{D_}/per_station_2016.csv', index=False)
print(PS.pivot_table(index=['sta', 'grp'], columns='kind', values=['swing', 'se_fam', 'nfam']).round(2).to_string())
for col in ('lag', 'lag_dc'):
    for nm, sel in (('short-period only', PS.grp == 'SP'), ('all surface', PS.grp.isin(['SP', 'FIX']))):
        x = PS[(PS.kind == col) & sel].swing; print(f'{col} {nm}: {len(x)} stations, mean {x.mean():+.2f} +- {x.std() / np.sqrt(len(x)):.2f} (SE over stations), '
                                                    f'median {x.median():+.2f}, negative {np.sum(x < 0)}/{len(x)}')
