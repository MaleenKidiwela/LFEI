#!/usr/bin/env python
"""2016 test with independent surface stations (user, 2026-11-27).
Input: all-channel direct-S timing (no coda cut) on the v2 stacks: data/sci/ducellier/timelapse_Sall/swave_dvv_shelly<F>_..._ALLv2_tau3-7_<KEY>.csv,
column <chan>_Sshift_ms = lag of the S packet [S-0.5, S+2.5] s of each 60-day stack vs the all-time stack (+ve = later), +-0.2 s search.
Station value per family-bin = median over its channels of (lag - channel median); lags within 10 ms of the +-200 ms search edge dropped.
Groups: BORE = PB boreholes (B###); FIX = KMR + KMPB; SP = NC short-period stations (KBN KBS KCR KCS KFP KIP KJJ KKP KLR KPR KSM; all
recording eras; KBU dropped by user); OTHER = remaining surface stations.
1. Timing audit: each station minus the median of the OTHER stations of the same family-bin; a straight line is fitted to each station's
   residual away from the quakes (+-1 yr) = its timing drift (as in the 2026-11-27 drift correction); drift-corrected lags = lag - line.
2. Differences per family-bin (catalogue time cancels): BORE-FIX, BORE-SP, SP-FIX (surface vs surface), raw and drift-corrected;
   mean over families per bin (>= 4 families), 6-month means for the figure; window means: drought 2013-07..2015-09, wet 2015-12..2016-05,
   2016-07..2017-07, 2017-08..2019-06.
Outputs data/sci/ducellier/timelapse_Sall/{audit_S.csv, drift.csv, diffs.csv, windows.csv}; figures/Stiming_shortperiod_{diffs,audit}.png"""
import glob, re, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D_ = 'data/sci/ducellier/timelapse_Sall'
SP = {'KBN', 'KBS', 'KCR', 'KCS', 'KFP', 'KIP', 'KJJ', 'KKP', 'KLR', 'KPR', 'KSM'}
Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
EP = [pd.Timestamp('2015-10-27'), pd.Timestamp('2016-04-28')]
WIN = {'drought 2013-07..2015-09': ('2013-07-01', '2015-09-30'), 'wet 2015-12..2016-05': ('2015-12-01', '2016-05-31'),
       '2016-07..2017-07': ('2016-07-01', '2017-07-31'), '2017-08..2019-06': ('2017-08-01', '2019-06-30')}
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
base = A.key.str.extract(r'^([A-Z]+?)(?:\d\d)?[ESH]?$')[0]
A['sta'] = np.where(A.key.str.match(r'^K[A-Z]{2}\d*[ES]$') & A.key.str[:3].isin(SP), A.key.str[:3], A.key)
A['grp'] = np.select([A.sta.str.match(r'^B\d{3}$'), A.sta.isin(['KMR', 'KMPB']), A.sta.isin(SP)], ['BORE', 'FIX', 'SP'], 'OTHER')
A = A.groupby(['fam', 'sta', 'grp', 'date'], as_index=False).lag.median()        # several eras of one SP station in a bin -> one value
print(A.groupby('grp').agg(stations=('sta', 'nunique'), families=('fam', 'nunique'), values=('lag', 'size')).to_string())
print('SP stations:', A[A.grp == 'SP'].groupby('sta').agg(fams=('fam', 'nunique'), first=('date', 'min'), last=('date', 'max')).to_string())

# ---------------- 1. audit + drift
au = []
for (F, d), g in A.groupby(['fam', 'date']):
    if len(g) < 4: continue
    for r in g.itertuples():
        au.append((r.fam, r.sta, r.grp, d, r.lag - g[g.sta != r.sta].lag.median()))
AU = pd.DataFrame(au, columns=['fam', 'sta', 'grp', 'date', 'res']); AU.to_csv(f'{D_}/audit_S.csv', index=False)
yr = lambda d: (d - pd.Timestamp('2008-01-01')).dt.days / 365.25
away = lambda d: np.all([np.abs((d - q).dt.days) > 365 for q in Q], axis=0)
dr = []
for s, g in AU.groupby('sta'):
    gm = g.groupby('date').res.median().reset_index(); ok = away(gm.date)
    if ok.sum() < 8: dr.append((s, g.grp.iloc[0], np.nan, np.nan, np.nan, ok.sum())); continue
    X = np.c_[np.ones(ok.sum()), yr(gm.date[ok])]; c, res_, *_ = np.linalg.lstsq(X, gm.res[ok], rcond=None)
    sig = np.sqrt(np.sum((gm.res[ok] - X @ c) ** 2) / max(ok.sum() - 2, 1) * np.linalg.inv(X.T @ X)[1, 1])
    dr.append((s, g.grp.iloc[0], c[0], c[1], sig, ok.sum()))
DR = pd.DataFrame(dr, columns=['sta', 'grp', 'a', 'drift_ms_per_yr', 'drift_err', 'nbins']).set_index('sta'); DR.to_csv(f'{D_}/drift.csv')
print('timing drift (ms/yr, residual vs other stations, away from quakes):')
print(DR[DR.grp.isin(['FIX', 'SP'])].round(3).to_string())
print('drift |z|>3:', ', '.join(f'{s} {r.drift_ms_per_yr:+.2f}±{r.drift_err:.2f}' for s, r in DR.iterrows() if abs(r.drift_ms_per_yr) > 3 * r.drift_err))
# remove only the drift SLOPE about each station's own mid-record (no intercept: the fitted line extrapolates badly for short records);
# stations with < 20 audit bins away from the quakes are not corrected
slope = DR.drift_ms_per_yr.where(DR.nbins >= 20).fillna(0); ymid = A.assign(y=yr(A.date)).groupby('sta').y.median()
A['lag_dc'] = A.lag - A.sta.map(slope).fillna(0) * (yr(A.date) - A.sta.map(ymid))

# ---------------- 2. differences
def diff(g1, g2, col):
    a = A[A.grp == g1].groupby(['fam', 'date'])[col].median(); b = A[A.grp == g2].groupby(['fam', 'date'])[col].median()
    j = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna(); j['d'] = j.a - j.b
    g = j.reset_index().groupby('date').d.agg(['mean', 'std', 'size']); g['se'] = g['std'] / np.sqrt(g['size']); return g[g['size'] >= 4], j.reset_index()
OUT, WROWS, PAIRS = {}, [], [('BORE', 'FIX'), ('BORE', 'SP'), ('SP', 'FIX'), ('BORE', 'OTHER')]
for g1, g2 in PAIRS:
    for col in ('lag', 'lag_dc'):
        g, j = diff(g1, g2, col); OUT[(g1, g2, col)] = g; g.assign(pair=f'{g1}-{g2}', kind=col).to_csv(f'{D_}/diffs.csv', mode='a' if OUT and len(OUT) > 1 else 'w', header=len(OUT) == 1)
        for wn, (t0, t1) in WIN.items():
            w = j[(j.date >= t0) & (j.date <= t1)]; fm = w.groupby('fam').d.mean()          # per-family window mean -> mean over families
            WROWS.append(dict(pair=f'{g1}-{g2}', kind=col, window=wn, mean_ms=fm.mean() if len(fm) else np.nan,
                              se_ms=fm.std() / np.sqrt(len(fm)) if len(fm) > 1 else np.nan, nfam=len(fm)))
W = pd.DataFrame(WROWS); W.to_csv(f'{D_}/windows.csv', index=False)
print(W.pivot_table(index=['pair', 'kind'], columns='window', values='mean_ms').round(2).to_string())
print(W.pivot_table(index=['pair', 'kind'], columns='window', values='se_ms').round(2).to_string())
print(W.pivot_table(index=['pair', 'kind'], columns='window', values='nfam').to_string())

# ---------------- figures
h = lambda g: g.assign(h=pd.to_datetime(g.index.year.astype(str) + np.where(g.index.month <= 6, '-04-01', '-10-01'))).groupby('h')['mean'].agg(['mean', 'sem', 'size'])
fig, ax = plt.subplots(len(PAIRS), 1, figsize=(14, 3.2 * len(PAIRS)), sharex=True)
lab = {'BORE': 'boreholes', 'FIX': 'KMR+KMPB', 'SP': 'short-period NC surface', 'OTHER': 'other surface (BK, NC BB)'}
for a, (g1, g2) in zip(ax, PAIRS):
    for col, c_, l_ in (('lag', '0.6', 'raw'), ('lag_dc', 'k', 'drift-corrected')):
        g = OUT[(g1, g2, col)]; hh = h(g); a.errorbar(hh.index, hh['mean'], 2 * hh['sem'].fillna(0), fmt='.-', color=c_, ms=4, capsize=2, label=l_)
    a.axhline(0, color='0.5', lw=0.5); a.set_ylim(-7, 7); a.set_ylabel('ms'); a.grid(alpha=0.3); a.legend(fontsize=8, loc='upper left')
    a.set_title(f'{lab[g1]} minus {lab[g2]}: direct-S timing (6-month means over families, ±2 SE); -ve = {lab[g1]} earlier', fontsize=10)
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.9)
    for e in EP: a.axvline(e, color='tab:purple', ls=':', lw=0.9)
    for wn, (t0, t1) in WIN.items():
        if wn.startswith(('drought', 'wet')): a.axvspan(pd.Timestamp(t0), pd.Timestamp(t1), color='tab:orange' if 'drought' in wn else 'tab:blue', alpha=0.08)
fig.suptitle('2016 test: S timing differences between station groups (orange = 2013-15 drought, blue = wet 2016 winter; purple = NC logger changes)', fontsize=11)
fig.tight_layout(); fig.savefig('figures/Stiming_shortperiod_diffs.png', dpi=100)
st = sorted(AU[AU.grp.isin(['FIX', 'SP'])].sta.unique()); nc = 4; nr = int(np.ceil(len(st) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(18, 2.6 * nr), sharex=True, sharey=True); axs = np.ravel(axs)
for a, s in zip(axs, st):
    g = AU[AU.sta == s]; g = g.assign(h=pd.to_datetime(g.date.dt.year.astype(str) + np.where(g.date.dt.month <= 6, '-04-01', '-10-01')))
    gg = g.groupby(['fam', 'h']).res.median().reset_index().groupby('h').res.agg(['mean', 'sem', 'size']); gg = gg[gg['size'] >= 2]
    a.errorbar(gg.index, gg['mean'], 2 * gg['sem'].fillna(0), fmt='k.-', ms=3, lw=0.8, capsize=1)
    if s in DR.index and np.isfinite(DR.loc[s, 'a']):
        tt = pd.date_range('2008-01-01', '2026-12-01', freq='6MS'); a.plot(tt, DR.loc[s, 'a'] + DR.loc[s, 'drift_ms_per_yr'] * yr(pd.Series(tt)), 'tab:orange', lw=1)
    a.axhline(0, color='0.5', lw=0.5); a.set_ylim(-8, 8); a.grid(alpha=0.3)
    a.set_title(f'{s}: {DR.loc[s, "drift_ms_per_yr"]:+.2f}±{DR.loc[s, "drift_err"]:.2f} ms/yr' if s in DR.index else s, fontsize=9)
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.6)
    for e in EP: a.axvline(e, color='tab:purple', ls=':', lw=0.6)
for a in axs[len(st):]: a.axis('off')
fig.suptitle('Station timing audit: S residual vs the other stations of the same family-bin (6-month means, ±2 SE); orange = fitted drift', fontsize=11)
fig.tight_layout(); fig.savefig('figures/Stiming_shortperiod_audit.png', dpi=100); print('figures/Stiming_shortperiod_{diffs,audit}.png')
