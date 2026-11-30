#!/usr/bin/env python
"""S-P over time at the NC short-period stations (vertical channels with user-approved P and S picks), 60-day v2 stacks.
Same method as scripts/sci_shelly_SmP_timing.py: P shift per stack = lag maximising cc with the all-time stack in [P-0.5, P+1.5] s,
+-0.1 s, x10 upsampling + parabolic; kept if cc >= 0.5 and the channel's median P cc >= 0.6 (P repeats across time).
S shift = the same channel's direct-S lag from the all-channel run (data/sci/ducellier/timelapse_Sall, [S-0.5, S+2.5] s).
Catalogue timing and station clock errors move P and S equally -> cancel in S-P. A near-surface slowdown under a station delays S more
than P (dP/dS ~ Vs/Vp, ~0.3-0.5 in shallow sediments): S-P grows.
Picks: data/locations/vertical_picks_shortperiod.csv (S_ok & P_ok & not excluded); trace time of P = P + (S_<key> in npz - S).
Usage: python -I scripts/sci_SmP_shortperiod.py
Outputs data/sci/ducellier/timelapse_Sall/SmP_shortperiod.csv, SmP_shortperiod_windows.csv; figures/SmP_shortperiod.png"""
import numpy as np, pandas as pd
from scipy.signal import resample_poly
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D_ = 'data/sci/ducellier/timelapse_Sall'; UP = 10
Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
WIN = {'2010-07..2013-06': ('2010-07-01', '2013-06-30'), 'drought 2013-07..2015-09': ('2013-07-01', '2015-09-30'),
       'wet 2015-12..2016-05': ('2015-12-01', '2016-05-31'), '2016-07..2017-07': ('2016-07-01', '2017-07-31'), '2017-08..2019-06': ('2017-08-01', '2019-06-30')}
VP = pd.read_csv('data/locations/vertical_picks_shortperiod.csv'); VP = VP[VP.S_ok & VP.P_ok & ~VP.excluded]
rows, chans = [], []
for F, g in VP.groupby('fam'):
    Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins60_ALLv2.npz'); sr = float(Z['fs'])
    dates = pd.to_datetime(Z['dates'], format='mixed').normalize()
    for r in g.itertuples():
        net, sta, loc, cha = r.chan.split('.'); ks = f'{sta}{loc}{cha[0]}'; key = f'{ks}_{cha}'
        if key not in Z.files or f'S_{ks}' not in Z.files: continue
        try:
            Sd = pd.read_csv(f'{D_}/swave_dvv_shelly{F:02d}_min0_G10_bins60_ALLv2_tau3-7_{ks}.csv', parse_dates=['date'])
        except FileNotFoundError:
            continue
        Sd['date'] = Sd.date.dt.normalize(); Sd = Sd.set_index('date')
        if f'{key}_Sshift_ms' not in Sd: continue
        Ssh = Sd[f'{key}_Sshift_ms'].where(Sd[f'{key}_Sshift_ms'].abs() < 190)
        X = Z[key].astype(float); ok = Z[key + '_n'] >= 7
        if ok.sum() < 10: continue
        X = X / (X.std(1, keepdims=True) + 1e-20); R = X[ok].mean(0)
        P = r.P + (float(Z[f'S_{ks}']) - r.S); i0, i1 = int((P - 0.5) * sr * UP), int((P + 1.5) * sr * UP); ML = int(0.1 * sr * UP)
        if i0 - ML < 0 or i1 + ML > X.shape[1] * UP: continue
        RU = resample_poly(R, UP, 1); rr = RU[i0:i1] - RU[i0:i1].mean(); rr /= np.linalg.norm(rr)
        res = []
        for b in np.where(ok)[0]:
            xU = resample_poly(X[b], UP, 1); cc = np.array([(lambda s_: s_ @ rr / (np.linalg.norm(s_) + 1e-20))(xU[i0 + L:i1 + L] - xU[i0 + L:i1 + L].mean())
                                                        for L in range(-ML, ML + 1)])
            k = int(np.argmax(cc)); d = 0.0
            if 0 < k < len(cc) - 1: d = 0.5 * (cc[k - 1] - cc[k + 1]) / (cc[k - 1] - 2 * cc[k] + cc[k + 1])
            res.append((dates[b], (k - ML + d) / (sr * UP) * 1000, cc[k], k in (0, len(cc) - 1)))
        Pcc = float(np.median([c for _, _, c, _ in res])); chans.append(dict(fam=F, chan=r.chan, key=key, P_cc=Pcc, nbins=len(res)))
        if Pcc < 0.6: continue
        for d_, dP, c, edge in res:
            if edge or c < 0.5: continue
            rows.append(dict(fam=F, sta=sta, key=key, date=d_, dP=dP, ccP=c, dS=Ssh.get(d_, np.nan)))
    print(F, len(rows), flush=True)
C = pd.DataFrame(chans); print(f'{len(C)} SP channel-families with picks; {(C.P_cc >= 0.6).sum()} with repeating P (median cc >= 0.6)')
print(C.assign(ok=C.P_cc >= 0.6).groupby(C.key.str[:3]).agg(n=('ok', 'size'), P_repeats=('ok', 'sum'), med_Pcc=('P_cc', 'median')).round(2).to_string())
A = pd.DataFrame(rows).dropna()
for c in ('dP', 'dS'): A[c] = A[c] - A.groupby(['fam', 'key'])[c].transform('median')
A['dSmP'] = A.dS - A.dP; A.to_csv(f'{D_}/SmP_shortperiod.csv', index=False)
print(f'{len(A)} station-bins, {A.sta.nunique()} stations, {A.fam.nunique()} families')
# window means: per (fam, station) window mean -> mean over (fam, station) series; SE over STATIONS (families share a station's site)
W = []
for wn, (t0, t1) in WIN.items():
    w = A[(A.date >= t0) & (A.date <= t1)]
    if not len(w): continue
    ps = w.groupby(['sta', 'fam'])[['dP', 'dS', 'dSmP']].mean().groupby('sta').mean()
    for c in ('dP', 'dS', 'dSmP'):
        W.append(dict(window=wn, q=c, mean=ps[c].mean(), se_sta=ps[c].std() / np.sqrt(len(ps)) if len(ps) > 1 else np.nan, nsta=len(ps),
                      **{f'{s}': v for s, v in ps[c].round(2).items()}))
W = pd.DataFrame(W); W.to_csv(f'{D_}/SmP_shortperiod_windows.csv', index=False); print(W.round(2).to_string(index=False))
dr = W.set_index(['window', 'q'])
for c in ('dS', 'dP', 'dSmP'):
    a, b = dr.loc[('drought 2013-07..2015-09', c)], dr.loc[('wet 2015-12..2016-05', c)]
    print(f'{c}: wet 2016 minus drought = {b["mean"] - a["mean"]:+.2f} +- {np.hypot(a.se_sta, b.se_sta):.2f} ms (SE over stations)')
# per-station-bin series: 6-month means over (fam) then over stations
A['h'] = pd.to_datetime(A.date.dt.year.astype(str) + np.where(A.date.dt.month <= 6, '-04-01', '-10-01'))
H = A.groupby(['sta', 'h'])[['dP', 'dS', 'dSmP']].mean().groupby('h').agg(['mean', 'sem', 'size'])
fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
for c, col, lab in (('dS', 'k', 'S shift'), ('dP', 'tab:green', 'P shift')):
    ax[0].errorbar(H.index, H[(c, 'mean')], 2 * H[(c, 'sem')].fillna(0), fmt='.-', color=col, capsize=2, label=lab)
ax[0].set_ylabel('shift vs catalogue time (ms)'); ax[0].legend(); ax[0].set_title('NC short-period stations: S and P shifts of the 60-day stacks (6-month means over stations, ±2 SE over stations)', fontsize=10)
ax[1].errorbar(H.index, H[('dSmP', 'mean')], 2 * H[('dSmP', 'sem')].fillna(0), fmt='.-', color='tab:blue', capsize=2)
ax[1].set_ylabel('S - P change (ms)'); ax[1].set_title('S - P at the short-period stations: catalogue timing and clocks cancel; +ve = S delayed more than P (slower near-surface)', fontsize=10)
for a in ax:
    a.axhline(0, color='0.5', lw=0.5); a.set_ylim(-8, 8); a.grid(alpha=0.3)
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.8)
    for e in ('2015-10-27', '2016-04-28'): a.axvline(pd.Timestamp(e), color='tab:purple', ls=':', lw=0.8)
    a.axvspan(pd.Timestamp('2013-07-01'), pd.Timestamp('2015-09-30'), color='tab:orange', alpha=0.08); a.axvspan(pd.Timestamp('2015-12-01'), pd.Timestamp('2016-05-31'), color='tab:blue', alpha=0.08)
ax2 = ax[1].twinx(); n = H[('dSmP', 'size')]; ax2.bar(n.index, n, width=60, color='0.8', alpha=0.4, zorder=0); ax2.set_ylabel('stations', color='0.5')
fig.tight_layout(); fig.savefig('figures/SmP_shortperiod.png', dpi=100); print('figures/SmP_shortperiod.png')
