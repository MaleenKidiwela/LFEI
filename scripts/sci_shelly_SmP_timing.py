#!/usr/bin/env python
"""S-P over time (user-approved cut: vertical channels whose P pick lies on the S-P vs distance line (|resid|<=0.5 s, p_ratio>=3) and whose
P window repeats across 60-day stacks with cc>=0.6). P shift per 60-day stack: lag maximising cc with the all-time stack in [P-0.5, P+1.5] s,
+-0.1 s, x10 upsampling + parabolic. S shift: the same station's channel-mean S shift from the aligned S+3-7 s run.
Catalogue timing moves P and S equally (dP = dS, d(S-P) = 0); a velocity change near the sources with Vp/Vs~1.75 gives dP ~ dS/1.75,
d(S-P) ~ 0.43 dS. Usage: python -I scripts/sci_shelly_SmP_timing.py"""
import glob, re
import numpy as np, pandas as pd
from scipy.signal import resample_poly
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
K = pd.read_csv('data/sci/ducellier/timelapse/P_coherence_bins60.csv'); K = K[K.pick_ok & (K.P_cc >= 0.6)]
Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]; UP = 10
rows = []
for F, g in K.groupby('family'):
    Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins60_ALL.npz'); sr = float(Z['fs']); dates = pd.to_datetime(Z['dates'], format='mixed').normalize()
    pk = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv'); pk['s2'] = pk.sta.str.split('.').str[1]; pk = pk.set_index('s2')
    for r in g.itertuples():
        X = Z[r.chan].astype(float); ok = Z[r.chan + '_n'] >= 7; X = X / (X.std(1, keepdims=True) + 1e-20); R = X[ok].mean(0)
        P = pk.loc[r.sta, 'P'] + 15.0; i0, i1 = int((P - 0.5) * sr * UP), int((P + 1.5) * sr * UP); ML = int(0.1 * sr * UP)
        RU = resample_poly(R, UP, 1); rr = RU[i0:i1] - RU[i0:i1].mean(); rr /= np.linalg.norm(rr)
        f = glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins60_ALL_tau3-7_{r.sta}.csv')
        if not f: continue
        D = pd.read_csv(f[0], parse_dates=['date']); D['date'] = D.date.dt.normalize(); D = D.set_index('date')
        sc = [x for x in D.columns if x.endswith('_Sshift_ms')]; Ssh = D[sc].mean(axis=1)
        for b in np.where(ok)[0]:
            xU = resample_poly(X[b], UP, 1); cc = []
            for L in range(-ML, ML + 1):
                s_ = xU[i0 + L:i1 + L] - xU[i0 + L:i1 + L].mean(); cc.append(s_ @ rr / (np.linalg.norm(s_) + 1e-20))
            cc = np.array(cc); k = int(np.argmax(cc)); d = 0.0
            if 0 < k < len(cc) - 1: d = 0.5 * (cc[k - 1] - cc[k + 1]) / (cc[k - 1] - 2 * cc[k] + cc[k + 1])
            if k in (0, len(cc) - 1) or cc[k] < 0.5: continue
            rows.append(dict(fam=F, sta=r.sta, date=dates[b], dP=(k - ML + d) / (sr * UP) * 1000, ccP=cc[k], dS=Ssh.get(dates[b], np.nan)))
    print(F, len(rows), flush=True)
A = pd.DataFrame(rows).dropna()
for c in ('dP', 'dS'): A[c] = A[c] - A.groupby(['fam', 'sta'])[c].transform('median')
A['dSmP'] = A.dS - A.dP; A.to_csv('data/sci/ducellier/timelapse/SmP_timing_bins60.csv', index=False)
fam = A.groupby(['fam', 'date'])[['dP', 'dS', 'dSmP']].median().reset_index()
M = fam.groupby('date')[['dP', 'dS', 'dSmP']].agg(['mean', 'sem', 'size'])
M = M[M[('dS', 'size')] >= 4]; M = M[M.index >= '2009-01-01']
w = lambda c, a, b: M[(M.index >= a) & (M.index < b)][(c, 'mean')].mean()
print(f'{len(A)} station-bins; {A.sta.nunique()} stations; {A.fam.nunique()} families')
for c in ('dS', 'dP', 'dSmP'):
    print(f'{c:5s} 2010-15 {w(c,"2010","2015-10"):+.2f} | Jan-Jun16 {w(c,"2016-01","2016-07"):+.2f} | 2017-21 {w(c,"2017","2021-12"):+.2f} | 2023-24 {w(c,"2023-03","2024-11"):+.2f} | 2025 {w(c,"2025-01","2025-07"):+.2f} ms')
# regression dP on dS over bins (common parts): ratio ~1 timing, ~0.57 velocity with Vp/Vs 1.75
base = lambda c: w(c, '2010', '2015-10')
rd = (w('dP', '2016-01', '2016-07') - base('dP')) / (w('dS', '2016-01', '2016-07') - base('dS')); rp = (w('dP', '2017', '2021-12') - base('dP')) / (w('dS', '2017', '2021-12') - base('dS'))
sl = np.nanmean([rd, rp]); print(f'dP/dS from window contrasts vs 2010-15: dip {rd:.2f}, plateau {rp:.2f} (1 = timing; ~0.57 = velocity change near the sources)')
def se_win(c, a, b):
    m = M[(M.index >= a) & (M.index < b)]; return np.sqrt((m[(c, 'sem')] ** 2).sum()) / max(len(m), 1)
for lab, a, b in [('dip Jan-Jun16', '2016-01', '2016-07'), ('plateau 2017-21', '2017', '2021-12')]:
    d = w('dSmP', a, b) - base('dSmP'); e = np.hypot(se_win('dSmP', a, b), se_win('dSmP', '2010', '2015-10')); print(f'  S-P change, {lab} vs 2010-15: {d:+.2f} +- {e:.2f} ms')
fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for c, col, lab in [('dS', 'k', 'S shift'), ('dP', 'tab:green', 'P shift')]:
    ax[0].fill_between(M.index, M[(c, 'mean')] - 2 * M[(c, 'sem')], M[(c, 'mean')] + 2 * M[(c, 'sem')], color=col, alpha=0.12); ax[0].plot(M.index, M[(c, 'mean')], color=col, marker='.', ms=3, label=lab)
ax[0].legend(); ax[0].set_ylabel('shift vs catalogue time (ms)'); ax[0].set_title(f'family-common S and P shifts (stations with a good, repeating P); P/S ratio of the dip and plateau ~{sl:.1f} (1 = timing, 0.57 = velocity near the sources)', fontsize=10)
ax[1].fill_between(M.index, M[('dSmP', 'mean')] - 2 * M[('dSmP', 'sem')], M[('dSmP', 'mean')] + 2 * M[('dSmP', 'sem')], color='tab:blue', alpha=0.15); ax[1].plot(M.index, M[('dSmP', 'mean')], color='tab:blue', marker='.', ms=3)
ax[1].set_ylabel('S - P change (ms)'); ax[1].set_title('S-P: catalogue timing cancels; a velocity change near the sources would show here', fontsize=10)
for a in ax:
    a.set_ylim(-8, 8); a.axhline(0, color='0.5', lw=0.5); a.grid(alpha=0.3)
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.8)
    for e in (pd.Timestamp('2015-10-27'), pd.Timestamp('2016-04-28')): a.axvline(e, color='tab:purple', ls=':', lw=0.8)
fig.tight_layout(); fig.savefig('figures/shelly_SmP_timing_bins60.png', dpi=110); print('figures/shelly_SmP_timing_bins60.png')
