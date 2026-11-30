#!/usr/bin/env python
"""Lag patterns across the per-family deep (source-side) terms (user, 2026-11-27: "are u super sure there's no patterns of lag?").
Reuses the data/null set-up of scripts/sci_srcrcv_pair_patterns.py (everything before its analysis loop is executed here).
Series: 'diff' (60-day changes, >= 2 stations per family-bin). Nulls: the 100 LEAKAGE solves (s = 0 + fitted C/r/o + sign-flipped residuals).
(a) INJECTION for the lag tests: a shared random walk per Cascades II cluster, delayed across families either west->east (total delay
    L bins across the family zone) or leader->follower (delay by rank of the family's 1-h lead score), amplitude amp (% per 60 d);
    detection = the lag statistic below with p < 0.05 vs the leakage null.
(b) FULL LAG SCAN: every pair, cross-correlation at lags -8..+8 bins (+ve = i earlier). Statistics:
    S1  number of pairs whose peak |r| over lags exceeds that pair's 95th percentile of the leakage null's peak -> vs the null count.
    S2  migration: Spearman between the cc-weighted mean lag of each pair (sum_L L*r_L+ / sum r_L+, positive r only) and the pair's
        separation along strike / down dip / in depth / west-east; p from the leakage null realisations and family-label permutation.
    S3  lag-resolved coherence: mean over pairs of r at each lag minus the null mean (is there excess correlation at any lag?).
Usage: python -I scripts/sci_srcrcv_lag_scan.py
Outputs <RUN>/pair_patterns/lag_scan_*.csv, figures/srcrcv_lag_scan.png"""
import os, sys
import numpy as np, pandas as pd
RUN = 'data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200'
sys.argv = ['x', RUN, 'data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALL_tau3-7_[A-Z0-9]*.csv']
exec(open('scripts/sci_srcrcv_pair_patterns.py').read().split('SUM = []; KEEP = {}')[0])
import matplotlib.pyplot as plt
LMAX = 8; LAGS_ = np.arange(-LMAX, LMAX + 1); rng = np.random.default_rng(11); NPERM2 = 1000
DIP = 23.0
downdip = E_km * np.sin(np.radians(DIP)) + N_km * np.cos(np.radians(DIP))


def lagcube(X, V):
    """R[k, i, j] = corr(x_i(b), x_j(b + L_k)); positive L = i earlier"""
    out = []
    for L in LAGS_:
        out.append(paircorr(X, V, L) if L >= 0 else paircorr(X, V, -L).T)
    return np.array(out)


def pair_stats(R):
    """per pair (iu order): peak |r| over lags, and cc-weighted mean lag (positive r only); NaN if no positive r"""
    Ru = R[:, iu[0], iu[1]]; peak = np.nanmax(np.abs(Ru), 0)
    Rp = np.clip(np.nan_to_num(Ru), 0, None); w = Rp.sum(0)
    ml = np.where(w > 0, (LAGS_[:, None] * Rp).sum(0) / np.where(w > 0, w, 1), np.nan)
    return peak, ml


sep = {'along_strike (j - i, km, + WNW)': along[iu[1]] - along[iu[0]], 'down_dip (j - i, km)': downdip[iu[1]] - downdip[iu[0]],
       'depth (j - i, km)': dep[iu[1]] - dep[iu[0]], 'east (j - i, km)': E_km[iu[1]] - E_km[iu[0]]}


def migr_stats(ml):
    out = {}
    for k, s in sep.items():
        ok = np.isfinite(ml) & np.isfinite(s); out[k] = spearmanr(ml[ok], s[ok])[0]
    return out


X, V = series(X0, 'diff')
LEAK = NULLS['leak']; NL = len(LEAK)
Rn = [lagcube(*series(Sk, 'diff')) for Sk in LEAK]
peak_n = np.array([pair_stats(R)[0] for R in Rn]); thr = np.nanpercentile(peak_n, 95, 0)
mig_n = pd.DataFrame([migr_stats(pair_stats(R)[1]) for R in Rn]); mean_n = np.array([np.nanmean(R[:, iu[0], iu[1]], 1) for R in Rn])
cnt_n = np.array([np.sum(p > thr) for p in peak_n])


def evaluate(Xs, Vs, perm=False):
    R = lagcube(Xs, Vs); peak, ml = pair_stats(R); m = migr_stats(ml); res = {}
    c = int(np.sum(peak > thr)); res['S1_count'] = c; res['S1_p'] = (np.sum(cnt_n >= c) + 1) / (NL + 1)
    for k, v in m.items():
        res[f'S2 {k}'] = v; res[f'S2 {k} p_leak'] = (np.sum(np.abs(mig_n[k] - mig_n[k].mean()) >= abs(v - mig_n[k].mean())) + 1) / (NL + 1)
    if perm:
        for k in sep:
            pm = []
            for _ in range(NPERM2):
                p = rng.permutation(J); Rp = R[:, p][:, :, p]; pm.append(migr_stats(pair_stats(Rp)[1])[k])
            res[f'S2 {k} p_perm'] = p_two(pm, m[k])
    mo = np.nanmean(R[:, iu[0], iu[1]], 1); res['S3'] = mo
    res['S3_maxdev_z'] = float(np.max(np.abs(mo - mean_n.mean(0)) / mean_n.std(0)))
    zn = np.max(np.abs(mean_n - mean_n.mean(0)) / mean_n.std(0), 1); res['S3_p'] = (np.sum(zn >= res['S3_maxdev_z']) + 1) / (NL + 1)
    return res, R, peak, ml


obs, Robs, peak_o, ml_o = evaluate(X, V, perm=True)
print(f'== (b) LAG SCAN, diff series, lags -{LMAX}..+{LMAX} bins (~60 d each), {len(iu[0])} pairs, leakage null {NL}')
print(f"S1 pairs with peak |r| above their null 95th pct: {obs['S1_count']} (null mean {cnt_n.mean():.1f}, 95th pct {np.percentile(cnt_n, 95):.0f}); p = {obs['S1_p']:.3f}")
for k in sep:
    print(f"S2 migration vs {k}: Spearman {obs[f'S2 {k}']:+.3f}, p_leak {obs[f'S2 {k} p_leak']:.3f}, p_perm {obs[f'S2 {k} p_perm']:.3f}")
print(f"S3 lag-resolved mean pair r minus null: max |z| {obs['S3_maxdev_z']:.2f} over lags, p {obs['S3_p']:.3f}; " +
      ', '.join(f'{L:+d}:{(a - b) / s:+.1f}' for L, a, b, s in zip(LAGS_, obs['S3'], mean_n.mean(0), mean_n.std(0))))
pd.DataFrame(dict(fam_i=[fams[i] for i in iu[0]], fam_j=[fams[j] for j in iu[1]], peak_abs_r=peak_o, null95=thr, mean_lag_bins=ml_o, **sep)).to_csv(
    f'{RUN}/pair_patterns/lag_scan_pairs.csv', index=False)

# ---------------- (a) injections
# lead score per family from Cascades II 1-h lead counts (sum over partners of (lead_fj - lead_jf) / (lead_fj + lead_jf))
ls = np.zeros(J)
for i in range(J):
    v = []
    for j in range(J):
        if i == j: continue
        a, b = sorted((int(fams[i]), int(fams[j]))); r = net.get((a, b))
        if r is None: continue
        li, lj = (r.lead_ij_1h, r.lead_ji_1h) if int(fams[i]) == a else (r.lead_ji_1h, r.lead_ij_1h)
        if li + lj > 0: v.append((li - lj) / (li + lj))
    ls[i] = np.mean(v) if v else 0
CL = [[1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 15, 16, 17, 18, 20, 22, 24, 25], [3, 11, 14], [8, 19, 26], [23, 27]]
DLS = ls[iu[0]] - ls[iu[1]]          # + when i leads more than j (leader i earlier -> positive mean lag expected)
NUL_LF = [(lambda m: spearmanr(m[np.isfinite(m)], DLS[np.isfinite(m)])[0])(pair_stats(R)[1]) for R in Rn]
INJ = []
for mode in ('west->east', 'leader->follower'):
    if mode == 'west->east':
        frac = (lon - lon.min()) / (lon.max() - lon.min())
    else:
        frac = (ls.max() - ls) / (ls.max() - ls.min())                # strongest leader 0, strongest follower 1
    for L in (2, 4):
        for amp in (0.002, 0.004, 0.008):
            hits = {'S2 along/east/lead': 0, 'S1': 0, 'S3': 0}
            for t in range(15):
                Xi = X0.copy()
                for cl in CL:
                    z = np.cumsum(rng.normal(0, amp, nb + L + 2))
                    for f in cl:
                        if f'{f:02d}' in fams:
                            k = fams.index(f'{f:02d}'); d = int(round(frac[k] * L)); Xi[k] += z[L + 2 - d: L + 2 - d + nb]
                res, R_, _, ml_ = evaluate(*series(Xi, 'diff'))
                if mode == 'west->east':
                    hits['S2 along/east/lead'] += res['S2 east (j - i, km) p_leak'] < 0.05
                else:   # leader->follower: migration statistic = Spearman(mean lag, lead-score difference)
                    ok = np.isfinite(ml_); s0 = spearmanr(ml_[ok], DLS[ok])[0]
                    hits['S2 along/east/lead'] += p_two(NUL_LF, s0, np.mean(NUL_LF)) < 0.05
                hits['S1'] += res['S1_p'] < 0.05; hits['S3'] += res['S3_p'] < 0.05
            row = dict(mode=mode, total_delay_bins=L, amp_pct_per_60d=amp, **{k: v / 15 for k, v in hits.items()}); INJ.append(row)
            print('(a) injection', row, flush=True)
# leader->follower statistic on the observed data
ok = np.isfinite(ml_o); s0 = spearmanr(ml_o[ok], DLS[ok])[0]
print(f'OBSERVED leader->follower migration: Spearman(mean lag, lead-score difference) {s0:+.3f}, p_leak {p_two(NUL_LF, s0, np.mean(NUL_LF)):.3f}')
pd.DataFrame(INJ).to_csv(f'{RUN}/pair_patterns/lag_scan_injection.csv', index=False)

# ---------------- figure
fig, ax = plt.subplots(1, 3, figsize=(19, 5.2))
a = ax[0]; a.plot(LAGS_, obs['S3'], 'ko-', label='observed'); a.fill_between(LAGS_, np.percentile(mean_n, 2.5, 0), np.percentile(mean_n, 97.5, 0), color='0.85', label='leakage null 95%')
a.axhline(0, color='k', lw=0.5); a.set_xlabel('lag (60-day bins; + = first family earlier)'); a.set_ylabel('mean pair correlation'); a.legend(fontsize=8)
a.set_title(f"S3: average correlation vs lag (p {obs['S3_p']:.2f})", fontsize=10)
a = ax[1]; s = sep['along_strike (j - i, km, + WNW)']; a.scatter(s, ml_o, c=peak_o, cmap='viridis', s=14); a.axhline(0, color='k', lw=0.5)
a.set_xlabel('separation along strike (km, + = second family WNW)'); a.set_ylabel('cc-weighted mean lag (bins)')
a.set_title(f"S2: lag vs along-strike separation (Spearman {obs['S2 along_strike (j - i, km, + WNW)']:+.2f}, p {obs['S2 along_strike (j - i, km, + WNW) p_leak']:.2f})", fontsize=10)
a = ax[2]; I = pd.DataFrame(INJ)
for (m, L), g in I.groupby(['mode', 'total_delay_bins']): a.plot(g.amp_pct_per_60d, g['S2 along/east/lead'], 'o-', label=f'{m}, delay {L} bins across zone')
a.axhline(0.05, color='0.5', ls=':'); a.set_xlabel('injected shared change (% per 60 d, rms)'); a.set_ylabel('detection rate (p < 0.05)'); a.set_ylim(-0.05, 1.05); a.legend(fontsize=8)
a.set_title('(a) injection: can the migration statistic see a delayed shared signal?', fontsize=10)
fig.tight_layout(); fig.savefig('figures/srcrcv_lag_scan.png', dpi=100); print('figures/srcrcv_lag_scan.png')
