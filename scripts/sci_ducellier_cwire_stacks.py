#!/usr/bin/env python
"""CWIRE dv/v from time-lapse LFE stacks at one station, using the project's CWIRE port (scripts/dvv_cwire.py:
nodes_for / build_G / reg_matrix / solve -- Hotovec-Ellis CWIRE design) on the stacks saved by
fig_ducellier_stack_timelapse.py (stacks of G consecutive events, dated by the LAST event).
Measurement (as dvv_cwire.channel_job): x10 upsampling; S = reference-envelope peak; each stack aligned on direct S to the
reference (all events) in [S-0.5, S+2.5] s (+-0.1 s); coda tau = t-S in [3 s, tau_end] (tau_end: reference envelope < 2x
pre-P noise, or user value); stretch about S (eps grid +-1 % / 0.02 %, parabolic, edge-reject); ALL stack pairs + each stack
vs the reference, every channel. Inversion: joint over channels, piecewise-linear curve on 30-d nodes, 1st+2nd difference
damping, weights CC^2/(1-CC^2), Huber IRLS, mean(curve)=0, per-channel offsets for reference rows; lambda by
leave-one-channel-out CV; block bootstrap over stacks (100). Per-channel inversions as a consistency check.
Usage: python -I scripts/sci_ducellier_cwire_stacks.py <stacks.npz> [tau_end_s|auto] [cc_min]"""
import sys, os
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import hilbert, resample_poly
from dvv_cwire import nodes_for, build_G, reg_matrix, solve, subsample_peak, epoch_s, EPS, CODA_START, SNR_END
f = sys.argv[1]; TEND = sys.argv[2] if len(sys.argv) > 2 else 'auto'; CCMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
Z = np.load(f); sr = float(Z['fs']); dates = pd.to_datetime(Z['dates'], format='mixed'); UP = 10; srU = sr * UP
chans = [k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n')]
stack_t = epoch_s(dates); ng = len(dates)
rows, meta = [], []
for ch in chans:
    X = Z[ch].astype(float); ok = Z[ch + '_n'] > 0
    X = X / (X.std(1, keepdims=True) + 1e-20); t = np.arange(X.shape[1]) / sr
    ref = X[ok].mean(0)
    env = np.convolve(np.abs(hilbert(ref)), np.ones(int(sr)) / sr, mode='same')
    sel = (t > 3) & (t < t[-1] - 8)
    S = t[sel][np.argmax(env[sel])]                                          # direct S = reference envelope max
    noise = np.sqrt(np.mean(ref[(t > 0.5) & (t < 5)] ** 2))                 # before P (~6.5 s)
    if TEND == 'auto':
        after = np.where((t > S + CODA_START) & (env < SNR_END * noise))[0]
        t_end = min(t[after[0]] if len(after) else t[-1] - 1, t[-1] - 1.0)
    else:
        t_end = min(S + float(TEND), t[-1] - 1.0)
    if t_end - (S + CODA_START) < 5.0: print(ch, 'skipped: coda shorter than 5 s'); continue
    up = lambda x: resample_poly(x, UP, 1)
    tU = np.arange(X.shape[1] * UP) / srU; refU = up(ref)
    sw = (tU >= S - 0.5) & (tU <= S + 2.5); i0 = np.where(sw)[0]; maxlag = int(0.1 * srU)
    def align(xU):
        r = refU[sw] - refU[sw].mean(); cc = []
        for L in range(-maxlag, maxlag + 1):
            c = xU[i0 + L] - xU[i0 + L].mean(); cc.append(r @ c / (np.linalg.norm(r) * np.linalg.norm(c) + 1e-20))
        cc = np.array(cc); k = int(np.argmax(cc)); fr, cm = subsample_peak(cc, k); lag = (k - maxlag + fr) / srU
        return np.interp(tU + lag, tU, xU), lag, cm
    tau = tU - S; coda = (tau >= CODA_START) & (tau <= t_end - S); tauc = tau[coda]
    keep, SL, lags, ccS = [], [], [], []
    for b in np.where(ok)[0]:
        xU, lag, cs = align(up(X[b])); keep.append(b); SL.append(xU); lags.append(lag); ccS.append(cs)
    B = np.array([x[coda] for x in SL]); B = B - B.mean(1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-20
    def stretched(xU):
        M = np.array([np.interp(tauc * (1 + e), tau, xU) for e in EPS]); M -= M.mean(1, keepdims=True)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-20; return M
    def best(C):
        k = np.argmax(C, axis=0); e, c = np.empty(C.shape[1]), np.empty(C.shape[1])
        for j in range(C.shape[1]):
            fr, c[j] = subsample_peak(C[:, j], k[j]); e[j] = EPS[k[j]] + fr * (EPS[1] - EPS[0])
            if k[j] in (0, len(EPS) - 1): c[j] = -1.0
        return e, c
    e, c = best(stretched(refU) @ B.T)
    for j, b in enumerate(keep): rows.append((ch, -1, b, e[j], c[j]))
    for i, b in enumerate(keep):
        if i + 1 >= len(keep): continue
        e, c = best(stretched(SL[i]) @ B[i + 1:].T)
        for jj, j in enumerate(range(i + 1, len(keep))): rows.append((ch, b, keep[j], e[jj], c[jj]))
    P_ = [r for r in rows if r[0] == ch]
    meta.append(dict(chan=ch, S_s=round(S, 2), coda_from_s=round(S + CODA_START, 2), coda_to_s=round(t_end, 2),
                     median_cc_ref=np.median([r[4] for r in P_ if r[1] < 0]), median_cc_pair=np.median([r[4] for r in P_ if r[1] >= 0]),
                     dtS_std_ms=np.std(lags) * 1e3))
    print(meta[-1], flush=True)
P = pd.DataFrame(rows, columns=['chan', 'a', 'b', 'eps', 'cc']); M = pd.DataFrame(meta)
tag = 'auto' if TEND == 'auto' else f'tau{TEND}'
out = f.replace('stacks_', 'cwire_').replace('.npz', f'_{tag}')
P.to_csv(out + '_pairs.csv', index=False); M.to_csv(out + '_channels.csv', index=False)
print(f'{len(P)} rows; {(P.cc >= CCMIN).sum()} with cc >= {CCMIN}')
MINREF = 0.4   # channel QC as dvv_cwire_pool (median cc of stacks vs reference)
goodch = set(M[M.median_cc_ref >= MINREF].chan); print('channels passing QC:', len(goodch), 'of', len(M), sorted(goodch))
def cwire(P, nboot=100, seed=3):
    P = P[(P.cc >= CCMIN) & P.chan.isin(goodch)]; good = sorted(P.chan.unique()); ck = {c: k for k, c in enumerate(good)}; nk = len(good)
    chan_k = P.chan.map(ck).values; has_a = (P.a >= 0).values
    ta = np.where(has_a, stack_t[np.clip(P.a.values, 0, None)], 0.0); tb = stack_t[P.b.values]; d = P.eps.values
    cc = np.clip(P.cc.values, 0, 0.99); w0 = cc ** 2 / (1 - cc ** 2); w0 /= w0.mean()
    segs = nodes_for(stack_t.min() - 86400, stack_t.max() + 86400)
    G, nn = build_G(ta, tb, has_a, segs, chan_k, nk); R = reg_matrix(segs, nn, nk); rng = np.random.default_rng(seed)
    stn = P.chan.str.split('_').str[0].values; us = np.unique(stn)
    if len(us) >= 5: folds = pd.Series(stn).map({u: i % 5 for i, u in enumerate(np.random.default_rng(1).permutation(us))}).values   # leave-stations-out, 5 folds
    elif nk >= 3: folds = chan_k                                 # leave-one-channel-out
    else: folds = P.b.values % 5                                  # single channel: leave-stack-blocks-out
    cv = []
    for lam in [1, 3, 10, 30, 100, 300, 1000, 3000]:
        num = den = 0.0
        for fo in np.unique(folds):
            tr = folds != fo; x, _ = solve(G[tr], d[tr], w0[tr], R, lam, nn, iters=2)
            te = (~tr) & has_a
            if te.sum() == 0: continue
            r = d[te] - G[te][:, :nn] @ x[:nn]; r = np.clip(r, -5 * r.std(), 5 * r.std())
            num += np.sum(w0[te] * r ** 2); den += np.sum(w0[te])
        cv.append((lam, num / den if den > 0 else np.inf))
    lam = min(cv, key=lambda x: x[1])[0]; x, w = solve(G, d, w0, R, lam, nn)
    sid_a, sid_b = np.where(has_a, P.a.values, -1), P.b.values; XB = []
    for i in range(nboot):
        cnt = np.bincount(rng.integers(0, ng, ng), minlength=ng).astype(float)
        mult = cnt[sid_b] * np.where(sid_a >= 0, cnt[np.clip(sid_a, 0, None)], 1.0)
        XB.append(solve(G, d, w0, R, lam, nn, iters=2, mult=mult)[0][:nn])
    node_t = np.concatenate(segs); dens = np.asarray((abs(G[:, :nn]) > 0).sum(0)).ravel()
    return pd.DataFrame(dict(t=pd.to_datetime(node_t, unit='s'), dvv_pct=x[:nn] * 100, err_pct=np.std(XB, 0) * 100, density=dens)), lam, cv, len(P)
res = {}
STNS = sorted({c.split('_')[0] for c in goodch})
subsets = [(c, P[P.chan == c]) for c in chans] if len(STNS) == 1 else [(s_, P[P.chan.str.startswith(s_ + '_')]) for s_ in STNS]
for lab, D in [('joint', P)] + subsets:
    if not D.chan.isin(goodch).any(): continue
    try: C, lam, cv, nrow = cwire(D)
    except np.linalg.LinAlgError: print(lab, 'inversion failed (too few rows)'); continue
    res[lab] = C; C.to_csv(out + f'_curve_{lab}.csv', index=False)
    tr = np.polyfit((C.t - C.t.iloc[0]).dt.days / 365.25, C.dvv_pct, 1)[0]
    print(f'{lab:9s} rows {nrow:5d}  lambda {lam:g} (CV {", ".join(f"{l:g}:{e:.2e}" for l, e in cv)})  '
          f'curve std {C.dvv_pct.std():.3f}%  median boot 1-sigma {C.err_pct.median():.3f}%  node trend {tr:+.4f} %/yr', flush=True)
# figure
fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1]))
C = res['joint']; ax[0].fill_between(C.t, C.dvv_pct - 2 * C.err_pct, C.dvv_pct + 2 * C.err_pct, color='0.8', label='±2σ bootstrap over stacks')
ref = P[(P.a < 0) & (P.cc >= CCMIN) & P.chan.isin(goodch)].copy(); ref['e'] = ref.eps * 100 - ref.groupby('chan').eps.transform('mean') * 100
med = ref.groupby('b').e.median()
ax[0].plot(dates[ref.b.values], ref.e, '.', color='tab:blue', ms=2, alpha=0.3, label='each channel: stack vs reference')
ax[0].plot(dates[med.index.values], med.values, 'o', color='tab:red', ms=4, label='median over channels per stack')
ax[0].plot(C.t, C.dvv_pct, 'k-', lw=1.5, label=f'joint CWIRE curve ({len(goodch)} channels)')
ax[0].axhline(0, color='0.5', lw=0.5); ax[0].set_ylabel('dv/v (%)'); ax[0].legend(fontsize=7, ncol=2)
lab1 = 'channel' if len(STNS) == 1 else 'station'
for k, D in res.items():
    if k != 'joint': ax[1].plot(D.t, D.dvv_pct, '-', lw=0.8, alpha=0.8, label=k.replace('_', ' '))
ax[1].plot(C.t, C.dvv_pct, 'k-', lw=2, label='joint'); ax[1].axhline(0, color='0.5', lw=0.5); ax[1].set_ylabel('dv/v (%)')
ax[1].legend(fontsize=6, ncol=6); ax[1].set_title(f'per-{lab1} CWIRE inversions (consistency check)', fontsize=9)
ax[2].bar(C.t, C.density, width=25, color='0.5'); ax[2].set_ylabel('rows per node')
ax[0].set_title(f'CWIRE: S aligned, stretch about S, coda S+{CODA_START:g}..S+{TEND} s, cc>={CCMIN:g}, all stack pairs + reference, '
                f'damped node curve, λ by CV ({len(goodch)} of {len(M)} channels pass median cc_ref>={MINREF})', fontsize=8)
fig.suptitle(f'{os.path.basename(f)[7:-4]}: CWIRE dv/v from stacks of consecutive LFEs', fontsize=10)
fig.tight_layout(); png = 'figures/' + os.path.basename(out) + '.png'; fig.savefig(png, dpi=120); print(png)
