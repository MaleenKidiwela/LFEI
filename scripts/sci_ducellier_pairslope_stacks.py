#!/usr/bin/env python
"""CWIRE-style dv/v from LFE stacks at one station (Brenguier et al. 2014 pairwise idea).
For every pair (i<j) of stacks and every channel: moving-window delays in sub-windows of the lag window
(FFT-upsampled x10, cc peak), weighted fit dt(t) = a + b t  ->  dv/v_ij = -b  (intercept a absorbs detection-time jitter).
Then least squares  dv/v_ij = m_j - m_i  (weights from fit errors, sum(m)=0) jointly over ALL pairs of ALL channels,
and per channel. Errors: posterior covariance scaled by reduced chi2. Intercepts inverted the same way (timing jitter series).
Usage: python -I scripts/sci_ducellier_pairslope_stacks.py <stacks.npz> [t0-t1] [subwin_s] [step_s]"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import resample
f = sys.argv[1]; T0, T1 = map(float, (sys.argv[2] if len(sys.argv) > 2 else '12-20').split('-'))
SW = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0; STEP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
Z = np.load(f); fs0 = float(Z['fs']); dates = pd.to_datetime(Z['dates'], format='mixed'); UP = 10; fs = fs0 * UP
chans = [k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n')]
ng = len(dates); MAXLAG = int(0.15 * fs)   # +-150 ms search
centers = np.arange(T0 + SW / 2, T1 - SW / 2 + 1e-6, STEP); hw = int(SW / 2 * fs); tap = np.hanning(2 * hw)
rows = []
for ch in chans:
    X = resample(Z[ch], Z[ch].shape[1] * UP, axis=1); ok = Z[ch + '_n'] > 0
    for i in range(ng):
        for j in range(i + 1, ng):
            if not (ok[i] and ok[j]): continue
            dts, ccs = [], []
            for c in centers:
                s0 = int(c * fs) - hw; a = X[i, s0:s0 + 2 * hw] * tap; a = (a - a.mean()) / (a.std() + 1e-20)
                cc = np.array([np.dot(a, (lambda b: (b - b.mean()) / (b.std() + 1e-20))(X[j, s0 + L:s0 + L + 2 * hw] * tap)) / len(a)
                               for L in range(-MAXLAG, MAXLAG + 1)])
                k = int(np.argmax(cc)); d = 0.0
                if 0 < k < 2 * MAXLAG: d = 0.5 * (cc[k - 1] - cc[k + 1]) / (cc[k - 1] - 2 * cc[k] + cc[k + 1])
                dts.append((k - MAXLAG + d) / fs); ccs.append(cc[k])
            dts, ccs = np.array(dts), np.clip(np.array(ccs), 0, 0.99)
            use = (ccs > 0.3) & (np.abs(dts) < 0.9 * MAXLAG / fs)
            if use.sum() < 4: continue
            w = ccs[use] ** 2 / (1 - ccs[use] ** 2)   # coherence-type weight
            A = np.c_[np.ones(use.sum()), centers[use] - centers.mean()]; W = np.diag(w)
            Cm = np.linalg.inv(A.T @ W @ A); p = Cm @ A.T @ W @ dts[use]
            r = dts[use] - A @ p; s2 = (w * r ** 2).sum() / max(use.sum() - 2, 1)
            rows.append(dict(ch=ch, i=i, j=j, a=p[0], dvv=-p[1], e_a=np.sqrt(Cm[0, 0] * s2), e_dvv=np.sqrt(Cm[1, 1] * s2),
                             nwin=int(use.sum()), mcc=float(ccs[use].mean())))
    print(ch, 'pairs measured:', sum(r['ch'] == ch for r in rows), flush=True)
P = pd.DataFrame(rows)
out = f.replace('stacks_', 'pairslope_').replace('.npz', f'_{T0:g}-{T1:g}')
P.to_csv(out + '_pairs.csv', index=False)
def invert(D, col, ecol):
    e = np.maximum(D[ecol].values, np.percentile(D[ecol], 5)); G = np.zeros((len(D), ng))
    G[np.arange(len(D)), D.j.values] = 1; G[np.arange(len(D)), D.i.values] = -1
    w = 1 / e; Gw = np.vstack([G * w[:, None], 1e3 * np.ones((1, ng))]); dw = np.r_[D[col].values * w, 0]
    m, *_ = np.linalg.lstsq(Gw, dw, rcond=None); res = (D[col].values - G @ m) / e
    chi2 = (res ** 2).sum() / max(len(D) - ng + 1, 1)
    C = np.linalg.pinv(Gw.T @ Gw) * chi2
    return m, np.sqrt(np.diag(C)), chi2
R = {'date': dates}
for lab, D in [('joint', P)] + [(c, P[P.ch == c]) for c in chans]:
    m, e, chi2 = invert(D, 'dvv', 'e_dvv'); R[f'dvv_{lab}'] = m * 100; R[f'err_{lab}'] = e * 100
    ma, ea, _ = invert(D, 'a', 'e_a'); R[f'shift_ms_{lab}'] = ma * 1000; R[f'shift_err_ms_{lab}'] = ea * 1000
    print(f'{lab:10s} pairs {len(D):5d}  reduced chi2 {chi2:5.2f}  dv/v std {np.std(m)*100:.3f}%  median 1-sigma {np.median(e)*100:.3f}%')
R = pd.DataFrame(R); R.to_csv(out + '_inversion.csv', index=False)
x = R.date.map(pd.Timestamp.toordinal).values; b = np.polyfit(x, R.dvv_joint, 1, w=1 / R.err_joint)
print(f'joint linear trend: {b[0]*365.25:.4f} %/yr  (over {(x[-1]-x[0])/365.25:.1f} yr)')
# figure
fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
cols = {c: cc for c, cc in zip(chans, ['tab:blue', 'tab:orange', 'tab:green'])}
for c in chans: ax[0].errorbar(R.date, R[f'dvv_{c}'], R[f'err_{c}'], fmt='.-', lw=0.6, ms=3, capsize=0, color=cols[c], alpha=0.7, label=c.replace('_', ' '))
ax[0].axhline(0, color='0.5', lw=0.5); ax[0].set_ylabel('dv/v (%)'); ax[0].legend(fontsize=8, ncol=3); ax[0].set_title('per channel (each inverted from its own 1035 pairs)', fontsize=9)
ax[1].errorbar(R.date, R.dvv_joint, R.err_joint, fmt='k.-', lw=0.8, ms=4, capsize=2)
ax[1].axhline(0, color='0.5', lw=0.5); ax[1].set_ylabel('dv/v (%)')
ax[1].set_title(f'joint inversion, all pairs of all channels ({len(P)} measurements); trend {b[0]*365.25:+.4f} %/yr', fontsize=9)
for c in chans: ax[2].plot(R.date, R[f'shift_ms_{c}'], '.-', lw=0.6, ms=3, color=cols[c], label=c.replace('_', ' '))
ax[2].axhline(0, color='0.5', lw=0.5); ax[2].set_ylabel('intercept shift (ms)'); ax[2].legend(fontsize=8, ncol=3)
ax[2].set_title('constant time shift per stack (detection-time jitter; removed from dv/v)', fontsize=9)
fig.suptitle(f'{os.path.basename(f)[7:-4]}: pairwise delay-slope dv/v (plain WLS, NOT CWIRE), window {T0:g}–{T1:g} s, sub-windows {SW:g} s / step {STEP:g} s', fontsize=10)
fig.tight_layout(); png = 'figures/' + os.path.basename(out) + '.png'; fig.savefig(png, dpi=120); print(png)
