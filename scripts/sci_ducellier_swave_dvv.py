#!/usr/bin/env python
"""dv/v from the S-wave of time-lapse LFE stacks at one station, all channels combined.
Per channel: x10 upsampling; S = reference (all-stack mean) envelope max in 12-18 s; each stack aligned on S to the reference in
[S-0.5, S+2.5] s (+-0.2 s, sub-sample) -> removes catalogue detection-time jitter; then stretching ABOUT S in the window
tau = t - S in [TAU0, T1 - S]: x(tau) vs ref(tau (1+eps)), eps grid +-2 % / 0.01 % (+ parabolic). eps = dv/v (positive = faster).
Joint estimate: eps maximising the MEAN cc over channels. Per-channel eps for consistency; Weaver et al. (2011) 1-sigma per channel.
Usage: python -I scripts/sci_ducellier_swave_dvv.py <stacks.npz> [T1=20] [TAU0=0.5] [T0=0]"""
import sys, os
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import hilbert, resample_poly
f = sys.argv[1]; T1s = sys.argv[2] if len(sys.argv) > 2 else '20'; REL = T1s.startswith('+'); T1 = float(T1s); TAU0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
T0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0   # optional absolute window start (s after detection)
JOINT = len(sys.argv) > 6 and sys.argv[6] == 'joint'   # fit shift and stretch jointly on the coda window [S+TAU0, end] (no separate alignment on S)
STA = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != '-' else None   # optional: only this station's channels (from an _ALL npz)
Z = np.load(f); sr = float(Z['fs']); dates = pd.to_datetime(Z['dates'], format='mixed'); UP = max(1, int(round(200 / sr))); srU = sr * UP   # ~200 Hz after upsampling
chans = [k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n') and not k.startswith('S_') and (STA is None or k.split('_')[0] == STA)]; ng = len(dates)
EPS = np.arange(-0.02, 0.02 + 1e-12, 0.0001)
def peak(y, k):
    if 0 < k < len(y) - 1:
        a, b, c = y[k - 1:k + 2]; d = a - 2 * b + c
        return (0.5 * (a - c) / d if d != 0 else 0.0), b - 0.25 * (a - c) * (0.5 * (a - c) / d if d != 0 else 0.0)
    return 0.0, y[k]
G0 = int(os.path.basename(f).split('_G')[1].split('_')[0]); NMIN = max(1, int(np.ceil(0.7 * G0)))   # stacks need >= 70 % of G events on this channel
chans = [c for c in chans if (Z[c + '_n'] >= NMIN).sum() >= 3]
KEEP = os.environ.get('SWAVE_KEEP')          # optional channel allow-list: csv with family, chan, cc_window; keep cc_window >= SWAVE_KEEP_MIN
if KEEP:
    import re as _re
    _m = _re.search(r'shelly(\d+)_', os.path.basename(f)); _K = pd.read_csv(KEEP)
    _ok = set(_K[(_K.family == int(_m.group(1))) & (_K.cc_window >= float(os.environ.get('SWAVE_KEEP_MIN', 0.6)))].chan)
    chans = [c for c in chans if c in _ok]
if not chans: print('no usable channels'); sys.exit()
CC, out, info = {}, {}, []
SPICK = {}
for st_ in sorted({c.split('_')[0] for c in chans}):
    cs = [c for c in chans if c.split('_')[0] == st_]; e_ = 0
    for c in cs:
        Xc = Z[c].astype(float); okc = Z[c + '_n'] >= NMIN; Xc = Xc / (Xc.std(1, keepdims=True) + 1e-20); rc = Xc[okc].mean(0)
        en = np.convolve(np.abs(hilbert(rc)), np.ones(int(sr / 2)) / (sr / 2), mode='same'); e_ = e_ + en / en.max()
    tt_ = np.arange(len(e_)) / sr; sel_ = (tt_ > 3) & (tt_ < tt_[-1] - 7)
    SPICK[st_] = float(Z[f'S_{st_}']) if f'S_{st_}' in Z.files else tt_[sel_][np.argmax(e_[sel_])]; print(f'S pick {st_}: {SPICK[st_]:.2f} s', flush=True)
for ch in chans:
    X = Z[ch].astype(float); ok = Z[ch + '_n'] >= NMIN; X = X / (X.std(1, keepdims=True) + 1e-20)
    t = np.arange(X.shape[1]) / sr; ref = X[ok].mean(0)
    S = SPICK[ch.split('_')[0]]   # one S per station
    tU = np.arange(X.shape[1] * UP) / srU; refU = resample_poly(ref, UP, 1); tau = tU - S
    sw = (tU >= S - 0.5) & (tU <= S + 2.5); i0 = np.where(sw)[0]; ML = int(0.2 * srU)
    win = (tau >= TAU0) & ((tau <= T1) if REL else (tU <= T1)) & (tU >= T0) & (tU <= tU[-1] - 1.0); tw = tau[win]
    R = np.array([np.interp(tw * (1 + e), tau, refU) for e in EPS]); R -= R.mean(1, keepdims=True); R /= np.linalg.norm(R, axis=1, keepdims=True)
    C = np.full((ng, len(EPS)), np.nan); lag = np.full(ng, np.nan); EJ = np.full(ng, np.nan)
    r0 = refU[sw] - refU[sw].mean()
    if JOINT:
        jw = (tau >= TAU0) & ((tau <= T1) if REL else (tU <= T1)) & (tU <= tU[-1] - 1.0); tj = tau[jw]; ij = np.where(jw)[0]
        RJ = np.array([np.interp(tj * (1 + e), tau, refU) for e in EPS]); RJ -= RJ.mean(1, keepdims=True); RJ /= np.linalg.norm(RJ, axis=1, keepdims=True)
        Ls = np.arange(-ML, ML + 1)
    for g in np.where(ok)[0]:
        xU = resample_poly(X[g], UP, 1)
        if JOINT:   # cc(eps, shift): stack sampled at tau + shift vs reference stretched about S
            XS = xU[ij[None, :] + Ls[:, None]]; XS = XS - XS.mean(1, keepdims=True); XS /= np.linalg.norm(XS, axis=1, keepdims=True) + 1e-20
            C2 = RJ @ XS.T; ke, kl = np.unravel_index(np.argmax(C2), C2.shape)
            if kl in (0, len(Ls) - 1) or ke in (0, len(EPS) - 1):   # shift or stretch at the search edge -> reject
                continue
            # 2-D quadratic fit on the 3x3 neighbourhood -> sub-sample (eps, shift)
            zz = C2[ke - 1:ke + 2, kl - 1:kl + 2]; yy, xx = np.mgrid[-1:2, -1:2]
            Aq = np.c_[np.ones(9), xx.ravel(), yy.ravel(), xx.ravel() ** 2, xx.ravel() * yy.ravel(), yy.ravel() ** 2]
            cq = np.linalg.lstsq(Aq, zz.ravel(), rcond=None)[0]; H = np.array([[2 * cq[3], cq[4]], [cq[4], 2 * cq[5]]])
            dxy = np.linalg.solve(H, -cq[1:3]) if np.linalg.det(H) > 0 and H[0, 0] < 0 else np.zeros(2)
            dxy = np.clip(dxy, -1, 1)
            lag[g] = (Ls[kl] + dxy[0]) / srU; EJ[g] = EPS[ke] + dxy[1] * (EPS[1] - EPS[0])
            C[g] = C2[:, kl]
            continue
        cc = np.array([(lambda c: r0 @ c / (np.linalg.norm(r0) * np.linalg.norm(c) + 1e-20))(xU[i0 + L] - xU[i0 + L].mean()) for L in range(-ML, ML + 1)])
        k = int(np.argmax(cc)); fr, _ = peak(cc, k); lag[g] = (k - ML + fr) / srU
        xa = np.interp(tU + lag[g], tU, xU)[win]; xa = xa - xa.mean(); xa /= np.linalg.norm(xa) + 1e-20
        C[g] = R @ xa
    CC[ch] = C
    k = np.nanargmax(np.nan_to_num(C, nan=-9), axis=1); e = np.full(ng, np.nan); c = np.full(ng, np.nan)
    for g in np.where(ok)[0]:
        fr, c[g] = peak(C[g], k[g]); e[g] = EPS[k[g]] + fr * (EPS[1] - EPS[0])
        if k[g] in (0, len(EPS) - 1): c[g] = np.nan
        if JOINT: e[g] = EJ[g]
    # Weaver et al. 2011: rms(eps) = sqrt(1-X^2)/(2X) * sqrt(6 sqrt(pi/2) T / (wc^2 (t2^3 - t1^3)))
    spec = np.abs(np.fft.rfft(refU[win])) ** 2; fr_ = np.fft.rfftfreq(win.sum(), 1 / srU); fc = np.sqrt((spec * fr_ ** 2).sum() / spec.sum())
    Tp = 1 / fc; t1, t2 = tw[0], tw[-1]
    lever = (t2 - t1) ** 3 / 4 if JOINT else (t2 ** 3 - t1 ** 3)   # with a free shift the lever arm is the spread about the window centre
    werr = np.sqrt(1 - np.clip(c, 0, 0.999) ** 2) / (2 * np.clip(c, 1e-3, 1)) * np.sqrt(6 * np.sqrt(np.pi / 2) * Tp / ((2 * np.pi * fc) ** 2 * lever))
    out[ch + '_dvv_pct'] = e * 100; out[ch + '_cc'] = c; out[ch + '_err_pct'] = werr * 100; out[ch + '_Sshift_ms'] = lag * 1e3
    info.append(f'{ch.split("_")[1]}: S {S:.2f} s, window {tU[win][0]:.1f}–{tU[win][-1]:.1f} s, fc {fc:.1f} Hz')
    print(info[-1], f' median cc {np.nanmedian(c):.2f}  median Weaver 1σ {np.nanmedian(werr) * 100:.3f}%  dv/v std {np.nanstd(e) * 100:.3f}%', flush=True)
# combine channels: cc-weighted mean of per-channel dv/v (Clements & Denolle), weights = cc (>0) per stack
Ev = np.array([out[c + '_dvv_pct'] for c in chans]); Wc = np.array([np.clip(out[c + '_cc'], 0, None) for c in chans])
Wc = np.where(np.isfinite(Ev) & np.isfinite(Wc), Wc, 0.0); Ev0 = np.nan_to_num(Ev)
ws = Wc.sum(0); ej = np.where(ws > 0, (Wc * Ev0).sum(0) / np.where(ws > 0, ws, 1), np.nan) / 100
cj = np.where(ws > 0, (Wc * Wc).sum(0) / np.where(ws > 0, ws, 1), np.nan)   # cc-weighted mean cc
D = pd.DataFrame(dict(date=dates, dvv_joint_pct=ej * 100, cc_joint=cj, **out))
errj = np.sqrt(1 / np.nansum([1 / D[c + '_err_pct'] ** 2 for c in chans], axis=0)) if len(chans) > 1 else D[chans[0] + '_err_pct'].values
D['err_joint_pct'] = errj
base = f.replace('stacks_', 'swave_dvv_').replace('.npz', (f'_T{T0:g}-{T1:g}' if T0 > 0 else (f'_tau{TAU0:g}-{T1:g}' if REL else f'_T{T1:g}')) + ('_joint' if JOINT else '') + (f'_{STA}' if STA else ''))
if os.environ.get('SWAVE_OUTDIR'):   # alternative output directory (e.g. all-channel S timing without the coda cut)
    os.makedirs(os.environ['SWAVE_OUTDIR'], exist_ok=True); base = os.path.join(os.environ['SWAVE_OUTDIR'], os.path.basename(base))
D.to_csv(base + '.csv', index=False)
y = (D.date - D.date.iloc[0]).dt.days / 365.25; okj = np.isfinite(D.dvv_joint_pct)
tr = np.polyfit(y[okj], D.dvv_joint_pct[okj], 1)[0]
G = G0; mov = '_moving' in f
nind = okj.sum() / G if mov else okj.sum()
rng = np.random.default_rng(0); idx = np.where(okj)[0]
if mov:   # block bootstrap with blocks of G stacks (independent sets of events)
    blocks = [idx[i:i + G] for i in range(0, len(idx), G)]
    bt = [np.polyfit(y[np.concatenate(s)], D.dvv_joint_pct[np.concatenate(s)], 1)[0] for s in ([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))] for _ in range(2000))]
else:
    bt = [np.polyfit(y[s], D.dvv_joint_pct[s], 1)[0] for s in (rng.choice(idx, len(idx)) for _ in range(2000))]
print(f'joint: median cc {np.nanmedian(cj):.2f}  dv/v std {np.nanstd(ej) * 100:.3f}%  median Weaver-combined 1σ {np.nanmedian(errj):.3f}%  '
      f'trend {tr:+.4f} ± {np.std(bt):.4f} %/yr (block bootstrap)  ~{nind:.0f} independent stacks')
import json; json.dump(dict(station=STA, chans=chans, trend_pct_yr=float(tr), trend_err_pct_yr=float(np.std(bt)), std_pct=float(np.nanstd(ej) * 100),
          median_cc=float(np.nanmedian(cj)), weaver_pct=float(np.nanmedian(errj)), n_indep=float(nind)), open(base + '_summary.json', 'w'))
if len(chans) > 1: cr = pd.DataFrame({c: D[c + '_dvv_pct'] for c in chans}).corr().values; print('inter-channel corr of dv/v:', cr[np.triu_indices(len(chans), 1)].round(2))
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 2, 0.8]))
for c, col in zip(chans, ['tab:blue', 'tab:orange', 'tab:green']):
    ax[0].plot(D.date, D[c + '_dvv_pct'], '-', lw=0.7, color=col, label=c.replace('_', ' '))
ax[0].axhline(0, color='0.5', lw=0.5); ax[0].set_ylabel('dv/v (%)'); ax[0].legend(fontsize=7, ncol=3); ax[0].set_title('each channel', fontsize=9)
ax[1].fill_between(D.date, D.dvv_joint_pct - 2 * errj, D.dvv_joint_pct + 2 * errj, color='0.85', label='±2σ (Weaver, channels combined)')
ax[1].plot(D.date, D.dvv_joint_pct, 'k-', lw=1, label='channels combined (cc-weighted mean)')
ax[1].axhline(0, color='0.5', lw=0.5); ax[1].set_ylabel('dv/v (%)'); ax[1].legend(fontsize=7)
ax[1].set_title(f'combined dv/v (cc-weighted mean of channels); trend {tr:+.4f} ± {np.std(bt):.4f} %/yr' + (f'; moving stacks: ~1 in {G} points independent' if mov else ''), fontsize=9)
ax[2].plot(D.date, D.cc_joint, 'k-', lw=0.7); ax[2].set_ylabel('cc (weighted)'); ax[2].set_ylim(0, 1)
fig.suptitle(f'{os.path.basename(f)[7:-4]}: S-wave dv/v (' + ('shift+stretch fitted jointly, stretch about S' if JOINT else 'aligned on S, stretched about S') + ')\n' + '; '.join(info), fontsize=8.5)
fig.tight_layout(); png = (base if os.environ.get('SWAVE_OUTDIR') else 'figures/' + os.path.basename(base)) + '.png'; fig.savefig(png, dpi=120); print(png)
