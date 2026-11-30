#!/usr/bin/env python3
"""Joint direct-wave + coda-wave-interferometry fit for one repeat pair (one station set, 2-4 Hz windows).
Model for every window w at station s (delay in ms, from the lapse-window measurements of Fable's test, pkl):
  delay = dt0 + g_w,s . dx * f(w) + eps * t_w
    dt0  origin-time difference (one number)            dx  source offset E,N,down (3 numbers, m)
    g    3-D slowness gradient: P window -> gp, S and coda -> gs  (tt3d.npz, s/km -> ms/m)
    f    1 for P and S windows; exp(-(t - tS)/tau) in the coda (source signature fades as scattered waves forget the
         take-off direction); tau grid-searched
    eps  = -dv/v (one number): delay grows with travel time t_w (time since origin of the window centre)
Robust (Huber-like) weighted least squares; sd from residual scatter. Plots observed and fitted delay vs time per
station. Usage: python -I scripts/fig_joint_direct_coda_fit.py <pkl> <idxA> <idxB> <label> [<pkl> <idxA> <idxB> <label>]
-> figures/joint_direct_coda_fit.png"""
import sys, pickle
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
T = np.load(f'{R}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True); stas = list(T['sta'])
args = sys.argv[1:]; specs = [args[k:k + 4] for k in range(0, len(args), 4)]


def build(o, ia, tau):
    rows, d, w, meta = [], [], [], []
    for (s, bn), L in o.items():
        if bn != '2-4': continue
        k = stas.index(s)
        for (t, tl, c, dl, cc, snr) in L:
            if not (snr > 3 and cc > 0.5 and np.isfinite(dl)): continue
            if tl < -0.5:
                g, f, kind = T['gp'][ia, k], 1.0, 'P'
                if c != 0: continue
            else:
                g = T['gs'][ia, k]; f = 1.0 if tl < 3 else np.exp(-(tl - 1.5) / tau); kind = 'S' if tl < 3 else 'coda'
            rows.append(np.r_[1.0, g * f, t]); d.append(dl); w.append(cc ** 2 / (1 - cc ** 2 + 0.01)); meta.append((s, tl, kind))
    return np.array(rows), np.array(d), np.array(w), meta


def fit(G, d, w):
    ww = w.copy()
    for _ in range(8):
        sw = np.sqrt(ww); m, *_ = np.linalg.lstsq(G * sw[:, None], d * sw, rcond=None)
        r = d - G @ m; s = 1.4826 * np.median(np.abs(r)) + 1e-6
        ww = w * np.minimum(1, 1.5 * s / (np.abs(r) + 1e-9))
    sw = np.sqrt(ww); Gw = G * sw[:, None]
    cov = np.linalg.inv(Gw.T @ Gw) * np.sum(ww * r ** 2) / max(1, len(d) - G.shape[1]) * np.mean(ww) / np.mean(ww)
    return m, r, s, np.sqrt(np.diag(cov))


fig, ax = plt.subplots(len(specs), 2, figsize=(15, 5 * len(specs)), squeeze=False)
for r_, (pk, ia, ib, lab) in enumerate(specs):
    o = pickle.load(open(pk, 'rb')); ia = int(ia)
    best = None
    for tau in (2, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        G, d, w, meta = build(o, ia, tau)
        pass                                    # g [s/km] x dx [m] = ms already
        G[:, 4] = G[:, 4] * 1000.0 / 100.0      # t (s) -> eps in % gives ms: eps[%]/100 * t*1000
        m, res, s, sd = fit(G, d, w)
        if best is None or s < best[3]: best = (tau, m, res, s, sd, G, d, meta)
    tau, m, res, s, sd, G, d, meta = best
    dvv = -m[4]
    print(f'{lab}: tau {tau} s, dt0 {m[0]:.1f} ms, dx E {m[1]:.0f} N {m[2]:.0f} down {m[3]:.0f} m, dv/v = {dvv:+.4f} +- {sd[4]:.4f} %, '
          f'residual scatter {s:.1f} ms, n {len(d)}')
    a = ax[r_, 0]; b = ax[r_, 1]
    tl = np.array([x[1] for x in meta]); st_ = np.array([x[0] for x in meta])
    pred = G @ m
    for k, sname in enumerate(sorted(set(st_))):
        q = st_ == sname; col = plt.get_cmap('tab10')(k); o_ = np.argsort(tl[q])
        a.plot(tl[q], d[q] - m[0], '.', color=col, ms=4, label=sname.split('.')[1])
        a.plot(tl[q][o_], (pred[q] - m[0])[o_], '-', color=col, lw=1.2)
    a.axhline(0, color='k', lw=0.5); a.axvline(0, color='r', ls='--', lw=0.8); a.set_ylim(-120, 60)
    a.set_title(f'{lab}\nobserved (dots) and joint fit (lines), origin-time difference {m[0]:+.0f} ms removed', fontsize=9)
    a.set_xlabel('time after S (s)  [P window left of red line]'); a.set_ylabel('delay (ms)'); a.legend(fontsize=7, ncol=3)
    # what the medium term alone looks like + residuals
    b.plot(tl, res, '.', color='0.4', ms=3, label='residual after fit')
    tt = np.linspace(-10, 45, 50)
    b.plot(tt, np.zeros_like(tt), 'k-', lw=0.6)
    for e, ls in ((0.01, ':'), (0.05, '--')):
        b.plot(tt, -e / 100 * (tt + 20) * 1000, 'b' + ls, lw=1, label=f'what a {e}% speed-up looks like (approx.)')
        b.plot(tt, e / 100 * (tt + 20) * 1000, 'r' + ls, lw=1, label=f'what a {e}% slow-down looks like (approx.)')
    b.set_ylim(-40, 40); b.set_xlabel('time after S (s)'); b.set_ylabel('ms')
    b.set_title(f'fitted dv/v = {dvv:+.4f} ± {sd[4]:.4f} %   (source offset {np.hypot(m[1], m[2]):.0f} m horiz., coda fade time {tau} s)', fontsize=9)
    b.legend(fontsize=7, loc='lower left')
fig.suptitle('One fit per pair: origin time + source offset (from direct P, S) + dv/v (from the growth of delay through P, S and coda)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/figures/joint_direct_coda_fit.png', dpi=110)
