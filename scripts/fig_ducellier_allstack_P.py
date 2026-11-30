#!/usr/bin/env python
"""All-event stack (every de-duplicated event, strength >= 2) per channel for one family, to check whether P is visible.
Marks the station S pick (summed envelope) and the expected P time S - (S-P) with Vp/Vs=1.75 from the S pick (tP = tS - (tS - t0)(1 - 1/1.75)
is unknown without origin time, so instead we show the envelope and its noise level and let the eye judge).
Usage: python -I scripts/fig_ducellier_allstack_P.py <stacks_*_ALL.npz>"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import hilbert
Z = np.load(sys.argv[1]); sr = float(Z['fs'])
ch = sorted([k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n')], key=lambda k: (k.split('_')[0], k[-1]))
# S pick exactly as sci_ducellier_swave_dvv.py: one per station, max of summed normalised 0.5-s-smoothed envelopes, 3 s < t < end-7 s
SP = {}
for st_ in sorted({c.split('_')[0] for c in ch}):
    e_ = 0
    for c in [c for c in ch if c.split('_')[0] == st_]:
        Xc = Z[c].astype(float); okc = Z[c + '_n'] > 0; Xc = Xc / (Xc.std(1, keepdims=True) + 1e-20); rc = Xc[okc].mean(0)
        en = np.convolve(np.abs(hilbert(rc)), np.ones(int(sr / 2)) / (sr / 2), mode='same'); e_ = e_ + en / en.max()
    tt_ = np.arange(len(e_)) / sr; sel_ = (tt_ > 3) & (tt_ < tt_[-1] - 7); SP[st_] = tt_[sel_][np.argmax(e_[sel_])]
print({k: round(v, 2) for k, v in SP.items()})
fig, ax = plt.subplots(figsize=(12, 0.42 * len(ch) + 1.5)); rows = []
for i, k in enumerate(ch):
    X = Z[k].astype(float); ok = Z[k + '_n'] > 0; X = X / (X.std(1, keepdims=True) + 1e-20); s = X[ok].sum(0); t = np.arange(len(s)) / sr
    env = np.convolve(np.abs(hilbert(s)), np.ones(int(sr / 2)) / (sr / 2), mode='same')
    ax.plot(t, -i + 0.42 * s / np.abs(s).max(), 'k-', lw=0.5); ax.plot(t, -i + 0.42 * env / env.max(), 'r-', lw=0.6, alpha=0.6)
    S_ = SP[k.split('_')[0]]; ax.plot([S_, S_], [-i - 0.4, -i + 0.4], 'b-', lw=1.5); ax.fill_between([S_ + 0.5, S_ + 5.5], -i - 0.4, -i + 0.4, color='tab:blue', alpha=0.12, lw=0)
    ax.text(-0.5, -i, f'{k.replace("_", " ")} (n={int(Z[k + "_n"].sum())})', ha='right', va='center', fontsize=7, family='monospace')
ax.set_yticks([]); ax.set_xlim(-6, t[-1]); ax.set_xlabel('time after detection (s)')
ax.set_title(f'{os.path.basename(sys.argv[1])[7:-4]}: stack of all events per channel (black), envelope (red); blue line = S pick used for dv/v, blue band = dv/v window S+0.5..S+5.5 s', fontsize=9)
fig.tight_layout(); out = 'figures/' + os.path.basename(sys.argv[1]).replace('stacks_', 'allstack_').replace('.npz', '.png'); fig.savefig(out, dpi=120); print(out)
