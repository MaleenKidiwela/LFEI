#!/usr/bin/env python
"""Coherence of the dv/v window across time for every Shelly family and channel: mean over the window [A, B] s after the S pick of the
median (over bin stacks) cc between each bin stack and the all-time stack in sliding 1-s windows (no shift/stretch).
Usage: python -I scripts/sci_shelly_window_coherence.py [BINS=60] [A=3] [B=7]  -> data/sci/ducellier/timelapse/window_coherence_bins<B>_<A>-<B>.csv"""
import sys
import numpy as np, pandas as pd
BN = int(sys.argv[1]) if len(sys.argv) > 1 else 60; A = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0; Bw = float(sys.argv[3]) if len(sys.argv) > 3 else 7.0
rows = []
for F in range(1, 28):
    import os; SUF = os.environ.get('STACK_SUFFIX', '')
    Z = np.load(f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G10_bins{BN}_ALL{SUF}.npz'); sr = float(Z['fs']); hw = int(0.5 * sr)
    for c in sorted(k for k in Z.files if k not in ('dates', 'fs') and not k.endswith('_n') and not k.startswith('S_')):
        ok = Z[c + '_n'] >= 7
        if ok.sum() < 10: continue
        X = Z[c].astype(float)[ok]; X = X / (X.std(1, keepdims=True) + 1e-20); R = X.mean(0); S = float(Z[f'S_{c.split("_")[0]}'])
        t = np.arange(X.shape[1]) / sr - S; cc = []
        for tc in np.arange(A + 0.5, Bw - 0.5 + 1e-6, 0.25):
            i = np.argmin(np.abs(t - tc)); a = X[:, i - hw:i + hw]; r = R[i - hw:i + hw]
            if a.shape[1] < 2 * hw: continue
            a = a - a.mean(1, keepdims=True); r = r - r.mean()
            cc.append(np.median(a @ r / (np.linalg.norm(a, axis=1) * np.linalg.norm(r) + 1e-20)))
        rows.append(dict(family=F, chan=c, n_bins=int(ok.sum()), cc_window=float(np.mean(cc)) if cc else np.nan))
    print(F, flush=True)
D = pd.DataFrame(rows); import os; out = f'data/sci/ducellier/timelapse/window_coherence_bins{BN}_{A:g}-{Bw:g}' + os.environ.get('STACK_SUFFIX', '') + '.csv'; D.to_csv(out, index=False)
print(out, len(D), 'channels; kept (cc>=0.6):', (D.cc_window >= 0.6).sum())
