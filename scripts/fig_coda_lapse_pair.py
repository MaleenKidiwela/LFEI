#!/usr/bin/env python3
"""Direct + scattered illumination for a repeat pair: delay and waveform similarity vs time after S.
Input: lapse-window measurements from Fable's test (scratchpad fable_ideas/coda_<i>_<j>.pkl: per (station, band) list of
(t after origin, t after predicted S, comp, delay_ms incl. origin, cc, snr)); 2-4 Hz delays shown (snr>3, cc>0.5),
minus the origin-time difference (dt0 from the direct-wave source fit, or median P-window delay if not given).
Usage: python -I scripts/fig_coda_lapse_pair.py <pklA> <dt0A or nan> <labelA> <pklB> <dt0B or nan> <labelB>
-> figures/coda_lapse_pairs.png"""
import sys, pickle
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
specs = [(sys.argv[1], float(sys.argv[2]), sys.argv[3]), (sys.argv[4], float(sys.argv[5]), sys.argv[6])]
fig, ax = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
edges = np.array([-12, -0.5, 3, 8, 15, 25, 45])
for r_, (pk, dt0, lab) in enumerate(specs):
    o = pickle.load(open(pk, 'rb'))
    stas = sorted({s for s, b in o})
    if not np.isfinite(dt0):
        v = [x[3] for s in stas for x in o.get((s, '2-4'), []) if x[1] < -0.5 and x[5] > 3 and x[4] > 0.5 and np.isfinite(x[3])]
        dt0 = float(np.median(v))
    a, b = ax[r_]
    allx, ally = [], []
    for k, s in enumerate(stas):
        q = np.array(o.get((s, '2-4'), []))
        if not len(q): continue
        m = (q[:, 5] > 3) & (q[:, 4] > 0.5) & np.isfinite(q[:, 3])
        a.plot(q[m, 1], q[m, 3] - dt0, '.', ms=4, color=plt.get_cmap('tab10')(k), label=s.split('.')[1])
        allx += list(q[m, 1]); ally += list(q[m, 3] - dt0)
    allx, ally = np.array(allx), np.array(ally)
    mid, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        w = (allx >= lo) & (allx < hi)
        if w.sum() >= 3: mid.append((lo + hi) / 2); med.append(np.median(ally[w]))
    a.plot(mid, med, 'k-o', lw=2, ms=6, label='median')
    a.axhline(0, color='k', lw=0.6); a.axvline(0, color='r', lw=0.8, ls='--'); a.set_ylim(-120, 60)
    a.set_ylabel(f'delay - origin-time difference ({dt0:+.0f} ms) [ms]')
    a.set_title(f'{lab}: 2-4 Hz delay vs time after S', fontsize=10); a.legend(fontsize=7, ncol=4, loc='lower right')
    for bn, c in (('1-2', '#1f6fb4'), ('2-4', '#3a9e4f'), ('4-8', '#d1495b')):
        xs, cs = [], []
        for s in stas:
            q = np.array(o.get((s, bn), []))
            if len(q): m = q[:, 5] > 3; xs += list(q[m, 1]); cs += list(q[m, 4])
        xs, cs = np.array(xs), np.array(cs)
        b.plot(xs, cs, '.', ms=2, color=c, alpha=0.3)
        mid, med = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            w = (xs >= lo) & (xs < hi)
            if w.sum() >= 3: mid.append((lo + hi) / 2); med.append(np.median(cs[w]))
        b.plot(mid, med, '-o', color=c, lw=2, label=f'{bn} Hz')
    b.axvline(0, color='r', lw=0.8, ls='--'); b.set_ylim(0, 1.02); b.set_ylabel('waveform similarity (CC)')
    b.set_title(f'{lab}: similarity vs time after S', fontsize=10); b.legend(fontsize=8)
for x in ax[1]: x.set_xlabel('time after predicted S (s)   [left of red line = P window]')
fig.suptitle('Direct waves (left of 0) see the source offset; late coda (scattered waves) forgets it and returns to the origin-time difference', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/figures/coda_lapse_pairs.png', dpi=110)
print('ok')
