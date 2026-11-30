"""Separation bias check on the all-pairs run: quiet-period control pairs (no big quake spanned, first event > 1 yr after
any big quake, dt < 2 yr). True dv/v should be ~0 for these, so any trend with separation is source-offset leakage.
Per coda variant, 2-4 and 1-2 Hz: median dv/v and scatter by separation bin; also loop closure by max separation.
Usage: python -I sepdiag.py DIR"""
import sys, itertools, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = sys.argv[1]
Q = pd.to_datetime(['2010-01-10 00:27', '2014-03-10 05:18', '2019-06-23 03:53', '2021-12-20 20:10', '2022-12-20 10:34', '2024-12-05 18:44'])
F = pd.read_parquet(f'{D}/pairs_fit.parquet'); F = F[F.tau == 10.0].copy()
last = pd.to_datetime([Q[Q < t].max() if (Q < t).any() else pd.Timestamp('2000-01-01') for t in F.ti]).values
F['quiet'] = (F.nq == 0) & ((F.ti.values - last) > np.timedelta64(365, 'D')) & (F.dt_d < 730)
VARS = ['dvv_coda8', 'dvv_coda15', 'dvv_coda25', 'dvv_coda8d5', 'dvv_coda8d10']
BINS = [0, 25, 50, 100, 150, 200, 300]
def rob(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    if len(v) < 5: return np.nan, np.nan, np.nan, len(v)
    md = np.median(v); mad = 1.4826 * np.median(np.abs(v - md)); return md, 1.2533 * mad / np.sqrt(len(v)), mad, len(v)
fig, ax = plt.subplots(2, 2, figsize=(14, 9))
for bi, b in enumerate(('2-4', '1-2')):
    q = F[(F.band == b) & F.quiet]; q = q.assign(sb=pd.cut(q.sep, BINS))
    print(f'=== {b} Hz quiet controls: {len(q)} pairs')
    for k, v in enumerate(VARS):
        r = [rob(g[v]) for _, g in q.groupby('sb', observed=False)]
        print(f'{v:13s} ' + '  '.join(f'{lo:>3}-{hi:<3}: {m:+.4f}±{e:.4f} sd {s:.3f} n{n}' for (lo, hi), (m, e, s, n) in zip(zip(BINS[:-1], BINS[1:]), r)))
        x = np.array([(lo + hi) / 2 for lo, hi in zip(BINS[:-1], BINS[1:])]) + k * 3
        ax[0, bi].errorbar(x, [z[0] for z in r], [z[1] for z in r], fmt='o-', label=v, ms=4)
        ax[1, bi].plot(x, [z[2] for z in r], 'o-', label=v, ms=4)
    ax[0, bi].axhline(0, color='k', lw=0.6); ax[0, bi].set_title(f'{b} Hz quiet control pairs: median dv/v vs separation (should be 0)', fontsize=9)
    ax[1, bi].set_title(f'{b} Hz: scatter (1.48 MAD) vs separation', fontsize=9); ax[1, bi].set_xlabel('source separation (m)')
    ax[0, bi].set_ylabel('dv/v (%)'); ax[1, bi].set_ylabel('scatter (%)'); ax[0, bi].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{D}/sepdiag.png', dpi=95)
# loop closure (2-4 Hz) by max separation in the triangle, all pairs (no quiet restriction needed: closure is model-free)
C = pd.read_csv('/home/seismic/LFE/data/sci/repeaters_2008_2026/clusters.csv')
g = F[F.band == '2-4'].copy(); g['fam'] = C.fixed_90.values[g.i]
for v in VARS:
    d = {(r.i, r.j): (getattr(r, v), r.sep) for r in g.itertuples()}
    out = []
    for fam, h in g.groupby('fam'):
        ev = sorted(set(h.i) | set(h.j))
        if len(ev) > 40: continue
        for a, b_, c in itertools.combinations(ev, 3):
            if (a, b_) in d and (b_, c) in d and (a, c) in d:
                x = d[(a, c)][0] - d[(a, b_)][0] - d[(b_, c)][0]
                if np.isfinite(x): out.append((x, max(d[(a, c)][1], d[(a, b_)][1], d[(b_, c)][1])))
    o = np.array(out)
    if not len(o): continue
    s = '  '.join(f'max sep<{hi}: med {np.median(o[(o[:, 1] < hi) & (o[:, 1] >= lo), 0]):+.4f} sd {1.4826 * np.median(np.abs(o[(o[:, 1] < hi) & (o[:, 1] >= lo), 0])):.4f} n{((o[:, 1] < hi) & (o[:, 1] >= lo)).sum()}'
                  for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 300)) if ((o[:, 1] < hi) & (o[:, 1] >= lo)).sum() > 5)
    print(f'closure {v:13s} {s}')
