"""Corrected recovery figure (Fable review 2026-11-28): model-free only, 2024 M7.0.
Pairs spanning ONLY the 2024 M7.0; bins in days after the quake of the second event; errors = bootstrap over SECOND EVENTS
(pairs share events, so pair-level errors are 2-2.5x too small); labels = pairs / distinct second events.
The fitted relaxation model is not shown: its healing time is not resolved (synthetic recovery test) and its day-1 drop is an
extrapolation."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'
MF = pd.read_parquet(f'{D}/recovery_modelfree.parquet'); x = MF[MF.quake == '2024 M7.0'].copy()
rng = np.random.default_rng(0)
fig, a = plt.subplots(figsize=(10, 6))
a.scatter(x.dt_after, x.dvv, s=4, alpha=0.15, color='0.4', label='one pair at one station')
bins = [0.05, 1, 38, 81, 168, 351, 730]; out = []
for lo, hi in zip(bins[:-1], bins[1:]):
    q = x[(x.dt_after >= lo) & (x.dt_after < hi)]
    if len(q) < 5: continue
    ev = q.j.unique(); md = q.dvv.median()
    bs = [np.median(np.concatenate([q[q.j == e].dvv.values for e in rng.choice(ev, len(ev))])) for _ in range(1000)]
    out.append((np.sqrt(lo * hi), md, np.std(bs), len(q), len(ev)))
o = np.array(out)
a.errorbar(o[:, 0], o[:, 1], o[:, 2], fmt='ko-', ms=7, lw=1.5, capsize=3, label='median ± bootstrap over events')
for xx, m, s, n, ne in out: a.annotate(f'{int(n)} pairs\n{int(ne)} events', (xx, m - s - 0.004), fontsize=7, ha='center', va='top')
a.set_xscale('log'); a.axhline(0, color='k', lw=0.6); a.set_ylim(-0.08, 0.04); a.set_xlim(0.05, 1500)
a.axhspan(0.005, 0.012, color='#9ecae1', alpha=0.5, label='same measurement at random dates (null): +0.005..+0.012')
a.set_xlabel('days after the 2024 M7.0 of the second event in the pair'); a.set_ylabel('dv/v (%)  + = faster')
a.set_title('Pairs spanning only the 2024 M7.0 (Cape-area families, < 100 m, coda 2-4 Hz)\n'
            'slower after the quake (real); recovery trend +0.016 ± 0.008 %/decade within family+station (~2 sigma); healing time not resolved', fontsize=9)
a.legend(fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(f'{R}/figures/recovery_after_quakes.png', dpi=100)
for r in out: print('bin %.1f d: median %+.4f ± %.4f  (%d pairs, %d events)' % r)
