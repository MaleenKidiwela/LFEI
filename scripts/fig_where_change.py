"""Figure for sci_where_change.py + sci_step_recovery.py -> figures/where_change_2024.png
(a) level A: per-family gain in held-out station-contrast loss vs A0 for each model (2024), random-date null dates and
    size-matched 2024 subsamples; (b) map of station terms (A1); (c) station term vs ShakeMap PGV; (d) level B gains;
(e) synthetic recovery test table; (f) station step (post events before 2025-06) vs later recovery rate (no shared events)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
R = '/home/seismic/LFE'; O = f'{R}/data/sci/where_change'
# three versions: BG on (leaky upper bound), BG off all spans (lower bound), BG off pre & post <= 365 d (cleanest)
V = {'on': '', 'off': '_nobg', 'short': '_nobg_short365', 'post180': '_nobg_post180'}
AV = {k: pd.read_parquet(f'{O}/scores_A{v}.parquet') for k, v in V.items()}; BV = {k: pd.read_parquet(f'{O}/scores_B{v}.parquet') for k, v in V.items()}
A, B = AV['off'], BV['off']; T = pd.read_csv(f'{O}/terms_real_nobg_short365.csv'); T = T[T.a_A1.abs() > 1e-6]   # stations without 2024 data have a = 0 exactly
M = pd.read_csv(f'{O}/step_recovery_main_stations.csv', index_col=0)
MODA = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7']
LAB = {'A1': 'station terms', 'A2': 'PGV slope', 'A3': 'borehole', 'A4': 'seasonal amp', 'A5': 'station + path cells', 'A6': 'path cells only', 'A7': 'PGV+bh+seas'}
def g(ds, ref, m, T_=A):
    x = T_[T_.ds == ds]; v = (x[ref] - x[m]).values; return v.mean(), v.std(ddof=1) / np.sqrt(len(v))
nulls = sorted(d for d in A.ds.unique() if d.startswith('null_')); recs = sorted(d for d in A.ds.unique() if d.startswith('recov_'))
fig = plt.figure(figsize=(20, 12))
a = fig.add_axes([0.04, 0.55, 0.42, 0.38])
for k, m in enumerate(MODA):
    for off, v, col, lab in ((-0.27, 'on', '#bbbbbb', 'background-corrected (leaky, upper bound)'), (-0.09, 'off', 'k', 'uncorrected, all spans (lower bound)'),
                             (0.09, 'post180', '#d6604d', 'uncorrected, post event <= 180 d'), (0.27, 'short', '#2166ac', 'uncorrected, pre & post <= 365 d')):
        x = AV[v]; mu, se = g('real', 'A0', m, x); a.errorbar(k + off, mu, 2 * se, fmt='o', color=col, ms=6, capsize=3, label=lab if k == 0 else None)
        nu = [g(d, 'A0', m, x)[0] for d in x.ds.unique() if d.startswith('null_')]
        if nu: a.plot([k + off - 0.06, k + off + 0.06], [max(nu)] * 2, color=col, lw=2.5, alpha=0.6, label='largest random-date null (same version)' if (k == 0 and v == 'off') else None)
a.axhline(0, color='k', lw=0.6); a.set_xticks(range(len(MODA))); a.set_xticklabels([f'{m}\n{LAB[m]}' for m in MODA], fontsize=8)
a.set_ylabel('gain in held-out contrast loss vs A0 (per family)'); a.legend(fontsize=7, loc='upper right')
a.set_title('(a) Level A: do station / path terms predict how stations differ within a LEFT-OUT family? (+-2 se; bar = largest null date)', fontsize=9)
b = fig.add_axes([0.50, 0.55, 0.22, 0.38]); coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
for _, cg in coast.groupby('seg'): b.plot(cg.lon, cg.lat, color='0.4', lw=0.7)
sc = b.scatter(T.lon, T.lat, c=T.a_A1, cmap='RdBu', vmin=-0.06, vmax=0.06, s=70, marker='^', edgecolor='k')
for r in T[np.abs(T.a_A1) > 0.025].itertuples(): b.annotate(r.sta.split('.')[1], (r.lon, r.lat), fontsize=6, xytext=(3, 3), textcoords='offset points')
b.plot(-125.022, 40.374, 'y*', ms=15, mec='k'); b.set_xlim(-125.3, -122.9); b.set_ylim(39.5, 41.4); b.set_aspect(1 / np.cos(np.radians(40.3)))
plt.colorbar(sc, ax=b, shrink=0.6, label='station term (%), red = slower than other stations'); b.set_title('(b) 2024 station terms (A1, uncorrected, pre & post <= 365 d)', fontsize=9)
c = fig.add_axes([0.78, 0.55, 0.2, 0.38])
for bh, mk in ((0, 'o'), (1, 's')):
    x = T[T.borehole == bh]; c.scatter(x.pgv, x.a_A1, marker=mk, c='k' if bh else 'w', edgecolor='k', label='borehole (PB)' if bh else 'surface')
c.set_xscale('log'); c.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); c.set_xticks([3, 10, 30, 60]); c.axhline(0, color='k', lw=0.6); c.set_xlabel('ShakeMap PGV 2024 M7.0 (cm/s)'); c.set_ylabel('station term (%)'); c.legend(fontsize=8)
c.set_title(f'(c) station term vs shaking: rank corr {T.a_A1.rank().corr(T.pgv.rank()):+.2f}', fontsize=9)
d = fig.add_axes([0.04, 0.06, 0.25, 0.38])
for k, (ref, m) in enumerate((('B0', 'B1'), ('B0', 'B3'), ('B1', 'B2'))):
    for off, v, col in ((-0.15, 'off', 'k'), (0, 'short', '#2166ac'), (0.15, 'on', '#bbbbbb')):
        mu, se = g('real', ref, m, BV[v]); d.errorbar(k + off, mu, 2 * se, fmt='o', color=col, capsize=3, label={'off': 'uncorrected', 'short': 'uncorrected short', 'on': 'corrected'}[v] if k == 0 else None)
    nv = [g(x, ref, m, B)[0] for x in nulls]; d.scatter(np.full(len(nv), k + 0.3), nv, color='0.5', s=12)
d.set_ylim(-1.5, 1.0); d.axhline(0, color='k', lw=0.6); d.set_xticks(range(3)); d.set_xticklabels(['B1 timing\nvs B0', 'B3 source region\nvs B0', 'B2 region (+timing)\nvs B1'], fontsize=8)
d.legend(fontsize=7, title='2024 data set', title_fontsize=7); d.set_ylabel('gain in log predictive score (per family)')
d.set_title('(d) Level B: does the family-mean step depend on source region\nor event timing? (43 families; LOW POWER)', fontsize=9)
e = fig.add_axes([0.32, 0.06, 0.3, 0.38]); e.axis('off'); lines = ['(e) synthetic recovery tests (uncorrected, all spans): fraction of 50 realisations', '    where the model is preferred (gain > 2 se)', '',
    f'{"signal":<6}' + ''.join(f'{h:>8}' for h in ('A1>A0', 'A2>A0', 'A5>A1', 'A6>A0', 'B1>B0', 'B2>B1', 'B3>B0'))]
for k in ['S0', 'S1', 'S1h', 'S2', 'S3', 'S4', 'S5']:
    ds = [x for x in A.ds.unique() if x.startswith(f'syn_{k}_')]; row = f'{k:<6}'
    for ref, m, TT_ in (('A0', 'A1', A), ('A0', 'A2', A), ('A1', 'A5', A), ('A0', 'A6', A), ('B0', 'B1', B), ('B1', 'B2', B), ('B0', 'B3', B)):
        row += f'{np.mean([(lambda v: v.mean() > 2 * v.std(ddof=1) / np.sqrt(len(v)))((TT_[TT_.ds == x][ref] - TT_[TT_.ds == x][m]).values) for x in ds]):8.2f}'
    lines.append(row)
lines += ['', 'S0 none; S1 station terms (as fitted); S1h half; S2 source region', '(-0.02, near -0.05); S3 uniform -0.02; S4 path cells only;',
          'S5 uniform with log-time recovery (real event timing)']
e.text(0, 1, '\n'.join(lines), family='monospace', fontsize=8, va='top')
f = fig.add_axes([0.68, 0.06, 0.3, 0.38])
f.scatter(M.median_s, M.median_r, s=20 + 3 * M.size_s, c='k', alpha=0.7)
for s_, r in M.iterrows(): f.annotate(s_.split('.')[1], (r.median_s, r.median_r), fontsize=6, xytext=(3, 2), textcoords='offset points')
f.axhline(0, color='k', lw=0.6); f.axvline(0, color='k', lw=0.6)
f.set_xlabel('2024 station step, post events before 2025-06 (%)'); f.set_ylabel('recovery rate, pairs starting after 2025-06 (%/yr)')
f.set_title(f'(f) step vs later recovery, no shared events: rank corr {M.median_s.rank().corr(M.median_r.rank()):+.2f} ({len(M)} stations)\n'
            'family-block bootstrap 95 % [-0.74, +0.24] -> suggestive only', fontsize=9)
fig.suptitle('Where does the 2024 M7.0 change live? Competing models scored by leaving out whole families (coda 2-4 Hz, pairs < 100 m)', fontsize=12)
fig.savefig(f'{R}/figures/where_change_2024.png', dpi=90)
