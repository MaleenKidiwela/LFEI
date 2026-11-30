"""Figures for sci_creep.py (tag from argv, default _fixed_90_uniform) -> figures/creep_between_quakes.png, figures/creep_quakes_map.png
(1) between-quake relative slip rate per region (level-normalised obs / constant-rate expectation per year, family-bootstrap 95 %,
    constant-rate band), depth split for CapeOff and Petrolia, repeats per 100 background events;
(2) windows around the 8 quakes vs the random-date null; map + depth section of families with the 1992 M7.2 box; 2024 afterslip."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; O = f'{R}/data/sci/continuous_creep'; TAG = sys.argv[1] if len(sys.argv) > 1 else '_fixed_90_uniform'
S = pd.read_csv(f'{O}/creep_series{TAG}.csv'); Q = pd.read_csv(f'{O}/creep_quakewin{TAG}.csv'); F = pd.read_csv(f'{O}/creep_families{TAG}.csv', index_col=0)
AF = pd.read_csv(f'{O}/creep_afterslip_frac{TAG}.csv'); AC = pd.read_csv(f'{O}/creep_afterslip_cum{TAG}.csv'); CUT = pd.read_csv(f'{O}/creep_cuts{TAG}.csv')
QN = ['2010-01 M6.5', '2014 M6.8', '2015 M5.7', '2019 M5.6', '2020-03 M5.8', '2021-12 M6.2', '2022-12 M6.4', '2024 M7.0']
QT = [2010.03, 2014.19, 2015.08, 2019.48, 2020.19, 2021.97, 2022.97, 2024.93]
cutd = CUT.groupby('reg').cut.max().to_dict()
def qlines(a):
    for t in QT: a.axvline(t, color='#b8432f', lw=0.7, ls=':')
fig, ax = plt.subplots(4, 2, figsize=(16, 15), sharex=True); ax = ax.T.ravel()
panels = [('CapeOff', 'all', 'Cape offshore (124.75-124.35W)'), ('Petrolia', 'all', 'Petrolia / onshore Cape (124.35-124.05W)'), ('E', 'all', 'east / inland (E of 124.05W)'),
          ('all', 'all', 'all regions'), ('CapeOff', '13-25', 'Cape offshore, 13-25 km'), ('CapeOff', '<13', 'Cape offshore, < 13 km'),
          ('Petrolia', '13-25', 'Petrolia, 13-25 km'), ('Petrolia', '<13', 'Petrolia, < 13 km')]
for a, (rg, zc, title) in zip(ax, panels):
    for fs, col, off in (('all', 'k', 0.35), ('pre2019', '#2a5d9a', 0.65)):
        x = S[(S.series == 'between') & (S.kind == 'nj') & (S.famset == fs) & (S.reg == rg) & (S.zc == zc) & (~S.masked)]
        if not len(x): continue
        t = x.bin0 + off
        if fs == 'all': a.fill_between(x.bin0 + 0.5, x.null_lo, x.null_hi, step='mid', color='0.88', label='95 % constant-rate band')
        a.errorbar(t, x.ratio_norm, [np.clip(x.ratio_norm - x.boot_lo, 0, None), np.clip(x.boot_hi - x.ratio_norm, 0, None)], fmt='o', color=col, ms=4, capsize=2, lw=0.8,
                   label=f'{"all creep families" if fs == "all" else "families first seen before 2019"} (n {x.nfam.iloc[0]})')
        s = x[x.star]; a.scatter(s.bin0 + off, s.ratio_norm, s=90, facecolor='none', edgecolor='#b8432f', lw=1.5, zorder=5, label='significant' if fs == 'all' else None)
    qlines(a); a.axhline(1, color='k', lw=0.6); a.set_ylim(0, 6); a.set_title(f'{title}  (cut M{cutd.get(rg, np.nan) if rg != "all" else "region"})', fontsize=9)
    a.set_ylabel('relative slip rate\n(1 = between-quake average)'); a.legend(fontsize=7, loc='upper left')
for a in ax[3::4]: a.set_xlabel('year')
fig.suptitle('Repeater slip rate year by year relative to a constant rate (edge censoring and magnitude cut included). Nadeau-Johnson slip; '
             '2008-2011 masked.\nRed dotted = 2010, 2014, 2015, 2019, 2020, 2021, 2022, 2024 quakes. Error bars = family bootstrap 95 %.', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/figures/creep_between_quakes{TAG}.png', dpi=85)

fig = plt.figure(figsize=(17, 12))
a = fig.add_axes([0.05, 0.56, 0.55, 0.38]); wins = ['pre2y', 'pre6m', 'pre30d', 'post30d', 'post1y']; cols = ['#2a5d9a', '#5a8fc7', '#9cc0e6', '#e07a62', '#b8432f']
x = Q[(~Q.noquick) & (Q.reg == 'all') & (Q.zc == 'all')]
for k, qn in enumerate(QN):
    for j, (wn, c) in enumerate(zip(wins, cols)):
        y = x[(x.quake == qn) & (x.win == wn)]
        if not len(y): continue
        y = y.iloc[0]; xx = k + (j - 2) * 0.15
        a.plot([xx, xx], [y.quiet_p05, y.quiet_p95], color='0.75', lw=5, solid_capstyle='butt')
        a.scatter(xx, y.ratio_norm, color=c, marker='x' if y.contaminated else 'o', s=40, zorder=5, label=wn if k == 7 else None)
a.axhline(1, color='k', lw=0.6); a.set_xticks(range(8)); a.set_xticklabels(QN, fontsize=8); a.set_yscale('symlog', linthresh=1); a.set_ylabel('relative slip rate in window')
a.legend(fontsize=8, ncol=5, loc='upper left'); a.set_title('(a) all regions: windows before / after each quake; grey = 5-95 % at quake-free random dates; x = window contains another quake', fontsize=9)
b = fig.add_axes([0.66, 0.56, 0.32, 0.38])
d = AF.copy(); d['mid'] = [0.05, 0.5, 2, 6.5, 20, 65, 200, 500][:0] if False else np.nan
edges = np.r_[-730, -365, 0, 0.1, 1, 3, 10, 30, 100, 300, 713]; mids = np.sqrt(np.abs(edges[:-1] * edges[1:])).clip(0.03)
pos = edges[:-1] >= 0
b.errorbar(mids[pos], d.frac[pos], d.frac_se[pos], fmt='o-', color='k', capsize=3, label='repeater fraction (M >= 3.5), W + Cape offshore')
b.scatter(mids[pos][-1], d.frac[pos].iloc[-1], s=120, facecolor='none', edgecolor='#b8432f', label='censored bin')
b.set_xscale('log'); b.set_xlabel('days after the 2024 M7.0'); b.set_ylabel('fraction of M >= 3.5 events in a family'); b.legend(fontsize=8, loc='upper left')
b2 = b.twinx(); b2.plot(AC.days, AC.cum_slip_cm, 's--', color='#2a5d9a'); b2.set_ylabel('cumulative repeat slip (cm, Nadeau-Johnson)', color='#2a5d9a')
b.set_title(f'(b) 2024 afterslip from repeaters; pre-quake 2 yr fraction {d.frac.iloc[0]:.2f}/{d.frac.iloc[1]:.2f}', fontsize=9)
c = fig.add_axes([0.05, 0.06, 0.55, 0.42]); coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
for _, cg in coast.groupby('seg'): c.plot(cg.lon, cg.lat, color='0.4', lw=0.7)
colr = {'W': '#7b3294', 'CapeOff': '#2a5d9a', 'Petrolia': '#2f7a4b', 'E': '#9a6a00'}
for (rg, st), g in F.groupby(['reg', 'set']):
    c.scatter(g.lon, g.lat, s=8 + 4 * g.n, color=colr[rg], marker='o' if st == 'creep' else '^', alpha=0.7, edgecolor='k', lw=0.3,
              label=f'{rg} {st} ({len(g)})')
x92 = F[F.in1992]; c.scatter(x92.lon, x92.lat, s=40, facecolor='none', edgecolor='r', lw=1.2, label=f'in 1992 M7.2 box, <= 15 km ({len(x92)})')
for lo_, la_, nm in ((-124.229, 40.335, '1992 M7.2'), (-124.286, 40.252, '1991 M6.0'), (-125.022, 40.374, '2024 M7.0'), (-124.423, 40.525, '2022 M6.4'), (-124.298, 40.390, '2021 M6.2')):
    c.plot(lo_, la_, '*', ms=14, color='y', mec='k'); c.annotate(nm, (lo_, la_), fontsize=7, xytext=(4, 4), textcoords='offset points')
for xv in (-124.75, -124.35, -124.05): c.axvline(xv, color='0.6', ls='--', lw=0.7)
c.set_xlim(-125.25, -123.2); c.set_ylim(39.8, 40.85); c.set_aspect(1 / np.cos(np.radians(40.3))); c.legend(fontsize=6.5, ncol=2, loc='lower left')
c.set_title('(c) repeater families above the cut: o = creep set, ^ = burst set; size ~ events; dashed = region borders', fontsize=9)
e = fig.add_axes([0.66, 0.06, 0.32, 0.42])
for (rg, st), g in F.groupby(['reg', 'set']): e.scatter(g.lon, g.dep, s=8 + 4 * g.n, color=colr[rg], marker='o' if st == 'creep' else '^', alpha=0.7, edgecolor='k', lw=0.3)
e.scatter(x92.lon, x92.dep, s=40, facecolor='none', edgecolor='r', lw=1.2); e.invert_yaxis(); e.set_xlabel('longitude'); e.set_ylabel('depth (km)')
e.plot([-124.229], [10], '*', ms=14, color='y', mec='k'); e.set_title('(d) depth section (all latitudes)', fontsize=9)
fig.savefig(f'{R}/figures/creep_quakes_map{TAG}.png', dpi=85)
