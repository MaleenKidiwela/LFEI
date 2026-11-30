"""Figure for sci_steps_allquakes.py -> figures/steps_allquakes.png
(a) step per quake: network median over stations (+- network family jackknife) for sets cape / all / near15, and the family-level
    mean (+- se); grey = 95 % of the conservative random-date null for set all (matched stations)
(b) 2024 M7.0: family-median dv/v of near (epicentre < 15 km) vs far families, and the near-minus-far difference vs the random
    family-label test
(c) map: 2024 station steps (set all) + near / far families with exclusive pairs"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'; tag = 'srw1_sep100'
S = {s: pd.read_csv(f'{D}/steps8_summary_{s}_{tag}.csv') for s in ('cape', 'all', 'near15', 'nearfar')}
FNF = pd.read_csv(f'{D}/steps8_families_nearfar_{tag}.csv'); TA = pd.read_parquet(f'{D}/steps8_all_{tag}.parquet')
QN = ['2010-01 M6.5', '2014 M6.8', '2015 M5.7', '2019 M5.6', '2020-03 M5.8+5.2', '2021-12 M6.2+5.7', '2022-12 M6.4+5.4', '2024 M7.0']
fig = plt.figure(figsize=(18, 12))
a = fig.add_axes([0.05, 0.55, 0.62, 0.38])
for k, q in enumerate(QN):
    r = S['all'][S['all'].quake == q]
    if len(r) and np.isfinite(r.null_sd_cons.iloc[0]):
        mu, sd = r.null_mean_cons.iloc[0], r.null_sd_cons.iloc[0]; a.fill_between([k - 0.4, k + 0.4], mu - 2 * sd, mu + 2 * sd, color='0.85', zorder=0)
    for off, (s, col) in zip((-0.24, -0.08, 0.08), (('cape', '#2166ac'), ('all', 'k'), ('near15', '#d6604d'))):
        x = S[s][S[s].quake == q]
        if 'median' not in x or not len(x) or not np.isfinite(x['median'].iloc[0]): continue
        x = x.iloc[0]
        a.errorbar(k + off, x['median'], x.fjk_sd, fmt='o', color=col, ms=7, capsize=3, label=f'{s}: network median (+- family jackknife)' if k == 7 else None)
        pass
        if np.isfinite(x.get('fam_mean', np.nan)):
            a.errorbar(k + off + 0.07, x.fam_mean, x.fam_se, fmt='s', mfc='none', color=col, ms=6, capsize=2,
                       label=f'{s}: mean of family medians (+- se)' if k == 7 else None)
a.axhline(0, color='k', lw=0.6); a.set_xticks(range(len(QN))); a.set_xticklabels(QN, fontsize=8); a.set_ylim(-0.09, 0.05)
a.set_ylabel('step in dv/v at the quake (%)  + = faster'); a.legend(fontsize=7, loc='upper left', ncol=2)
a.set_title('(a) step at each quake (pairs < 100 m, coda 2-4 Hz). Grey: 95 % of random-date network medians (set all, same stations).\n'
            'Station counts are NOT independent: all stations see the same few pre-quake events per family', fontsize=9)
# (b) near vs far families, 2024
b = fig.add_axes([0.73, 0.55, 0.24, 0.38])
F = FNF[FNF.subset == 'nearfar_2024_epi15']
for k, (g, col) in enumerate((('near', '#d6604d'), ('far', '#2166ac'))):
    v = F[F.group == g]
    b.scatter(k + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v.fam_med, s=10 + 6 * v.n_pre, color=col, alpha=0.7, edgecolor='k', lw=0.3)
    b.errorbar(k + 0.3, v.fam_med.mean(), v.fam_med.std(ddof=1) / np.sqrt(len(v)), fmt='D', color='k', capsize=3)
    b.annotate(f'{len(v)} fam\n{(v.fam_med < 0).sum()} slower', (k, 0.11), ha='center', fontsize=8)
r = S['nearfar'][(S['nearfar'].subset == 'nearfar_2024_epi15:diff')]
if len(r) and 'label_mean' in r:
    r = r.iloc[0]; b.set_title(f'(b) 2024 M7.0, family medians (size ~ pre events)\nnear-minus-far {r["median"]:+.4f}; random family labels '
                               f'{r.label_mean:+.4f}+-{r.label_sd:.4f}, frac as extreme {r.label_frac2:.2f}', fontsize=8)
b.axhline(0, color='k', lw=0.6); b.set_xticks([0, 1]); b.set_xticklabels(['near (< 15 km)', 'far']); b.set_ylabel('family-median dv/v of exclusive pairs (%)')
b.set_ylim(-0.15, 0.13)
# (c) map
c = fig.add_axes([0.05, 0.05, 0.42, 0.42])
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
for _, cg in coast.groupby('seg'): c.plot(cg.lon, cg.lat, color='0.4', lw=0.7)
for g, col in (('near', '#d6604d'), ('far', '#2166ac')):
    v = F[F.group == g]; c.scatter(fl.Longitude[v.fam], fl.Latitude[v.fam], c=col, s=15, edgecolor='k', lw=0.3, label=f'{g} families with exclusive 2024 pairs')
x = TA[(TA.quake == '2024 M7.0') & (TA.n_excl >= 5) & (TA.n_pre >= 3) & (TA.n_post >= 3) & (TA.nfam_excl >= 2)].set_index('sta')
sc = c.scatter(st.lon[x.index], st.lat[x.index], c=x.step, cmap='RdBu', vmin=-0.08, vmax=0.08, s=70, marker='^', edgecolor='k')
c.plot(-125.022, 40.374, 'y*', ms=18, mec='k'); c.set_xlim(-125.3, -123.2); c.set_ylim(39.6, 41.2); c.set_aspect(1 / np.cos(np.radians(40.3)))
plt.colorbar(sc, ax=c, shrink=0.7, label='2024 step per station, set all (%)  red = slower'); c.legend(fontsize=7, loc='lower left')
c.set_title('(c) 2024 M7.0: station steps (all families) and the near / far families', fontsize=9)
# (d) text table
t = fig.add_axes([0.52, 0.05, 0.46, 0.42]); t.axis('off')
lines = ['set all, SRW x1, pairs < 100 m:', f'{"quake":<34}{"median":>8}{"fam.jk":>8}{"fam mean":>9}{"fam":>5}{"z(cons)":>8}{"delay d":>8}{"ramp pre/post":>14}']
for _, r in S['all'].iterrows():
    if not np.isfinite(r.get('median', np.nan)): lines.append(f'{r.quake:<34}  not reported ({int(r.n_sta)} sta)'); continue
    lines.append(f'{r.quake:<34}{r["median"]:+8.4f}{r.fjk_sd:8.4f}{r.get("fam_mean", np.nan):+9.4f}{int(r.fam_n):5d}{r.get("z_cons", np.nan):+8.1f}'
                 f'{r.get("delay", np.nan):8.0f}   {r.get("ramp_pre", np.nan):.2f}/{r.get("ramp_post", np.nan):.2f}')
lines += ['', 'ramp pre/post = synthetic recovery test: fraction of a gradual -0.03 % change over the year before / after',
          'the quake that the fit puts into the step.  delay = median days from the quake to the post-quake event.']
t.text(0, 1, '\n'.join(lines), family='monospace', fontsize=7.5, va='top')
fig.suptitle('Steps at all 8 strong-shaking quakes: Cape families, all families, near-source families', fontsize=12)
fig.savefig(f'{R}/figures/steps_allquakes.png', dpi=95)
