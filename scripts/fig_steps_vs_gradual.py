"""Figure for steps.py: (a) per-quake step at each station vs random-date null; (b-d) maps of the 2021, 2022, 2024 steps;
(e) smooth background (gradual change) per station, south -> north."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'
T = pd.read_parquet(f'{D}/steps_srw1.parquet'); B = np.load(f'{D}/steps_bg_srw1.npz')
NN = {m: pd.read_parquet(f'{D}/steps_netnull_srw{m}.parquet')['median'].values for m in ('0.25', '1', '4')}
TV = {m: pd.read_parquet(f'{D}/steps_srw{m}.parquet') for m in ('0.25', '1', '4')}
QN = ['2010 M6.5', '2014 M6.8', '2019 M5.6', '2021 M6.2', '2022 M6.4', '2024 M7.0']
EPI = {'2010 M6.5': (40.65, -124.69), '2014 M6.8': (40.83, -125.13), '2019 M5.6': (40.27, -124.30), '2021 M6.2': (40.39, -124.30),
       '2022 M6.4': (40.53, -124.42), '2024 M7.0': (40.37, -125.02)}
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
cape = fl[fl.Latitude.between(40.15, 40.45) & fl.Longitude.between(-124.75, -124.05)]

fig = plt.figure(figsize=(18, 13))
a = fig.add_axes([0.05, 0.56, 0.40, 0.38])
lo, hi = np.quantile(NN['1'], [0.025, 0.975])
a.axhspan(lo, hi, color='0.75', zorder=0, label='95% of network medians at random dates (same date all stations)')
for k, q in enumerate(QN):
    x = T[(T.quake == q) & (T.n_excl >= 5)]
    xx = k + np.random.default_rng(k).uniform(-0.25, 0.25, len(x))
    a.errorbar(xx, x.step, x.sd, fmt='o', ms=3, lw=0.5, alpha=0.6, color='#d1495b')
    if len(x):
        md = x.step.median(); a.plot([k - 0.35, k + 0.35], [md, md], 'k-', lw=2.5)
        rng_ = [TV[m_][(TV[m_].quake == q) & (TV[m_].n_excl >= 5)].step.median() for m_ in ('0.25', '4')]
        zz = (md - NN['1'].mean()) / NN['1'].std()
        a.plot([k + 0.38] * 2, rng_, 'b-', lw=3, alpha=0.6)
        a.annotate(f'{md:+.4f}\n[{min(rng_):+.3f}..{max(rng_):+.3f}]\n{zz:+.1f} sd\nn={len(x)}', (k, 0.079), ha='center', fontsize=7, va='top')
a.axhline(0, color='k', lw=0.6); a.set_xticks(range(len(QN))); a.set_xticklabels(QN, fontsize=8); a.set_ylim(-0.08, 0.08)
a.set_ylabel('sudden step in dv/v at the quake (%)  + = faster'); a.legend(fontsize=8, loc='lower left')
a.set_title('(a) sudden step at each quake, one dot per station (>= 5 pairs spanning only that quake); black = median;\nblue bar / [..] = range of the median over smoothing x0.25..x4; sd = distance from the random-date null', fontsize=8)
for p, q in zip(([0.50, 0.56, 0.15, 0.38], [0.66, 0.56, 0.15, 0.38], [0.82, 0.56, 0.15, 0.38]), ('2021 M6.2', '2022 M6.4', '2024 M7.0')):
    b = fig.add_axes(p)
    for _, cg in coast.groupby('seg'): b.plot(cg.lon, cg.lat, color='0.5', lw=0.7)
    b.plot(cape.Longitude, cape.Latitude, 'k.', ms=2, alpha=0.4)
    x = T[(T.quake == q) & (T.n_excl >= 5)].set_index('sta')
    sc = b.scatter(st.lon[x.index], st.lat[x.index], c=x.step, cmap='RdBu', vmin=-0.04, vmax=0.04, s=60, marker='^', edgecolor='k')
    sig = x[np.abs(x.step) > 2 * x.sd]
    b.scatter(st.lon[sig.index], st.lat[sig.index], s=160, facecolor='none', edgecolor='k', lw=1.2)
    b.plot(EPI[q][1], EPI[q][0], 'y*', ms=16, mec='k')
    b.set_xlim(-125.3, -123.2); b.set_ylim(39.6, 41.2); b.set_aspect(1 / np.cos(np.radians(40.3))); b.set_title(f'step at {q}\n(circled: > 2 sd)', fontsize=9)
plt.colorbar(sc, ax=b, shrink=0.6, label='step (%)  red = slower')
c = fig.add_axes([0.05, 0.06, 0.86, 0.42])
nodes = B['nodes']; keys = [k for k in B.files if k != 'nodes' and not k.startswith('span_')]
names = [k.replace('_', '.', 1) for k in keys]
o = np.argsort([st.lat.get(n, np.nan) for n in names])
img = np.array([np.where((nodes >= B['span_' + keys[k]][0]) & (nodes <= B['span_' + keys[k]][1]), B[keys[k]], np.nan) for k in o])
m = c.pcolormesh(nodes, np.arange(len(o) + 1), img[:, :-1], cmap='RdBu', vmin=-0.03, vmax=0.03, shading='flat')
c.set_yticks(np.arange(len(o)) + 0.5); c.set_yticklabels([f'{names[k].split(".")[1]} {st.lat.get(names[k], np.nan):.2f}N' for k in o], fontsize=6)
for q in pd.to_datetime(['2010-01-10', '2014-03-10', '2019-06-23', '2021-12-20', '2022-12-20', '2024-12-05']): c.axvline(q, color='k', ls='--', lw=0.7)
plt.colorbar(m, ax=c, shrink=0.8, label='gradual change (%)', pad=0.01)
c.set_title('(e) gradual (smooth) part of dv/v(t) per station after removing the quake steps; red = slower; blank = no events; south -> north.\nOnly background + steps together are well fixed by the data; slowdowns < ~0.02-0.03 % over 2 yr before 2024 cannot be excluded (synthetic recovery test)', fontsize=8)
fig.suptitle('Sudden vs gradual velocity change, Cape-area repeat families (pairs < 100 m, coda 2-4 Hz)', fontsize=11)
fig.savefig(f'{R}/figures/steps_vs_gradual.png', dpi=95)
