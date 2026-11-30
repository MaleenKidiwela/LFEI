"""Data-space path maps (no inversion): where is the dv/v change - near the stations or near the sources?
Data: station_fit.parquet, 2-4 Hz, c8, within-family pairs < 100 m (as sci_steps_allquakes.py, set all).
Path = (family, station); path value = median dv/v of its pairs; station / family value = median of its path values
(each path counts once).
Fig 1 figures/path_maps_2024.png: 2024 M7.0, exclusive pairs (span the M7.0 and no other of the 8 quakes)
  (a) every path as a segment family -> station, coloured by its value; (b) station medians; (c) family medians;
  (d) station median vs station distance from the M7.0 epicentre; (e) family median vs family distance from the epicentre.
Fig 2 figures/path_maps_between.png: between quakes, pairs spanning none of the 8 quakes, span >= 0.5 yr;
  path value = median of dv/v / span (% per yr); 4 epochs (2010-14, 2015-19, 2022-24, after the M7.0)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); TT = pd.to_datetime(C.Time).values
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
S = pd.read_parquet(f'{D}/station_fit.parquet')
S = S[(S.band == '2-4') & (S['var'] == 'c8') & (S.sep < 100) & np.isfinite(S.dvv)].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[(S.fam >= 0) & (C.fixed_90.values[S.j] == S.fam)]
QT = pd.to_datetime(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
                     '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21']).values
EPI = (40.374, -125.022)
H = np.stack([(TT[S.j.values] > q).astype(int) - (TT[S.i.values] > q).astype(int) for q in QT], 1)
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
def dist_km(lat, lon, la2, lo2): return 111.2 * np.hypot(lat - la2, (lon - lo2) * np.cos(np.radians(40.3)))
def basemap(a):
    for _, cg in coast.groupby('seg'): a.plot(cg.lon, cg.lat, color='0.4', lw=0.7)
    a.plot(EPI[1], EPI[0], 'y*', ms=16, mec='k', zorder=5); a.set_xlim(-125.4, -122.9); a.set_ylim(39.5, 41.4); a.set_aspect(1 / np.cos(np.radians(40.3)))
def paths(X, val='v'):
    p = X.groupby(['fam', 'sta'])[val].agg(['median', 'size']).reset_index(); p = p[p.sta.isin(st.index)]
    s = p.groupby('sta')['median'].agg(['median', 'size']); f = p.groupby('fam')['median'].agg(['median', 'size'])
    return p, s, f
def draw_paths(a, p, vm, cmap='RdBu'):
    seg = [[(fl.Longitude[r.fam], fl.Latitude[r.fam]), (st.lon[r.sta], st.lat[r.sta])] for r in p.itertuples()]
    lc = LineCollection(seg, array=p['median'].values, cmap=cmap, norm=plt.Normalize(-vm, vm), lw=0.6 + 0.5 * np.minimum(p['size'].values, 4), alpha=0.6)
    a.add_collection(lc); return lc

# ---------- Fig 1: 2024
ex = (H[:, 7] != 0) & ((H[:, :7] != 0).sum(1) == 0); X = S[ex].copy(); X['v'] = X.dvv
p, s, f = paths(X); vm = 0.08
fig, ax = plt.subplots(2, 3, figsize=(20, 13)); ax = ax.ravel()
a = ax[0]; basemap(a); lc = draw_paths(a, p, vm); plt.colorbar(lc, ax=a, shrink=0.6, label='path median dv/v (%)  red = slower')
a.set_title(f'(a) 2024 M7.0: {len(p)} paths ({len(f)} families -> {len(s)} stations), median of exclusive pairs\nline width ~ number of pairs (1-4+)', fontsize=9)
a = ax[1]; basemap(a); a.scatter(fl.Longitude[f.index], fl.Latitude[f.index], s=8, c='0.6')
sc = a.scatter(st.lon[s.index], st.lat[s.index], c=s['median'], cmap='RdBu', vmin=-vm, vmax=vm, s=25 + 8 * np.minimum(s['size'], 30), marker='^', edgecolor='k')
plt.colorbar(sc, ax=a, shrink=0.6, label='station median of its path values (%)'); a.set_title('(b) per station (size ~ number of paths)', fontsize=9)
a = ax[2]; basemap(a); a.scatter(st.lon[s.index], st.lat[s.index], s=20, c='0.6', marker='^')
sc = a.scatter(fl.Longitude[f.index], fl.Latitude[f.index], c=f['median'], cmap='RdBu', vmin=-vm, vmax=vm, s=20 + 3 * np.minimum(f['size'], 40), edgecolor='k')
plt.colorbar(sc, ax=a, shrink=0.6, label='family median of its path values (%)'); a.set_title('(c) per family (size ~ number of stations)', fontsize=9)
ds = dist_km(st.lat[s.index].values, st.lon[s.index].values, *EPI); df = dist_km(fl.Latitude[f.index].values, fl.Longitude[f.index].values, *EPI)
for a, d, g, lab in ((ax[3], ds, s, 'station'), (ax[4], df, f, 'family')):
    a.scatter(d, g['median'], s=10 + 3 * np.minimum(g['size'], 40), c='k', alpha=0.6)
    o = np.argsort(d); w = 9 if lab == 'station' else 11
    run = pd.Series(g['median'].values[o]).rolling(w, center=True, min_periods=5).median()
    a.plot(d[o], run, 'r-', lw=2, label=f'running median ({w})'); a.axhline(0, color='k', lw=0.6); a.legend(fontsize=8)
    r = np.corrcoef(d, g['median'])[0, 1]; rs = pd.Series(d).rank().corr(pd.Series(g['median'].values).rank())
    a.set_xlabel(f'{lab} distance from the M7.0 epicentre (km)'); a.set_ylabel(f'{lab} median dv/v (%)'); a.set_ylim(-0.15, 0.1)
    a.set_title(f'({"d" if lab == "station" else "e"}) {lab} median vs distance; {len(g)} {lab}s, rank corr {rs:+.2f}', fontsize=9)
# (f) how much of the path scatter is station-like vs family-like: medians of path values after removing one or the other
a = ax[5]; pp = p[p['size'] >= 1].copy()
pp['s'] = pp.sta.map(s['median']); pp['f'] = pp.fam.map(f['median'])
rng = np.random.default_rng(0); txt = []
for nm, col in (('raw', 'median'), ('minus station median', 's'), ('minus family median', 'f')):
    r = pp['median'] - (0 if nm == 'raw' else pp[col]); txt.append(f'{nm:<22} IQR {np.subtract(*np.percentile(r, [75, 25])):.4f}')
    a.hist(r, np.linspace(-0.3, 0.3, 61), histtype='step', lw=1.5, label=f'path value {nm}')
a.legend(fontsize=8); a.set_xlabel('dv/v (%)'); a.set_title('(f) path-value spread: raw, minus station median, minus family median\n' + '\n'.join(txt), fontsize=8, family='monospace')
fig.suptitle('2024 M7.0 change along each source-station path (data only, no inversion). Pairs < 100 m, coda 2-4 Hz, windows >= 8 s after S.\n'
             'Caveat: all stations of one family share the same few pre-quake events, so neighbouring paths are not independent.', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/figures/path_maps_2024.png', dpi=90)
print(f'2024: {len(p)} paths, {len(s)} stations, {len(f)} families; path median {p["median"].median():+.4f}; station medians: '
      f'{s["median"].median():+.4f} (IQR {np.subtract(*np.percentile(s["median"], [75, 25])):.4f}); family medians: {f["median"].median():+.4f} '
      f'(IQR {np.subtract(*np.percentile(f["median"], [75, 25])):.4f})'); print('\n'.join(txt))
for lab, d, g in (('station', ds, s), ('family', df, f)):
    for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 300)):
        m = (d >= lo) & (d < hi)
        if m.any(): print(f'  {lab} {lo}-{hi} km: n {m.sum():3d}  median {np.median(g["median"].values[m]):+.4f}')
P24 = p

# ---------- Fig 2: between quakes
nosp = (H != 0).sum(1) == 0; Y = S[nosp].copy(); Y['span'] = (TT[Y.j.values] - TT[Y.i.values]) / np.timedelta64(365, 'D')
Y['ep'] = np.searchsorted(QT, TT[Y.i.values]); Y = Y[Y.span >= 0.5]; Y['v'] = Y.dvv / Y.span
EPS = [(1, '2010-01 to 2014-03'), (3, '2015-01 to 2019-06'), (7, '2022-12 to 2024-12'), (8, 'after the 2024 M7.0 (to 2026)')]
fig, ax = plt.subplots(2, 2, figsize=(17, 14)); vm = 0.06
for a, (e, lab) in zip(ax.ravel(), EPS):
    p, s, f = paths(Y[Y.ep == e]); basemap(a); lc = draw_paths(a, p, vm)
    sc = a.scatter(st.lon[s.index], st.lat[s.index], c=s['median'], cmap='RdBu', vmin=-vm, vmax=vm, s=30 + 6 * np.minimum(s['size'], 30), marker='^', edgecolor='k', zorder=4)
    a.set_title(f'{lab}: {len(p)} paths, {len(f)} families, {len(s)} stations\npath median {p["median"].median():+.4f} %/yr; '
                f'station medians IQR {np.subtract(*np.percentile(s["median"], [75, 25])):.4f}', fontsize=9)
    print(f'{lab}: paths {len(p)} fams {len(f)} stas {len(s)}; path median {p["median"].median():+.4f} %/yr; station median of medians {s["median"].median():+.4f}')
plt.colorbar(sc, ax=ax, shrink=0.5, label='dv/v rate (% per yr), median over pairs of the path; triangles = station median')
fig.suptitle('Between quakes: rate of dv/v change along each path (pairs spanning no strong-shaking quake, span >= 0.5 yr). Data only.', fontsize=11)
fig.savefig(f'{R}/figures/path_maps_between.png', dpi=85, bbox_inches='tight')
