"""First look: dv/v(t) per PATH = one repeat family (fixed_90) -> one station.
Unknowns: v at each event of the family that has pairs at that station. Data: pair coda dv/v (station_fit, 2-4 Hz, coda >= 8 s)
minus the network pair bias (+0.0062 %). Random-walk smoothing between consecutive events, sd 0.008 %/sqrt(quarter) (network CV value).
Data sd = sqrt(se^2 + 0.03^2), Huber IRLS. Gauge: mean of pre-2024 events = 0. 100x bootstrap over pairs.
Outputs: paths_fam<F>.png (all stations for one family), paths_2024_map.png (2024 step per path), paths.parquet."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; OUT = '/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad'
BIAS, S0, SRW = 0.0062, 0.03, 0.008
Q24 = pd.Timestamp('2024-12-05 18:44')
QY = {'2010': '2010-01-10', '2014': '2014-03-10', '2019': '2019-06-23', '2021': '2021-12-20', '2022': '2022-12-20', '2024': '2024-12-05'}
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
S = pd.read_parquet(f'{R}/data/sci/repeater_coda/station_fit.parquet'); S = S[S.band == '2-4'].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[C.fixed_90.values[S.j] == S.fam]

def solve(ev, t, i, j, d, se, it=5):
    k = {e: n for n, e in enumerate(ev)}; n = len(d); K = len(ev)
    A = np.zeros((n, K)); A[np.arange(n), [k[x] for x in j]] = 1; A[np.arange(n), [k[x] for x in i]] -= 1
    dty = np.diff(t) / np.timedelta64(1, 'D') / 91.3
    D = np.zeros((K - 1, K)); D[np.arange(K - 1), np.arange(K - 1)] = -1; D[np.arange(K - 1), np.arange(1, K)] = 1
    D /= (SRW * np.sqrt(np.maximum(dty, 0.01)))[:, None]
    pre = (t < Q24).astype(float); pre = pre if pre.sum() else np.ones(K)
    g = (pre / pre.sum())[None] * 100
    sig = np.sqrt(se ** 2 + S0 ** 2); hub = np.ones(n)
    for _ in range(it):
        W = hub / sig
        v = np.linalg.lstsq(np.vstack([A * W[:, None], D, g]), np.concatenate([d * W, np.zeros(K - 1), [0]]), rcond=None)[0]
        r = np.abs(d - A @ v) / sig; hub = np.where(r < 1.5, 1, np.sqrt(1.5 / r))
    return v

def path(g, nb=100, rng=np.random.default_rng(0)):
    ev = np.unique(np.r_[g.i, g.j]); t = C.t.values[ev]; o = np.argsort(t); ev, t = ev[o], t[o]
    i, j, d, se = g.i.to_numpy(), g.j.to_numpy(), g.dvv.to_numpy() - BIAS, g.dvv_se.to_numpy()
    v = solve(ev, t, i, j, d, se)
    B = []
    for _ in range(nb):
        b = rng.integers(0, len(d), len(d)); B.append(solve(ev, t, i[b], j[b], d[b], se[b]))
    B = np.array(B)
    # an event is constrained only if it appears in >= 1 pair with the others (always true here) -> keep all
    return ev, t, v, B

def step24(t, v, B):
    bef = (t < Q24) & (t > Q24 - pd.Timedelta(days=5 * 365)); aft = (t > Q24) & (t < Q24 + pd.Timedelta(days=2 * 365))
    if bef.sum() < 2 or aft.sum() < 1: return np.nan, np.nan
    f = lambda x: x[..., aft].mean(-1) - x[..., bef].mean(-1)
    return f(v), f(B).std()

ns = S.groupby(['fam', 'sta']).apply(lambda g: len(np.unique(np.r_[g.i, g.j])))
keep = ns[ns >= 5].index
rows = []
fam_plot = int(sys.argv[1]) if len(sys.argv) > 1 else 259
curves = {}
for (f, s) in keep:
    g = S[(S.fam == f) & (S.sta == s)]
    ev, t, v, B = path(g, nb=100 if f == fam_plot else 40)
    st, se = step24(t, v, B)
    rows.append(dict(fam=f, sta=s, nev=len(ev), npair=len(g), t0=t[0], t1=t[-1], step24=st, step24_sd=se,
                     resid_sd=np.nan))
    if f == fam_plot: curves[s] = (t, v, B)
P = pd.DataFrame(rows); P.to_parquet(f'{OUT}/paths.parquet')
print('paths', len(P), 'families', P.fam.nunique(), 'with 2024 step', P.step24.notna().sum())

# ---- figure 1: one family, all stations
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
stl = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
fe = C[C.fixed_90 == fam_plot]; flat, flon = fe.Latitude.median(), fe.Longitude.median()
def az(s): return (np.degrees(np.arctan2((stl.lon[s] - flon) * np.cos(np.radians(40.3)), stl.lat[s] - flat)) % 360)
def dist(s): return 111.2 * np.hypot(stl.lat[s] - flat, (stl.lon[s] - flon) * np.cos(np.radians(40.3)))
ss = sorted(curves, key=az); n = len(ss); nc = 4; nr = int(np.ceil(n / nc))
fig, ax = plt.subplots(nr, nc, figsize=(16, 2.1 * nr + 1), sharex=True, sharey=True); ax = ax.ravel()
for a, s in zip(ax, ss):
    t, v, B = curves[s]; lo, hi = np.percentile(B, [16, 84], 0)
    a.fill_between(t, lo, hi, color='#d1495b', alpha=0.25, step=None); a.plot(t, v, 'k.-', lw=1, ms=4)
    for q in QY.values(): a.axvline(pd.Timestamp(q), color='b', ls='--', lw=0.6)
    a.axhline(0, color='k', lw=0.4); a.set_ylim(-0.08, 0.08)
    p = P[(P.fam == fam_plot) & (P.sta == s)].iloc[0]
    a.set_title(f'{s}  az {az(s):.0f}°  {dist(s):.0f} km  ({p.nev} ev, {p.npair} pairs)  2024 step {p.step24:+.3f}±{p.step24_sd:.3f}', fontsize=7)
for a in ax[n:]: a.axis('off')
fig.supylabel('dv/v (%)  + = faster;  band = ±1 sd bootstrap'); fig.suptitle(
    f'Family {fam_plot} ({len(fe)} events, {flat:.3f}N {flon:.3f}W, {fe.depth.median():.0f} km): dv/v at each repeat, one panel per station path (sorted by azimuth); blue = M>=5.6 quakes', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/paths_fam{fam_plot}.png', dpi=95)

# ---- figure 2: 2024 step per path as source->station lines
q = P[P.step24.notna() & (P.step24_sd < 0.03)].copy()
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
cm = plt.get_cmap('RdBu')
for a, sel, ttl in ((ax[0], q, 'all paths'), (ax[1], q[np.abs(q.step24) > 2 * q.step24_sd], 'only paths with |step| > 2 sd')):
    for _, cg in coast.groupby('seg'): a.plot(cg.lon, cg.lat, color='0.5', lw=0.7)
    for r in sel.sort_values('step24', key=np.abs).itertuples():
        a.plot([fl.Longitude[r.fam], stl.lon[r.sta]], [fl.Latitude[r.fam], stl.lat[r.sta]], '-', color=cm(0.5 + r.step24 / 0.08), lw=1.2, alpha=0.8)
    a.plot(fl.Longitude[sel.fam.unique()], fl.Latitude[sel.fam.unique()], 'ko', ms=3)
    a.plot(stl.lon[sel.sta.unique()], stl.lat[sel.sta.unique()], 'k^', ms=5)
    a.plot(-125.02, 40.37, 'r*', ms=16, mec='k')
    a.set_xlim(-125.3, -122.9); a.set_ylim(39.5, 41.3); a.set_aspect(1 / np.cos(np.radians(40.3)))
    a.set_title(f'{ttl}: {len(sel)} paths, {sel.fam.nunique()} families', fontsize=10)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(-0.04, 0.04)); fig.colorbar(sm, ax=ax, shrink=0.6, label='dv/v step across 2024 M7.0 (%)  red = slower')
fig.suptitle('Change across the 2024 M7.0 on each source -> station path (mean after (<2 yr) minus mean before (<5 yr)); families with >= 5 events at that station', fontsize=10)
fig.savefig(f'{OUT}/paths_2024_map.png', dpi=95, bbox_inches='tight')
print(q.step24.describe().round(4).to_string()); print('frac negative', (q.step24 < 0).mean().round(2))
print(P[P.fam == fam_plot][['sta', 'nev', 'npair', 'step24', 'step24_sd']].round(4).to_string())
