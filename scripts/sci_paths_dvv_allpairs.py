"""Per-path dv/v(t), all within-family pairs (path = family fixed_90 -> station). No bias term (Fable review).
Unknown v at each event of the family with data at the station; data = per-station pair coda dv/v (chosen variant);
random-walk smoothing between consecutive events (sd SRW per sqrt(quarter)); data sd sqrt(se^2 + S0^2); Huber IRLS.
Gauge: mean of pre-2024 events = 0. Errors: delete-d event jackknife (d = 20 % of events, 60 draws).
Usage: python -I paths2.py DIR VAR SEPMAX [FAM]   e.g.  DIR c8d10 150 259"""
import sys, itertools, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
D, VAR, SEPMAX = sys.argv[1], sys.argv[2], float(sys.argv[3]); FAMP = int(sys.argv[4]) if len(sys.argv) > 4 else 259
S0, SRW, BAND = 0.03, 0.008, '2-4'
# extra noise grows with source separation (quiet-control scatter, 2-4 Hz coda8: 0.02 % < 50 m, 0.04 % 50-100, 0.07 % 100-150)
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125, 175, 250], [1.0, 1.0, 1.8, 3.2, 5.0, 7.0])
Q24 = pd.Timestamp('2024-12-05 18:44')
QY = ['2010-01-10', '2014-03-10', '2019-06-23', '2021-12-20', '2022-12-20', '2024-12-05']
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
S = pd.read_parquet(f'{D}/station_fit.parquet'); S = S[(S.band == BAND) & (S['var'] == VAR) & (S.sep < SEPMAX) & np.isfinite(S.dvv)].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[(C.fixed_90.values[S.j] == S.fam) & (S.fam >= 0)]

def solve(ev, t, i, j, d, se, sp, it=5):
    k = {e: n for n, e in enumerate(ev)}; n = len(d); K = len(ev)
    A = np.zeros((n, K)); A[np.arange(n), [k[x] for x in j]] = 1; A[np.arange(n), [k[x] for x in i]] -= 1
    dty = np.diff(t) / np.timedelta64(1, 'D') / 91.3
    Dm = np.zeros((K - 1, K)); Dm[np.arange(K - 1), np.arange(K - 1)] = -1; Dm[np.arange(K - 1), np.arange(1, K)] = 1
    Dm /= (SRW * np.sqrt(np.maximum(dty, 0.01)))[:, None]
    pre = (t < Q24).astype(float); pre = pre if pre.sum() else np.ones(K)
    g = (pre / pre.sum())[None] * 100
    sig = np.sqrt(se ** 2 + (S0 * sfac(sp)) ** 2); hub = np.ones(n)
    for _ in range(it):
        W = hub / sig
        v = np.linalg.lstsq(np.vstack([A * W[:, None], Dm, g]), np.concatenate([d * W, np.zeros(K - 1), [0]]), rcond=None)[0]
        r = np.abs(d - A @ v) / sig; hub = np.where(r < 1.5, 1, np.sqrt(1.5 / r))
    return v, np.median(r)

def step24(t, v):
    bef = (t < Q24) & (t > Q24 - pd.Timedelta(days=5 * 365)); aft = (t > Q24) & (t < Q24 + pd.Timedelta(days=2 * 365))
    if bef.sum() < 2 or aft.sum() < 1: return np.nan
    return v[aft].mean() - v[bef].mean()

def path(g, ndraw=60, rng=None):
    ev = np.unique(np.r_[g.i, g.j]); t = C.t.values[ev]; o = np.argsort(t); ev, t = ev[o], t[o]
    i, j, d, se, sp = g.i.to_numpy(), g.j.to_numpy(), g.dvv.to_numpy(), g.dvv_se.to_numpy(), g.sep.to_numpy()
    v, rmed = solve(ev, t, i, j, d, se, sp); st = step24(t, v)
    n = len(ev); dd = max(1, int(round(0.2 * n))); V = np.full((ndraw, n), np.nan); ST = []
    for b in range(ndraw):
        drop = set(rng.choice(ev, dd, replace=False)); kk = ~(np.isin(i, list(drop)) | np.isin(j, list(drop)))
        keep = np.array([e not in drop for e in ev])
        if kk.sum() < 2 or keep.sum() < 3: continue
        vb, _ = solve(ev[keep], t[keep], i[kk], j[kk], d[kk], se[kk], sp[kk]); V[b, keep] = vb; ST.append(step24(t[keep], vb))
    fac = (n - dd) / dd                                                 # delete-d jackknife variance factor
    vsd = np.sqrt(fac * np.nanmean((V - np.nanmean(V, 0)) ** 2, 0))
    ST = np.array(ST, float); ST = ST[np.isfinite(ST)]
    ssd = np.sqrt(fac * np.mean((ST - ST.mean()) ** 2)) if len(ST) > 5 else np.nan
    return ev, t, v, vsd, st, ssd, rmed

rng = np.random.default_rng(0)
ns = S.groupby(['fam', 'sta']).apply(lambda g: len(np.unique(np.r_[g.i, g.j])))
rows, curves = [], {}
for (f, s) in ns[ns >= 5].index:
    g = S[(S.fam == f) & (S.sta == s)]
    ev, t, v, vsd, st, ssd, rmed = path(g, rng=rng)
    rows.append(dict(fam=f, sta=s, nev=len(ev), npair=len(g), step24=st, step24_sd=ssd, rmed=rmed))
    if f == FAMP: curves[s] = (t, v, vsd)
P = pd.DataFrame(rows); tag = f'{VAR}_sep{int(SEPMAX)}'; P.to_parquet(f'{D}/paths_{tag}.parquet')
print(f'{tag}: paths {len(P)}, families {P.fam.nunique()}, pairs/path median {P.npair.median():.0f} (events {P.nev.median():.0f})')
q = P[P.step24.notna() & (P.step24_sd < 0.03)]
print(f'2024 step: {len(q)} paths; median {q.step24.median():+.4f}; frac slower {(q.step24 < 0).mean():.2f}; |step|>2sd: {(np.abs(q.step24) > 2 * q.step24_sd).sum()} (slower {((q.step24 < -2 * q.step24_sd)).sum()})')

inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
stl = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
fe = C[C.fixed_90 == FAMP]; flat, flon = fe.Latitude.median(), fe.Longitude.median()
az = lambda s: np.degrees(np.arctan2((stl.lon[s] - flon) * np.cos(np.radians(40.3)), stl.lat[s] - flat)) % 360
dist = lambda s: 111.2 * np.hypot(stl.lat[s] - flat, (stl.lon[s] - flon) * np.cos(np.radians(40.3)))
ss = sorted(curves, key=az); n = len(ss); nc = 4; nr = int(np.ceil(n / nc))
fig, ax = plt.subplots(nr, nc, figsize=(16, 2.1 * nr + 1), sharex=True, sharey=True); ax = np.atleast_1d(ax).ravel()
for a, s in zip(ax, ss):
    t, v, vsd = curves[s]
    a.fill_between(t, v - vsd, v + vsd, color='#d1495b', alpha=0.25); a.plot(t, v, 'k.-', lw=1, ms=4)
    for x in QY: a.axvline(pd.Timestamp(x), color='b', ls='--', lw=0.6)
    a.axhline(0, color='k', lw=0.4); a.set_ylim(-0.08, 0.08)
    p = P[(P.fam == FAMP) & (P.sta == s)].iloc[0]
    a.set_title(f'{s}  az {az(s):.0f}°  {dist(s):.0f} km  ({p.nev} ev, {p.npair} pairs)  2024 step {p.step24:+.3f}±{p.step24_sd:.3f}', fontsize=7)
for a in ax[n:]: a.axis('off')
fig.supylabel('dv/v (%)  + = faster;  band = ±1 sd (event jackknife)')
fig.suptitle(f'Family {FAMP} ({len(fe)} events, {flat:.3f}N {flon:.3f}W, {fe.depth.median():.0f} km), ALL within-family pairs < {SEPMAX:.0f} m, coda variant {VAR}: one panel per station path', fontsize=10)
fig.tight_layout(); fig.savefig(f'{D}/paths_fam{FAMP}_{tag}.png', dpi=95)

fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv'); cm = plt.get_cmap('RdBu')
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for a, sel, ttl in ((ax[0], q, 'all paths'), (ax[1], q[np.abs(q.step24) > 2 * q.step24_sd], 'only paths with |step| > 2 sd')):
    for _, cg in coast.groupby('seg'): a.plot(cg.lon, cg.lat, color='0.5', lw=0.7)
    for r in sel.sort_values('step24', key=np.abs).itertuples():
        a.plot([fl.Longitude[r.fam], stl.lon[r.sta]], [fl.Latitude[r.fam], stl.lat[r.sta]], '-', color=cm(0.5 + r.step24 / 0.08), lw=1.2, alpha=0.8)
    a.plot(fl.Longitude[sel.fam.unique()], fl.Latitude[sel.fam.unique()], 'ko', ms=3); a.plot(stl.lon[sel.sta.unique()], stl.lat[sel.sta.unique()], 'k^', ms=5)
    a.plot(-125.02, 40.37, 'r*', ms=16, mec='k'); a.set_xlim(-125.3, -122.9); a.set_ylim(39.5, 41.3); a.set_aspect(1 / np.cos(np.radians(40.3)))
    a.set_title(f'{ttl}: {len(sel)} paths, {sel.fam.nunique()} families', fontsize=10)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(-0.04, 0.04)); fig.colorbar(sm, ax=ax, shrink=0.6, label='dv/v step across 2024 M7.0 (%)  red = slower')
fig.suptitle(f'Change across the 2024 M7.0 per source -> station path, all within-family pairs < {SEPMAX:.0f} m ({VAR})', fontsize=10)
fig.savefig(f'{D}/paths_2024_map_{tag}.png', dpi=95, bbox_inches='tight')
