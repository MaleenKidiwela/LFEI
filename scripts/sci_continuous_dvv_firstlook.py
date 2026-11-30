"""First look: continuous dv/v(t) from repeat-pair coda measurements.
Each pair (i,j) at station s gives d = v_s(tj) - v_s(ti).  Solve for v_s on a time grid (linear interp),
first-difference smoothing (lets steps through if data demand), mean-zero gauge. Bootstrap over pairs for errors.
Network curve uses the pair-level coda slope (dvv_coda8); station curves use station_fit."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeater_coda'; OUT = '/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad'
DT = 0.25                                   # node spacing (yr)
nodes = np.arange(2008.0, 2027.0 + 1e-9, DT); K = len(nodes)
def yr(t): t = pd.to_datetime(t); return (t.dt.year + (t.dt.dayofyear - 1) / 365.25 + t.dt.hour / 8766).to_numpy()
def G_row(t):
    k = np.clip(np.searchsorted(nodes, t) - 1, 0, K - 2); w = (t - nodes[k]) / DT
    return k, w
def design(ti, tj):
    n = len(ti); A = np.zeros((n, K + 1)); A[:, K] = 1.0          # last column = constant per-pair bias
    ki, wi = G_row(ti); kj, wj = G_row(tj); r = np.arange(n)
    np.add.at(A, (r, kj), 1 - wj); np.add.at(A, (r, kj + 1), wj); np.add.at(A, (r, ki), -(1 - wi)); np.add.at(A, (r, ki + 1), -wi)
    return A
GAUGE = ((nodes >= 2010) & (nodes < 2023)).astype(float)
def invert(ti, tj, d, se, srw, s0, rng=None, it=6):
    """d = v(tj) - v(ti) + bias; random-walk prior with sd srw per node; data sd sqrt(se^2+s0^2); Huber IRLS."""
    if rng is not None:
        b = rng.integers(0, len(d), len(d)); ti, tj, d, se = ti[b], tj[b], d[b], se[b]
    A = design(ti, tj); sig = np.sqrt(se ** 2 + s0 ** 2); hub = np.ones(len(d))
    D = np.zeros((K - 1, K + 1)); D[:, :K] = (np.eye(K, k=1) - np.eye(K))[:-1]; D /= srw
    g = np.r_[GAUGE / GAUGE.sum(), 0][None] * 100
    for _ in range(it):
        W = hub / sig
        m = np.linalg.lstsq(np.vstack([A * W[:, None], D, g]), np.concatenate([d * W, np.zeros(K - 1), [0]]), rcond=None)[0]
        r = np.abs(d - A @ m) / sig; hub = np.where(r < 1.5, 1, np.sqrt(1.5 / r))
    return m
def cv(ti, tj, d, se, srw, s0, nf=5):
    f = np.random.default_rng(1).integers(0, nf, len(d)); e = []
    for k in range(nf):
        m = invert(ti[f != k], tj[f != k], d[f != k], se[f != k], srw, s0)
        r = (d[f == k] - design(ti[f == k], tj[f == k]) @ m) / np.sqrt(se[f == k] ** 2 + s0 ** 2); e.append(np.minimum(r ** 2, 9))
    return np.mean(np.concatenate(e))
def coverage(ti, tj):
    # number of pairs whose interval straddles each node (they constrain changes across it)
    return np.array([((ti < x) & (tj > x)).sum() for x in nodes])
QY = {'2010': 2010.03, '2014': 2014.19, '2019': 2019.48, '2021': 2021.97, '2022': 2022.97, '2024': 2024.93}

F = pd.read_parquet(f'{O}/pairs_fit.parquet'); F = F[(F.band == '2-4') & (F.tau == 10.0) & F.dvv_coda8_sd.notna()]
S = pd.read_parquet(f'{O}/station_fit.parquet'); S = S[S.band == '2-4']
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
S0N, S0S = 0.015, 0.03
rng = np.random.default_rng(0)

# network
ti, tj = yr(F.ti), yr(F.tj); d, se = F.dvv_coda8.to_numpy(), F.dvv_coda8_sd.to_numpy()
for srw in (0.001, 0.002, 0.004, 0.008, 0.016): print('CV network srw', srw, round(cv(ti, tj, d, se, srw, S0N), 4))
SRW = float(__import__('sys').argv[1]) if len(__import__('sys').argv) > 1 else 0.004
mN = invert(ti, tj, d, se, SRW, S0N); vN = mN[:K]; print('pair bias', round(mN[K], 4))
bN = np.array([invert(ti, tj, d, se, SRW, S0N, rng)[:K] for _ in range(200)]); covN = coverage(ti, tj)
# random-date null on the network curve: shuffle the event times of pairs is wrong (breaks pairing); instead flip sign of d randomly
# (keeps sampling, kills any real time signal) -> spread of curves under no-signal
nN = np.array([invert(ti, tj, (d - mN[K]) * rng.choice([-1, 1], len(d)), se, SRW, S0N)[:K] for _ in range(200)])

# per station
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
rows = []; img = []; cov = []
for s, g in S.groupby('sta'):
    if len(g) < 60 or s not in st.index: continue
    a, b = yr(g.ti), yr(g.tj)
    v = invert(a, b, g.dvv.to_numpy(), g.dvv_se.to_numpy(), SRW, S0S)[:K]
    c = coverage(a, b); v = np.where(c >= 3, v, np.nan)
    img.append(v); cov.append(c); rows.append(s)
img = np.array(img); lat = st.lat[rows].to_numpy(); o = np.argsort(lat); img = img[o]; rows = [rows[k] for k in o]
np.savez(f'{OUT}/continuous.npz', nodes=nodes, vN=vN, bN=bN, nN=nN, covN=covN, img=img, rows=np.array(rows))

fig, ax = plt.subplots(3, 1, figsize=(14, 13), gridspec_kw=dict(height_ratios=[1, 0.35, 1.6]), sharex=True)
a = ax[0]; lo, hi = np.percentile(bN, [2.5, 97.5], 0); nlo, nhi = np.percentile(nN, [2.5, 97.5], 0)
a.fill_between(nodes, nlo, nhi, color='0.85', label='95% range with no real time signal (random-sign null)')
a.fill_between(nodes, lo, hi, color='#d1495b', alpha=0.3, label='95% bootstrap over pairs')
a.plot(nodes, vN, 'k-', lw=1.8, label='network dv/v(t)')
for k, x in QY.items(): a.axvline(x, color='b', ls='--', lw=0.7); a.text(x, 0.028, k + ' quake', fontsize=7, color='b', rotation=90, va='top')
a.axhline(0, color='k', lw=0.5); a.set_ylim(-0.03, 0.03); a.set_ylabel('dv/v (%)  + = faster'); a.legend(fontsize=8, loc='lower left')
a.set_title('(a) continuous dv/v(t) from all 803 co-located repeat pairs (coda >= 8 s after S, 2-4 Hz), 3-month nodes, random-walk smoothing %.3f %%/node (cross-validated)' % SRW, fontsize=10)
ax[1].bar(nodes, covN, width=DT * 0.9, color='0.5'); ax[1].set_ylabel('# pairs spanning\neach node'); ax[1].set_yscale('log')
c = ax[2]; m = c.pcolormesh(np.r_[nodes - DT / 2, nodes[-1] + DT / 2], np.arange(len(rows) + 1), img, cmap='RdBu', vmin=-0.04, vmax=0.04, shading='flat')
c.set_yticks(np.arange(len(rows)) + 0.5); c.set_yticklabels([f'{r.split(".")[1]} {st.lat[r]:.2f}N' for r in rows], fontsize=6)
for x in QY.values(): c.axvline(x, color='k', ls='--', lw=0.7)
c.set_ylabel('station (sorted south -> north)'); c.set_xlabel('year')
c.set_title('(c) dv/v(t) per station path (all repeat families to that station); blank = < 3 pairs constrain it; red = slower', fontsize=10)
plt.colorbar(m, ax=ax, shrink=0.35, label='dv/v (%)', location='right', pad=0.01)
fig.savefig(f'{OUT}/continuous_dvv.png', dpi=100, bbox_inches='tight')
print('network v at nodes around 2024.5-2026:', np.round(vN[(nodes > 2023.5)], 4))
print('null 95% halfwidth median', np.median((nhi - nlo) / 2).round(4), 'boot halfwidth median', np.median((hi - lo) / 2).round(4))
