#!/usr/bin/env python
"""Hidden pair structure in the per-family deep (source-side) terms of the source/receiver separation.

Question (user, 2026-11-27): no uniform deep change, but do changes of one family relate to those of others, the way neighbouring
families fire together (Cascades II interaction network)?
Data: <RUN>/source_series.csv (deep term s_j(b), 60-d bins; 9 of 114 intervals are 30-48 d because bin edges sit at the quakes),
<RUN>/mc_source_series.npz (white-noise-only solves) and <RUN>/leak_source_series.npz (LEAKAGE null: fitted C + r + o with s = 0 plus
real residuals with random signs per station-bin block, through the same solver). Family-bins are used only where the family has
>= MINSTA stations measured (coverage from the dv/v CSVs, same edge filter as the inversion).
Series kinds: 'detr' (linear trend removed on covered bins), 'diff' (first differences of consecutive covered bins), 'diff_noq'
(diff without the three differences that span a quake). PRE-DECLARED PRIMARY TEST: diff, coupling G_1h, Mantel p.
A  pair correlation r_ij vs firing coupling (Cascades II Gsym 10 min / 1 h / 6 h), 3-D distance, shared-station overlap
   (time-resolved: mean over common bins of |common stations| / |union|). Excess = r_obs - mean(r_leak).
   p_mantel: family-label permutation; p_leak / p_mc: same statistic on each null realisation; partial: controls distance + overlap.
B  lagged correlation asymmetry (1-3 bins): leader->follower (Cascades II 1-h leads, q<0.05), west->east, west->east close pairs.
   p_perm (family labels), p_leak.
C  SVD of families x bins (rows centred on covered bins and scaled by the observed sd, gaps 0); singular values vs per-family circular
   -shift surrogates (keep each family's own autocorrelation, break cross-family timing) and vs the leakage null. Participation =
   number of families effectively carrying the mode (1/sum u^4).
BH-FDR over all p values. Usage: python -I scripts/sci_srcrcv_pair_patterns.py <RUN dir> "<dv/v csv glob>"
Outputs <RUN>/pair_patterns/{pairs_<kind>.csv, summary.csv, summary.txt, svd_<kind>_loadings.csv}; figures/srcrcv_pair_patterns_{A,B,C}.png"""
import sys, glob, re, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN, PAT = sys.argv[1], sys.argv[2]
OUT = f'{RUN}/pair_patterns'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7); NPERM = int(os.environ.get('NPERM', 2000)); NSUR = 500
EDGE, MINC, MINSTA, LAGS, STRIKE = 1.9, 12, 2, (1, 2, 3), 293.0
QUAKES = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
KINDS = ('diff', 'diff_noq', 'detr')
LOG = []
def say(*a):
    s = ' '.join(str(v) for v in a); print(s, flush=True); LOG.append(s)
def fmt(d): return ', '.join(f'{k}={v:.3f}' if isinstance(v, (float, np.floating)) else f'{k}={v}' for k, v in d.items())

S = pd.read_csv(f'{RUN}/source_series.csv'); dates = pd.to_datetime(S.pop('date')).dt.normalize()
fams = list(S.columns); J, nb = len(fams), len(dates); X0 = S.values.T.astype(float)
NULLS = {}
for nm in ('mc', 'leak'):
    f_ = f'{RUN}/{nm}_source_series.npz'
    if os.path.exists(f_):
        M = np.load(f_); assert list(M['fams']) == fams and M['S'].shape[1:] == (J, nb), f'{f_} does not match'; NULLS[nm] = M['S'].astype(float)
say(f'{J} families, {nb} bins; nulls: ' + ', '.join(f'{k} {len(v)}' for k, v in NULLS.items()))
# per family-bin station sets -> coverage
d2i = {d: i for i, d in enumerate(dates)}; SB = [[set() for _ in range(nb)] for _ in range(J)]
for fn in glob.glob(PAT):
    m = re.search(r'swave_dvv_shelly(\d+)_.*_tau[0-9.]+-[0-9.]+_(?:joint_)?([A-Z0-9]+)\.csv$', fn)
    if not m or m.group(1) not in fams: continue
    x = pd.read_csv(fn, parse_dates=['date']); x = x[np.isfinite(x.dvv_joint_pct) & np.isfinite(x.err_joint_pct) & (x.dvv_joint_pct.abs() < EDGE)]
    if len(x) < 5: continue
    j = fams.index(m.group(1))
    for d in x.date.dt.normalize():
        if d in d2i: SB[j][d2i[d]].add(m.group(2))
cov = np.array([[len(SB[j][b]) >= MINSTA for b in range(nb)] for j in range(J)])
say(f'covered family-bins (>= {MINSTA} stations): {cov.sum()} of {sum(len(s) > 0 for r in SB for s in r)} with any station')
qdiff = np.array([any(dates[b] < q <= dates[b + 1] for q in QUAKES) for b in range(nb - 1)])   # differences spanning a quake

sh = pd.read_csv('data/families/shelly_family_locations.csv').set_index('idnum')
lon = np.array([sh.loc[int(f), 'lon'] for f in fams]); lat = np.array([sh.loc[int(f), 'lat'] for f in fams]); dep = np.array([sh.loc[int(f), 'depth_km'] for f in fams])
E_km = (lon - lon.mean()) * 111.19 * np.cos(np.radians(lat.mean())); N_km = (lat - lat.mean()) * 111.19
along = E_km * np.sin(np.radians(STRIKE)) + N_km * np.cos(np.radians(STRIKE))     # + toward azimuth 293 (WNW)
NET = pd.read_csv('data/sci/cascades2/network_pairs_thin_all.csv'); net = {(int(r.i), int(r.j)): r for r in NET.itertuples()}


def series(X, kind):
    """(values, valid) J x n"""
    if kind == 'detr':
        Y = np.full_like(X, np.nan)
        for j in range(J):
            ok = cov[j]
            if ok.sum() >= 3:
                p = np.polyfit(np.flatnonzero(ok), X[j, ok], 1); Y[j] = X[j] - np.polyval(p, np.arange(nb))
        return np.nan_to_num(Y), cov
    D = np.diff(X, axis=1); V = cov[:, 1:] & cov[:, :-1]
    if kind == 'diff_noq':
        V = V & ~qdiff[None, :]
    return D, V


def paircorr(X, V, lag=0):
    """R[i, j] = corr(x_i(b), x_j(b + lag)) over bins valid in both (>= MINC); positive lag = i earlier"""
    n = X.shape[1]; A, B = X[:, :n - lag], X[:, lag:]; VA, VB = V[:, :n - lag].astype(float), V[:, lag:].astype(float)
    N = VA @ VB.T; R = np.full((J, J), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        Sa, Sb = (A * VA) @ VB.T, VA @ (B * VB).T; Saa, Sbb = (A * A * VA) @ VB.T, VA @ (B * B * VB).T; Sab = (A * VA) @ (B * VB).T
        num = Sab - Sa * Sb / N; den = np.sqrt((Saa - Sa ** 2 / N) * (Sbb - Sb ** 2 / N)); R = np.where(N >= MINC, num / den, np.nan)
    if lag == 0: np.fill_diagonal(R, np.nan)
    return R


iu = np.triu_indices(J, 1); npair = len(iu[0])
dist3 = np.array([np.sqrt((E_km[i] - E_km[j]) ** 2 + (N_km[i] - N_km[j]) ** 2 + (dep[i] - dep[j]) ** 2) for i, j in zip(*iu)])
ovl = np.array([np.mean([len(SB[i][b] & SB[j][b]) / len(SB[i][b] | SB[j][b]) for b in range(nb) if cov[i, b] and cov[j, b]] or [np.nan])
                for i, j in zip(*iu)])
def netval(i, j, col):
    a, b = sorted((int(fams[i]), int(fams[j]))); r = net.get((a, b)); return np.nan if r is None else getattr(r, col)
COUP = {f'G_{w}': np.array([netval(i, j, f'Gsym_{w}') for i, j in zip(*iu)]) for w in ('10min', '1h', '6h')}
say(f'collinearity (Spearman): G_1h~dist {spearmanr(COUP["G_1h"], dist3)[0]:+.2f}, G_1h~overlap {spearmanr(COUP["G_1h"], ovl, nan_policy="omit")[0]:+.2f}, '
    f'dist~overlap {spearmanr(dist3, ovl, nan_policy="omit")[0]:+.2f}')


def resid(y, Z):
    y = rankdata(y); Zm = np.c_[np.ones(len(y)), np.column_stack([rankdata(z) for z in Z])]
    return y - Zm @ np.linalg.lstsq(Zm, y, rcond=None)[0]


def pstat(y, xv, ctrl=None):
    ok = np.isfinite(y) & np.isfinite(xv)
    if ctrl is not None:
        for c in ctrl: ok &= np.isfinite(c)
        return np.corrcoef(resid(y[ok], [c[ok] for c in ctrl]), resid(xv[ok], [c[ok] for c in ctrl]))[0, 1]
    return spearmanr(y[ok], xv[ok])[0]


def p_two(null, s0, centre=0.0):
    null = np.asarray(null); return (np.sum(np.abs(null - centre) >= abs(s0 - centre)) + 1) / (len(null) + 1)


SUM = []; KEEP = {}
for kind in KINDS:
    X, V = series(X0, kind); Robs = paircorr(X, V)
    RN = {nm: np.array([paircorr(*series(Sk, kind)) for Sk in NS]) for nm, NS in NULLS.items()}
    ref = 'leak' if 'leak' in RN else 'mc'; mu, sd = np.nanmean(RN[ref], 0), np.nanstd(RN[ref], 0); EXC = Robs - mu; Z = EXC / sd
    pd.DataFrame(dict(fam_i=[fams[i] for i in iu[0]], fam_j=[fams[j] for j in iu[1]], r_obs=Robs[iu], **{f'r_{k}_mean': np.nanmean(v, 0)[iu] for k, v in RN.items()},
                      r_null_sd=sd[iu], z=Z[iu], dist3_km=dist3, station_overlap=ovl, **COUP)).to_csv(f'{OUT}/pairs_{kind}.csv', index=False)
    zz = Z[iu][np.isfinite(Z[iu])]
    zn = np.concatenate([((Rk - mu) / sd)[iu] for Rk in RN[ref]]); zn = zn[np.isfinite(zn)]
    say(f'== A [{kind}] {len(zz)} pairs: mean r obs {np.nanmean(Robs[iu]):+.3f}, ' + ', '.join(f'{k} {np.nanmean(v[:, iu[0], iu[1]]):+.3f}' for k, v in RN.items())
        + f'; |z|>2 obs {np.mean(np.abs(zz) > 2):.2f} vs {ref}-null {np.mean(np.abs(zn) > 2):.2f}; sd(z) obs {zz.std():.2f} vs null {zn.std():.2f}')
    for name, xv in [('dist3', dist3), ('overlap', ovl)] + list(COUP.items()):
        line = dict(test='A', kind=kind, x=name, spearman=pstat(EXC[iu], xv))
        perm = []
        for _ in range(NPERM):
            p = rng.permutation(J); perm.append(pstat(EXC[np.ix_(p, p)][iu], xv))
        line['p_mantel'] = p_two(perm, line['spearman'])
        for nm, Rn in RN.items():
            line[f'p_{nm}'] = p_two([pstat((Rk - mu)[iu], xv) for Rk in Rn], line['spearman'])
        if name.startswith('G_'):
            line['partial'] = pstat(EXC[iu], xv, [dist3, ovl]); pp = []
            for _ in range(NPERM // 2):
                p = rng.permutation(J); pp.append(pstat(EXC[np.ix_(p, p)][iu], xv, [dist3, ovl]))
            line['p_partial'] = p_two(pp, line['partial'])
        line['primary'] = (kind == 'diff' and name == 'G_1h'); SUM.append(line); say('   ' + fmt(line))
    # ---------------- B
    lead = []
    for i, j in zip(*iu):
        a, b = sorted((int(fams[i]), int(fams[j]))); r = net.get((a, b))
        if r is None or not np.isfinite(r.q_lead) or r.q_lead >= 0.05: continue
        ldr = a if r.lead_ij_1h > r.lead_ji_1h else b; lead.append((i, j) if int(fams[i]) == ldr else (j, i))
    we = [(i, j) if lon[i] < lon[j] else (j, i) for i, j in zip(*iu)]
    close = [p for p, d_ in zip(we, dist3) if d_ < np.median(dist3)]
    BL = {}
    for L in LAGS:
        Ro = paircorr(X, V, L); RnL = {nm: [paircorr(*series(Sk, kind), L) for Sk in NS] for nm, NS in NULLS.items()}
        for nm, PR in (('leader->follower', lead), ('west->east', we), ('west->east close', close)):
            ai, bi = np.array([a for a, b in PR]), np.array([b for a, b in PR])
            asym = lambda R: np.nanmean(R[ai, bi] - R[bi, ai])
            line = dict(test='B', kind=kind, x=f'{nm} lag {L}', npairs=len(PR), asym=asym(Ro))
            perm = []
            for _ in range(NPERM):
                p = rng.permutation(J); perm.append(asym(Ro[np.ix_(p, p)]))
            line['p_perm'] = p_two(perm, line['asym'])
            for k_, Rl in RnL.items():
                an = [asym(R) for R in Rl]; line[f'{k_}_mean'] = float(np.mean(an)); line[f'p_{k_}'] = p_two(an, line['asym'], np.mean(an))
            line['null_sd'] = float(np.std(perm)); line['primary'] = False; SUM.append(line); say('   ' + fmt(line)); BL[(nm, L)] = line
    # ---------------- C
    def mat(Xk):
        Xv, Vv = series(Xk, kind); A = np.where(Vv, Xv, 0.0)
        m_ = A.sum(1) / np.maximum(Vv.sum(1), 1); A = np.where(Vv, A - m_[:, None], 0.0)
        s_ = np.sqrt((A ** 2).sum(1) / np.maximum(Vv.sum(1), 1)) + 1e-12; return A / s_[:, None], Vv
    A0, V0 = mat(X0); U, sv, Vt = np.linalg.svd(A0, full_matrices=False); fv = sv ** 2 / np.sum(sv ** 2)
    sur = []
    for _ in range(NSUR):
        As = np.empty_like(A0)
        for j in range(J): As[j] = np.roll(A0[j], rng.integers(A0.shape[1]))
        sur.append(np.linalg.svd(As, compute_uv=False))
    sur = np.array(sur); svn = {k: np.array([np.linalg.svd(mat(Sk)[0], compute_uv=False) for Sk in NS]) for k, NS in NULLS.items()}
    say(f'== C [{kind}] var fraction modes 1-4: ' + ', '.join(f'{v:.3f}' for v in fv[:4]) + '; sv / 95th pct: shift-surrogates ' +
        ', '.join(f'{a / b:.2f}' for a, b in zip(sv[:4], np.percentile(sur, 95, 0)[:4])) +
        ''.join(f'; {k} ' + ', '.join(f'{a / b:.2f}' for a, b in zip(sv[:4], np.percentile(v, 95, 0)[:4])) for k, v in svn.items()))
    for m in range(3):
        u = U[:, m] * np.sign(U[np.argmax(np.abs(U[:, m])), m])
        line = dict(test='C', kind=kind, x=f'mode {m + 1}', var_frac=fv[m], p_shift=(np.sum(sur[:, m] >= sv[m]) + 1) / (NSUR + 1),
                    **{f'p_{k}': (np.sum(v[:, m] >= sv[m]) + 1) / (len(v) + 1) for k, v in svn.items()},
                    participation=1 / np.sum(u ** 4), rho_lon=spearmanr(u, lon)[0], rho_along=spearmanr(u, along)[0], rho_depth=spearmanr(u, dep)[0],
                    top=' '.join(f'{fams[i]}({u[i]:+.2f})' for i in np.argsort(-np.abs(u))[:5]), primary=False)
        SUM.append(line); say('   ' + fmt(line))
    pd.DataFrame(U[:, :3], index=fams, columns=['u1', 'u2', 'u3']).assign(lon=lon, lat=lat, depth=dep, along_km=along).to_csv(f'{OUT}/svd_{kind}_loadings.csv')
    KEEP[kind] = dict(R=Robs, mu=mu, Z=Z, BL=BL, U=U, sv=sv, Vt=Vt, fv=fv, sur=sur, V0=V0)

# BH-FDR over every p value in the table
T = pd.DataFrame(SUM); pc = [c for c in T.columns if c.startswith('p_')]
allp = T[pc].stack(); order_ = np.argsort(allp.values); m_ = len(allp); q = np.empty(m_)
q[order_] = np.minimum.accumulate((allp.values[order_] * m_ / np.arange(1, m_ + 1))[::-1])[::-1]; q = np.minimum(q, 1)
Q = pd.Series(q, index=allp.index).unstack(); T = T.join(Q.add_prefix('q_'))
T.to_csv(f'{OUT}/summary.csv', index=False)
say(f'BH-FDR over {m_} p values: q < 0.05 for ' + (', '.join(f'{r.test}/{r.kind}/{r.x}/{c[2:]}' for r in T.itertuples() for c in Q.columns
                                                     if getattr(r, f'q_{c}', np.nan) < 0.05) or 'none'))
pr = T[T.primary].iloc[0]; say(f'PRIMARY (diff, G_1h): Spearman {pr.spearman:+.3f}, p_mantel {pr.p_mantel:.4f}, partial {pr.partial:+.3f} (p {pr.p_partial:.4f})')
open(f'{OUT}/summary.txt', 'w').write('\n'.join(LOG) + '\n')

# ---------------------------------------------------------------- figures
order = np.argsort(lon); lab = [fams[i] for i in order]
fig, ax = plt.subplots(len(KINDS), 4, figsize=(22, 5 * len(KINDS)))
for r_, kind in enumerate(KINDS):
    K_ = KEEP[kind]
    for c_, (M_, tt, vm, cm) in enumerate(((K_['R'], 'r observed', 0.8, 'RdBu_r'), (K_['mu'], 'r expected from leakage + noise null', 0.8, 'RdBu_r'), (K_['Z'], 'excess z', 4, 'PuOr_r'))):
        a = ax[r_, c_]; im = a.imshow(M_[np.ix_(order, order)], cmap=cm, vmin=-vm, vmax=vm); plt.colorbar(im, ax=a, shrink=0.7)
        a.set_xticks(range(J)); a.set_xticklabels(lab, fontsize=6, rotation=90); a.set_yticks(range(J)); a.set_yticklabels(lab, fontsize=6); a.set_title(f'{kind}: {tt}', fontsize=9)
    a = ax[r_, 3]; P_ = pd.read_csv(f'{OUT}/pairs_{kind}.csv'); nc = [c for c in P_.columns if c.startswith('r_') and c.endswith('_mean')][-1]
    sc = a.scatter(P_.G_1h, P_.r_obs - P_[nc], c=P_.dist3_km, s=12, cmap='viridis'); a.set_xscale('log'); a.axhline(0, color='k', lw=0.6); plt.colorbar(sc, ax=a, shrink=0.7, label='3-D distance (km)')
    s = T[(T.test == 'A') & (T.kind == kind) & (T.x == 'G_1h')].iloc[0]
    a.set_title(f'{kind}: excess r vs co-firing gain (1 h)\nSpearman {s.spearman:+.2f} (p_Mantel {s.p_mantel:.3f}); partial {s.partial:+.2f} (p {s.p_partial:.3f})', fontsize=9)
    a.set_xlabel('co-firing gain G (1 h)'); a.set_ylabel('r_obs - r_null')
fig.suptitle('A: do families that fire together also change together? (families sorted west to east)'); fig.tight_layout(); fig.savefig('figures/srcrcv_pair_patterns_A.png', dpi=90)

fig, ax = plt.subplots(1, len(KINDS), figsize=(6 * len(KINDS), 4.5))
for a, kind in zip(ax, KINDS):
    for (lbl, col) in (('leader->follower', 'C0'), ('west->east', 'C1'), ('west->east close', 'C2')):
        Ls = [KEEP[kind]['BL'][(lbl, L)] for L in LAGS]; ref = 'leak_mean' if 'leak_mean' in Ls[0] else 'mc_mean'
        a.errorbar(np.array(LAGS) + 0.05 * ['C0', 'C1', 'C2'].index(col), [l['asym'] - l[ref] for l in Ls], yerr=[2 * l['null_sd'] for l in Ls], fmt='o-', color=col, capsize=3, label=lbl)
    a.axhline(0, color='k', lw=0.6); a.set_xlabel('lag (bins, ~60 d)'); a.set_ylabel('r(A leads B) - r(B leads A), minus null mean')
    a.set_title(f'B [{kind}]: does one family change first? (bars ±2σ label-permutation)', fontsize=9); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig('figures/srcrcv_pair_patterns_B.png', dpi=90)

fig, ax = plt.subplots(len(KINDS), 4, figsize=(22, 4.5 * len(KINDS)))
for r_, kind in enumerate(KINDS):
    K_ = KEEP[kind]; fv, sur = K_['fv'], K_['sur']
    a = ax[r_, 0]; a.plot(np.arange(1, 11), K_['sv'][:10], 'ko-', label='data'); a.plot(np.arange(1, 11), np.percentile(sur, 95, 0)[:10], 'r--', label='shift-surrogate 95th pct')
    a.set_xlabel('mode'); a.set_ylabel('singular value'); a.legend(); a.set_title(f'C [{kind}]: is there a shared mode beyond chance?', fontsize=9)
    for m in range(2):
        sg = np.sign(K_['U'][np.argmax(np.abs(K_['U'][:, m])), m]); u = K_['U'][:, m] * sg; v = K_['Vt'][m] * sg * K_['sv'][m]
        a = ax[r_, 1 + m]; sc = a.scatter(lon, lat, c=u, cmap='RdBu_r', vmin=-0.6, vmax=0.6, s=30 + 20 * (dep - dep.min()), edgecolor='k')
        for i in range(J): a.annotate(fams[i], (lon[i], lat[i]), fontsize=6, xytext=(3, 3), textcoords='offset points')
        plt.colorbar(sc, ax=a, shrink=0.7); a.set_title(f'mode {m + 1} loadings ({fv[m]:.0%} var; size = depth)', fontsize=9)
        tt = dates.values if kind == 'detr' else dates.values[1:]; ax[r_, 3].plot(tt, v, label=f'mode {m + 1}')
    ax[r_, 3].legend(); ax[r_, 3].set_title('mode time functions', fontsize=9)
    for qq in QUAKES: ax[r_, 3].axvline(qq, color='k', ls='--', lw=0.7)
fig.tight_layout(); fig.savefig('figures/srcrcv_pair_patterns_C.png', dpi=90)
say('figures: figures/srcrcv_pair_patterns_{A,B,C}.png')
