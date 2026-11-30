#!/usr/bin/env python
"""Do the observations follow SURFACES? For each stage-3 component (station 0-3 km apparent amplitudes ± SD, both kappa runs),
fit smooth surfaces f(x,y) = mean + GP(L) with FIXED correlation length L in {10,20,40,80} km and NO station-specific term
(only the station measurement errors), plus a planar-trend variant (mean + a*x + b*y), and score each by leave-one-station-out
(leave-one-SITE-out, 5 km) prediction: chi2_LOSO = sum ((d_i - pred_i)^2 / (sd_i^2 + predvar_i)). Compare with the constant (network mean) model.
A surface 'explains' the observations if it beats the constant model in LOSO. Prints the variance explained and residuals.
Outputs data/sci/dvv_3d/stage3/surfaces/{scores.csv, best_surfaces.npz}; figures/sci_dvv_3d_s3_surfaces.png"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

J = json.load(open('data/sci/dvv_3d/stage3/viewer.json'))
st = pd.DataFrame(J['stations']).set_index('sta')
lat0 = st.lat.mean(); kx = 111.2 * np.cos(np.radians(lat0)); ky = 111.2
def xy(lat, lon): return np.c_[(np.asarray(lon) - st.lon.mean()) * kx, (np.asarray(lat) - lat0) * ky]
COMPS = [k for k in J['components'] if k != 'ENV_amp']

def gp_fit(X, d, s, L, sig, Xs=None):
    """mean marginalised (broad prior), exponential cov sig^2 exp(-r/L) + diag(s^2)."""
    r = np.linalg.norm(X[:, None] - X[None], axis=2)
    K = sig ** 2 * np.exp(-r / L) + np.diag(s ** 2)
    Ki = np.linalg.inv(K); one = np.ones(len(d))
    mu = one @ Ki @ d / (one @ Ki @ one)
    res = d - mu
    if Xs is None: return mu, None
    rs = np.linalg.norm(Xs[:, None] - X[None], axis=2); ks = sig ** 2 * np.exp(-rs / L)
    pred = mu + ks @ Ki @ res
    var = sig ** 2 - np.einsum('ij,jk,ik->i', ks, Ki, ks)
    return pred, np.maximum(var, 0)

SITE_KM = 5.0   # leave-one-SITE-out: stations within SITE_KM of the held-out one are also removed (co-located KCPB/KCPC etc.)
def loso(X, d, s, model):
    n = len(d); c2 = 0; preds = np.zeros(n)
    for i in range(n):
        m = np.linalg.norm(X - X[i], axis=1) > SITE_KM
        p, v = model(X[m], d[m], s[m], X[i:i + 1]); preds[i] = p[0]
        c2 += (d[i] - p[0]) ** 2 / (s[i] ** 2 + (v[0] if v is not None else 0))
    return c2, preds

rows = []; best = {}
for kap in ('k1', 'kprof'):
    for k in COMPS:
        S = J['components'][k]['kappa_runs'][kap]
        sta = [s for s in S if S[s].get('amp') is not None and S[s].get('amp_sd') and s in st.index]
        if len(sta) < 8: continue
        d = np.array([S[s]['amp'] for s in sta]); s = np.array([S[s]['amp_sd'] for s in sta]); X = xy(st.loc[sta].lat, st.loc[sta].lon)
        w = 1 / s ** 2; mu = (w * d).sum() / w.sum()
        # constant model (network mean)
        def const(Xt, dt, st_, Xs):
            ww = 1 / st_ ** 2; m = (ww * dt).sum() / ww.sum(); return np.full(len(Xs), m), np.full(len(Xs), 1 / ww.sum())
        c0, p0 = loso(X, d, s, const)
        rows.append(dict(kappa=kap, comp=k, model='network mean', n=len(d), chi2_loso=c0, chi2_per_sta=c0 / len(d), rms_resid=np.sqrt(np.mean((d - p0) ** 2))))
        # planar trend
        def plane(Xt, dt, st_, Xs):
            A = np.c_[np.ones(len(dt)), Xt]; W = np.diag(1 / st_ ** 2); cf = np.linalg.solve(A.T @ W @ A, A.T @ W @ dt)
            C = np.linalg.inv(A.T @ W @ A); As = np.c_[np.ones(len(Xs)), Xs]; return As @ cf, np.einsum('ij,jk,ik->i', As, C, As)
        c1, p1 = loso(X, d, s, plane)
        rows.append(dict(kappa=kap, comp=k, model='planar trend', n=len(d), chi2_loso=c1, chi2_per_sta=c1 / len(d), rms_resid=np.sqrt(np.mean((d - p1) ** 2))))
        # GP surfaces with fixed L; field SD set from the excess scatter of the data around the mean
        sig = np.sqrt(max(np.var(d) - np.mean(s ** 2), (0.25 * np.std(d)) ** 2))
        for L in (3, 5, 10, 20, 40, 80):
            cL, pL = loso(X, d, s, lambda a, b, c, e: gp_fit(a, b, c, L, sig, e))
            rows.append(dict(kappa=kap, comp=k, model=f'surface L={L} km', n=len(d), chi2_loso=cL, chi2_per_sta=cL / len(d), rms_resid=np.sqrt(np.mean((d - pL) ** 2))))
        R = pd.DataFrame([r for r in rows if r['kappa'] == kap and r['comp'] == k])
        b = R.loc[R.chi2_loso.idxmin()]
        best[(kap, k)] = (b.model, sta, d, s, X, sig)
Sc = pd.DataFrame(rows); Sc.to_csv('data/sci/dvv_3d/stage3/surfaces/scores.csv', index=False)
P = Sc[Sc.kappa == 'k1'].pivot_table(index='comp', columns='model', values='chi2_per_sta').round(2)
print('LOSO chi2 per station (lower = better prediction of unseen stations; k1):'); print(P.to_string())
print(); print('best model per component (k1):'); print(Sc[Sc.kappa == 'k1'].loc[Sc[Sc.kappa == 'k1'].groupby('comp').chi2_loso.idxmin()][['comp', 'model', 'chi2_per_sta', 'rms_resid']].round(3).to_string())

# figure: best surface for the quake components + residuals at stations
show = ['drop0_M7', 'level_M7', 'drop0_Ferndale', 'drop0_Petrolia', 'ENV_sin', 'ramp21']
lon = np.linspace(-124.45, -123.0, 120); lat = np.linspace(39.45, 40.65, 110); LO, LA = np.meshgrid(lon, lat); Xg = xy(LA.ravel(), LO.ravel())
coast = pd.read_csv('data/maps/coast_ne10m_mtj.csv')
fig, axs = plt.subplots(2, 3, figsize=(16, 10))
for ax, k in zip(axs.ravel(), show):
    if ('k1', k) not in best: ax.set_visible(False); continue
    mdl, sta, d, s, X, sig = best[('k1', k)]
    if mdl.startswith('surface'):
        L = float(mdl.split('=')[1].split()[0]); G, _ = gp_fit(X, d, s, L, sig, Xg)
    elif mdl == 'planar trend':
        A = np.c_[np.ones(len(d)), X]; W = np.diag(1 / s ** 2); cf = np.linalg.solve(A.T @ W @ A, A.T @ W @ d); G = np.c_[np.ones(len(Xg)), Xg] @ cf
    else:
        G = np.full(len(Xg), (d / s ** 2).sum() / (1 / s ** 2).sum())
    vm = np.percentile(np.abs(d), 90)
    im = ax.pcolormesh(LO, LA, G.reshape(LA.shape), cmap='RdBu', vmin=-vm, vmax=vm, shading='auto')
    ax.plot(coast.lon, coast.lat, 'k-', lw=1)
    sc = ax.scatter(st.loc[sta].lon, st.loc[sta].lat, c=d, cmap='RdBu', vmin=-vm, vmax=vm, s=60 + 0 * d, edgecolors='k', zorder=3)
    for nm, x0, y0 in zip(sta, st.loc[sta].lon, st.loc[sta].lat): ax.text(x0 + 0.02, y0 + 0.02, nm.split('.')[1], fontsize=6)
    c0 = Sc[(Sc.kappa == 'k1') & (Sc.comp == k) & (Sc.model == 'network mean')].chi2_per_sta.iloc[0]
    cb = Sc[(Sc.kappa == 'k1') & (Sc.comp == k) & (Sc.model == mdl)].chi2_per_sta.iloc[0]
    ax.set_title(f'{k}: best = {mdl}\nLOSO χ²/sta {cb:.2f} vs network mean {c0:.2f}', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8, label='apparent dv/v (%)'); ax.set_xlim(-124.45, -123.0); ax.set_ylim(39.45, 40.65)
fig.suptitle('Best-fitting surface per cause (station values = circles, same colour scale); chosen by leave-one-station-out prediction', fontsize=11)
fig.tight_layout(); fig.savefig('figures/sci_dvv_3d_s3_surfaces.png', dpi=120)
