"""(2026-11-30) Superposition follow-up: load + BROAD deep slow slip on the southern Cascadia interface (ETS-like, tremor depth band)
instead of the small tremor patch. Patches: interface plane fitted to slab2 nodes 25-45 km deep in 40.0-42.0 N (all lon), length
along strike = 40.0-42.0 N (~220 km), down-dip 25-45 km; variants shifted north (40.5-42.5 N) and narrower depth (28-40 km).
Thrust + strike-slip components. Fit load+broad and T+load+broad; null as in sci_fortuna2014_gps.py. -> gps_superposition_broad.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fortuna2014_gps as A
days, M, V = A.series(); ns = len(M)
S = pd.read_csv('/home/seismic/LFE/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
S['lon'] = np.where(S.lon > 180, S.lon - 360, S.lon); S['z'] = -S.dep
def broad(la0, la1, z0, z1):
    s = S[S.lat.between(la0, la1) & S.z.between(z0, z1)]
    e, n = A.en(s.lat.values, s.lon.values)
    c, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(e)), e, n]), s.z.values, rcond=None)
    dip = np.degrees(np.arctan(np.hypot(c[1], c[2]))); strike = (np.degrees(np.arctan2(c[1], c[2])) - 90) % 360
    lat, lon = s.lat.mean(), s.lon.mean(); zc = c[0] + c[1] * A.en(lat, lon)[0] + c[2] * A.en(lat, lon)[1]
    g = dict(lat=float(lat), lon=float(lon), dep=float(zc), strike=float(strike), dip=float(dip), L=(la1 - la0) * 111.195 / max(abs(np.cos(np.radians(strike))), 0.5),
             W=(z1 - z0) / np.sin(np.radians(dip)), n=len(s))
    return g, A.rect_green(M, g['lat'], g['lon'], g['dep'], g['strike'], g['dip'], g['L'], g['W'], [90.0, 0.0])
VARS = {'broad_40-42N_25-45km': (40.0, 42.0, 25, 45), 'broad_40.5-42.5N_25-45km': (40.5, 42.5, 25, 45), 'broad_40-42N_28-40km': (40.0, 42.0, 28, 40)}
B = {'load': [A.green_load(M)]}; GEO = {}
for k, a in VARS.items():
    GEO[k], B[k] = broad(*a); print(k, {kk: round(v, 2) if isinstance(v, float) else v for kk, v in GEO[k].items()})
cols = A.design_cols(ns, B)
L = A.W_DUR[1] - A.W_DUR[0]; NS = A.null_starts(L); rows = []
for var in ('resid', 'resid+cme'):
    o = A.offsets(days, V[var], *A.W_DUR); Nl = np.array([A.offsets(days, V[var], t, t + L) for t in NS]); s = np.nanstd(Nl, axis=0).ravel()
    MOD = {'load': ['load'], 'T+load': ['T', 'load']}
    for k in VARS:
        MOD.update({k: [k], f'load+{k}': ['load', k], f'T+load+{k}': ['T', 'load', k]})
    fit = lambda yv: {m: A.wls(yv, s, sum((cols[p] for p in parts), [])) for m, parts in MOD.items()}
    F = fit(o.ravel()); NF = [fit(n.ravel()) for n in Nl]
    print(f'== {var}')
    for m, parts in MOD.items():
        x, chi, n = F[m]
        b = None if m in ('load', 'T+load') else ('T+load' if m.startswith('T+') else ('load' if m.startswith('load+') else None))
        if b is None and m not in ('load', 'T+load'):
            chi0 = float(np.nansum((o.ravel() / s) ** 2)); dchi = chi0 - chi
            nd = np.array([float(np.nansum((nn.ravel() / s) ** 2)) - nf[m][1] for nn, nf in zip(Nl, NF)]); b = 'none'
        elif b:
            dchi = F[b][1] - chi; nd = np.array([nf[b][1] - nf[m][1] for nf in NF])
        pred = (np.column_stack(sum((cols[q] for q in parts), [])) @ x).reshape(ns, 3)
        info = {'pred_netE': float(np.nanmedian(np.where(np.isfinite(o[:, 0]), pred[:, 0], np.nan))), 'obs_netE': float(np.nanmedian(o[:, 0])),
                'pred_netU': float(np.nanmedian(np.where(np.isfinite(o[:, 2]), pred[:, 2], np.nan))), 'obs_netU': float(np.nanmedian(o[:, 2]))}
        i = 0
        for p in parts:
            kk = len(cols[p]); xx = x[i:i + kk]; i += kk
            if p == 'load': info['water_mm'] = -xx[0] * 1e3
            if p in GEO: info['Mw'] = A.mw_slip(float(np.hypot(*xx)), GEO[p]['L'], GEO[p]['W']); info['thrust_mm'] = 1e3 * xx[0]; info['ss_mm'] = 1e3 * xx[1]
        p_ = float(np.mean(nd >= dchi)) if b else np.nan
        rows.append(dict(variant=var, model=m, chi2=chi, vs=b, dchi2=dchi if b else np.nan, p_null=p_, **info))
        print(f'  {m:32s} chi2 {chi:7.1f}' + (f' vs {b:7s} dchi2 {dchi:6.1f} p {p_:.3f}' if b else ' ' * 33)
              + f' | E pred {info["pred_netE"]:+.2f} obs {info["obs_netE"]:+.2f} U pred {info["pred_netU"]:+.2f} obs {info["obs_netU"]:+.2f} | '
              + ' '.join(f'{k} {v:.3g}' for k, v in info.items() if k in ('water_mm', 'Mw', 'thrust_mm', 'ss_mm')))
pd.DataFrame(rows).to_csv('/home/seismic/LFE/data/sci/fortuna2014/gps_superposition_broad.csv', index=False)
