"""(2026-11-30, user: 'it could be a superposition') GPS offset 2013-12-24..2014-01-20 (vs 60 d before) fitted with COMBINED sources:
drought unloading + slip (Fortuna/Ferndale fault, deep slip under the tremor at slab2 depth or tremor depth), with and without a
uniform translation T. Same series, Green's functions, sigma and random-window null as scripts/sci_fortuna2014_gps.py (imported).
Each combination is tested against load alone (and T+load) by delta-chi2 on the null windows -> p. Output
data/sci/fortuna2014/gps_superposition.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fortuna2014_gps as A
days, M, V = A.series(); ns = len(M)
T, d = A.tremor_daily(); tw = T[(T.t >= '2013-12-24') & (T.t < '2014-01-21')]
clat, clon, cdep = float(tw.lat.median()), float(tw.lon.median()), float(tw.depth.median())
Fg = A.fault_geom(); Dg = A.deep_geom(clat, clon); DgT = A.deep_geom(clat, clon, cdep); GEO = {'fault': Fg, 'deep': Dg, 'deepT': DgT}
B = {'load': [A.green_load(M)],
     'fault': A.rect_green(M, Fg['lat'], Fg['lon'], Fg['dep'], Fg['strike'], Fg['dip'], Fg['L'], Fg['W'], [0.0, 90.0]),
     'deep': A.rect_green(M, Dg['lat'], Dg['lon'], Dg['dep'], Dg['strike'], Dg['dip'], Dg['L'], Dg['W'], [90.0, 0.0]),
     'deepT': A.rect_green(M, DgT['lat'], DgT['lon'], DgT['dep'], DgT['strike'], DgT['dip'], DgT['L'], DgT['W'], [90.0, 0.0])}
cols = A.design_cols(ns, B)
MOD = {'load': ['load'], 'load+fault': ['load', 'fault'], 'load+deep': ['load', 'deep'], 'load+deepT': ['load', 'deepT'],
       'load+fault+deep': ['load', 'fault', 'deep'], 'load+fault+deepT': ['load', 'fault', 'deepT'],
       'T+load': ['T', 'load'], 'T+load+fault': ['T', 'load', 'fault'], 'T+load+deep': ['T', 'load', 'deep'], 'T+load+deepT': ['T', 'load', 'deepT']}
BASE = {m: ('T+load' if m.startswith('T+') else 'load') for m in MOD}; BASE['load'] = None; BASE['T+load'] = None
L = A.W_DUR[1] - A.W_DUR[0]; NS = A.null_starts(L)
rows = []
for var in ('resid', 'resid+cme'):
    Y = V[var]; o = A.offsets(days, Y, *A.W_DUR)
    Nl = np.array([A.offsets(days, Y, t, t + L) for t in NS]); sd = np.nanstd(Nl, axis=0)
    y, s = o.ravel(), sd.ravel()
    def fit(yv):
        return {m: A.wls(yv, s, sum((cols[p] for p in parts), [])) for m, parts in MOD.items()}
    F = fit(y); NF = [fit(n.ravel()) for n in Nl]
    print(f'== {var} (n = {F["load"][2]} data; {len(NS)} null windows)')
    for m, parts in MOD.items():
        x, chi, n = F[m]; i = 0; info = {}
        for p in parts:
            k = len(cols[p]); xx = x[i:i + k]; i += k
            if p == 'load': info['water_mm'] = -xx[0] * 1e3
            if p == 'T': info.update(TE=xx[0], TN=xx[1], TU=xx[2])
            if p in GEO:
                sl = float(np.hypot(*xx)); info[f'{p}_Mw'] = A.mw_slip(sl, GEO[p]['L'], GEO[p]['W'])
                info[f'{p}_{"ll" if p == "fault" else "thrust"}_mm'] = 1e3 * xx[0]; info[f'{p}_{"rev" if p == "fault" else "ss"}_mm'] = 1e3 * xx[1]
        b = BASE[m]
        if b:
            dchi = F[b][1] - chi; nd = np.array([nf[b][1] - nf[m][1] for nf in NF]); p = float(np.mean(nd >= dchi))
        else:
            dchi, p = np.nan, np.nan
        # horizontal fit quality: fraction of the observed horizontal 'west' explained
        pred = np.column_stack([np.column_stack(sum((cols[q] for q in parts), [])) @ x]).reshape(ns, 3)
        info.update(pred_netE=float(np.nanmedian(np.where(np.isfinite(o[:, 0]), pred[:, 0], np.nan))), obs_netE=float(np.nanmedian(o[:, 0])),
                    pred_netU=float(np.nanmedian(np.where(np.isfinite(o[:, 2]), pred[:, 2], np.nan))), obs_netU=float(np.nanmedian(o[:, 2])))
        rows.append(dict(variant=var, model=m, chi2=chi, vs=b, dchi2=dchi, p_null=p, **info))
        print(f'  {m:17s} chi2 {chi:7.1f}' + (f'  vs {b}: dchi2 {dchi:5.1f} p {p:.3f}' if b else ' ' * 30)
              + f'  | net E pred {info["pred_netE"]:+.2f} obs {info["obs_netE"]:+.2f}, U pred {info["pred_netU"]:+.2f} obs {info["obs_netU"]:+.2f} | '
              + ' '.join(f'{k} {v:.3g}' for k, v in info.items() if k.endswith(('Mw', 'water_mm', '_mm')) and not k.startswith('pred')))
pd.DataFrame(rows).to_csv('/home/seismic/LFE/data/sci/fortuna2014/gps_superposition.csv', index=False)
