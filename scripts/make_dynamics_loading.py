#!/usr/bin/env python
"""Data for the 'creeping patches load locked patches' figure of web/dynamics: every repeater family near the 2021 doublet and the 2022 M6.4
with its creep rate (Nadeau & Johnson slip of its repeats / window length) in two windows: 2017.0 .. doublet and doublet .. M6.4, its
first event, and the repeater-free distance around each hypocentre (nearest family that existed before the quake, 3-D)."""
import json, importlib.util
import numpy as np, pandas as pd
R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
TD = float(sh.dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(sh.dyr(['2022-12-20T10:34:24.77'])[0])
HYP = dict(S=(40.297833, -124.626, 16.51, TD), D=(40.3901667, -124.298, 27.04, TD), M64=(40.525, -124.423, 17.91, T64))
k = 111.2 * np.cos(np.radians(40.4))
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
F = pd.read_csv(f'{R}/data/sci/slip_history/families.csv'); F = F[F.n_allM.notna()].set_index('fam')
def dh(la, lo, p): return np.hypot((np.asarray(la) - p[0]) * 111.2, (np.asarray(lo) - p[1]) * k)
near = (dh(F.Latitude, F.Longitude, HYP['S']) <= 25) | (dh(F.Latitude, F.Longitude, HYP['D']) <= 25) | (dh(F.Latitude, F.Longitude, HYP['M64']) <= 20)
fams = []
for f, row in F[near].iterrows():
    g = E[E.fam == f]; rep = g[g.rep]
    def rate(a, b): x = rep[(rep.yr >= a) & (rep.yr < b)]; return float(10 * x.slip_nj_cm.sum() / (b - a)), int(len(x))
    ra, na = rate(2017.0, TD); rb, nb = rate(TD, T64)
    fams.append(dict(fam=int(f), lat=round(row.Latitude, 4), lon=round(row.Longitude, 4), depth=round(row.depth, 2), first=round(float(g.yr.min()), 4),
                     last=round(float(g.yr.max()), 4), n=int(len(g)), creep_before=round(ra, 1), n_before=na, creep_after=round(rb, 1), n_after=nb,
                     new_after=bool(TD <= g.yr.min() < T64)))
gaps = {}
for kq, (la, lo, z, t) in HYP.items():
    f = F[F.t_first_allM < t]; d = np.hypot(dh(f.Latitude, f.Longitude, (la, lo)), f.depth - z)
    if kq == 'M64':      # include families born after the doublet (they existed before the M6.4)
        pass
    i = int(np.argmin(d.values)); gaps[kq] = dict(nearest_km=round(float(d.min()), 2), fam=int(f.index[i]), n_within10=int((d <= 10).sum()), n_within15=int((d <= 15).sum()))
json.dump(dict(families=fams, gaps=gaps, TD=TD, T64=T64, hyp={k_: v[:3] for k_, v in HYP.items()}),
          open(f'{R}/web/dynamics/data/loading.json', 'w'), separators=(',', ':'))
print(len(fams), 'families;', gaps)
a = pd.DataFrame(fams); print('creeping before (>=1 repeat 2017..doublet):', (a.n_before > 0).sum(), '| active after:', (a.n_after > 0).sum(), '| new after:', a.new_after.sum())

# ---- all families within RADIUS km (3-D, family centre) of each hypocentre that existed before the rupture (user 2026-11-29: not only the
# user's selections). Sliding 1-yr repeat counts (monthly steps, 2012 .. rupture) and where the final year ranks among earlier windows.
RADIUS = 15.0
tf = E.groupby('fam').yr.min()
vol = {}
for kq, (la, lo, z, t) in HYP.items():
    d3 = np.hypot(np.hypot((F.Latitude - la) * 111.2, (F.Longitude - lo) * k), F.depth - z)
    fams = d3[(d3 <= RADIUS) & (tf.reindex(d3.index) < t)].index
    e = E[E.fam.isin(fams)].sort_values('yr')
    reps = e[e.rep]
    ends = np.arange(2013.0, t + 1e-9, 1 / 12)
    cnt = [int(((reps.yr >= s - 1) & (reps.yr < s)).sum()) for s in ends]
    final = int(((reps.yr >= t - 1) & (reps.yr < t)).sum())
    prior = np.array([c for s, c in zip(ends, cnt) if s <= t - 1])              # windows ending at least 1 yr before (no overlap with the final year)
    vol[kq] = dict(radius_km=RADIUS, n_fam=int(len(fams)), final_year=final, prior_median=float(np.median(prior)), prior_p95=float(np.percentile(prior, 95)),
                   prior_max=int(prior.max()), frac_prior_ge=float((prior >= final).mean()), n_prior_windows=int(len(prior)), n_indep=int(round((t - 1 - 2013) + 1)),
                   long_term_per_yr=float(len(reps[(reps.yr >= 2012) & (reps.yr < t - 1)]) / (t - 1 - 2012)),
                   series=[[round(s, 3), c] for s, c in zip(ends, cnt)],
                   fams=[dict(fam=int(f), lat=round(F.loc[f, 'Latitude'], 4), lon=round(F.loc[f, 'Longitude'], 4), depth=round(F.loc[f, 'depth'], 2),
                              d3=round(float(d3[f]), 2), first=round(float(tf[f]), 4),
                              ev=[[round(float(a), 4), round(float(m), 2), round(float(sl), 2)] for a, m, sl in zip(e[e.fam == f].yr, e[e.fam == f].Magnitude, e[e.fam == f].slip_nj_cm)])
                         for f in fams])
    print(kq, {k_: v for k_, v in vol[kq].items() if k_ not in ('series', 'fams')})
D = json.load(open(f'{R}/web/dynamics/data/loading.json')); D['volumes'] = vol
json.dump(D, open(f'{R}/web/dynamics/data/loading.json', 'w'), separators=(',', ':'))
