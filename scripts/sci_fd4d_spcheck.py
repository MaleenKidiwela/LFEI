#!/usr/bin/env python3
"""Ferndale Vp/Vs, step A (plans/ferndale_timelapse_vpvs_plan_v2.md; rewritten after Fable code review
plans/ferndale_timelapse_vpvs_code_review.md fixes 1-7): data-space S-P residual change per source block and epoch.
r = (tS - tP)_obs - (TS - TP)_3D, same event and station (origin time cancels); 3-D times from scripts/sci_fd4d_rays.py (0.75 km,
Furlong Vp, Vp/Vs 1.78, fixed hypoDD hypocentres). Pairs with P and S on different instrument bands dropped; |r - station median| < 1 s.
Source blocks (source-side test): interseismic_box, deep_west, deep_east. Joint regression per block and comparison:
  r = a[station-band] + b[station-band] . (x, y, z)  (source-position control, review fix 3)  + step[epoch]  (epochs vs a reference)
station-bands need >= NMIN pairs in the reference; uncertainty from one joint event bootstrap (fix 5). Unmatched version (no x,y,z
terms) reported beside it. Slip patch (only 2 events inside before the M6.4) as a crossing-ray test (fix 2): sources outside the patch,
r = a[sb] + b[sb].(x,y,z) + c[epoch] + f[epoch] * tS_patch, f = fractional S-slowness (Vp/Vs at fixed Vp) change inside the patch
relative to the reference epoch. Comparisons: E1b-E1a (real-data floor, no big quake), E2-E1, E2-E1b, E3a-E1, E3b-E1, E5-E1.
Checks (fix 6): M >= 2; no HN; E1 without 2014; E3a without the first 2 days. Block-confined Vp/Vs: d(S-P) / median S time in block.
Outputs data/sci/ferndale_4d/spcheck_results.csv, spcheck_pairs.parquet."""
import sys, numpy as np, pandas as pd
R0 = '/home/seismic/LFE'; B = f'{R0}/data/sci/ferndale_4d'; NMIN = 15; NBOOT = 300
_g = {}; _argv = sys.argv; sys.argv = sys.argv[:1]
_src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_src[:_src.index('Ev = pd.read_csv')], _g)   # own namespace (fix 1)
sys.argv = _argv; xy = _g['xy']
T64 = pd.Timestamp('2022-12-20 10:34:24')
EP = [('E1a', '2014-01-01', '2019-01-01'), ('E1b', '2019-01-01', '2021-12-20 20:10'), ('E2', '2021-12-20 20:10', '2022-12-20 10:34'),
      ('E3a', '2022-12-20 10:34', '2023-01-19 10:34'), ('E3b', '2023-01-19 10:34', '2024-12-05 18:44'), ('E5', '2024-12-05 18:44', '2027-01-01')]
BLK = {'interseismic_box': dict(x=(5, 10), y=(-7, -4), z=(17, 20)), 'deep_west': dict(x=(-15, 3), y=(-12, -3), z=(22, 28)),
       'deep_east': dict(x=(3, 20), y=(-12, -3), z=(22, 28))}
PATCH = dict(x=(0, 16), y=(-2, 2), z=(14, 22))

obs = pd.read_parquet(f'{B}/obs.parquet')
pk = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run/pick_table.csv', usecols=['event_id', 'code', 'phase', 'cha'])
obs = obs.merge(pk.rename(columns={'event_id': 'eid'}), on=['eid', 'code', 'phase'], how='left')
obs['band'] = obs.cha.str[:2].replace({'SH': 'EH', 'BH': 'HH', 'HL': 'HN'})
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19])
R['x'], R['y'] = xy(R.lat.values, R.lon.values); R['ep'] = None
for n, a, b in EP:
    R.loc[(R.t >= a) & (R.t < b), 'ep'] = n
P_ = obs[obs.phase == 'P'].set_index(['eid', 'code']); S_ = obs[obs.phase == 'S'].set_index(['eid', 'code'])
J = P_[['t_obs', 'T_eik', 'band']].join(S_[['t_obs', 'T_eik', 'band']], lsuffix='_P', rsuffix='_S', how='inner').reset_index()
J = J[J.band_P == J.band_S].copy(); J['band'] = J.band_S; J['sb'] = J.code + '.' + J.band
J['r'] = (J.t_obs_S - J.t_obs_P) - (J.T_eik_S - J.T_eik_P)
J = J[(J.r - J.groupby('sb').r.transform('median')).abs() < 1.0]
J = J.merge(R[['id', 'ep', 'mag', 'x', 'y', 'depth', 't']], left_on='eid', right_on='id')
C = pd.read_parquet(f'{B}/rays_cells.parquet', filters=[('phase', '==', 'S')])
mP = C.ix.between(PATCH['x'][0], PATCH['x'][1] - 1) & C.iy.between(PATCH['y'][0], PATCH['y'][1] - 1) & C.iz.between(PATCH['z'][0], PATCH['z'][1] - 1)
J = J.join(C[mP].groupby(['eid', 'code']).t_s.sum().rename('tS_patch'), on=['eid', 'code']); J['tS_patch'] = J.tS_patch.fillna(0.)
for n, c in BLK.items():
    m = C.ix.between(c['x'][0], c['x'][1] - 1) & C.iy.between(c['y'][0], c['y'][1] - 1) & C.iz.between(c['z'][0], c['z'][1] - 1)
    J = J.join(C[m].groupby(['eid', 'code']).t_s.sum().rename(f'tS_{n}'), on=['eid', 'code'])
J['inpatch'] = J.x.between(*PATCH['x']) & J.y.between(*PATCH['y']) & J.depth.between(*PATCH['z'])
J['blk'] = None
for n, c in BLK.items():
    J.loc[J.x.between(*c['x']) & J.y.between(*c['y']) & J.depth.between(*c['z']), 'blk'] = n
J.to_parquet(f'{B}/spcheck_pairs.parquet')
print(f'pairs {len(J)} (same band); per epoch', J.ep.value_counts().to_dict(), '; per block', J.blk.value_counts().to_dict(), flush=True)
rng = np.random.default_rng(0)


def design(g, ref, cmps, pos=True, patch=False):
    """columns: station-band intercepts (+ position slopes) + epoch steps (+ epoch x tS_patch)"""
    sbs = sorted(g.sb.unique()); isb = {s: i for i, s in enumerate(sbs)}; k = g.sb.map(isb).values; n = len(g)
    cols = [np.eye(len(sbs))[k]]
    if pos:
        for v in ('x', 'y', 'depth'):
            q = (g[v] - g.groupby('sb')[v].transform('mean')).values
            cols.append(np.eye(len(sbs))[k] * q[:, None])
    names = []
    for e in cmps:
        cols.append(g.ep.isin([e]).values[:, None].astype(float)); names.append(f'step_{e}')
    if patch:
        for e in [ref] + cmps if isinstance(ref, str) else ref + cmps:
            pass
        cols.append((g.tS_patch.values * g.ep.isin(ref if isinstance(ref, list) else [ref]).values)[:, None]); names.append('f_ref')
        for e in cmps:
            cols.append((g.tS_patch.values * g.ep.isin([e]).values)[:, None]); names.append(f'f_{e}')
    X = np.hstack(cols); return X, names


def fit(g, ref, cmps, pos=True, patch=False):
    X, names = design(g, ref, cmps, pos, patch)
    beta = np.linalg.lstsq(X, g.r.values, rcond=None)[0]; return dict(zip(names, beta[-len(names):]))


def run(g, ref, cmps, pos=True, patch=False):
    refl = ref if isinstance(ref, list) else [ref]
    g = g[g.ep.isin(refl + cmps)].copy()
    cnt = g[g.ep.isin(refl)].groupby('sb').size(); g = g[g.sb.isin(cnt[cnt >= NMIN].index)]
    if patch:
        hit = g[g.tS_patch > 0.3].groupby(['sb', 'ep']).size().unstack(fill_value=0)
        keep = hit.index[(hit.reindex(columns=refl, fill_value=0).sum(axis=1) >= 5)]; g = g[g.sb.isin(keep)]
    cmps = [e for e in cmps if (g.ep == e).sum() >= NMIN]                        # keep epochs with data (others reported as missing)
    g = g[g.ep.isin(refl + cmps)]
    if g.empty or not cmps:
        return None
    est = fit(g, ref, cmps, pos, patch)
    ev = g.eid.unique(); grp = {e: np.where(g.eid.values == e)[0] for e in ev}; bs = []
    for _ in range(NBOOT):
        idx = np.concatenate([grp[e] for e in rng.choice(ev, len(ev))]); gb = g.iloc[idx]
        try:
            bs.append(fit(gb, ref, cmps, pos, patch))
        except Exception:
            pass
    sd = {k: float(np.nanstd([b.get(k, np.nan) for b in bs])) for k in est}
    return est, sd, dict(n_pairs=len(g), n_sb=g.sb.nunique(), n_ev={e: int(g[g.ep == e].eid.nunique()) for e in refl + cmps})


COMPS = [('E1a', ['E1b']), (['E1a', 'E1b'], ['E2', 'E3a', 'E3b', 'E5']), ('E1b', ['E2'])]
VAR = {'main': lambda g: g, 'M>=2': lambda g: g[g.mag >= 2], 'noHN': lambda g: g[g.band != 'HN'],
       'E1_no2014': lambda g: g[~((g.ep == 'E1a') & (g.t < '2015-01-01'))], 'E3a_no2d': lambda g: g[~((g.ep == 'E3a') & (g.t < T64 + pd.Timedelta('2D')))]}
rows = []
for vname, vf in VAR.items():
    for blk in BLK:
        g0 = vf(J[J.blk == blk])
        tin = g0[f'tS_{blk}'].median()
        for ref, cmps in COMPS:
            for pos in (True, False):
                out = run(g0, ref, cmps, pos)
                if out is None:
                    continue
                est, sd, info = out
                for k, v in est.items():
                    rows.append(dict(variant=vname, block=blk, ref='E1' if isinstance(ref, list) else ref, cmp=k.replace('step_', ''), pos_control=pos,
                                     dSP_ms=v * 1e3, sd_ms=sd[k] * 1e3, n_pairs=info['n_pairs'], n_sb=info['n_sb'], n_ev=str(info['n_ev']),
                                     S_time_in_block_s=tin, dlnVpVs_if_in_block_pct=v / tin * 100 if tin and tin > 0 else np.nan))
    # slip patch, crossing rays from sources outside the patch
    g0 = vf(J[~J.inpatch])
    for ref, cmps in COMPS:
        out = run(g0, ref, cmps, True, patch=True)
        if out is None:
            continue
        est, sd, info = out
        for e in [k[2:] for k in est if k.startswith('f_') and k != 'f_ref']:
            fk = f'f_{e}'
            rows.append(dict(variant=vname, block='slip_patch_crossing', ref='E1' if isinstance(ref, list) else ref, cmp=e, pos_control=True,
                             dSP_ms=np.nan, sd_ms=np.nan, n_pairs=info['n_pairs'], n_sb=info['n_sb'], n_ev=str(info['n_ev']),
                             S_time_in_block_s=np.nan, dlnVpVs_if_in_block_pct=(est[fk] - est['f_ref']) * 100,
                             sd_pct=np.hypot(sd[fk], sd['f_ref']) * 100))
    print('variant done', vname, flush=True)
T = pd.DataFrame(rows); T.to_csv(f'{B}/spcheck_results.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
cols = ['variant', 'block', 'ref', 'cmp', 'pos_control', 'dSP_ms', 'sd_ms', 'n_sb', 'n_ev', 'dlnVpVs_if_in_block_pct']
print(T[T.variant == 'main'][cols + (['sd_pct'] if 'sd_pct' in T else [])].round(3).to_string(index=False))
print(T[(T.variant != 'main') & T.pos_control][cols].round(2).to_string(index=False))
