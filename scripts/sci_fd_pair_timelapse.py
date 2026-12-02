#!/usr/bin/env python3
"""Pair time-lapse of S-P through the 2022 M6.4 slip patch from cross-correlation differential times
(step 4 of plans/ferndale_vpvs_refine_advice.md, 2026-12-01; revised after plans/ferndale_vpvs_cc_code_review.md,
fixes 1-8 and 11).

Aim (user framing): not a proof of "no change". The script gives, for ONE main contrast (after minus before the
M6.4) and a few secondary ones, the estimate of the Vp/Vs change, its 1-sigma, the support behind it (how many pairs
link the two periods, how many rows have path in the patch, which stations) and the detection limit.

Physical picture
  Two neighbouring events i (earlier), j (later) at station k. sp_k = (tS - tP)_j - (tS - tP)_i from cross-correlation:
  free of both origin times and of the station clock. Two things change sp_k:
    (1) the two events are not at the same place: sp_k = (gS - gP)_k . dx, with g the travel-time gradient at the
        source (s/km) and dx the relative position. Toy numbers: gS - gP ~ 0.1 s/km, so 100 m = 10 ms.
    (2) the medium changed between the two origin times: a Vp/Vs change c (fraction, Vp fixed) inside a block adds
        X_k c to S-P, X_k = S travel time of that ray inside the block. Toy numbers: 1 % x 1 s = 10 ms.
  (1) has a 3-parameter pattern over stations, (2) follows X_k; the position term is removed from data and model alike.
  What the data can link: before the M6.4 the sources lie SOUTH of and below the patch, after it mostly inside. A
  before/after value needs a pair with one event on each side (a 'link pair') and a station whose ray from the
  southern source crosses the patch. That is a path average along those few rays, not a block average.

Data
  S-P product of scripts/sci_fd_ccdt.py (--sp DIR/sp_pairs.parquet), rows --sel (sel_main | sel_NE | sel_N | sel_E |
  sel_NEZ = NE, or Z at vertical-only stations) AND same_era (review rule R5); variants with all eras fit station x
  response-era terms. Error columns are RELATIVE weights only (rule R6): sigma_k^2 = err_S^2 + err_P^2 + floor^2
  (--err-floor 3 ms); rows beyond the product's error table (separation > 1.5 km) take the values of the 1.25-1.5 km
  rows of the same cc class.
  Strong motion: --sp data/sci/ferndale_ccdt_hn (or _hn_s07; the 56 stations plus 7 HN stations) with --rays-extra
  data/sci/ferndale_4d_hn (rays of the HN stations, run_main positions) and --era-major
  data/sci/ferndale_hn/arrays/meta.npz (HN stations: response era = major changes only; without it the strict rule).
  PROVISIONAL until the review of the HN extension passes. (--sp-extra adds a second product with other stations.)
  --max-sep-link S: rows with separation between --max-sep and S are kept only for pairs that straddle the M6.4
  (for the product measured to 2.5 km, data/sci/ferndale_ccdt_wide).
  Rays (--rays): data/sci/ferndale_4d_all56/ (hypoDD catalogue positions run_main) or ..._all56_cc/ (cc hypoDD
  positions run_cc_main; then also --reloc .../run_cc_main/reloc.csv so that separations are taken from those
  positions). 0.75 km eikonal, Furlong Vp, Vp/Vs 1.78: P and S time, gradient at the source (TM frame), S time
  per 1-km cell in fault coordinates (ix, iy, iz).
  Blocks (X = S time of the ray in the block):
    patch  slip patch x 0..16, |y| <= 2, z 14..22 km
    ctrl   south of the fault, x 0..16, y -8..-4, z 14..22. It CONTAINS the pre-M6.4 sources: a source volume
           before the M6.4, not a path control.
    north  x 0..24, y 4..8, z 14..22: few sources (14-16 events); the rays from the southern sources to BK.JCC run
           through it after the patch (a control on the same path, outside the patch).
    narrow |y| <= 1 km of the patch, for one injection only.
  Time bins: E1a 2014-18, E1b 2019-doublet, E2 doublet-M6.4, E3a M6.4+0-30 d, E3b 30 d-M7.0, E5 after M7.0.
  Models: 'two_bins' pre / post M6.4 (the main contrast post-pre); 'refE1' E1 (= E1a+E1b), E2, E3a, E3b, E5 (contrasts
  E3b-E1, E5-E3b, E2-E1); 'six_bins' with reference E1a (contrast E1b-E1a).

Method
  1 e_k = sp_k - [(TS - TP)_j - (TS - TP)_i]  (eikonal times at the hypoDD positions).
  2 per pair, unknown correction dx (3; TM east, north, depth) to the relative position: e_k = G_k . dx + ...,
    G_k = mean over the two events of (gS - gP)_k. Pairs need >= --min-sta (5) stations.
  3 model of what is left, per block B (patch and the control blocks):
      shared static ('shared'):  (X_j - X_i) c0_B + X_j c_B[bin_j] - X_i c_B[bin_i]     for every pair
      links only ('links'):      pairs with both events in one bin get their own static term per bin,
                                 (X_j - X_i) c0in_B[bin]; only link pairs (two bins) carry c_B[bin] (and one c0_B).
    c0 = static error of the reference model in the block, c[bin] = change relative to the reference bin.
    'shared' lets pairs inside a bin move c[bin] through (X_j - X_i)(c0 + c[bin]): that compares source groups in
    SPACE. 'links' keeps time and space apart and is the main version.
    + s[k, era_j] - s[k, era_i] (station x response era, all-era variants); optional station x time-bin terms.
    dx is eliminated exactly: in the error-weighted space the rows of each pair (data and design) are projected on
    the complement of the 3 columns of G (equivalent to solving for dx jointly). With a dx prior S (km) dx is damped
    instead (Gaussian prior of S km per component; allows 4 stations). The prior treats the row errors as ABSOLUTE
    errors, which they are not (rule R6); the 0.1 and 0.3 km variants bracket it.
    Robust: 3 passes; Huber weights (corner 1.5 x robust sigma) from the projected residuals, then re-projection.
  4 uncertainty: bootstrap over EVENTS (--nboot 300; events drawn with replacement, a pair counts m_i x m_j times;
    weights and projection of the fit kept): sd = half the 16-84 % range, and the 2.5-97.5 % range (tails are heavy:
    draws that lose the few linking rows). Station jackknife sigma (each station left out; jk_lost = stations
    without which the contrast cannot be estimated at all). noise = max of the two.
  Unit: per cent Vp/Vs change (= S-slowness change at fixed Vp) along the sampled paths in the block; 1 % = 10 ms
  of S-P per second of S path.

Support columns (per contrast A-B)
  n_link_pairs      pairs with one event in A and one in B (the only pairs that compare the two periods in time)
  n_link_rows_X     rows of those pairs with > 0.3 s of S path in the block (either event)
  n_link_sta_X, link_sta_X   stations of those rows (with counts); n_link_ev_early / _late: events of those rows
  top_station, top_share     station whose removal inflates the formal variance of the contrast most;
                             share = 1 - var(with) / var(without) (1 = contrast not estimable without it)
  n_pairs_bin_other pairs with one event in A and the other in ANY other bin (not the link count)

Tests
  synthetic recovery (replaces the injection as the detection test): synthetic e = (G + dG) . dx + noise, with dx the
        per-pair position corrections fitted to the real data, dG a relative error of the gradient per station and
        component (0 / 10 / 20 / 30 %), noise = --syn-noise (0.7) x the observed residual scatter of each station
        (BK.JCC is noisier than the average station), half of its variance as a term per event x station that is
        common to all pairs of that event (real residuals belong to events, not rows), half per row; with and without a -1 % step of the patch at the M6.4, added
        BEFORE the position fit; --nsyn 30 realisations (same noise for both, so their difference is exact; the
        information is in the scatter). 'recovery' = mean estimate with the step / -1 %; 'scatter' = sd of the
        no-change estimates; the gradient error whose residual is closest to the observed one is marked.
  unit check       -1 % x X added in the model's own geometry returns -1 % exactly (signs, bins); no information on
        detectability. One more injection: -3 % in |y| <= 1 km only (a narrow zone reads about half).
  random-date splits   a date inside 2014-01-01 .. doublet / inside M6.4+30 d .. M7.0 splits that period in two bins
        (all pairs, other bins as in refE1, shared static); 'after - before'. Dates that split the events in the same
        way are ONE split; the distinct splits are listed. They are samples of what the method gives with no large
        earthquake in between; they are not a noise floor, and none has the geometry of the M6.4 contrast.
  path residual    for --path-sta (BK.JCC): S-P residual at that station after the position fit by the OTHER
        stations, for the link pairs across the M6.4 with X > 0.3 s (the raw numbers behind the main contrast) and
        for pairs inside the pre-M6.4 period (their scatter = the per-row floor on that path).
  variants (each for two_bins and refE1, shared and links): products / selections (sel_NE, sel_E, sel_N, sel_NEZ),
        all eras + era terms, >= 4 stations with dx prior 0.3 / 0.1 km, separation classes, cc >= 0.9, dz fixed,
        >= 3 stations with prior 0.1 km and >= 2 stations with prior 0.1 km on all eras, NE or Z (these lean on the
        catalogue positions: use with the cc hypoDD positions), link pairs only, station x time-bin term for --path-sta alone ('path_sta_term') and for all stations,
        control blocks (south, north, both, none), common offset per bin, >= 6 stations, most links (all eras, NE or
        Z, >= 4 stations with prior).
  links table      per link option: link pairs across the M6.4, rows with X > 0.3 s, crossing stations, events.

Outputs (--out, default data/sci/ferndale_vpvs_cc/, names carry --tag)
  timelapse_{tag}_results.csv    variant, model, static, block, contrast, est_pct, sd_pct, lo95_pct, hi95_pct,
                                 sd_std_pct, jk_sigma_pct, jk_station, jk_shift_pct, noise_pct, formal_pct, support
                                 columns, n_pairs, n_rows, n_sta, res_ms
  timelapse_{tag}_links.csv      the links table; timelapse_{tag}_synth.csv  synthetic recovery
  timelapse_{tag}_nullsplits.csv distinct random-date splits; timelapse_{tag}_pathres.csv  path residuals
  timelapse_{tag}_injection.csv  unit check and narrow-zone injection
  timelapse_{tag}_jackknife.csv  every leave-one-station-out estimate (variant x model x static x contrast)
  timelapse_{tag}_summary.csv    the reportable rows; timelapse_{tag}.json  parameters, data checks

Usage
  OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_pair_timelapse.py --tag cc08 --procs 12
  ... --sp data/sci/ferndale_ccdt_s07 --tag cc07                        (S cc >= 0.7)
  ... --sp data/sci/ferndale_ccdt_wide --max-sep-link 2.5 --tag wide    (link pairs to 2.5 km, S cc >= 0.7)
  ... --rays data/sci/ferndale_4d_all56_cc --reloc data/sci/ferndale_hypodd/run_cc_main/reloc.csv --tag cc08_ccpos
  options: --sel sel_main, --min-sta 5, --max-sep 1.5, --nboot 300, --nsyn 30, --err-floor 0.003, --path-sta BK.JCC,
           --quick (few variants, 40 bootstrap draws)
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
RAYS = f'{ROOT}/data/sci/ferndale_4d_all56'
EP = [('E1a', '2014-01-01'), ('E1b', '2019-01-01'), ('E2', '2021-12-20 20:10'), ('E3a', '2022-12-20 10:34'),
      ('E3b', '2023-01-19 10:34'), ('E5', '2024-12-05 18:44')]
T_END = '2027-01-01'
T64 = '2022-12-20 10:34'
BLOCKS = {'XP': dict(x=(0, 16), y=(-2, 2), z=(14, 22)),        # slip patch
          'XC': dict(x=(0, 16), y=(-8, -4), z=(14, 22)),       # south of the fault (holds the pre-M6.4 sources)
          'XQ': dict(x=(0, 24), y=(4, 8), z=(14, 22)),         # north of the fault (few sources; BK.JCC path)
          'XN': dict(x=(0, 16), y=(-1, 1), z=(14, 22))}        # narrow zone, injection only
BNAME = {'XP': 'patch', 'XC': 'ctrl', 'XQ': 'north'}
NULLP = {'2014-21': ('2014-01-01', '2021-12-20 20:10'), '2023-24': ('2023-01-19 10:34', '2024-12-05 18:44')}
HUBER = 1.5
XMIN = 0.3
_G = {}


def rs(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def spread(x):
    """1-sigma of a set of draws: half the 16-84 % range."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(0.5 * (np.quantile(x, 0.84) - np.quantile(x, 0.16))) if len(x) > 10 else np.nan


def ts(s):
    return np.datetime64(pd.Timestamp(s), 'ns')


def model(name):
    """labels, edges, reference bins, contrasts (name, plus bin, minus bin or None = reference)."""
    L = [e[0] for e in EP]
    E = np.array([ts(e[1]) for e in EP] + [ts(T_END)])
    if name == 'two_bins':
        return ['pre', 'post'], np.array([E[0], ts(T64), E[-1]]), ['pre'], [('post-pre', 'post', None)]
    if name == 'refE1':
        return (['E1'] + L[2:], np.r_[E[0], E[2:]], ['E1'],
                [('E3b-E1', 'E3b', None), ('E5-E3b', 'E5', 'E3b'), ('E2-E1', 'E2', None), ('E3a-E1', 'E3a', None),
                 ('E5-E1', 'E5', None)])
    if name == 'six_bins':
        return L, E, ['E1a'], [('E1b-E1a', 'E1b', None)]
    raise ValueError(name)


# ------------------------------------------------------------------------------------------------------- data
def load_rays(rdir):
    S = pd.read_parquet(f'{rdir}/rays_summary.parquet')
    S['code'] = S.code.astype(str)
    cc = ['eid', 'code', 'T_eik', 'dTdx', 'dTdy', 'dTdz']
    J = S.loc[S.phase == 'P', cc].merge(S.loc[S.phase == 'S', cc], on=['eid', 'code'], suffixes=('_P', '_S'))
    J = J.drop_duplicates(['eid', 'code']).set_index(['eid', 'code'])
    out = pd.DataFrame(dict(SP=J.T_eik_S - J.T_eik_P, g0=J.dTdx_S - J.dTdx_P, g1=J.dTdy_S - J.dTdy_P,
                            g2=J.dTdz_S - J.dTdz_P), index=J.index)
    lo = [min(b[c][0] for b in BLOCKS.values()) for c in 'xyz']
    hi = [max(b[c][1] for b in BLOCKS.values()) for c in 'xyz']
    C = pd.read_parquet(f'{rdir}/rays_cells.parquet',
                        filters=[('phase', '==', 'S'), ('ix', '>=', lo[0]), ('ix', '<', hi[0]), ('iy', '>=', lo[1]),
                                 ('iy', '<', hi[1]), ('iz', '>=', lo[2]), ('iz', '<', hi[2])])
    C['code'] = C.code.astype(str)
    for nm, b in BLOCKS.items():                                    # cell (ix, iy, iz) covers [ix, ix + 1) km etc.
        m = (C.ix.between(b['x'][0], b['x'][1] - 1) & C.iy.between(b['y'][0], b['y'][1] - 1)
             & C.iz.between(b['z'][0], b['z'][1] - 1))
        out[nm] = C[m].groupby(['eid', 'code']).t_s.sum().reindex(out.index).fillna(0.0)
    return out


def load_rows(a, sel, same_era):
    Q = pd.read_parquet(f'{a.sp}/sp_pairs.parquet')
    if getattr(a, 'sp_extra', ''):                     # a second product with other stations (e.g. strong motion)
        Q = pd.concat([Q, pd.read_parquet(f'{a.sp_extra}/sp_pairs.parquet')], ignore_index=True)
    if getattr(a, 'era_major', '') == 'column':        # v2 products carry the major-era rule as columns
        Q['same_era'] = Q.same_era_major.values
        for s_ in 'ij':
            if f'eram_{s_}' in Q:
                Q[f'era_{s_}'] = Q[f'eram_{s_}'].values
    elif getattr(a, 'era_major', ''):                  # strong-motion stations: response eras from major changes only
        MM = np.load(a.era_major)
        jx = {str(s_): j_ for j_, s_ in enumerate(MM['sta'])}
        hm = Q.sta.isin(list(jx)).values
        if hm.any():
            jj = Q.sta[hm].map(jx).values
            ei_, ej_ = MM['era_major'][Q.ki.values[hm], jj], MM['era_major'][Q.kj.values[hm], jj]
            Q['era_i'], Q['era_j'], Q['same_era'] = Q.era_i.values.copy(), Q.era_j.values.copy(), Q.same_era.values.copy()
            Q.loc[hm, 'era_i'], Q.loc[hm, 'era_j'], Q.loc[hm, 'same_era'] = ei_, ej_, ei_ == ej_
    if sel == 'sel_NEZ':
        useZ = ~Q.sel_NE.values & Q.sel_Z.values
        m = Q.sel_NE.values | Q.sel_Z.values
        Q['sp'] = np.where(useZ, Q.sp_Z, Q.sp_NE)
        eS = np.where(useZ, Q.err_S_s, Q.err_S_NE_s).astype(float)
        ccS = np.where(useZ, Q.cc_S_Z, Q.cc_S_NE)
    else:
        cm = {'sel_main': 'NE', 'sel_NE': 'NE', 'sel_N': 'N', 'sel_E': 'E', 'sel_Z': 'Z'}[sel]
        m = Q[sel].values.copy()
        Q['sp'] = Q[f'sp_{cm}']
        eS = np.array(Q.err_S_NE_s if cm == 'NE' else Q.err_S_s, float)
        ccS = Q[f'cc_S_{cm}'].values
    if same_era:
        m = m & Q.same_era.values
    else:
        m = m & (Q.era_i.values >= 0) & (Q.era_j.values >= 0)
    Q['cc'] = np.minimum(Q.cc_P.values, ccS)
    eP = np.array(Q.err_P_s, float)
    far = Q.sep_km.values > 1.25                       # rows beyond the error table: 1.25-1.5 km values, same cc class
    cls = np.digitize(np.nan_to_num(ccS, nan=0.0), [0.85, 0.9, 0.95])
    for e_ in (eS, eP):
        bad = ~np.isfinite(e_) & (Q.sep_km.values > 1.5)
        if bad.any():
            for c_ in range(4):
                src = e_[far & np.isfinite(e_) & (cls == c_)]
                e_[bad & (cls == c_)] = np.median(src) if len(src) else np.nanmedian(e_)
    Q['sig'] = np.sqrt(eS ** 2 + eP ** 2 + a.err_floor ** 2)
    Q = Q[m].copy()
    Q['code'] = Q.sta.str.split('.').str[1]
    if a.reloc:                                        # separations from another set of positions
        R = pd.read_csv(a.reloc).set_index('id')
        p = np.c_[R.x.values / 1e3, R.y.values / 1e3, R.depth.values]
        ix = pd.Series(np.arange(len(R)), index=R.index)
        Q['sep_km'] = np.linalg.norm(p[ix.reindex(Q.evid_i).values] - p[ix.reindex(Q.evid_j).values], axis=1)
    Rr = _G['rays']
    for s in ('i', 'j'):
        r = Rr.reindex(pd.MultiIndex.from_arrays([Q[f'evid_{s}'].values, Q.code.values]))
        for c in Rr.columns:
            Q[f'{c}_{s}'] = r[c].values
    n0 = len(Q)
    Q = Q[np.isfinite(Q.SP_i) & np.isfinite(Q.SP_j) & np.isfinite(Q.sp) & np.isfinite(Q.sig)].copy()
    Q['pred'] = Q.SP_j - Q.SP_i
    Q['e'] = Q.sp - Q.pred
    for c in ('g0', 'g1', 'g2'):
        Q[c] = 0.5 * (Q[f'{c}_i'] + Q[f'{c}_j'])
    Q['ti'], Q['tj'] = Q.t_i.values.astype('datetime64[ns]'), Q.t_j.values.astype('datetime64[ns]')
    link = (Q.ti.values < ts(T64)) & (Q.tj.values >= ts(T64))
    Q = Q[(Q.sep_km <= a.max_sep) | (link & (Q.sep_km <= a.max_sep_link))]
    keep = (['ki', 'kj', 'evid_i', 'evid_j', 'sta', 'sep_km', 'sp', 'pred', 'e', 'sig', 'cc', 'era_i', 'era_j', 'ti',
             'tj', 'g0', 'g1', 'g2', 'dsp_pred_s'] + [f'{b}_{s}' for b in BLOCKS for s in 'ij'])
    return Q[keep].reset_index(drop=True), n0


def get_rows(a, sel=None, same_era=True):
    key = (sel or a.sel, same_era)
    if key not in _G['rows']:
        _G['rows'][key] = load_rows(a, *key)[0]
    return _G['rows'][key]


# ------------------------------------------------------------------------------------------------------- the fit
def fit(D, labels, edges, ref, a, min_sta=None, dz_fixed=False, dx_prior=0.0, straddle=False, sta_terms=None,
        controls=('XC',), common=False, split_static=False, inject=None, inject_col='XP', nboot=0, seed=0,
        drop_sta=None, sep=(0.0, 9.0), cc_min=0.0, era_terms=False, synth=None, keep=False, extra=None):
    """One joint fit. labels: bin names; edges: len(labels) + 1 datetimes; ref: list of reference bin names.
    inject: {bin: fraction} added to the data before everything else. synth: dict(grad_err, step, bins, n, noise, seed)
    -> synthetic recovery instead of bootstrap; synth may also carry column (a known signal per row, s) and
    offset_cols (catalogue offsets of the pair, km, on which the gradient error acts too).
    extra: names of columns of D used as additional design columns (parameters 'x:name').
    The last three are used by scripts/sci_fd_vpvs_timeseries.py. Returns dict or None."""
    min_sta = a.min_sta if min_sta is None else min_sta
    D = D[(D.sep_km > sep[0]) & (D.sep_km <= sep[1]) & (D.cc >= cc_min)]
    if drop_sta is not None:
        D = D[D.sta != drop_sta]
    bi = np.searchsorted(edges, D.ti.values, side='right') - 1
    bj = np.searchsorted(edges, D.tj.values, side='right') - 1
    ok = (bi >= 0) & (bi < len(labels)) & (bj >= 0) & (bj < len(labels))
    if straddle:
        ok &= bi != bj
    D, bi, bj = D[ok], bi[ok], bj[ok]
    if not len(D):
        return None
    pid = D.groupby(['ki', 'kj'], sort=False).ngroup().values
    ok = np.bincount(pid)[pid] >= min_sta
    D, bi, bj = D[ok], bi[ok], bj[ok]
    if D.groupby(['ki', 'kj']).ngroups < 5:
        return None
    pid = D.groupby(['ki', 'kj'], sort=False).ngroup().values
    o = np.argsort(pid, kind='stable')
    D, bi, bj, pid = D.iloc[o], bi[o], bj[o], pid[o]
    n = len(D)
    st = np.r_[0, np.flatnonzero(np.diff(pid)) + 1, n]
    e = D.e.values.astype(float).copy()
    X = {b: (D[f'{b}_i'].values, D[f'{b}_j'].values) for b in BLOCKS}
    if inject:
        Ii, Ij = X[inject_col]
        for b, f in inject.items():
            k = labels.index(b)
            e += f * (Ij * (bj == k) - Ii * (bi == k))
    refi = [labels.index(r) for r in ref]
    free = [k for k in range(len(labels)) if k not in refi]
    lk = bi != bj
    names, cols = [], []
    for b in ('XP',) + tuple(controls):
        Xi, Xj = X[b]
        nm = BNAME[b]
        if split_static:
            names.append(f'c0_{nm}')
            cols.append((Xj - Xi) * lk)
            for k in range(len(labels)):
                col = (Xj - Xi) * (~lk & (bi == k))
                if np.any(col):
                    names.append(f'c0in_{nm}:{labels[k]}')
                    cols.append(col)
        else:
            names.append(f'c0_{nm}')
            cols.append(Xj - Xi)
        for k in free:
            names.append(f'{nm}:{labels[k]}')
            col = Xj * (bj == k) - Xi * (bi == k)
            cols.append(col * lk if split_static else col)
    sta = D.sta.values
    if era_terms:                                    # station x response era, reference = the era with most rows
        ei, ej = D.era_i.values, D.era_j.values
        for s in np.unique(sta[ei != ej]):
            m = sta == s
            eras, c = np.unique(np.r_[ei[m], ej[m]], return_counts=True)
            for er in eras[np.argsort(-c)][1:]:
                col = (m & (ej == er)).astype(float) - (m & (ei == er)).astype(float)
                if np.any(col):
                    cols.append(col)
                    names.append(f'era:{s}:{er}')
    if common:                                       # one S-P offset per time bin, the same at all stations
        for k in free:
            col = (bj == k).astype(float) - (bi == k).astype(float)
            if np.any(col):
                cols.append(col)
                names.append(f'common:{labels[k]}')
    for xc in (extra or []):                         # additional design columns taken from D
        cols.append(D[xc].values.astype(float))
        names.append(f'x:{xc}')
    if sta_terms is not None:                        # station x time bin (a change under the station / on its path)
        for s in (np.unique(sta) if sta_terms == 'all' else sta_terms):
            m = sta == s
            for k in free:
                col = (m & (bj == k)).astype(float) - (m & (bi == k)).astype(float)
                if np.any(col):
                    cols.append(col)
                    names.append(f'stabin:{s}:{labels[k]}')
    A = np.column_stack(cols)
    Graw = D[['g0', 'g1', 'g2']].values.astype(float)
    G = Graw[:, :2] if dz_fixed else Graw
    if dx_prior > 0:
        G = G * dx_prior
    w0 = 1.0 / D.sig.values

    def solve(ev):
        hub, corr = np.ones(n), np.ones(n)
        for it in range(3):
            w = w0 * np.sqrt(hub)
            At, et = A * w[:, None], ev * w
            dof = 0
            for p in range(len(st) - 1):
                sl = slice(st[p], st[p + 1])
                U, s, _ = np.linalg.svd(G[sl] * w[sl, None], full_matrices=False)
                kp = s > 1e-9 * max(s[0], 1e-300)
                U, s = U[:, kp], s[kp]
                h = 1.0 - (1.0 / np.sqrt(s * s + 1.0) if dx_prior > 0 else 0.0) * np.ones(len(s))
                At[sl] -= U @ (h[:, None] * (U.T @ At[sl]))
                et[sl] -= U @ (h * (U.T @ et[sl]))
                m_ = st[p + 1] - st[p]
                r_ = len(s) if dx_prior <= 0 else 0
                corr[sl] = np.sqrt(m_ / max(m_ - r_, 1))
                dof += m_ - r_
            c = np.linalg.lstsq(At, et, rcond=1e-10)[0]
            rt = (et - At @ c) * corr
            if it < 2:
                hub = np.minimum(1.0, HUBER * rs(rt) / np.maximum(np.abs(rt), 1e-12))
        return c, At, et, w, dof, corr

    c, At, et, w, dof, corr = solve(e)
    N = At.T @ At
    Ni = np.linalg.pinv(N, rcond=1e-10)
    res = et - At @ c
    fscale = rs(res) * np.sqrt(n / max(dof - len(c), 1))
    out = dict(names=names, est=c, Ni=Ni, fscale=fscale, n_rows=n, n_pairs=len(st) - 1, n_sta=len(np.unique(sta)),
               n_events=len(np.unique(np.r_[D.evid_i.values, D.evid_j.values])), res_ms=rs(res / w) * 1e3,
               labels=labels, ref=ref, N=N)
    if keep:                                         # per-row arrays for the support columns (worker only)
        out.update(At=At, Aw=A * w[:, None], et=et, bi=bi, bj=bj, sta=sta, pid=pid, X=X, ev_i=D.evid_i.values, ev_j=D.evid_j.values)
    if synth:
        rng = np.random.default_rng(synth['seed'])
        r0 = e - A @ c                               # per-pair position corrections fitted to the real data
        dx = np.zeros((len(st) - 1, 3))
        for p in range(len(st) - 1):
            sl = slice(st[p], st[p + 1])
            dx[p] = np.linalg.lstsq(Graw[sl] * w[sl, None], r0[sl] * w[sl], rcond=1e-6)[0]
        stas, si = np.unique(sta, return_inverse=True)
        rr = res / w * corr                          # observed residual per row (s), corrected for the 3 lost per pair
        g_all = rs(rr)
        sig_sta = np.array([rs(rr[si == q]) if (si == q).sum() >= 20 else g_all for q in range(len(stas))])
        rho = synth.get('event_frac', 0.5)           # share of the noise variance that belongs to an event at a station
        ev_codes, ev_inv = np.unique(np.r_[D.evid_i.values.astype(np.int64) * 1000 + si, D.evid_j.values.astype(np.int64) * 1000 + si],
                                     return_inverse=True)
        ei_c, ej_c = ev_inv[:n], ev_inv[n:]
        step = np.zeros(n)
        if synth.get('column'):                      # a known signal per row (s), column of D
            step = step + D[synth['column']].values.astype(float)
        off = D[synth['offset_cols']].values.astype(float) if synth.get('offset_cols') else None   # catalogue offsets, km
        for b in synth.get('bins', []):
            k = labels.index(b)
            amp = synth['step'][b] if isinstance(synth['step'], dict) else synth['step']      # one value or per bin
            step += amp * (X['XP'][1] * (bj == k) - X['XP'][0] * (bi == k))
        S0, S1, RES = [], [], []
        for _ in range(synth['n']):
            fac = 1.0 + synth['grad_err'] * rng.normal(0, 1, (len(stas), 3))
            u = rng.normal(0, 1, len(ev_codes))        # error of one event at one station, common to all its pairs
            nz = np.sqrt(1 - rho) * rng.normal(0, 1, n) + np.sqrt(rho / 2) * (u[ej_c] - u[ei_c])
            es = np.einsum('ij,ij->i', Graw * fac[si], dx[pid]) + synth['noise'] * sig_sta[si] * nz
            if off is not None:                      # gradient error acting on the catalogue offset of the pair as well
                es += np.einsum('ij,ij->i', Graw * (fac[si] - 1.0), off)
            c0, At0, et0, w_ = solve(es)[:4]
            c1 = solve(es + step)[0]
            S0.append(c0)
            S1.append(c1)
            RES.append(rs((et0 - At0 @ c0) / w_) * 1e3)
        out['synth'] = (np.array(S0), np.array(S1), float(np.mean(RES)))
    if nboot:
        rng = np.random.default_rng(seed)
        ev = np.unique(np.r_[D.evid_i.values, D.evid_j.values])
        ii, jj = np.searchsorted(ev, D.evid_i.values), np.searchsorted(ev, D.evid_j.values)
        B = np.full((nboot, len(c)), np.nan)
        for b in range(nboot):
            m = np.bincount(rng.integers(0, len(ev), len(ev)), minlength=len(ev))
            Aw = At * (m[ii] * m[jj]).astype(float)[:, None]
            B[b] = np.linalg.lstsq(Aw.T @ At, Aw.T @ et, rcond=1e-10)[0]
        out['boot'] = B
    return out


def cvec(F, block, plus, minus):
    """contrast vector over the parameters (None if a bin has no column)."""
    v = np.zeros(len(F['names']))
    for b, sgn in ((plus, 1.0), (minus, -1.0)):
        if b is None or b in F['ref']:
            continue
        k = f'{block}:{b}'
        if k not in F['names']:
            return None
        v[F['names'].index(k)] = sgn
    return v


def contrasts(F, cons, support=True):
    """rows block x contrast: estimate, bootstrap spread and ranges, formal error, support columns."""
    if F is None:
        return []
    rows, labels = [], F['labels']
    B = F.get('boot')
    blocks = [b for b in BNAME if f'c0_{BNAME[b]}' in F['names']]
    for b in blocks:
        nm = BNAME[b]
        for cname, plus, minus in cons:
            if plus not in labels or (minus is not None and minus not in labels):
                continue
            v = cvec(F, nm, plus, minus)
            if v is None:
                continue
            estim = bool(np.linalg.norm(F['N'] @ (F['Ni'] @ v) - v) <= 1e-4 * np.linalg.norm(v)) if 'N' in F else True
            r = dict(block=nm, contrast=cname, est_pct=float(v @ F['est']) * 100 if estim else np.nan, estimable=estim,
                     formal_pct=float(np.sqrt(max(v @ F['Ni'] @ v, 0.0))) * F['fscale'] * 100, n_pairs=F['n_pairs'],
                     n_rows=F['n_rows'], n_sta=F['n_sta'], n_events=F['n_events'], res_ms=F['res_ms'])
            if B is not None:
                d = (B @ v) * 100
                d = d[np.isfinite(d)]
                r.update(sd_pct=spread(d), lo95_pct=float(np.quantile(d, 0.025)), hi95_pct=float(np.quantile(d, 0.975)),
                         sd_std_pct=float(np.std(d)))
            if support and 'At' in F:
                bi, bj, sta, pid = F['bi'], F['bj'], F['sta'], F['pid']
                kp = labels.index(plus)
                km = [labels.index(minus)] if minus is not None else [labels.index(x) for x in F['ref']]
                inp, inm = (bi == kp) | (bj == kp), np.isin(bi, km) | np.isin(bj, km)
                link = inp & inm & (bi != bj)
                other = ((bi == kp) ^ (bj == kp))
                xr = link & (np.maximum(*F['X'][b]) > XMIN)
                cnt = pd.Series(sta[xr]).value_counts()
                r.update(n_link_pairs=int(len(np.unique(pid[link]))), n_pairs_bin_other=int(len(np.unique(pid[other]))),
                         n_link_rows_X=int(xr.sum()), n_link_pairs_X=int(len(np.unique(pid[xr]))),
                         n_link_sta_X=int(len(cnt)), link_sta_X=' '.join(f'{s.split(".")[1]}:{c_}' for s, c_ in cnt.items()),
                         n_link_ev_early=int(len(np.unique(F['ev_i'][xr]))), n_link_ev_late=int(len(np.unique(F['ev_j'][xr]))),
                         X_link_med_s=float(np.median(np.maximum(*F['X'][b])[xr])) if xr.any() else 0.0)
                var0 = float(v @ F['Ni'] @ v)
                best, shares = ('', 0.0), {}
                for s in np.unique(sta):
                    As = F['At'][sta == s]
                    N1 = F['N'] - As.T @ As
                    P1 = np.linalg.pinv(N1, rcond=1e-8)
                    if np.linalg.norm(N1 @ (P1 @ v) - v) > 1e-4 * max(np.linalg.norm(v), 1e-12):
                        sh = 1.0                     # contrast not estimable without this station
                    else:
                        var1 = float(v @ P1 @ v)
                        sh = 1.0 - var0 / var1 if var1 > 0 else 0.0
                    shares[s] = sh
                    if sh > best[1]:
                        best = (s, sh)
                ps = getattr(_G.get('a'), 'path_sta', '')
                r.update(top_station=best[0], top_share=best[1], path_share=shares.get(ps, 0.0))
            rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------------- jobs
def variants(a):
    most = dict(_sel='sel_NEZ', _same_era=False, era_terms=True, dx_prior=0.3, min_sta=4)
    v = {'main': dict(),
         # fix 8: options for more links across the M6.4
         'min4_prior0.3': dict(dx_prior=0.3, min_sta=4), 'min4_prior0.1': dict(dx_prior=0.1, min_sta=4),
         'sel_NE': dict(_sel='sel_NE'), 'sel_E': dict(_sel='sel_E'), 'sel_N': dict(_sel='sel_N'),
         'sel_NEZ': dict(_sel='sel_NEZ'), 'all_eras+era_terms': dict(_same_era=False, era_terms=True),
         'sel_NE+min4_prior0.3': dict(_sel='sel_NE', dx_prior=0.3, min_sta=4), 'most_links': most,
         'min3_prior0.1': dict(dx_prior=0.1, min_sta=3),
         'most_links_min2_prior0.1': dict(_sel='sel_NEZ', _same_era=False, era_terms=True, dx_prior=0.1, min_sta=2),
         # station and control tests
         'path_sta_term': dict(sta_terms=[a.path_sta]), 'sta_bin_terms': dict(sta_terms='all', controls=()),
         'ctrl_north': dict(controls=('XQ',)), 'ctrl_south+north': dict(controls=('XC', 'XQ')),
         'no_control': dict(controls=()),
         # sensitivity
         'sep<=0.5': dict(sep=(0.0, 0.5)), 'sep>0.5': dict(sep=(0.5, 9.0)), 'cc>=0.9': dict(cc_min=0.9),
         'dz_fixed': dict(dz_fixed=True), 'link_pairs_only': dict(straddle=True), 'min_sta6': dict(min_sta=6),
         'common_term': dict(common=True)}
    if a.quick:
        v = {k: v[k] for k in ('main', 'min4_prior0.3', 'path_sta_term', 'ctrl_north', 'most_links')}
    return v


def split_kw(kw):
    kw = dict(kw)
    return kw, kw.pop('_sel', None), kw.pop('_same_era', True)


def run_variant(t):
    """one variant x model x static version, with bootstrap; or (drop_sta given) one jackknife fit."""
    name, kw, mname, split, seed, drop = t
    a = _G['a']
    labels, edges, ref, cons = model(mname)
    kw, sel, same = split_kw(kw)
    D = get_rows(a, sel, same)
    F = fit(D, labels, edges, ref, a, split_static=split, nboot=0 if drop else a.nboot, seed=seed, drop_sta=drop,
            keep=not drop, **kw)
    rows = contrasts(F, cons, support=not drop)
    tag = dict(variant=name, model=mname, static='links' if split else 'shared')
    if drop:
        return [dict(dropped=drop, **tag, block=r['block'], contrast=r['contrast'], est_pct=r['est_pct']) for r in rows]
    return [dict(**tag, **r) for r in rows]


def run_synth(t):
    mname, split, ge, seed = t
    a = _G['a']
    labels, edges, ref, cons = model(mname)
    bins = ['post'] if mname == 'two_bins' else ['E3a', 'E3b', 'E5']
    F = fit(get_rows(a), labels, edges, ref, a, split_static=split,
            synth=dict(grad_err=ge, step=-0.01, bins=bins, n=a.nsyn, noise=a.syn_noise, seed=seed))
    if F is None:
        return []
    S0, S1, res = F['synth']
    rows = []
    for cname, plus, minus in cons:
        v = cvec(F, 'patch', plus, minus)
        if v is None:
            continue
        tru = -1.0 * ((plus in bins) - (minus in bins if minus else 0))
        a0, a1 = S0 @ v * 100, S1 @ v * 100
        rows.append(dict(model=mname, static='links' if split else 'shared', contrast=cname, grad_err_pct=ge * 100,
                         n=len(a0), res_ms=res, res_obs_ms=F['res_ms'], true_step_pct=tru, nochange_mean_pct=a0.mean(),
                         scatter_pct=a0.std(ddof=1), step_mean_pct=a1.mean(),
                         recovery=float(a1.mean() / tru) if tru else np.nan))
    return rows


def run_null(t):
    """a date inside a period splits it in two bins; all pairs, other bins as in refE1; 'after - before'."""
    period, d = t
    a = _G['a']
    D = get_rows(a)
    t0, t1 = ts(NULLP[period][0]), ts(NULLP[period][1])
    L, E, _, _ = model('refE1')
    kp = [(lb, e_) for lb, e_ in zip(L, E[:-1]) if not (t0 < e_ < t1) and e_ != t0] + [('before', t0), ('after', d)]
    kp.sort(key=lambda x: x[1])
    labels, edges = [x[0] for x in kp], np.array([x[1] for x in kp] + [E[-1]])
    F = fit(D, labels, edges, ['before'], a, keep=True)
    if F is None:
        return None
    r = {x['block']: x for x in contrasts(F, [('after-before', 'after', None)])}
    if 'patch' not in r:
        return None
    ev_t = np.unique(np.r_[D.ti.values, D.tj.values])
    return dict(period=period, date=str(d)[:10], n_ev_before=int(((ev_t >= t0) & (ev_t < d)).sum()),
                n_ev_after=int(((ev_t >= d) & (ev_t < t1)).sum()), patch_pct=r['patch']['est_pct'],
                ctrl_pct=r['ctrl']['est_pct'] if 'ctrl' in r else np.nan, n_link_pairs=r['patch']['n_link_pairs'],
                n_link_rows_X=r['patch']['n_link_rows_X'], link_sta_X=r['patch']['link_sta_X'],
                top_station=r['patch']['top_station'], top_share=r['patch']['top_share'])


def run_inject(t):
    name, mname, split, f, col = t
    a = _G['a']
    labels, edges, ref, cons = model(mname)
    bins = ['post'] if mname == 'two_bins' else ['E3a', 'E3b', 'E5']
    D = get_rows(a)
    F0 = fit(D, labels, edges, ref, a, split_static=split)
    F1 = fit(D, labels, edges, ref, a, split_static=split, inject={b: f for b in bins}, inject_col=col)
    rows = []
    for cname, plus, minus in cons:
        for blk in ('patch', 'ctrl'):
            v = cvec(F0, blk, plus, minus)
            if v is None:
                continue
            tru = f * 100 * ((plus in bins) - (minus in bins if minus else 0)) if blk == 'patch' else 0.0
            rec = float(v @ (F1['est'] - F0['est'])) * 100
            rows.append(dict(injection=name, model=mname, static='links' if split else 'shared', block=blk, contrast=cname,
                             true_pct=tru, recovered_pct=rec, ratio=rec / tru if tru else np.nan))
    return rows


def path_residuals(a):
    """S-P residual at --path-sta after the position fit by the OTHER stations of the pair (>= 4 others)."""
    D = get_rows(a)
    s0 = a.path_sta
    rows = []
    t64 = ts(T64)
    for (ki, kj), g in D.groupby(['ki', 'kj'], sort=False):
        m = g.sta.values == s0
        if m.sum() != 1 or (~m).sum() < 4:
            continue
        o = g[~m]
        w = 1.0 / o.sig.values
        dx = np.linalg.lstsq(o[['g0', 'g1', 'g2']].values * w[:, None], o.e.values * w, rcond=1e-6)[0]
        t = g[m].iloc[0]
        r = float(t.e - np.array([t.g0, t.g1, t.g2]) @ dx)
        cls = 'link M6.4' if (t.ti < t64 <= t.tj) else ('pre' if t.tj < t64 else 'post')
        rows.append(dict(evid_i=t.evid_i, evid_j=t.evid_j, t_i=str(t.ti)[:10], t_j=str(t.tj)[:10], cls=cls,
                         n_other=int((~m).sum()), sep_km=t.sep_km, XP_i=t.XP_i, XP_j=t.XP_j, res_ms=r * 1e3))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sp', default=f'{ROOT}/data/sci/ferndale_ccdt')
    ap.add_argument('--rays', default=RAYS)
    ap.add_argument('--reloc', default='', help='positions for the separations (default: those of the product)')
    ap.add_argument('--sp-extra', default='', help='second S-P product with other stations, added to --sp (e.g. data/sci/ferndale_ccdt_hn)')
    ap.add_argument('--era-major', default='', help="'column' = use the same_era_major (and eram_i / eram_j) columns of a v2 product; or the "
                    'meta.npz of the strong-motion arrays (data/sci/ferndale_hn/arrays/meta.npz): for its '
                    'stations the era is era_major (scale change > 1 %%, ScaleFreq / sample-rate change, gap > 1 day)')
    ap.add_argument('--rays-extra', default='', help='rays of the stations of --sp-extra (e.g. data/sci/ferndale_4d_hn)')
    ap.add_argument('--out', default=f'{ROOT}/data/sci/ferndale_vpvs_cc')
    ap.add_argument('--tag', default='cc08')
    ap.add_argument('--sel', default='sel_main')
    ap.add_argument('--min-sta', type=int, default=5)
    ap.add_argument('--max-sep', type=float, default=1.5)
    ap.add_argument('--max-sep-link', type=float, default=0.0, help='larger limit for pairs that straddle the M6.4')
    ap.add_argument('--err-floor', type=float, default=0.003)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nsyn', type=int, default=30)
    ap.add_argument('--syn-noise', type=float, default=0.7)
    ap.add_argument('--nnull', type=int, default=80)
    ap.add_argument('--path-sta', default='BK.JCC')
    ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    a.max_sep_link = max(a.max_sep_link, a.max_sep)
    if a.quick:
        a.nboot, a.nsyn, a.nnull = 40, 6, 12
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 280, 'display.max_rows', 600, 'display.max_columns', 60,
                  'display.float_format', lambda v: f'{v:.3g}')
    _G.update(a=a, rays=load_rays(a.rays), rows={})
    if a.rays_extra:
        rx = load_rays(a.rays_extra)
        _G['rays'] = pd.concat([_G['rays'], rx[~rx.index.isin(_G['rays'].index)]])
    D, n0 = load_rows(a, a.sel, True)
    _G['rows'][(a.sel, True)] = D
    V = variants(a)
    for kw in V.values():                            # load every row set before the fork
        get_rows(a, kw.get('_sel'), kw.get('_same_era', True))
    # data checks
    npair = D.groupby(['ki', 'kj']).size()
    slope = float(np.polyfit(D.pred, D.sp, 1)[0])
    chk = dict(rows_selected=n0, rows_with_rays=len(D), pairs=int(len(npair)), pairs_ge_min_sta=int((npair >= a.min_sta).sum()),
               corr_sp_vs_eikonal=float(np.corrcoef(D.sp, D.pred)[0, 1]), slope_sp_on_eikonal=slope,
               sigma_e_ms=rs(D.e) * 1e3, sigma_e_tt3d_ms=rs(D.sp - D.dsp_pred_s) * 1e3, stations=int(D.sta.nunique()),
               rows_XP_gt_0p3=int(((D.XP_i > XMIN) | (D.XP_j > XMIN)).sum()))
    print(f'product {a.sp}; rays {a.rays}; separations from {a.reloc or "the product"}\n{a.sel} & same_era: {n0} rows, '
          f'{len(D)} kept, {len(npair)} pairs, {chk["pairs_ge_min_sta"]} with >= {a.min_sta} stations, {chk["stations"]} stations')
    print(f'sp vs eikonal prediction: correlation {chk["corr_sp_vs_eikonal"]:.3f}, slope {slope:.3f} (sign check; pulled '
          f'below 1 by position errors of about the pair separation); robust sigma of e {chk["sigma_e_ms"]:.1f} ms', flush=True)

    jobs, jk = [], []
    stas = sorted(D.sta.unique())
    for i, (k, kw) in enumerate(V.items()):
        ms = [('two_bins', True), ('two_bins', False), ('refE1', True), ('refE1', False)]
        if k == 'main':
            ms += [('six_bins', False), ('six_bins', True)]
        for mname, split in ms:
            jobs.append((k, kw, mname, split, 100 * i + len(jobs), None))
            if not a.quick or k == 'main':
                jk += [(k, kw, mname, split, 0, s) for s in stas]
    syn = [(m, s, ge, 7 + j) for j, (m, s) in enumerate([('two_bins', True), ('two_bins', False), ('refE1', True),
                                                         ('refE1', False)]) for ge in (0.0, 0.1, 0.2, 0.3)]
    nul = []
    tt = np.unique(np.r_[D.ti.values, D.tj.values])
    for per, (p0, p1) in NULLP.items():
        x = tt[(tt >= ts(p0)) & (tt < ts(p1))].astype('int64')
        nul += [(per, np.datetime64(int(q), 'ns')) for q in np.quantile(x, np.linspace(0.1, 0.9, a.nnull))]
    inj = [('unit check -1 % x X', 'two_bins', True, -0.01, 'XP'), ('unit check -1 % x X', 'refE1', False, -0.01, 'XP'),
           ('-3 % in |y|<=1 km', 'two_bins', True, -0.03, 'XN'), ('-3 % in |y|<=1 km', 'two_bins', False, -0.03, 'XN'),
           ('-3 % in |y|<=1 km', 'refE1', False, -0.03, 'XN')]
    with Pool(a.procs) as p:
        res = [r for rr in p.imap(run_variant, jobs) for r in rr]
        jkr = [r for rr in p.imap(run_variant, jk, chunksize=8) for r in rr]
        synr = [r for rr in p.imap(run_synth, syn) for r in rr]
        nulr = [r for r in p.imap(run_null, nul, chunksize=2) if r is not None]
        injr = [r for rr in p.imap(run_inject, inj) for r in rr]
    T, Jk, Sy, Nn, I = (pd.DataFrame(x) for x in (res, jkr, synr, nulr, injr))
    key = ['variant', 'model', 'static', 'block', 'contrast']
    Jk.to_csv(f'{a.out}/timelapse_{a.tag}_jackknife.csv', index=False)
    if len(Jk):                                      # station jackknife sigma and the station that moves it most
        base = T.set_index(key).est_pct
        rows = []
        for kk, g in Jk.groupby(key, sort=False):
            d = g.est_pct.values - base.get(kk, np.nan)
            nst = len(stas)
            lost = list(g.dropped.values[~np.isfinite(d)])     # stations without which the contrast cannot be estimated
            miss = nst - int(np.isfinite(d).sum())
            if not np.isfinite(d).any():
                rows.append(dict(zip(key, kk), jk_sigma_pct=np.nan, jk_station='', jk_shift_pct=np.nan, jk_not_estimable=miss,
                                 jk_lost=' '.join(lost)))
                continue
            i = int(np.nanargmax(np.abs(d)))
            if lost:                                   # F4: not estimable without these stations
                rows.append(dict(zip(key, kk), jk_sigma_pct=np.nan, jk_station=lost[0], jk_shift_pct=np.nan, jk_not_estimable=miss,
                                 jk_lost=' '.join(lost), jk_note='not measured without ' + ' '.join(lost)))
                continue
            rows.append(dict(zip(key, kk), jk_sigma_pct=float(np.sqrt((nst - 1) / nst * np.nansum((d - np.nanmean(d)) ** 2))),
                             jk_station=g.dropped.values[i], jk_shift_pct=float(d[i]), jk_not_estimable=miss,
                             jk_lost=' '.join(lost)))
        T = T.merge(pd.DataFrame(rows), on=key, how='left')
    else:
        T['jk_sigma_pct'] = np.nan
    T['jk_note'] = T['jk_note'].fillna('') if 'jk_note' in T else ''
    near = T.jk_sigma_pct > 5 * T.sd_pct                # F4: near-singular without one station: no number, a statement
    T.loc[near, 'jk_note'] = 'not measured without ' + T.loc[near, 'jk_station'].astype(str)
    T.loc[near, 'jk_sigma_pct'] = np.nan
    T['noise_pct'] = T[['sd_pct', 'jk_sigma_pct']].max(axis=1)
    T['estimable_pt'] = (T.get('estimable', True) != False) & (T.sd_pct < 5)            # noqa: E712
    T.to_csv(f'{a.out}/timelapse_{a.tag}_results.csv', index=False)
    Sy.to_csv(f'{a.out}/timelapse_{a.tag}_synth.csv', index=False)
    I.to_csv(f'{a.out}/timelapse_{a.tag}_injection.csv', index=False)

    P = T[T.block == 'patch']
    show = ['variant', 'static', 'est_pct', 'sd_pct', 'lo95_pct', 'hi95_pct', 'jk_sigma_pct', 'jk_station', 'noise_pct',
            'n_link_pairs', 'n_link_pairs_X', 'n_link_rows_X', 'n_link_sta_X', 'link_sta_X', 'n_link_ev_early',
            'n_link_ev_late', 'top_station', 'top_share', 'n_pairs', 'res_ms']
    show = [c for c in show if c in T]
    print('\n== MAIN CONTRAST: Vp/Vs change in the slip patch, after minus before the M6.4 (two bins), % ')
    print('   static = links: only pairs with one event on each side carry the change; shared: all pairs (mixes space)')
    print(P[(P.model == 'two_bins')][show].to_string(index=False))
    print('\n== same, E3b (M6.4+30 d .. M7.0) minus E1 (2014-21), model refE1')
    print(P[(P.model == 'refE1') & (P.contrast == 'E3b-E1')][show].to_string(index=False))
    print('\n== across the M7.0: E5 minus E3b (aftershock sources inside the patch: source side)')
    print(P[(P.model == 'refE1') & (P.contrast == 'E5-E3b')][show].to_string(index=False))
    print('\n== other contrasts of the main variant (E3a-E1 and E5-E1 are E3b-E1 plus source-side differences, not '
          'separate before/after measurements)')
    print(T[(T.variant == 'main') & ~((T.model == 'two_bins') | T.contrast.isin(['E3b-E1', 'E5-E3b'])) | ((T.variant == 'main') & (T.block != 'patch'))]
          [['model', 'static', 'block', 'contrast'] + show[2:]].to_string(index=False))
    print('\n== control blocks, two_bins post-pre and refE1 E5-E3b (variants with that block)')
    print(T[(T.block != 'patch') & T.contrast.isin(['post-pre', 'E5-E3b']) & T.variant.isin(['main', 'ctrl_north', 'ctrl_south+north', 'path_sta_term'])]
          [['variant', 'model', 'static', 'block', 'contrast'] + show[2:]].to_string(index=False))

    # links table (fix 8)
    Lk = P[(P.model == 'two_bins') & (P.static == 'links')][['variant', 'n_pairs', 'n_link_pairs', 'n_link_pairs_X', 'n_link_rows_X',
                                                             'n_link_sta_X', 'link_sta_X', 'n_link_ev_early', 'n_link_ev_late',
                                                             'top_station', 'top_share', 'est_pct', 'sd_pct', 'lo95_pct',
                                                             'hi95_pct', 'jk_sigma_pct', 'noise_pct']].copy()
    Lk.insert(0, 'tag', a.tag)
    Lk.to_csv(f'{a.out}/timelapse_{a.tag}_links.csv', index=False)
    print('\n== links across the M6.4 per option (two bins, links only): pairs, pairs / rows with X > 0.3 s, crossing stations')
    print(Lk.to_string(index=False))

    print(f'\n== synthetic recovery: position error + gradient error + noise, -1 % step at the M6.4 added before the position '
          f'fit ({a.nsyn} realisations); * = residual closest to the observed one')
    if len(Sy):
        Sy['match'] = ''
        for _, g in Sy.groupby(['model', 'static', 'contrast']):
            Sy.loc[(g.res_ms - g.res_obs_ms).abs().idxmin(), 'match'] = '*'
        Sy.to_csv(f'{a.out}/timelapse_{a.tag}_synth.csv', index=False)
        print(Sy[Sy.contrast.isin(['post-pre', 'E3b-E1', 'E5-E3b'])].to_string(index=False))
    print('\n== injections: unit check (exact by construction; code path only) and a narrow zone')
    print(I[(I.block == 'patch') & I.contrast.isin(['post-pre', 'E3b-E1'])].to_string(index=False))

    # random-date splits: distinct ways of splitting the events
    ns = []
    if len(Nn):
        for (per, nb), g in Nn.groupby(['period', 'n_ev_before'], sort=True):
            r = g.iloc[0]
            ns.append(dict(period=per, date_from=g.date.min(), date_to=g.date.max(), n_dates=len(g), n_ev_before=nb,
                           n_ev_after=r.n_ev_after, patch_pct=r.patch_pct, ctrl_pct=r.ctrl_pct, n_link_pairs=r.n_link_pairs,
                           n_link_rows_X=r.n_link_rows_X, link_sta_X=r.link_sta_X, top_station=r.top_station,
                           top_share=r.top_share))
    NS = pd.DataFrame(ns)
    NS.to_csv(f'{a.out}/timelapse_{a.tag}_nullsplits.csv', index=False)
    print('\n== random-date splits inside a period with no large earthquake on the fault: after - before, % (distinct '
          'splits; samples, not a noise floor; none has the geometry of the M6.4 contrast)')
    for per, g in NS.groupby('period'):
        print(f'{per}: {len(g)} distinct splits; patch min / median / max {g.patch_pct.min():+.2f} / {g.patch_pct.median():+.2f} / '
              f'{g.patch_pct.max():+.2f}; ctrl {g.ctrl_pct.min():+.2f} / {g.ctrl_pct.median():+.2f} / {g.ctrl_pct.max():+.2f}')
        print(g.iloc[::max(1, len(g) // 12)].drop(columns='period').to_string(index=False))

    PR = path_residuals(a)
    PR.to_csv(f'{a.out}/timelapse_{a.tag}_pathres.csv', index=False)
    pr = {}
    if len(PR):
        x = PR[np.maximum(PR.XP_i, PR.XP_j) > XMIN]
        lkr, pre = x[x.cls == 'link M6.4'], x[x.cls == 'pre']
        pr = dict(station=a.path_sta, n_link=len(lkr), link_res_ms=[round(v, 1) for v in lkr.res_ms],
                  link_mean_ms=float(lkr.res_ms.mean()) if len(lkr) else np.nan,
                  link_X_s=float(np.maximum(lkr.XP_i, lkr.XP_j).median()) if len(lkr) else np.nan,
                  link_ev_early=int(lkr.evid_i.nunique()), link_ev_late=int(lkr.evid_j.nunique()),
                  late_from=lkr.t_j.min() if len(lkr) else '', late_to=lkr.t_j.max() if len(lkr) else '',
                  n_pre=len(pre), pre_median_ms=float(pre.res_ms.median()) if len(pre) else np.nan,
                  pre_sigma_ms=rs(pre.res_ms) * 1e3 / 1e3 if len(pre) else np.nan,
                  pre_X_s=float(np.maximum(pre.XP_i, pre.XP_j).median()) if len(pre) else np.nan)
        pr['link_mean_pct'] = pr['link_mean_ms'] / 10 / pr['link_X_s'] if len(lkr) else np.nan
        pr['link_minus_pre_ms'] = pr['link_mean_ms'] - pr['pre_median_ms'] if len(lkr) and len(pre) else np.nan     # F5: against its own baseline
        pr['link_minus_pre_pct'] = pr['link_minus_pre_ms'] / 10 / pr['link_X_s'] if len(lkr) and len(pre) else np.nan
        pr['pre_sigma_pct_per_row'] = pr['pre_sigma_ms'] / 10 / pr['pre_X_s'] if len(pre) else np.nan
        print(f'\n== path residual at {a.path_sta} (S-P after the position fit by the other stations; X > {XMIN} s in the patch)')
        print(f'link pairs across the M6.4: {pr["n_link"]} rows ({pr["link_ev_early"]} earlier, {pr["link_ev_late"]} later events, '
              f'later events {pr["late_from"]} .. {pr["late_to"]}), X = {pr["link_X_s"]:.2f} s: {pr["link_res_ms"]} ms; '
              f'mean {pr["link_mean_ms"]:+.1f} ms = {pr["link_mean_pct"]:+.2f} %; minus its own pre-M6.4 median: {pr["link_minus_pre_ms"]:+.1f} ms = '
              f'{pr["link_minus_pre_pct"]:+.2f} %')
        print(f'pairs inside the pre-M6.4 period: {pr["n_pre"]} rows, median {pr["pre_median_ms"]:+.1f} ms, robust sigma '
              f'{pr["pre_sigma_ms"]:.1f} ms = {pr["pre_sigma_pct_per_row"]:.2f} % per row')

    # summary of the reportable rows
    def pick(variant, mname, static, block, contrast):
        q = T[(T.variant == variant) & (T.model == mname) & (T.static == static) & (T.block == block) & (T.contrast == contrast)]
        return q.iloc[0] if len(q) else None

    def synrow(mname, static, contrast):
        q = Sy[(Sy.model == mname) & (Sy.static == static) & (Sy.contrast == contrast) & (Sy.match == '*')] if len(Sy) else []
        return q.iloc[0] if len(q) else None

    srows = []
    for lab, (mname, static, block, contrast) in [
            ('M6.4 after-before, links only', ('two_bins', 'links', 'patch', 'post-pre')),
            ('M6.4 after-before, all pairs (shared static)', ('two_bins', 'shared', 'patch', 'post-pre')),
            ('E3b-E1, links only', ('refE1', 'links', 'patch', 'E3b-E1')),
            ('E3b-E1, shared static', ('refE1', 'shared', 'patch', 'E3b-E1')),
            ('M7.0 step E5-E3b (source side), links only', ('refE1', 'links', 'patch', 'E5-E3b')),
            ('M7.0 step E5-E3b (source side), shared', ('refE1', 'shared', 'patch', 'E5-E3b')),
            ('E2-E1 (doublet), shared', ('refE1', 'shared', 'patch', 'E2-E1'))]:
        r = pick('main', mname, static, block, contrast)
        if r is None:
            continue
        s = synrow(mname, static, contrast) if block == 'patch' else None
        t = pick('path_sta_term', mname, static, block, contrast)
        rec = float(s.recovery) if s is not None and np.isfinite(s.recovery) else np.nan
        jq = Jk[(Jk.variant == 'main') & (Jk.model == mname) & (Jk.static == static) & (Jk.block == block) & (Jk.contrast == contrast)
                & (Jk.dropped == a.path_sta)] if len(Jk) else []
        wo = float(jq.est_pct.iloc[0]) if len(jq) else np.nan
        srows.append(dict(result=lab, est_pct=r.est_pct, sd_boot_pct=r.sd_pct, lo95_pct=r.lo95_pct, hi95_pct=r.hi95_pct,
                          limit_2sigma_boot_pct=2 * r.sd_pct / (rec if np.isfinite(rec) and rec > 0.2 else 1.0),
                          without_path_sta=('not measured' if not np.isfinite(wo) else f'{wo:+.2f}'),
                          share_path_sta=getattr(r, 'path_share', np.nan), jk_note=getattr(r, 'jk_note', ''),
                          half95_pct=0.5 * (r.hi95_pct - r.lo95_pct),
                          jk_sigma_pct=r.get('jk_sigma_pct', np.nan), jk_station=r.get('jk_station', ''), noise_pct=r.noise_pct,
                          synth_scatter_pct=float(s.scatter_pct) if s is not None else np.nan, recovery=rec,
                          limit_2sigma_pct=2 * r.noise_pct / (rec if np.isfinite(rec) and rec > 0.2 else 1.0),
                          with_path_sta_term_est=t.est_pct if t is not None else np.nan,
                          with_path_sta_term_sd=t.sd_pct if t is not None else np.nan,
                          with_path_sta_term_half95=0.5 * (t.hi95_pct - t.lo95_pct) if t is not None else np.nan,
                          n_link_pairs=r.n_link_pairs, n_link_pairs_X=r.n_link_pairs_X, n_link_rows_X=r.n_link_rows_X,
                          link_sta_X=r.link_sta_X, n_link_ev_early=r.n_link_ev_early, n_link_ev_late=r.n_link_ev_late,
                          top_station=r.top_station, top_share=r.top_share))
    Sm = pd.DataFrame(srows)
    Sm.to_csv(f'{a.out}/timelapse_{a.tag}_summary.csv', index=False)
    print('   (E1b-E1a and the south block are not listed: they have no link rows with path in the patch, so they compare '
          'source groups in space and are not no-quake samples of this method)')
    print('   sd_boot = sampling error given the stations; without_path_sta = the estimate with ' + a.path_sta + ' left out '
          '(a separate statement: what the number rests on); n_link_ev_late = later events behind the link rows')
    print('\n== SUMMARY (main variant), % Vp/Vs. noise = max(bootstrap 16-84 % half-range, station jackknife sigma); '
          'limit = 2 x noise / recovery;\n   half95 = half the 2.5-97.5 % bootstrap range; with_path_sta_term = the same contrast with a free '
          + a.path_sta + ' x time-bin term')
    print(Sm.to_string(index=False))
    json.dump(dict(params=vars(a), checks=chk, epochs=EP, blocks=BLOCKS, null_periods=NULLP, path_residual=pr,
                   variants={k: {kk: str(vv) for kk, vv in v.items()} for k, v in V.items()}),
              open(f'{a.out}/timelapse_{a.tag}.json', 'w'), indent=1, default=str)
    print(f'\nwritten {a.out}/timelapse_{a.tag}_*.csv, timelapse_{a.tag}.json')


if __name__ == '__main__':
    main()
