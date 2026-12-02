#!/usr/bin/env python3
"""In-situ Vp/Vs per source cluster and time bin from cross-correlation P and S differential times
(step 3 of plans/ferndale_vpvs_refine_advice.md, 2026-12-01; method of Lin & Shearer 2007).

Aim (user framing): find change where the data resolve it. Every number is given as estimate, 1-sigma from the event
bootstrap, and next to it the tests that say whether the absolute value can be trusted. If the absolute value is
biased (synthetic recovery or the separation / cc tests fail), only DIFFERENCES between time bins of the same
cluster, measured with the same stations, are to be used.

Physical picture
  Two neighbouring events i, j recorded at station k. If the pair is small compared with the path, the rays leave the
  source region in the same direction for P and S, so
        dtS_k - a_S = (Vp/Vs) (dtP_k - a_P)
  with a_P, a_S the same for all stations of the pair (origin-time difference, mean path). The slope over stations
  is the Vp/Vs of the rock BETWEEN the two events (not along the path). Numbers for this data set: events 0.4-0.5 km
  apart could give a dtP spread of +-77 ms if stations surrounded the sources; the stations lie on one side, and
  the observed spread of dtP over stations is 8-14 ms (robust sigma), about the size of the S residual (7-9 ms).
  So one pair says little, a cluster-bin of 30-100 pairs gives +-0.04-0.08 (2-5 %), and the value depends on the
  assumed P : S error ratio by about +-0.13 (plain regressions S on P / P on S give 1.55 / 1.81).

Data
  S-P product of scripts/sci_fd_ccdt.py (--sp DIR/sp_pairs.parquet): per pair x station delay_P (Z, 2-8 Hz) and
  delay_S_{NE,N,E,Z} (2-8 Hz), delay = arrival of j minus arrival of i (array origins; a constant per pair).
  Rows: --sel (sel_main | sel_NE | sel_N | sel_E | sel_Z) AND same_era (review rule R5; --all-eras lifts it).
  Error columns err_P_s, err_S_NE_s / err_S_s are used as RELATIVE weights only (rule R6).
  Events: data/sci/ferndale_hypodd/run_main/reloc.csv; fault coordinates as scripts/sci_fd4d_spcheck.py.

Clusters (both events of a pair inside) and time bins (both events inside the bin)
  slip_patch x 0..16, |y| <= 2, z 14..22 km (and its halves slip_patch_W x 0..8, slip_patch_E x 8..16);
  control_south x 0..16, y -8..-4, z 14..22; interseismic_box x 5..10, y -7..-4, z 17..20; deep_west, deep_east
  (as sci_fd4d_spcheck.py); fortuna_2014 = reloc.csv grp 'Fortuna 2014'.
  Bins: E1a 2014-18, E1b 2019-doublet, E2 doublet-M6.4, E3a M6.4+0-30 d, E3b 30 d-M7.0, E5 after M7.0; 'all' = any
  two events of the cluster (static value, mixes periods).

Method
  1 pairs with >= --min-sta (4) selected stations and separation <= --max-sep (1.0 km).
  2 for a trial slope r: d_k = dtS_k - r dtP_k; the pair constant is the MEDIAN of d_k over the stations of the pair
    (median demeaning: one cycle skip does not move it; with the mean the pilot slope collapsed to 0.5-1.4).
  3 error-scaled robust misfit: u_k = (d_k - median) / sqrt(eS_k^2 + r^2 eP_k^2) (errors in both variables, effective
    variance), Huber loss with corner 1.5 x robust sigma of u (scale re-estimated; the errors act as relative weights).
    r = minimum over 1.2..2.6 (grid of 0.01, then bounded refinement).
  4 uncertainty: bootstrap over EVENTS (--nboot 300): events drawn with replacement, a pair counts m_i x m_j times.
    (errors that belong to an event at a station are common to all its pairs; rows are not independent.)
    sd = the larger of half the 16-84 % range of the draws (sd_1684) and their standard deviation (sd_std);
    lo95 / hi95 = 2.5-97.5 %. The draws of this estimator are lumpy (the minimum jumps between a few slopes), so the
    16-84 % half-range alone can collapse where most draws repeat one value; the larger of the two is used everywhere.
  Positions: clusters and separations from --reloc (default hypoDD run_main; run_cc_main = cc hypoDD positions).

Tests (all written to the output directory)
  synthetic recovery  per cluster x bin, real pairs / stations / separations: dtP_true = 3-D model prediction
        (dpred_P) SCALED so that its spread over stations equals the observed one (factor ~0.2-0.4, column
        lever_scale; the model spread is ~3 x the observed spread, and an unscaled synthetic is 5-10 x too
        optimistic), dtS_true = 1.78 x dtP_true + pair constant; Gaussian noise --noise-scale (1 and 2) x the error
        columns; cycle skips at rate --skip-rate (0.02) of rows, +-(0.05..0.25) s on P or S, then the S-P outlier cut
        of the product (0.15 s/km x sep + 0.03 s); 20 realisations. Must return 1.78 within the scatter. Because the
        error columns may be too small (rule R6), the test is repeated with the noise set to the OBSERVED residual
        scatter of the real fit ('obs' rows); that is the relevant one. 'obs, excess on P' puts all scatter beyond
        the S error column on P while the fit still weights with the error columns: the worst case for a slope
        biased low (errors in the abscissa); it bounds the bias, it is not part of the verdict.
  separation bins     0-0.3 / 0.3-0.6 / 0.6-1.0 / 1.0-1.5 km, per cluster (bin 'all').
  cc threshold        min(cc_P, cc_S) >= 0.8 / 0.85 / 0.9 / 0.95 (the product's own gate is the lower limit).
  same stations       difference between two bins of a cluster, using only stations with >= --min-rows-sta (8) rows in
        BOTH bins and pairs that still have >= min-sta of those; event bootstrap in each bin. Differences with a
        slope at the edge of the search range are dropped.
  component           N-only, E-only, NE (sel_N, sel_E, sel_NE) for the 'all' and per-bin values.

Outputs (--out, default data/sci/ferndale_vpvs_cc/, file names carry --tag)
  insitu_{tag}_results.csv   cluster, bin, test, value: vpvs, sd (bootstrap), n_pairs, n_events, n_rows, n_sta,
                             res_ms (robust sigma of the S residual), lever_ms (robust sigma of the median-demeaned
                             dtP over stations = the spread the slope is measured on; the stations lie on one side
                             of the sources, so it is smaller than separation / Vp), sep_med,
                             at_bound (slope at the edge of the 1.2..2.6 search range: no usable minimum)
  insitu_{tag}_diffs.csv     same-station differences between bins: d_vpvs, sd, d_pct, sd_pct
  insitu_{tag}_synth.csv     synthetic recovery: true, mean and sd of the recovered slope, bias
  insitu_{tag}.json          parameters, verdict of the tests per cluster with FIXED limits: |synthetic bias|
                             (observed noise + skips) <= 0.03; spread (max - min) over separation bins, over cc
                             thresholds and over N / E / NE each <= 0.03 (--verdict-max). All four -> absolute value
                             usable; else differences only (and those only as far as the two products agree).

Usage
  OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_insitu_cc.py --tag cc08
  ... --sp data/sci/ferndale_ccdt_s07 --tag cc07     (second product, S cc >= 0.7)
  options: --sel sel_main, --all-eras, --min-sta 4, --max-sep 1.0, --nboot 300, --procs 8, --quick (small test)
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = '/home/seismic/LFE'
RELOC = f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv'


def spread(x):
    """1-sigma of a set of draws: half the 16-84 % range."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(0.5 * (np.quantile(x, 0.84) - np.quantile(x, 0.16))) if len(x) > 10 else np.nan
EP = [('E1a', '2014-01-01'), ('E1b', '2019-01-01'), ('E2', '2021-12-20 20:10'), ('E3a', '2022-12-20 10:34'),
      ('E3b', '2023-01-19 10:34'), ('E5', '2024-12-05 18:44')]
BLK = {'slip_patch': dict(x=(0, 16), y=(-2, 2), z=(14, 22)),
       'slip_patch_W': dict(x=(0, 8), y=(-2, 2), z=(14, 22)),
       'slip_patch_E': dict(x=(8, 16), y=(-2, 2), z=(14, 22)),
       'control_south': dict(x=(0, 16), y=(-8, -4), z=(14, 22)),
       'interseismic_box': dict(x=(5, 10), y=(-7, -4), z=(17, 20)),
       'deep_west': dict(x=(-15, 3), y=(-12, -3), z=(22, 28)),
       'deep_east': dict(x=(3, 20), y=(-12, -3), z=(22, 28))}
TRUE = 1.78
SP_CUT = (0.15, 0.03)          # s/km, s : the S-P outlier cut of the product (sci_fd_ccdt.py)
RGRID = np.arange(1.2, 2.6001, 0.01)
SEPB = [(0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.5)]
CCT = [0.8, 0.85, 0.9, 0.95]
_G = {}


def fault_xy():
    """fault coordinates exactly as scripts/sci_fd4d_spcheck.py (own namespace)."""
    g = {}
    argv = sys.argv
    sys.argv = sys.argv[:1]
    src = open(f'{ROOT}/scripts/poster_ferndale_fault_slip.py').read()
    exec(src[:src.index('Ev = pd.read_csv')], g)
    sys.argv = argv
    return g['xy']


def rs(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def load_events(reloc=RELOC):
    R = pd.read_csv(reloc)
    xy = fault_xy()
    R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)
    t = pd.to_datetime(R.time.str[:19]).values.astype('datetime64[ns]')
    edges = np.array([np.datetime64(pd.Timestamp(e[1]), 'ns') for e in EP])
    k = np.searchsorted(edges, t, side='right') - 1
    R['ep'] = np.where(k >= 0, np.array([e[0] for e in EP])[np.clip(k, 0, None)], 'pre')
    for n, c in BLK.items():
        R[n] = R.fx.between(*c['x']) & R.fy.between(*c['y']) & R.depth.between(*c['z'])
    R['fortuna_2014'] = R.grp == 'Fortuna 2014'
    return R.set_index('id')


def load_rows(a, sel=None, same_era=None):
    """rows of the S-P product for one selection, with the S delay and S error that belong to it."""
    sel = sel or a.sel
    same_era = (not a.all_eras) if same_era is None else same_era
    Q = pd.read_parquet(f'{a.sp}/sp_pairs.parquet')
    m = Q[sel].values.copy()
    if same_era:
        m &= Q.same_era.values
    Q = Q[m].copy()
    cm = {'sel_main': 'NE', 'sel_NE': 'NE', 'sel_N': 'N', 'sel_E': 'E', 'sel_Z': 'Z'}[sel]
    Q['dS'], Q['ccS'] = Q[f'delay_S_{cm}'], Q[f'cc_S_{cm}']
    Q['eS'] = Q.err_S_NE_s if cm == 'NE' else Q.err_S_s
    Q['eP'] = Q.err_P_s
    Q = Q[np.isfinite(Q.dS) & np.isfinite(Q.delay_P) & np.isfinite(Q.eS) & np.isfinite(Q.eP)].copy()
    if a.reloc != RELOC:                               # separations from the chosen positions
        R = pd.read_csv(a.reloc).set_index('id')
        p = np.c_[R.x.values / 1e3, R.y.values / 1e3, R.depth.values]
        ix = pd.Series(np.arange(len(R)), index=R.index)
        Q['sep_km'] = np.linalg.norm(p[ix.reindex(Q.evid_i).values] - p[ix.reindex(Q.evid_j).values], axis=1)
    Q = Q[Q.sep_km <= a.max_sep_load]
    return Q[['ki', 'kj', 'evid_i', 'evid_j', 'sta', 'sep_km', 'delay_P', 'dS', 'cc_P', 'ccS', 'eP', 'eS', 'dpred_P',
              'dpred_S']].rename(columns=dict(delay_P='dP')).reset_index(drop=True)


# --------------------------------------------------------------------------------------------- the estimator
class Fit:
    """pairs x stations padded to 2-D arrays (NaN = no row) so that the per-pair median is one nanmedian call."""

    def __init__(self, q, min_sta):
        q = q.copy()
        q['pid'] = q.groupby(['evid_i', 'evid_j'], sort=False).ngroup()
        n = q.groupby('pid').size()
        q = q[q.pid.map(n) >= min_sta]
        self.ok = len(q) > 0
        if not self.ok:
            return
        q['pid'] = q.groupby(['evid_i', 'evid_j'], sort=False).ngroup()
        q = q.sort_values('pid', kind='stable')
        pid = q.pid.values
        col = np.arange(len(q)) - np.searchsorted(pid, pid, side='left')
        shape = (pid.max() + 1, col.max() + 1)
        self.pid, self.col, self.shape = pid, col, shape
        self.q = q
        self.x, self.y = self.pad(q.dP.values), self.pad(q.dS.values)
        self.eP, self.eS = self.pad(q.eP.values), self.pad(q.eS.values)
        pr = q.drop_duplicates('pid')
        self.ev_i, self.ev_j = pr.evid_i.values, pr.evid_j.values
        self.events = np.unique(np.r_[self.ev_i, self.ev_j])
        self.npairs, self.nrows, self.nsta = shape[0], len(q), q.sta.nunique()
        xm = self.pad(q.dpred_P.values.astype(float))
        self.lever_obs = rs(self.x - np.nanmedian(self.x, axis=1)[:, None])
        self.lever_model = rs(xm - np.nanmedian(xm, axis=1)[:, None])
        self.lever_scale = float(min(1.0, self.lever_obs / self.lever_model)) if self.lever_model > 0 else 1.0
        self.sep_med = float(pr.sep_km.median())

    def pad(self, v):
        o = np.full(self.shape, np.nan)
        o[self.pid, self.col] = v
        return o

    def resid(self, r, x=None, y=None):
        """error-scaled residual u (pairs x stations) and the plain S residual d (s) for slope r."""
        x = self.x if x is None else x
        y = self.y if y is None else y
        d = y - r * x
        d = d - np.nanmedian(d, axis=1)[:, None]
        return d / np.sqrt(self.eS ** 2 + (r * self.eP) ** 2), d

    def cost(self, r, w=None, x=None, y=None):
        u, _ = self.resid(r, x, y)
        s = rs(u)
        if not s > 0:
            s = 1.0
        z = np.abs(u) / (1.5 * s)
        rho = np.where(z <= 1, 0.5 * z * z, z - 0.5)          # Huber
        c = np.nansum(rho, axis=1)
        # the scale s changes with r: multiply back so that the cost is in the units of u (comparable between r)
        return float((c if w is None else c * w).sum() * s * s)

    def slope(self, w=None, x=None, y=None):
        c = np.array([self.cost(r, w, x, y) for r in RGRID[::3]])
        r0 = RGRID[::3][int(np.argmin(c))]
        o = minimize_scalar(self.cost, bounds=(max(1.2, r0 - 0.04), min(2.6, r0 + 0.04)), args=(w, x, y),
                            method='bounded', options=dict(xatol=1e-4))
        return float(o.x)

    def boot(self, nboot, rng):
        ev = self.events
        ii, jj = np.searchsorted(ev, self.ev_i), np.searchsorted(ev, self.ev_j)
        out = []
        for _ in range(nboot):
            m = np.bincount(rng.integers(0, len(ev), len(ev)), minlength=len(ev))
            w = (m[ii] * m[jj]).astype(float)
            if (w > 0).sum() < 3:
                continue
            out.append(self.slope(w))
        return np.array(out)

    def weights_draw(self, rng):
        ev = self.events
        m = np.bincount(rng.integers(0, len(ev), len(ev)), minlength=len(ev))
        return (m[np.searchsorted(ev, self.ev_i)] * m[np.searchsorted(ev, self.ev_j)]).astype(float)

    def synth(self, rng, noise, skip_rate, obs_sigma=None, all_on_p=False):
        """slope recovered from a synthetic data set with true slope TRUE on the real geometry."""
        q = self.q
        xt = q.dpred_P.values.astype(float) * self.lever_scale      # true dtP with the OBSERVED spread over stations
        yt = TRUE * xt
        if obs_sigma is None:
            eP, eS = noise * q.eP.values, noise * q.eS.values
        else:                                # observed S residual scatter, split between P and S as the error columns
            tot = np.sqrt(q.eS.values ** 2 + (TRUE * q.eP.values) ** 2)
            f = obs_sigma / np.median(tot)
            eP, eS = f * q.eP.values, f * q.eS.values
            if all_on_p:                     # worst case for a slope biased low: the whole excess scatter is P error
                eS = q.eS.values
                eP = np.sqrt(np.clip((f * tot) ** 2 - eS ** 2, 0, None)) / TRUE
        x = xt + rng.normal(0, 1, len(q)) * eP
        y = yt + rng.normal(0, 1, len(q)) * eS
        sk = rng.random(len(q)) < skip_rate
        amp = rng.uniform(0.05, 0.25, len(q)) * rng.choice([-1, 1], len(q)) * sk
        onS = rng.random(len(q)) < 0.5
        y = y + amp * onS
        x = x + amp * ~onS
        bad = np.abs((y - x) - (yt - xt)) > SP_CUT[0] * q.sep_km.values + SP_CUT[1]     # the product's S-P cut
        x[bad], y[bad] = np.nan, np.nan
        X, Y = self.pad(x), self.pad(y)
        good = np.isfinite(X).sum(axis=1) >= 3
        w = good.astype(float)
        X[~good], Y[~good] = 0.0, 0.0        # keeps nanmedian quiet; weight 0
        return self.slope(w, X, Y)


def estimate(q, a, seed, nboot=None, synth=False):
    F = Fit(q, a.min_sta)
    if not F.ok or F.npairs < a.min_pairs:
        return None
    rng = np.random.default_rng(seed)
    r = F.slope()
    u, d = F.resid(r)
    b = F.boot(a.nboot if nboot is None else nboot, rng)
    s1, s2 = spread(b), (float(np.std(b)) if len(b) > 10 else np.nan)
    out = dict(vpvs=r, sd=float(np.nanmax([s1, s2])) if len(b) > 10 else np.nan, sd_1684=s1, sd_std=s2, lo95=float(np.quantile(b, 0.025)) if len(b) > 10 else np.nan,
               hi95=float(np.quantile(b, 0.975)) if len(b) > 10 else np.nan, n_pairs=F.npairs, n_events=len(F.events),
               n_rows=F.nrows, n_sta=F.nsta, res_ms=rs(d) * 1e3, res_scaled=rs(u), sep_med=F.sep_med,
               lever_ms=F.lever_obs * 1e3, lever_model_ms=F.lever_model * 1e3, lever_scale=F.lever_scale,
               at_bound=bool(r <= RGRID[0] + 0.011 or r >= RGRID[-1] - 0.011))
    if synth:
        rows = []
        for lab, kw in [('noise x1', dict(noise=1.0)), ('noise x2', dict(noise=2.0)),
                        ('obs', dict(noise=1.0, obs_sigma=rs(d))),
                        ('obs, excess on P', dict(noise=1.0, obs_sigma=rs(d), all_on_p=True))]:
            for sr in (0.0, a.skip_rate):
                v = np.array([F.synth(rng, skip_rate=sr, **kw) for _ in range(a.nsyn)])
                rows.append(dict(noise=lab, skip_rate=sr, true=TRUE, rec_mean=v.mean(), rec_sd=v.std(),
                                 bias=v.mean() - TRUE))
        out['synth'] = rows
    return out


def subset(Q, R, cluster, ep):
    m = R[cluster].reindex(Q.evid_i).values & R[cluster].reindex(Q.evid_j).values
    if ep != 'all':
        e = R.ep
        m &= (e.reindex(Q.evid_i).values == ep) & (e.reindex(Q.evid_j).values == ep)
    return Q[m]


def job(t):
    kind, cluster, ep, test, value, seed = t
    a, R = _G['a'], _G['R']
    Q = _G['Q'][value] if test == 'component' else _G['Q'][a.sel]
    q = subset(Q, R, cluster, ep)
    q = q[q.sep_km <= a.max_sep] if test != 'sep' else q
    if test == 'sep':
        q = q[(q.sep_km > value[0]) & (q.sep_km <= value[1])]
    if test == 'cc':
        q = q[np.minimum(q.cc_P, q.ccS) >= value]
    e = estimate(q, a, seed, synth=(test == 'main'))
    if e is None:
        return None
    return dict(cluster=cluster, bin=ep, test=test, value=str(value), **e)


def diff_job(t):
    cluster, e1, e2, seed = t
    a, R = _G['a'], _G['R']
    Q = _G['Q'][a.sel]
    Q = Q[Q.sep_km <= a.max_sep]
    q1, q2 = subset(Q, R, cluster, e1), subset(Q, R, cluster, e2)
    n1, n2 = q1.sta.value_counts(), q2.sta.value_counts()
    common = sorted(set(n1.index[n1 >= a.min_rows_sta]) & set(n2.index[n2 >= a.min_rows_sta]))
    if len(common) < a.min_sta:
        return None
    F1, F2 = Fit(q1[q1.sta.isin(common)], a.min_sta), Fit(q2[q2.sta.isin(common)], a.min_sta)
    if not (F1.ok and F2.ok) or min(F1.npairs, F2.npairs) < a.min_pairs:
        return None
    rng = np.random.default_rng(seed)
    r1, r2 = F1.slope(), F2.slope()
    b1, b2 = F1.boot(a.nboot, rng), F2.boot(a.nboot, rng)      # bins hold different events: independent draws
    n = min(len(b1), len(b2))
    sda, sdb = max(spread(b1), float(np.std(b1))), max(spread(b2), float(np.std(b2)))
    sd = float(np.hypot(sda, sdb)) if n > 10 else np.nan
    sd_std = float(np.hypot(np.std(b1), np.std(b2))) if n > 10 else np.nan
    mean = 0.5 * (r1 + r2)
    return dict(cluster=cluster, bin_a=e1, bin_b=e2, n_common_sta=len(common), vpvs_a=r1, sd_a=sda,
                vpvs_b=r2, sd_b=sdb, sd_std=sd_std, sd_std_pct=sd_std / (0.5 * (r1 + r2)) * 100, d_vpvs=r2 - r1, sd=sd, d_pct=(r2 - r1) / mean * 100,
                sd_pct=sd / mean * 100, n_pairs_a=F1.npairs, n_pairs_b=F2.npairs, n_events_a=len(F1.events),
                n_events_b=len(F2.events), sep_med_a=F1.sep_med, sep_med_b=F2.sep_med,
                at_bound=bool(min(r1, r2) <= RGRID[0] + 0.011 or max(r1, r2) >= RGRID[-1] - 0.011),
                stations=' '.join(common))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sp', default=f'{ROOT}/data/sci/ferndale_ccdt', help='directory of the S-P product')
    ap.add_argument('--out', default=f'{ROOT}/data/sci/ferndale_vpvs_cc')
    ap.add_argument('--tag', default='cc08')
    ap.add_argument('--sel', default='sel_main')
    ap.add_argument('--all-eras', action='store_true')
    ap.add_argument('--min-sta', type=int, default=4)
    ap.add_argument('--min-pairs', type=int, default=10)
    ap.add_argument('--min-rows-sta', type=int, default=8)
    ap.add_argument('--max-sep', type=float, default=1.0)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nsyn', type=int, default=20)
    ap.add_argument('--skip-rate', type=float, default=0.02)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--reloc', default=RELOC, help='positions for clusters and separations')
    ap.add_argument('--verdict-max', type=float, default=0.03)
    ap.add_argument('--quick', action='store_true', help='small test: 2 clusters, 40 bootstrap draws')
    a = ap.parse_args()
    a.max_sep_load = 1.5
    if a.quick:
        a.nboot, a.nsyn = 40, 5
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.float_format', lambda v: f'{v:.4g}')
    R = load_events(a.reloc)
    comps = ['sel_NE', 'sel_N', 'sel_E']
    Qs = {s: load_rows(a, s) for s in dict.fromkeys([a.sel] + comps)}
    _G.update(a=a, R=R, Q=Qs)
    print(f'product {a.sp}; selection {a.sel}{"" if a.all_eras else " & same_era"}: {len(Qs[a.sel])} rows, '
          f'{Qs[a.sel].groupby(["evid_i", "evid_j"]).ngroups} pairs', flush=True)
    clusters = list(BLK) + ['fortuna_2014']
    eps = ['all'] + [e[0] for e in EP]
    if a.quick:
        clusters = ['slip_patch', 'interseismic_box']
    jobs, seed = [], 0
    for c in clusters:
        for e in eps:
            seed += 1
            jobs.append(('est', c, e, 'main', '', seed))
            for s in comps:
                seed += 1
                jobs.append(('est', c, e, 'component', s, seed))
        for sb in SEPB:
            seed += 1
            jobs.append(('est', c, 'all', 'sep', sb, seed))
        for cc in CCT:
            seed += 1
            jobs.append(('est', c, 'all', 'cc', cc, seed))
    djobs = [(c, e1, e2, 10_000 + i) for i, (c, e1, e2) in enumerate(
        (c, eps[i1], eps[i2]) for c in clusters for i1 in range(1, len(eps)) for i2 in range(i1 + 1, len(eps)))]
    with Pool(a.procs) as p:
        res = [r for r in p.imap(job, jobs, chunksize=1) if r is not None]
        dif = [r for r in p.imap(diff_job, djobs, chunksize=1) if r is not None]
    syn = []
    for r in res:
        for s in r.pop('synth', []):
            syn.append(dict(cluster=r['cluster'], bin=r['bin'], n_pairs=r['n_pairs'], sd_boot=r['sd'],
                            res_ms=r['res_ms'], **s))
    T, S, Df = pd.DataFrame(res), pd.DataFrame(syn), pd.DataFrame(dif)
    n_bound = int(Df.at_bound.sum()) if len(Df) else 0
    if len(Df):
        Df = Df[~Df.at_bound].reset_index(drop=True)       # no usable minimum in one of the bins
    T.to_csv(f'{a.out}/insitu_{a.tag}_results.csv', index=False)
    S.to_csv(f'{a.out}/insitu_{a.tag}_synth.csv', index=False)
    Df.to_csv(f'{a.out}/insitu_{a.tag}_diffs.csv', index=False)

    cols = ['cluster', 'bin', 'vpvs', 'sd', 'sd_1684', 'sd_std', 'lo95', 'hi95', 'n_pairs', 'n_events', 'n_rows', 'n_sta', 'res_ms', 'lever_ms',
            'lever_scale', 'sep_med', 'at_bound']
    print('\n== in-situ Vp/Vs per cluster x time bin (1-sigma from the event bootstrap)')
    print(T[T.test == 'main'][cols].to_string(index=False))
    print('\n== components (N-only, E-only, NE)')
    print(T[T.test == 'component'].pivot_table(index=['cluster', 'bin'], columns='value', values=['vpvs', 'sd'],
                                               sort=False).to_string())
    print('\n== separation bins (km) and cc thresholds, bin = all')
    print(T[T.test.isin(['sep', 'cc'])][['cluster', 'test', 'value', 'vpvs', 'sd', 'n_pairs', 'n_rows', 'res_ms']]
          .to_string(index=False))
    print(f'\n== synthetic recovery (true {TRUE}); obs = noise set to the observed residual scatter')
    if len(S):
        print(S.to_string(index=False))
    print(f'\n== differences between time bins, same stations (b minus a); {n_bound} dropped (slope at the search edge)')
    if len(Df):
        print(Df.drop(columns='stations').to_string(index=False))

    # verdict on the absolute value, per cluster: fixed limits
    verdict, lim = {}, a.verdict_max
    for c in clusters:
        v = {}
        s_ = S[(S.cluster == c) & (S.bin == 'all') & (S.noise == 'obs') & (S.skip_rate > 0)]
        m = T[(T.cluster == c) & (T.bin == 'all') & (T.test == 'main')]
        if len(s_) and len(m):
            v['synth_bias'], v['synth_sd'], v['boot_sd'] = float(s_.bias.iloc[0]), float(s_.rec_sd.iloc[0]), float(m.sd.iloc[0])
            v['synth_ok'] = bool(abs(s_.bias.iloc[0]) <= lim)
        for test, sub in (('sep', T[(T.cluster == c) & (T.test == 'sep')]), ('cc', T[(T.cluster == c) & (T.test == 'cc')]),
                          ('comp', T[(T.cluster == c) & (T.test == 'component') & (T.bin == 'all')])):
            sub = sub[~sub.at_bound]
            if len(sub) >= 2:
                v[f'{test}_spread'] = float(sub.vpvs.max() - sub.vpvs.min())
                v[f'{test}_ok'] = bool(v[f'{test}_spread'] <= lim)
        if v:
            v['absolute_value_usable'] = bool(all(v.get(k, False) for k in ('synth_ok', 'sep_ok', 'cc_ok', 'comp_ok')))
            verdict[c] = v
    json.dump(dict(params={k: v for k, v in vars(a).items()}, true=TRUE, epochs=EP, blocks=BLK, verdict=verdict),
              open(f'{a.out}/insitu_{a.tag}.json', 'w'), indent=1)
    print(f'\n== verdict per cluster: absolute value usable only if |synthetic bias| and the three spreads are <= {lim}')
    print(pd.DataFrame(verdict).T.to_string())
    print(f'\nwritten {a.out}/insitu_{a.tag}_{{results,synth,diffs}}.csv, insitu_{a.tag}.json')


if __name__ == '__main__':
    main()
