#!/usr/bin/env python3
"""S-P time change through time in three regions where earthquakes repeat in the same place
(plans/ferndale_vpvs_timeseries_plan.md with the changes 1-17 of plans/ferndale_vpvs_timeseries_review.md, 2026-12-01).
Fit of scripts/sci_fd_pair_timelapse.py (imported): cross-correlation S-P of event pairs, per-pair relative-position term
eliminated, time-bin terms from link pairs only, event bootstrap, station jackknife, synthetic recovery.

WHAT IS MEASURED (wording to keep)
  "Change of the S-P time common to the stations, for sources in region R, between time bins A and B: d ms (+- noise)."
  It equals p % of Vp/Vs over the X s of S path inside the region box ONLY IF
    (i)   the change lies in the box (cannot be tested from inside one region: the whole shared path is equivalent),
    (ii)  Vp did not change (an equal 1 % drop of Vp and Vs reads as +0.44 % "Vp/Vs"),
    (iii) no shallow change is shared by the stations (not separable inside one region; bounded only by region 2
          across the M6.4 and by the station deviations).
  Main result: common term per bin in ms (design column 1 for every station). Beside it: the box-X version in per cent
  (column X = S time of the ray inside the box). Neither measures the M6.4 step in region 1 (no pre-M6.4 link pairs).

Physical picture, toy numbers
  Two events 0.5 km apart in the region, 7 stations. S-P difference per station = (1) relative position,
  (gS - gP) . dx, up to 60 ms, a pattern over stations; + (2) a change of the medium near the source between the two
  origin times, X_k c: 1 % over 1.4 s = 14 ms, nearly the same at every station; + (3) a change near a station.
  The stations lie on one side of the sources, so 90-97 % of a station-constant signal looks like a position shift and
  is removed with dx. The estimate stays unbiased if the model gradients are right, but its sigma is 3-6 x larger than
  the row count suggests (columns retained_med and retained_rows = sum over link pairs of retained share x rows), and
  it leans on the gradients. Pairs need >= 5 stations (3 position unknowns + the common term).

Regions (fault coordinates x along the M6.4 plane, y across, z depth, km; both events of a pair inside), final bins
  aftershock    x -10..35, |y| <= 3, z 14..24; events AFTER the M6.4 only. Bins: A1 M6.4 + 0-0.3 d, A2 0.3-3 d, B 3-30 d,
                D 30-90 d, E 90-365 d (REFERENCE), F 1 yr - M7.0, H first year after the M7.0 (first event 88 d after),
                I later. In the same-era products A1 + A2 = A and H + I = HI. Floor model: F split at 2024-04-28.
                Pre-declared: recovery A1 (A) -> E, slope per decade of time, and F -> H (HI) across the M7.0.
  interseismic  x 5..10.5, y -8.5..-3.5, z 15..22. Bins: P1 2015-16, P2 2018 - doublet (REFERENCE), P3a doublet -
                2022-01-27, P3b 2022-01-27 - M6.4, P4 after the M6.4 (4-8 later events). 2014 and 2017 dropped.
                Pre-declared: P2 -> P3a / P3b (swarm onset), P3b -> P4 (across the M6.4: station side + source side).
                Floor: P3b - P3a. A migrating source: bin centroids move 1-2 km (see offsets and the migration variants).
  faultcross    FAULT-CROSSING series (a second fault product next to the aftershock zone): sources = the interseismic
                clusters (box of 'interseismic'), X = S time of the ray inside the fault zone x -10..35, |y| <= 3,
                z 12..24, set to 0 where it is < 0.3 s. Model per bin: path term x X (result in %) + a common term per
                bin (all stations; fitted by the non-crossing ones) so that a change at the clusters is not mapped into
                the fault; station x era terms; all stations kept (no fixed set); bins P1 .. P4 as below plus P5 after
                the M7.0. Pre-declared: P4 - P3b (across the M6.4), P5 - P4 (across the M7.0). Floors: P3b - P3a,
                P3a - P2, P2 - P1. Crossing stations are few (BK.JCC, NC.KHMB = an edge path with X uncertain by ~2,
                NC.KRP, strong motion when available): support columns n_link_rows_X, link_sta_X. 'no_common' variant =
                without the source-side term.
  fortuna       x 26..31, |y| <= 2, z 16..20; events BEFORE the M6.4. Bins: Q1 2014 Mar-Jun, Q2 2014 Jul (REFERENCE),
                Q3 2014 Aug-Dec, Q4 2015-22. No large earthquake: the region is a floor (Q1 - Q2, Q3 - Q2) plus
                2014 -> 2015-22 (Q4 - Q3).
Products
  cc08  data/sci/ferndale_ccdt      sel_main, same era          cc07  data/sci/ferndale_ccdt_s07  sel_main, same era
  wide  data/sci/ferndale_ccdt_s07  sel_NE, all eras + station x response-era terms (rule R5)
  wide+hn  as wide, from the product that also holds the 7 strong-motion stations (--hn-sp ferndale_ccdt_hn_s07 --hn-rays
           data/sci/ferndale_4d_hn, run_main positions); HN stations use era_major, wide+hn_strict the strict era rule.
           PROVISIONAL until the review of the HN extension passes.
  Main product: wide for the aftershock zone (needed for A1, D, H, I), cc07 for the other two; the others are checks.
  Error columns are relative weights (R6).
Positions: --rays / --reloc (default cc hypoDD positions run_cc_main with data/sci/ferndale_4d_all56_cc; run_main with
  data/sci/ferndale_4d_all56 as the check).

Method
  fit of sci_fd_pair_timelapse.py with 'links' static: pairs inside one bin get their own static term; only pairs that
  link two bins carry the bin terms. kind 'ms': X = 1 at every station (coefficient in s, printed in ms);
  kind 'pct': X = S time in the box. Station set fixed per region and product: stations with rows in every bin (the
  first 30 days lack six BK stations); 'all_stations' is a variant. sd = larger of the event-bootstrap 16-84 % half-range
  and standard deviation; noise = max(sd, station jackknife sigma); 2.5-97.5 % ranges printed. n_link_ev_late = number
  of later events behind a contrast.
  Bins far from the reference are tied to it through chains of link pairs; adjacent steps are listed as well.
  Region 1 also: one slope per decade of time since the M6.4 from the event times of all pairs before the M7.0
  (column X_j log10 t_j - X_i log10 t_i; uses the pairs inside A1 too; times clipped at 0.01 d). Its checks (review of
  region 1): all stations; events after 0.3 d / 3 d / of the first 3 d; pairs spanning more / less than a decade; offset
  terms with the along-strike coefficient; offsets <= 0.1 km; later event east / west of the earlier; east / west half
  and three eastern clusters; separation <= 0.3 km; log + linear time; per-station gradient correction; shuffled
  event times (--nshuffle 150); the slope that a position leak of -12 / -25 ms per km would produce; the pattern per
  station. Wording for a non-zero slope: "candidate trend, consistent in sign with recovery, not separable from
  aftershock migration or a shallow change". The three 56-station products are nested (one data set).

Tests and checks
  floors           real data, one sample each with its links: F late - F early; P3b - P3a; Q1 - Q2, Q3 - Q2.
  station deviations  station x time-bin terms for stations with >= 10 link rows in that bin, read as deviations from
                   their mean (sum to zero): scatter over stations against their bootstrap sigma, and slope against
                   distance from the rupture. They test uniformity over stations, nothing else.
  station side     region 2 P3b -> P4 on the stations of region 1 ('sta_region1'); west minus east half of region 1
                   (split at x = 8 km; separate fits on the same station set, difference free of a shared station term).
  migration        mean signed offset of the link pairs per contrast (later minus earlier, km, with scatter);
                   'zero_offset' = link pairs thinned until the mean offset per bin pair is < 0.05 km;
                   'grad_corr' = static per-station gradient correction fitted on same-bin pairs.
  other variants   shared static; dx fixed to the hypoDD positions (prior 0.05 km; hypoDD used the same cc times);
                   >= 4 stations with a 0.3 km prior (check only); order_term (one constant for every pair, later minus
                   earlier); separation <= 0.5 km.
  order offset     mean per-pair common term of SAME-bin pairs (later minus earlier), by era class: the +1.8 ms offset
                   seen in region 1 wide.
  data quality     cc and stations per pair by bin (are the first hours dominated by overlapping events?).
  synthetic        real pairs and stations, signal added before the position fit, --nsyn 30 noise realisations (noise
                   per station as observed, half of its variance common to an event at a station):
                   (a) nothing, exact gradients; (d) nothing, 20 % gradient error acting on the fitted position
                   corrections AND on the catalogue offsets of the pairs (so the measured mean offsets of the later
                   events are in it); on top of (d), known signals (the fit is linear, so each is mapped exactly and
                   scales with its size: -0.3 / -1 / -3 %): (b) step x X at the M7.0 / swarm onset / 2015; (c) logarithmic
                   curve in region 1, -1 % at 1 day, zero at 1000 days, at each event time; (e) shallow change, 5 ms at
                   all stations and 5 ms at the 8 nearest stations only; (f) equal Vp and Vs drop of 1 % (0.44 x X).
                   Detection limit = 2 x scatter of (d) / recovery of (b) (recovery is 1 for a signal of the model's form).

Outputs (data/sci/ferndale_vpvs_ts/, names carry --tag)
  ts_{tag}_results.csv      region, product, kind (ms | pct), variant, model, contrast, est, sd, lo95, hi95, jk_sigma,
                            jk_station, noise, unit + support: n_link_pairs, n_link_rows, n_link_sta, n_link_ev_early,
                            n_link_ev_late, top_station, top_share, retained_med, retained_rows, off_x/y/z (+ _sd), X_med_s
  ts_{tag}_bins.csv         bins: time span, events, pairs inside, link pairs, mean position, cc, stations per pair
  ts_{tag}_events.csv, ts_{tag}_linkpairs.csv, ts_{tag}_stations.csv   for the map / section
  ts_{tag}_stadev.csv       station deviations; ts_{tag}_stadev_summary.csv
  ts_{tag}_slope.csv        region 1 slope per decade; ts_{tag}_westeast.csv; ts_{tag}_order.csv
  ts_{tag}_synth.csv        synthetic recovery; ts_{tag}_summary.csv  main rows with limits; ts_{tag}.json

Usage
  OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_vpvs_timeseries.py --tag ccpos --procs 16
  ... --rays data/sci/ferndale_4d_all56 --reloc data/sci/ferndale_hypodd/run_main/reloc.csv --tag mainpos
  options: --regions aftershock interseismic fortuna, --nboot 300, --nsyn 30, --quick
  figure: scripts/fig_fd_vpvs_timeseries.py --tag ccpos
"""
import argparse
import copy
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_pair_timelapse as TL                                   # noqa: E402
import sci_fd_insitu_cc as IS                                        # noqa: E402

TS = pd.Timestamp
T64, T70, TDB, TEND = TS('2022-12-20 10:34'), TS('2024-12-05 18:44'), TS('2021-12-20 20:10'), TS('2027-01-01')
D_ = pd.Timedelta
MIN_STA = 5
PRODUCTS = {'cc08': dict(sp='ferndale_ccdt', sel='sel_main', same=True), 'cc07': dict(sp='ferndale_ccdt_s07', sel='sel_main', same=True),
            'wide': dict(sp='ferndale_ccdt_s07', sel='sel_NE', same=False)}
_A = [('A1', T64), ('A2', T64 + D_('0.3D')), ('B', T64 + D_('3D')), ('D', T64 + D_('30D')), ('E', T64 + D_('90D')),
      ('F', T64 + D_('365D')), ('H', T70), ('I', T70 + D_('365D'))]
_As = [('A', T64), ('B', T64 + D_('3D')), ('D', T64 + D_('30D')), ('E', T64 + D_('90D')), ('F', T64 + D_('365D')), ('HI', T70)]
REGIONS = {
    'aftershock': dict(
        block=dict(x=(-10, 35), y=(-3, 3), z=(14, 24)), span=(T64, TEND), main='wide', ref='E',
        bins=dict(wide=_A, cc08=_As, cc07=_As), gaps=[],
        declared=dict(wide=[('recovery: E minus A1', 'E', 'A1'), ('M7.0 step: H minus F', 'H', 'F')],
                      same=[('recovery: E minus A', 'E', 'A'), ('M7.0 step: HI minus F', 'HI', 'F')]),
        floor_split=('F', TS('2024-04-28'), 'floor: F late minus F early'), floors=[],
        t_step=T70, step_name='M7.0'),
    'interseismic': dict(
        block=dict(x=(5, 10.5), y=(-8.5, -3.5), z=(15, 22)), span=(TS('2015-01-01'), TEND), main='cc07', ref='P2',
        bins={p: [('P1', TS('2015-01-01')), ('_gap2017', TS('2017-01-01')), ('P2', TS('2018-01-01')), ('P3a', TDB),
                  ('P3b', TS('2022-01-27')), ('P4', T64)] for p in PRODUCTS}, gaps=['_gap2017'],
        declared=dict(wide=[('swarm onset: P3a minus P2', 'P3a', 'P2'), ('swarm onset: P3b minus P2', 'P3b', 'P2'),
                            ('across the M6.4: P4 minus P3b', 'P4', 'P3b')]),
        floors=[('floor: P3b minus P3a', 'P3b', 'P3a'), ('floor (wide only): P2 minus P1', 'P2', 'P1')],
        t_step=TDB, step_name='swarm onset'),
    'fortuna': dict(
        block=dict(x=(26, 31), y=(-2, 2), z=(16, 20)), span=(TS('2014-03-01'), T64), main='cc07', ref='Q2',
        bins={p: [('Q1', TS('2014-03-01')), ('Q2', TS('2014-07-01')), ('Q3', TS('2014-08-01')), ('Q4', TS('2015-01-01'))]
              for p in PRODUCTS}, gaps=[], end=T64,
        declared=dict(wide=[('2014 -> 2015-22: Q4 minus Q3', 'Q4', 'Q3')]),
        floors=[('floor: Q1 minus Q2', 'Q1', 'Q2'), ('floor: Q3 minus Q2', 'Q3', 'Q2')],
        t_step=TS('2015-01-01'), step_name='2015'),
}
# fault-crossing series: sources of the interseismic clusters, S path through the fault zone (user 2026-12-01)
REGIONS['faultcross'] = dict(
    block=dict(x=(-10, 35), y=(-3, 3), z=(12, 24)), src=dict(x=(5, 10.5), y=(-8.5, -3.5), z=(15, 22)),
    span=(TS('2015-01-01'), TEND), main='wide', ref='P2', kinds=('pct',), main_kind='pct', common=True, xmin=0.3, fixed=False,
    bins={p: [('P1', TS('2015-01-01')), ('_gap2017', TS('2017-01-01')), ('P2', TS('2018-01-01')), ('P3a', TDB),
              ('P3b', TS('2022-01-27')), ('P4', T64), ('P5', T70)] for p in list(PRODUCTS) + ['wide+hn']}, gaps=['_gap2017'],
    declared=dict(wide=[('across the M6.4: P4 minus P3b', 'P4', 'P3b'), ('across the M7.0: P5 minus P4', 'P5', 'P4')]),
    floors=[('floor: P3b minus P3a', 'P3b', 'P3a'), ('floor: P3a minus P2', 'P3a', 'P2'), ('floor: P2 minus P1', 'P2', 'P1')],
    t_step=T64, step_name='M6.4')
_G = {}


def ns(t):
    return np.datetime64(TS(t), 'ns')


def station_table():
    xy = IS.fault_xy()
    sl = []
    for fn in ('sta_ncedc', 'sta_iris', 'sta_ncedc_wide', 'sta_iris_wide'):
        p = f'{ROOT}/data/stations/{fn}.txt'
        if os.path.exists(p):
            sl.append(pd.read_csv(p, sep='|', comment='#', header=None, usecols=[0, 1, 2, 3], names=['net', 'sta', 'lat', 'lon']))
    s = pd.concat(sl)
    s['code'] = s.net.str.strip() + '.' + s.sta.str.strip()
    s = s.groupby('code')[['lat', 'lon']].median()
    s['fx'], s['fy'] = xy(s.lat.values, s.lon.values)
    s['dist_rupture_km'] = np.hypot(s.fx - 8.0, s.fy)
    return s


def bin_index(edges, t):
    return np.searchsorted(edges, t, side='right') - 1


def pair_frame(D):
    return D.groupby(['ki', 'kj'], sort=False).agg(n=('sta', 'size'), ti=('ti', 'first'), tj=('tj', 'first'), ei=('evid_i', 'first'),
                                                    ej=('evid_j', 'first'), fox=('fox', 'first'), foy=('foy', 'first'), foz=('foz', 'first'))


def prep(region, a):
    """rows of every product for one region, bins, station sets, synthetic signal columns."""
    cfg = REGIONS[region]
    TL.BLOCKS, TL.BNAME = {'XP': cfg['block']}, {'XP': 'region'}
    TL._G.update(rays=TL.load_rays(a.rays), rows={})
    if a.hn_rays:
        rx = TL.load_rays(a.hn_rays)
        TL._G['rays'] = pd.concat([TL._G['rays'], rx[~rx.index.isin(TL._G['rays'].index)]])
    R, b, S = _G['R'], cfg['block'], _G['S']
    sb = cfg.get('src', b)                             # box of the sources (the X box unless the path is elsewhere)
    inside = R.index[R.fx.between(*sb['x']) & R.fy.between(*sb['y']) & R.depth.between(*sb['z']) & (R.t >= cfg['span'][0]) & (R.t < cfg['span'][1])]
    out = dict(rows={}, models={}, stations={}, info={})
    pos = R[['x', 'y', 'depth', 'fx', 'fy']]
    cen = (0.5 * sum(sb['x']), 0.5 * sum(sb['y']))
    by_dist = list(S.assign(d=np.hypot(S.fx - cen[0], S.fy - cen[1])).sort_values('d').index)
    for prod, pc in PRODUCTS.items():
        a2 = copy.copy(a)
        a2.sp, a2.max_sep_link = f'{ROOT}/data/sci/{pc["sp"]}', a.max_sep
        a2.sp_extra, a2.era_major = '', (a.hn_era_major if pc.get('hn') == 'major' else '')
        Q = TL.load_rows(a2, pc['sel'], pc['same'])[0]
        Q = Q[Q.evid_i.isin(inside) & Q.evid_j.isin(inside)].copy()
        if cfg.get('xmin'):                            # stations whose ray does not cross the zone: X = 0 (they carry the common term)
            Q.loc[Q.XP_i < cfg['xmin'], 'XP_i'] = 0.0
            Q.loc[Q.XP_j < cfg['xmin'], 'XP_j'] = 0.0
        bins = cfg['bins'][prod]
        labels = [x[0] for x in bins]
        edges = np.array([ns(x[1]) for x in bins] + [ns(cfg.get('end', TEND))])
        bi, bj = bin_index(edges, Q.ti.values), bin_index(edges, Q.tj.values)
        lab = np.array(labels)
        gap = np.isin(lab[np.clip(bi, 0, len(labels) - 1)], cfg['gaps']) | np.isin(lab[np.clip(bj, 0, len(labels) - 1)], cfg['gaps'])
        Q = Q[(bi >= 0) & (bj >= 0) & ~gap].reset_index(drop=True)
        pi, pj = pos.reindex(Q.evid_i).values, pos.reindex(Q.evid_j).values
        Q['ox'], Q['oy'], Q['oz'] = (pj[:, 0] - pi[:, 0]) / 1e3, (pj[:, 1] - pi[:, 1]) / 1e3, pj[:, 2] - pi[:, 2]     # east, north, depth (km)
        Q['fox'], Q['foy'], Q['foz'] = pj[:, 3] - pi[:, 3], pj[:, 4] - pi[:, 4], pj[:, 2] - pi[:, 2]                  # fault frame
        Q['fxi'], Q['fxj'] = pi[:, 3], pj[:, 3]
        Q['one'] = 1.0
        Q['XB_i'], Q['XB_j'] = Q.XP_i.values, Q.XP_j.values                 # box X kept beside the working X
        # synthetic signals (s), per row
        t0 = ns(cfg['t_step'])
        aft_i, aft_j = (Q.ti.values >= t0).astype(float), (Q.tj.values >= t0).astype(float)
        Q['syn_step'] = -0.01 * (Q.XB_j * aft_j - Q.XB_i * aft_i)           # Vp/Vs -1 % in the box
        Q['syn_equal'] = 0.0044 * (Q.XB_j * aft_j - Q.XB_i * aft_i)         # Vp and Vs both -1 %: S-P grows by 0.44 % x X
        Q['syn_shallow'] = 0.005 * (aft_j - aft_i)
        present = set(Q.sta)
        n8 = Q.sta.isin([s_ for s_ in by_dist if s_ in present][:8]).values.astype(float)
        Q['syn_shallow8'] = 0.005 * (aft_j - aft_i) * n8
        dti = np.maximum((Q.ti.values - ns(T64)) / np.timedelta64(1, 'D'), 0.01)
        dtj = np.maximum((Q.tj.values - ns(T64)) / np.timedelta64(1, 'D'), 0.01)
        Q['lti'], Q['ltj'] = np.log10(dti), np.log10(dtj)
        Q['syn_log'] = Q.XB_j * (-0.01 * np.clip(1 - Q.ltj.values / 3.0, 0, None)) - Q.XB_i * (-0.01 * np.clip(1 - Q.lti.values / 3.0, 0, None))
        Q['lg_ms'] = Q.ltj - Q.lti
        Q['lg_pct'] = Q.XB_j * Q.ltj - Q.XB_i * Q.lti
        Q['lin_ms'] = (dtj - dti) / 365.25
        Q['lin_pct'] = (Q.XB_j * dtj - Q.XB_i * dti) / 365.25
        Q['syn_leak12'], Q['syn_leak25'] = -0.012 * Q.fox, -0.025 * Q.fox      # a position leak of -12 / -25 ms per km along strike
        # fixed station set: stations with rows (pairs >= 5 stations) in every bin
        n = Q.groupby(['ki', 'kj']).sta.transform('size')
        q5 = Q[n >= MIN_STA]
        live = [l_ for l_ in labels if l_ not in cfg['gaps']]
        cnt = pd.concat([pd.DataFrame(dict(sta=q5.sta.values, b=bin_index(edges, q5.ti.values))),
                         pd.DataFrame(dict(sta=q5.sta.values, b=bin_index(edges, q5.tj.values)))]).groupby(['sta', 'b']).size().unstack(fill_value=0)
        need = [labels.index(l_) for l_ in live if labels.index(l_) in cnt.columns and cnt[labels.index(l_)].sum() > 0]
        fixed = sorted(cnt.index[(cnt[need] >= 3).all(axis=1)]) if need and cfg.get('fixed', True) else sorted(cnt.index)
        ref = cfg['ref'] if cfg['ref'] in labels else live[0]
        cons = [(f'{l_} - {ref}', l_, None) for l_ in live if l_ != ref]
        cons += [(f'step {live[i + 1]} - {live[i]}', live[i + 1], live[i]) for i in range(len(live) - 1)]
        dk = 'wide' if prod.startswith('wide') or 'same' not in cfg['declared'] else 'same'
        decl = [c for c in cfg['declared'][dk] if c[1] in labels and c[2] in labels]
        floors = [c for c in cfg['floors'] if c[1] in labels and c[2] in labels]
        models = {'fine': dict(labels=labels, edges=edges, ref=[ref], cons=cons + decl + floors)}
        fnames = [c[0] for c in floors]
        if 'floor_split' in cfg and cfg['floor_split'][0] in labels:
            k = labels.index(cfg['floor_split'][0])
            l3 = labels[:k] + [f'{labels[k]} early', f'{labels[k]} late'] + labels[k + 1:]
            e3 = np.r_[edges[:k + 1], ns(cfg['floor_split'][1]), edges[k + 1:]]
            models['floor'] = dict(labels=l3, edges=e3, ref=[ref], cons=[(cfg['floor_split'][2], f'{labels[k]} late', f'{labels[k]} early')])
            fnames.append(cfg['floor_split'][2])
        if region == 'aftershock':
            models['slope'] = dict(labels=['all'], edges=np.array([ns(T64), ns(T70)]), ref=['all'], cons=[])
        out['rows'][prod], out['models'][prod], out['stations'][prod] = Q, models, fixed
        out['info'][prod] = dict(declared=[c[0] for c in decl], floors=fnames, era_terms=not pc['same'], ref=ref, live=live)
    return out


def thin_zero_offset(D, edges):
    """drop link pairs until the mean offset (fault frame) of each bin pair is < 0.05 km (at most 40 %)."""
    P = pair_frame(D)
    P = P[P.n >= MIN_STA]
    bi, bj = bin_index(edges, P.ti.values), bin_index(edges, P.tj.values)
    lk = bi != bj
    drop = []
    for _, g in P[lk].groupby([bi[lk], bj[lk]]):
        v = g[['fox', 'foy', 'foz']].values
        idx = list(range(len(g)))
        n0 = len(idx)
        while len(idx) > max(5, 0.6 * n0) and np.linalg.norm(v[idx].mean(0)) > 0.05:
            tot = v[idx].sum(0)
            k = min(idx, key=lambda q: np.linalg.norm((tot - v[q]) / (len(idx) - 1)))
            idx.remove(k)
        keep = set(idx)
        drop += [g.index[q] for q in range(n0) if q not in keep]
    if not drop:
        return D
    return D[~pd.MultiIndex.from_arrays([D.ki, D.kj]).isin(drop)]


def grad_corr(D, edges):
    """static per-station correction of the S-P gradient, fitted on same-bin pairs (2 passes)."""
    D = D.sort_values(['ki', 'kj'], kind='stable').reset_index(drop=True)
    pid = D.groupby(['ki', 'kj'], sort=False).ngroup().values
    st = np.r_[0, np.flatnonzero(np.diff(pid)) + 1, len(D)]
    G, w, e, sta = D[['g0', 'g1', 'g2']].values.astype(float).copy(), 1.0 / D.sig.values, D.e.values, D.sta.values
    same = bin_index(edges, D.ti.values) == bin_index(edges, D.tj.values)
    gmed = np.median(np.linalg.norm(G, axis=1))
    for _ in range(2):
        r, DX = np.full(len(D), np.nan), np.zeros((len(D), 3))
        for p in range(len(st) - 1):
            sl = slice(st[p], st[p + 1])
            if st[p + 1] - st[p] >= MIN_STA and same[st[p]]:
                dx = np.linalg.lstsq(G[sl] * w[sl, None], e[sl] * w[sl], rcond=1e-6)[0]
                r[sl], DX[sl] = e[sl] - G[sl] @ dx, dx
        for s in np.unique(sta):
            m = (sta == s) & np.isfinite(r)
            if m.sum() >= 30:
                dg = np.linalg.lstsq(DX[m] * w[m, None], r[m] * w[m], rcond=1e-6)[0]
                nrm = np.linalg.norm(dg)
                if nrm > 0.5 * gmed:
                    dg *= 0.5 * gmed / nrm
                G[sta == s] += dg
    D[['g0', 'g1', 'g2']] = G
    return D


VARIANTS = {'main': dict(), 'all_stations': dict(_allsta=True), 'shared_static': dict(_shared=True), 'zero_offset': dict(_thin=True),
            'grad_corr': dict(_gcorr=True), 'dx_fixed_hypodd': dict(dx_prior=0.05), 'min4_prior0.3': dict(dx_prior=0.3, min_sta=4),
            'order_term': dict(extra=['one']), 'sep<=0.5': dict(sep=(0.0, 0.5)), 'sta_dev': dict(_stadev=True),
            'west': dict(_half='W'), 'east': dict(_half='E'), 'sta_region1': dict(_sta_r1=True), 'no_common': dict(_nocommon=True)}


# checks of the slope per decade (review of region 1, fix 2): one fit each
SLOPE = {'as run (fixed stations)': dict(), 'all stations': dict(allsta=True), 'events later than 0.3 d': dict(tmin=0.3),
         'events later than 3 d': dict(tmin=3.0), 'events of the first 3 d': dict(tmax=3.0), 'pairs spanning > 1 decade': dict(span='gt'),
         'pairs spanning <= 1 decade': dict(span='le'), 'with offset terms (along, across, depth)': dict(offset=True),
         'offsets <= 0.1 km in all directions': dict(offmax=0.1), 'later event EAST of the earlier': dict(later='E'),
         'later event WEST of the earlier': dict(later='W'), 'east half (x >= 8 km)': dict(xr=(8, 99)), 'west half (x < 8 km)': dict(xr=(-99, 8)),
         'east cluster x 8-14 km': dict(xr=(8, 14)), 'east cluster x 14-22 km': dict(xr=(14, 22)), 'east cluster x 22-35 km': dict(xr=(22, 99)),
         'separation <= 0.3 km': dict(sep=0.3), 'log + linear time together (log term)': dict(linear=True),
         'per-station gradient correction from same-bin pairs': dict(gcorr=True)}


def slope_subset(D, sv, P, prod):
    if sv.get('tmin'):
        D = D[D.lti >= np.log10(sv['tmin'])]
    if sv.get('tmax'):
        D = D[D.ltj <= np.log10(sv['tmax'])]
    if sv.get('span'):
        d = (D.ltj - D.lti).values
        D = D[d > 1] if sv['span'] == 'gt' else D[d <= 1]
    if sv.get('offmax'):
        D = D[(D.fox.abs() <= sv['offmax']) & (D.foy.abs() <= sv['offmax']) & (D.foz.abs() <= sv['offmax'])]
    if sv.get('later'):
        D = D[D.fox > 0] if sv['later'] == 'E' else D[D.fox < 0]
    if sv.get('xr'):
        lo, hi = sv['xr']
        D = D[(D.fxi >= lo) & (D.fxi < hi) & (D.fxj >= lo) & (D.fxj < hi)]
    if sv.get('sep'):
        D = D[D.sep_km <= sv['sep']]
    if sv.get('gcorr'):
        D = grad_corr(D, P['models'][prod]['fine']['edges'])
    return D


def rows_for(region, prod, kind, kw, mname):
    P = _G['P'][region]
    D = P['rows'][prod]
    m = P['models'][prod][mname]
    if not kw.pop('_allsta', False):
        D = D[D.sta.isin(P['stations'][prod])]
    if kw.pop('_sta_r1', False) and 'aftershock' in _G['P']:
        D = D[D.sta.isin(_G['P']['aftershock']['stations'][REGIONS['aftershock']['main']])]
    h = kw.pop('_half', None)
    if h:
        w_ = (D.fxi.values < 8) & (D.fxj.values < 8)
        e_ = (D.fxi.values >= 8) & (D.fxj.values >= 8)
        D = D[w_ if h == 'W' else e_]
    if kw.pop('_thin', False):
        n = D.groupby(['ki', 'kj']).sta.transform('size')
        D = thin_zero_offset(D[n >= MIN_STA], m['edges'])
    if kw.pop('_gcorr', False):
        D = grad_corr(D, m['edges'])
    if mname == 'slope':
        D = D[(D.tj.values < ns(T70))]
        sv = kw.pop('_slope', None)
        if sv:
            D = slope_subset(D, sv, P, prod)
    if kind == 'ms':
        D = D.assign(XP_i=1.0, XP_j=1.0)
    return D, m


def link_stats(F, D, plus, minus, m, min_sta):
    """rows, stations, retained share and offsets of the link pairs between two bins."""
    labels, ref = m['labels'], m['ref']
    kp = labels.index(plus)
    km = [labels.index(minus)] if minus is not None else [labels.index(x) for x in ref]
    bi, bj, pid = F['bi'], F['bj'], F['pid']
    link = ((bi == kp) & np.isin(bj, km)) | ((bj == kp) & np.isin(bi, km))
    name = f'region:{plus}' if plus not in ref else (f'region:{minus}' if minus else None)
    out = dict(retained_med=np.nan, retained_rows=np.nan, n_link_rows=int(link.sum()), n_link_sta=int(len(np.unique(F['sta'][link]))))
    if name in F['names'] and link.any():
        c = F['names'].index(name)
        num = pd.Series(F['At'][link, c] ** 2).groupby(pid[link]).sum()
        den = pd.Series(F['Aw'][link, c] ** 2).groupby(pid[link]).sum()
        nr = pd.Series(1, index=pid[link]).groupby(level=0).sum()
        ret = (num / den).replace([np.inf, -np.inf], np.nan)
        out.update(retained_med=float(ret.median()), retained_rows=float((ret * nr).sum()))
    sub = D.groupby(['ki', 'kj'], sort=False).agg(n=('sta', 'size'), ti=('ti', 'first'), tj=('tj', 'first'), fox=('fox', 'first'),
                                                   foy=('foy', 'first'), foz=('foz', 'first'))
    sub = sub[sub.n >= min_sta]
    b1, b2 = bin_index(m['edges'], sub.ti.values), bin_index(m['edges'], sub.tj.values)
    fw, bw = (b2 == kp) & np.isin(b1, km), (b1 == kp) & np.isin(b2, km)        # plus bin later / earlier
    v = sub[['fox', 'foy', 'foz']].values
    off = np.r_[v[fw], -v[bw]]                                                 # plus minus minus
    if len(off):
        out.update(off_x=off[:, 0].mean(), off_y=off[:, 1].mean(), off_z=off[:, 2].mean(), off_x_sd=off[:, 0].std(), off_y_sd=off[:, 1].std(),
                   off_z_sd=off[:, 2].std())
    return out


def run_fit(t):
    region, prod, kind, vname, mname, seed, drop = t
    a, P = _G['a'], _G['P'][region]
    TL.BLOCKS, TL.BNAME = {'XP': REGIONS[region]['block']}, {'XP': 'region'}
    kw = dict(VARIANTS.get(vname, {}))
    sv = None
    if vname.startswith('slope:'):
        sv = SLOPE[vname[6:]]
        kw = dict(_slope=sv, _allsta=bool(sv.get('allsta')))
    shared, stadev = kw.pop('_shared', False), kw.pop('_stadev', False)
    common = bool(REGIONS[region].get('common')) and not kw.pop('_nocommon', False)
    D, m = rows_for(region, prod, kind, kw, mname)
    kw.setdefault('min_sta', MIN_STA)
    extra = list(kw.pop('extra', []))
    if mname == 'slope':
        extra.append('lg_ms' if kind == 'ms' else 'lg_pct')
        if sv and sv.get('offset'):
            extra += ['fox', 'foy', 'foz']
        if sv and sv.get('linear'):
            extra.append('lin_ms' if kind == 'ms' else 'lin_pct')
    sta_terms = None
    if stadev:                                        # stations with >= 10 link rows
        c_ = pd.Series(D.sta.values[bin_index(m['edges'], D.ti.values) != bin_index(m['edges'], D.tj.values)]).value_counts()
        sta_terms = sorted(c_.index[c_ >= 10])
    F = TL.fit(D, m['labels'], m['edges'], m['ref'], a, controls=(), split_static=not shared and mname != 'slope',
               nboot=0 if drop else a.nboot, seed=seed, drop_sta=drop, keep=not drop, era_terms=P['info'][prod]['era_terms'],
               extra=extra or None, sta_terms=sta_terms, common=common, **kw)
    scale, unit = (1000.0, 'ms') if kind == 'ms' else (100.0, '%')
    tag = dict(region=region, product=prod, kind=kind, variant=vname, model=mname, unit=unit)
    if F is None:
        return dict(rows=[], dev=[])
    rows, dev = [], []
    if mname == 'slope':
        lgc = 'lg_ms' if kind == 'ms' else 'lg_pct'
        i = F['names'].index('x:' + lgc)
        r = dict(**tag, contrast='slope per decade of time since the M6.4 (before the M7.0)', est=F['est'][i] * scale,
                 n_pairs=F['n_pairs'], n_rows=F['n_rows'], n_sta=F['n_sta'], n_events=F['n_events'])
        if 'boot' in F:
            d = F['boot'][:, i] * scale
            r.update(sd=max(TL.spread(d), float(np.nanstd(d))), lo95=float(np.nanquantile(d, 0.025)), hi95=float(np.nanquantile(d, 0.975)))
        if drop:
            return dict(rows=[dict(dropped=drop, **tag, contrast=r['contrast'], est=r['est'])], dev=[])
        out_rows = [r]
        if 'At' in F:                                 # what is fitted: share of the column left after the position fit
            ret = float((F['At'][:, i] ** 2).sum() / max((F['Aw'][:, i] ** 2).sum(), 1e-300))
            r.update(retained=ret, pattern=r['est'] * np.sqrt(ret), offx_per_decade=float(np.polyfit(D.drop_duplicates(['ki', 'kj'])[lgc.replace('lg_pct', 'lg_ms')],
                                                                                                    D.drop_duplicates(['ki', 'kj']).fox, 1)[0]))
            if vname in ('main', 'slope:pairs spanning > 1 decade') and kind == 'ms':
                part = F['et'] - F['At'] @ F['est'] + F['At'][:, i] * F['est'][i]      # projected data without the other terms
                tot = float((F['At'][:, i] ** 2).sum())
                for s_ in np.unique(F['sta']):                                          # the pattern, station by station
                    m_ = F['sta'] == s_
                    a_ = F['At'][m_, i]
                    den = float(a_ @ a_)
                    if den > 0:
                        dev.append(dict(region=region, product=prod, kind='slope_station', bin=vname, sta=s_, dev_ms=float(a_ @ part[m_]) / den * 1000,
                                        sd_ms=np.nan, n_link_rows=int(m_.sum()), dist_rupture_km=float(_G['S'].dist_rupture_km.get(s_, np.nan)),
                                        weight_share=den / tot))
        if sv and sv.get('offset') and 'x:fox' in F['names']:
            j = F['names'].index('x:fox')
            r2 = dict(**tag, contrast='along-strike offset coefficient (per km)', est=F['est'][j] * scale, n_pairs=F['n_pairs'], n_rows=F['n_rows'],
                      n_sta=F['n_sta'], n_events=F['n_events'])
            if 'boot' in F:
                d = F['boot'][:, j] * scale
                r2.update(sd=max(TL.spread(d), float(np.nanstd(d))), lo95=float(np.nanquantile(d, 0.025)), hi95=float(np.nanquantile(d, 0.975)))
            out_rows.append(r2)
        return dict(rows=out_rows, dev=dev)
    for c in TL.contrasts(F, m['cons'], support=not drop):
        r = dict(**tag, contrast=c['contrast'], est=c['est_pct'] / 100 * scale, estimable=c.get('estimable', True))
        if drop:
            rows.append(dict(dropped=drop, **tag, contrast=r['contrast'], est=r['est']))
            continue
        r.update(sd=c.get('sd_pct', np.nan) / 100 * scale, lo95=c.get('lo95_pct', np.nan) / 100 * scale, hi95=c.get('hi95_pct', np.nan) / 100 * scale,
                 sd_std=c.get('sd_std_pct', np.nan) / 100 * scale, n_pairs=c['n_pairs'], n_rows=c['n_rows'], n_sta=c['n_sta'],
                 res_ms=c['res_ms'], n_link_pairs=c['n_link_pairs'], n_link_ev_early=c['n_link_ev_early'], n_link_ev_late=c['n_link_ev_late'],
                 top_station=c['top_station'], top_share=c['top_share'], n_link_rows_X=c['n_link_rows_X'], link_sta_X=c['link_sta_X'])
        cdef = [x for x in m['cons'] if x[0] == c['contrast']][0]
        r.update(link_stats(F, D, cdef[1], cdef[2], m, kw['min_sta']))
        r['X_med_s'] = float(np.median(np.r_[D.XB_i.values, D.XB_j.values]))
        rows.append(r)
    if stadev and not drop and 'boot' in F:           # deviations of the station x bin terms from their mean
        S = _G['S']
        bi, bj, sta = F['bi'], F['bj'], F['sta']
        for l_ in P['info'][prod]['live']:
            if l_ in m['ref']:
                continue
            k = m['labels'].index(l_)
            cnt = pd.Series(sta[((bi == k) | (bj == k)) & (bi != bj)]).value_counts()
            ok = [s_ for s_ in cnt.index[cnt >= 10] if f'stabin:{s_}:{l_}' in F['names']]
            if len(ok) < 4:
                continue
            ii = [F['names'].index(f'stabin:{s_}:{l_}') for s_ in ok]
            v, B = F['est'][ii] * 1000, F['boot'][:, ii] * 1000
            d, Bd = v - v.mean(), B - B.mean(axis=1, keepdims=True)
            for s_, dv, bd in zip(ok, d, Bd.T):
                dev.append(dict(region=region, product=prod, kind=kind, bin=l_, sta=s_, dev_ms=dv, sd_ms=TL.spread(bd), n_link_rows=int(cnt[s_]),
                                dist_rupture_km=float(S.dist_rupture_km.get(s_, np.nan))))
    return dict(rows=rows, dev=dev)


def run_shuffle(t):
    """slope with the event times shuffled among the events (null test of the time order)."""
    region, prod, kind, seed = t
    a, P = _G['a'], _G['P'][region]
    TL.BLOCKS, TL.BNAME = {'XP': REGIONS[region]['block']}, {'XP': 'region'}
    D, m = rows_for(region, prod, kind, {}, 'slope')
    rng = np.random.default_rng(seed)
    ev = pd.concat([pd.Series(D.lti.values, index=D.evid_i.values), pd.Series(D.ltj.values, index=D.evid_j.values)])
    ev = ev[~ev.index.duplicated()]
    sh = pd.Series(rng.permutation(ev.values), index=ev.index)
    li, lj = sh.reindex(D.evid_i).values, sh.reindex(D.evid_j).values
    D = D.assign(lg_ms=lj - li, lg_pct=D.XB_j.values * lj - D.XB_i.values * li)
    col = 'lg_ms' if kind == 'ms' else 'lg_pct'
    F = TL.fit(D, m['labels'], m['edges'], m['ref'], a, controls=(), split_static=False, min_sta=MIN_STA,
               era_terms=P['info'][prod]['era_terms'], extra=[col])
    if F is None:
        return None
    return dict(region=region, product=prod, kind=kind, est=F['est'][F['names'].index('x:' + col)] * (1000.0 if kind == 'ms' else 100.0))


def run_synth(t):
    region, prod, kind, mname, sig, ge, use_off, n, seed = t
    a, P = _G['a'], _G['P'][region]
    TL.BLOCKS, TL.BNAME = {'XP': REGIONS[region]['block']}, {'XP': 'region'}
    D, m = rows_for(region, prod, kind, {}, mname)
    extra = (['lg_ms' if kind == 'ms' else 'lg_pct'] if mname == 'slope' else None)
    syn = dict(grad_err=ge, n=n, noise=a.syn_noise, seed=seed, bins=[], step=0.0)
    if sig:
        syn['column'] = sig
    if use_off:
        syn['offset_cols'] = ['ox', 'oy', 'oz']
    F = TL.fit(D, m['labels'], m['edges'], m['ref'], a, controls=(), split_static=mname != 'slope', min_sta=MIN_STA,
               era_terms=P['info'][prod]['era_terms'], extra=extra, synth=syn, common=bool(REGIONS[region].get('common')))
    if F is None:
        return []
    S0, S1, res = F['synth']
    scale = 1000.0 if kind == 'ms' else 100.0
    tag = dict(region=region, product=prod, kind=kind, model=mname, signal=sig or 'none', grad_err_pct=ge * 100, offsets=use_off, n=n,
               res_ms=res, res_obs_ms=F['res_ms'])
    if mname == 'slope':
        i = F['names'].index('x:' + extra[0])
        return [dict(**tag, contrast='slope per decade', nochange_mean=S0[:, i].mean() * scale, scatter=S0[:, i].std(ddof=1) * scale if n > 1 else np.nan,
                     response=float((S1[:, i] - S0[:, i]).mean()) * scale)]
    rows = []
    for cname, plus, minus in m['cons']:
        v = TL.cvec(F, 'region', plus, minus)
        if v is None:
            continue
        a0, a1 = S0 @ v * scale, S1 @ v * scale
        rows.append(dict(**tag, contrast=cname, nochange_mean=a0.mean(), scatter=a0.std(ddof=1) if n > 1 else np.nan,
                         response=float((a1 - a0).mean())))
    return rows


def order_offset(region):
    """per-pair common term (later minus earlier) after the position fit; weight = retained x sum of row weights."""
    P = _G['P'][region]
    rows = []
    for prod in PRODUCTS:
        D, m = P['rows'][prod], P['models'][prod]['fine']
        D = D[D.sta.isin(P['stations'][prod])]
        for _, g in D.groupby(['ki', 'kj'], sort=False):
            if len(g) < MIN_STA:
                continue
            bi, bj = bin_index(m['edges'], g.ti.values[:1])[0], bin_index(m['edges'], g.tj.values[:1])[0]
            w = 1.0 / g.sig.values
            Gm = np.c_[g[['g0', 'g1', 'g2']].values, np.ones(len(g))] * w[:, None]
            sol = np.linalg.lstsq(Gm, g.e.values * w, rcond=1e-8)[0]
            U = np.linalg.svd(Gm[:, :3], full_matrices=False)[0]
            one = Gm[:, 3] - U @ (U.T @ Gm[:, 3])
            rows.append(dict(region=region, product=prod, same_bin=bool(bi == bj), cross_era=bool((g.era_i.values != g.era_j.values).any()),
                             common_ms=sol[3] * 1e3, weight=float(one @ one), dlogt=float(g.ltj.values[0] - g.lti.values[0])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rays', default=f'{ROOT}/data/sci/ferndale_4d_all56_cc')
    ap.add_argument('--reloc', default=f'{ROOT}/data/sci/ferndale_hypodd/run_cc_main/reloc.csv')
    ap.add_argument('--out', default=f'{ROOT}/data/sci/ferndale_vpvs_ts')
    ap.add_argument('--tag', default='ccpos')
    ap.add_argument('--regions', nargs='+', default=list(REGIONS))
    ap.add_argument('--max-sep', type=float, default=1.5)
    ap.add_argument('--err-floor', type=float, default=0.003)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nsyn', type=int, default=30)
    ap.add_argument('--nshuffle', type=int, default=150)
    ap.add_argument('--syn-noise', type=float, default=0.7)
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--hn-sp', default='', help='S-P product with the strong-motion stations (name under data/sci, e.g. ferndale_ccdt_hn_s07): '
                    'adds the products wide+hn (era_major for the HN stations) and wide+hn_strict')
    ap.add_argument('--sp-base', default='ferndale_ccdt', help='name of the 56-station product under data/sci (cc08 = base, cc07 and wide = '
                    'base_s07); e.g. ferndale_ccdt_v2')
    ap.add_argument('--hn-era-major', default='column', help="'column' (v2 products: same_era_major, eram_i, eram_j) or the meta.npz of the HN arrays")
    ap.add_argument('--hn-rays', default='', help='its rays (data/sci/ferndale_4d_hn)')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    a.min_sta, a.max_sep_link, a.sp, a.sel = MIN_STA, a.max_sep, '', 'sel_main'
    PRODUCTS['cc08']['sp'], PRODUCTS['cc07']['sp'], PRODUCTS['wide']['sp'] = a.sp_base, a.sp_base + '_s07', a.sp_base + '_s07'
    if a.hn_sp:                                       # same rows as 'wide' plus the strong-motion stations
        PRODUCTS['wide+hn'] = dict(sp=a.hn_sp, sel='sel_NE', same=False, hn='major')
        PRODUCTS['wide+hn_strict'] = dict(sp=a.hn_sp, sel='sel_NE', same=False, hn='strict')
        for cfg in REGIONS.values():
            cfg['bins']['wide+hn'] = cfg['bins']['wide']
            cfg['bins']['wide+hn_strict'] = cfg['bins']['wide']
    if a.quick:
        a.nboot, a.nsyn = 40, 6
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 330, 'display.max_rows', 800, 'display.max_columns', 70, 'display.max_colwidth', 60,
                  'display.float_format', lambda v: f'{v:.3g}')
    R = IS.load_events(a.reloc)
    R['t'] = pd.to_datetime(R.time.str[:19])
    _G.update(a=a, R=R, S=station_table(), P={})
    TL._G['a'] = a
    for region in a.regions:
        _G['P'][region] = prep(region, a)
    jobs, jk, syn, shuf = [], [], [], []
    for region in a.regions:
        P, cfg = _G['P'][region], REGIONS[region]
        for prod in PRODUCTS:
            ismain = prod == cfg['main']
            for kind in cfg.get('kinds', ('ms', 'pct')):
                for mname in P['models'][prod]:
                    vs = ['main']
                    if ismain and mname == 'fine':
                        vs = [v for v in VARIANTS if not (v in ('west', 'east') and region != 'aftershock')
                              and not (v == 'sta_region1' and region != 'interseismic') and not (v == 'sta_dev' and kind == 'pct')
                              and not (v == 'no_common' and not cfg.get('common'))]
                        if a.quick:
                            vs = [v for v in vs if v in ('main', 'all_stations', 'sta_dev', 'zero_offset', 'grad_corr', 'west', 'east', 'sta_region1')]
                    jobs += [(region, prod, kind, v, mname, len(jobs) + i_, None) for i_, v in enumerate(vs)]
                    if mname == 'slope' and not a.quick:
                        jobs += [(region, prod, kind, 'slope:' + v, mname, len(jobs) + i_, None) for i_, v in enumerate(SLOPE) if v != 'as run (fixed stations)']
                        if kind == 'ms':
                            shuf += [(region, prod, kind, 5000 + q_) for q_ in range(a.nshuffle)]
                    stas = sorted(P['stations'][prod])
                    jk += [(region, prod, kind, 'main', mname, 0, s) for s in stas]
                    if ismain and region == 'aftershock' and mname == 'fine':
                        jk += [(region, prod, kind, v, mname, 0, s) for v in ('west', 'east') for s in stas]
        prod = cfg['main']
        for kind in cfg.get('kinds', ('ms', 'pct')):
            for mname in P['models'][prod]:
                syn.append((region, prod, kind, mname, None, 0.0, False, a.nsyn, 11))      # (a)
                syn.append((region, prod, kind, mname, None, 0.2, True, a.nsyn, 12))       # (d)
                sigs = ['syn_step', 'syn_shallow', 'syn_shallow8', 'syn_equal'] + (['syn_log', 'syn_leak12', 'syn_leak25'] if region == 'aftershock' else [])
                syn += [(region, prod, kind, mname, s_, 0.2, True, 3, 13) for s_ in sigs]
    with Pool(a.procs) as p:
        fr = list(p.imap(run_fit, jobs))
        jkr = [r for x in p.imap(run_fit, jk, chunksize=8) for r in x['rows']]
        synr = [r for rr in p.imap(run_synth, syn) for r in rr]
        shr = [r for r in p.imap(run_shuffle, shuf, chunksize=8) if r is not None]
    Sh = pd.DataFrame(shr)
    T = pd.DataFrame([r for x in fr for r in x['rows']])
    Dev = pd.DataFrame([r for x in fr for r in x['dev']])
    Jk, Sy = pd.DataFrame(jkr), pd.DataFrame(synr)
    key = ['region', 'product', 'kind', 'variant', 'model', 'contrast']
    if len(Jk):
        base = T.set_index(key).est
        base = base[~base.index.duplicated()]
        rows = []
        for kk, g in Jk.groupby(key, sort=False):
            d = g.est.values - base.get(kk, np.nan)
            nst = len(g)
            if not np.isfinite(d).any():
                rows.append(dict(zip(key, kk), jk_sigma=np.nan, jk_station='', jk_shift=np.nan))
                continue
            i = int(np.nanargmax(np.abs(d)))
            lost = list(g.dropped.values[~np.isfinite(d)])
            if lost:                                   # not estimable without these stations: a statement, not a number
                rows.append(dict(zip(key, kk), jk_sigma=np.nan, jk_station=lost[0], jk_shift=np.nan, jk_lost=' '.join(lost),
                                 jk_note='not measured without ' + ' '.join(lost)))
                continue
            rows.append(dict(zip(key, kk), jk_sigma=float(np.sqrt((nst - 1) / nst * np.nansum((d - np.nanmean(d)) ** 2))),
                             jk_station=g.dropped.values[i], jk_shift=float(d[i]), jk_lost=' '.join(g.dropped.values[~np.isfinite(d)])))
        T = T.merge(pd.DataFrame(rows), on=key, how='left')
    else:
        T['jk_sigma'], T['jk_station'] = np.nan, ''
    T['sd_1684'] = T.sd
    T['sd'] = T[['sd', 'sd_std']].max(axis=1) if 'sd_std' in T else T.sd      # larger of the 16-84 % half-range and the standard deviation
    T['jk_note'] = T['jk_note'].fillna('') if 'jk_note' in T else ''
    near = T.jk_sigma > 5 * T.sd                        # near-singular without one station
    T.loc[near, 'jk_note'] = 'not measured without ' + T.loc[near, 'jk_station'].astype(str)
    T.loc[near, 'jk_sigma'] = np.nan
    T['noise'] = T[['sd', 'jk_sigma']].max(axis=1)
    lim_ = np.where(T.unit == '%', 5.0, 50.0)          # a point with a bootstrap sd above 5 % / 50 ms or without link pairs is not estimable
    T['estimable_pt'] = (T.estimable.fillna(True).astype(bool) if 'estimable' in T else True) & (T.sd < lim_) & (T.n_link_pairs.fillna(1) > 0)
    T.to_csv(f'{a.out}/ts_{a.tag}_results.csv', index=False)
    Jk.to_csv(f'{a.out}/ts_{a.tag}_jackknife.csv', index=False)
    Sh.to_csv(f'{a.out}/ts_{a.tag}_slope_shuffle.csv', index=False)
    Sy.to_csv(f'{a.out}/ts_{a.tag}_synth.csv', index=False)
    Dev.to_csv(f'{a.out}/ts_{a.tag}_stadev.csv', index=False)

    binrows, evrows, lprows, strows, summ, meta, slopes, we, orders, devs = [], [], [], [], [], {}, [], [], [], []
    for region in a.regions:
        P, cfg = _G['P'][region], REGIONS[region]
        mp = cfg['main']
        print(f'\n{"#" * 30} {region}: box {cfg["block"]}; main product {mp}; reference bin {P["info"][mp]["ref"]}')
        for prod in PRODUCTS:
            D, m = P['rows'][prod], P['models'][prod]['fine']
            Dm = D[D.sta.isin(P['stations'][prod])]
            pf = pair_frame(Dm)
            pf = pf[pf.n >= MIN_STA]
            bi, bj = bin_index(m['edges'], pf.ti.values), bin_index(m['edges'], pf.tj.values)
            Dq = Dm.assign(bj=bin_index(m['edges'], Dm.tj.values), nst=Dm.groupby(['ki', 'kj']).sta.transform('size'))
            ev = pd.DataFrame(dict(evid=np.r_[pf.ei.values, pf.ej.values], t=np.r_[pf.ti.values, pf.tj.values], b=np.r_[bi, bj])).drop_duplicates('evid')
            ev = ev.join(_G['R'][['fx', 'fy', 'depth', 'mag']], on='evid')
            for k, l_ in enumerate(m['labels']):
                if l_ in cfg['gaps']:
                    continue
                e_ = ev[ev.b == k]
                q_ = Dq[(Dq.bj == k) & (Dq.nst >= MIN_STA)]
                binrows.append(dict(region=region, product=prod, bin=l_, start=str(m['edges'][k])[:16], end=str(m['edges'][k + 1])[:16],
                                    mid=str(TS(np.sort(e_.t.values)[len(e_) // 2]))[:16] if len(e_) else '', is_ref=l_ in m['ref'],
                                    n_events=len(e_), n_pairs_inside=int(((bi == k) & (bj == k)).sum()),
                                    n_link_pairs=int(((bi == k) ^ (bj == k)).sum()), x_mean=e_.fx.mean(), y_mean=e_.fy.mean(),
                                    z_mean=e_.depth.mean(), cc_med=q_.cc.median(), sta_per_pair=q_.nst.median()))
            if prod == mp:
                ev['bin'] = np.array(m['labels'])[ev.b.values]
                evrows.append(ev.assign(region=region))
                lp = pf[bi != bj].join(_G['R'][['fx', 'fy', 'depth']].add_suffix('_i'), on='ei').join(_G['R'][['fx', 'fy', 'depth']].add_suffix('_j'), on='ej')
                lprows.append(lp.assign(region=region).reset_index())
                sc = Dm[Dm.groupby(['ki', 'kj']).sta.transform('size') >= MIN_STA]
                sc = sc[bin_index(m['edges'], sc.ti.values) != bin_index(m['edges'], sc.tj.values)].sta.value_counts()
                st_ = _G['S'].reindex(sc.index)
                st_['n_link_rows'], st_['region'], st_['sta'] = sc.values, region, sc.index
                strows.append(st_.reset_index(drop=True))
            meta.setdefault(region, {})[prod] = dict(rows=len(D), stations_fixed=P['stations'][prod], stations_all=int(D.sta.nunique()),
                                                     pairs_ge5=int(len(pf)), labels=m['labels'], edges=[str(e)[:16] for e in m['edges']],
                                                     ref=m['ref'], declared=P['info'][prod]['declared'], floors=P['info'][prod]['floors'])
        B = pd.DataFrame([r for r in binrows if r['region'] == region])
        print('\n== bins (fixed station set, pairs with >= 5 stations); cc_med and sta_per_pair for pairs whose later event is in the bin')
        print(B.drop(columns='region').to_string(index=False))
        for prod in PRODUCTS:
            print(f'   {prod}: {len(P["stations"][prod])} stations in every bin (of {meta[region][prod]["stations_all"]}); '
                  f'{meta[region][prod]["pairs_ge5"]} pairs with >= 5 of them')
        Tr = T[T.region == region] if len(T) else T
        mk = cfg.get('main_kind', 'ms')
        ms = Tr[(Tr.kind == mk) & (Tr.variant == 'main') & (Tr.model != 'slope')]
        pc = Tr[(Tr.kind == 'pct') & (Tr.variant == 'main') & (Tr.model != 'slope') & (mk == 'ms')].set_index(['product', 'contrast'])
        pc = pc[~pc.index.duplicated()]
        sy = Sy[(Sy.region == region)] if len(Sy) else pd.DataFrame()
        for prod in [mp] + [p_ for p_ in PRODUCTS if p_ != mp]:
            q = ms[ms['product'] == prod].copy()
            if not len(q):
                continue
            q['pct'] = [pc.est.get((prod, c), np.nan) for c in q.contrast]
            q['pct_noise'] = [pc.noise.get((prod, c), np.nan) for c in q.contrast]
            q['kind_'] = np.where(q.contrast.isin(P['info'][prod]['declared']), 'pre-declared', np.where(q.contrast.isin(P['info'][prod]['floors']), 'floor',
                                  np.where(q.contrast.str.startswith('step'), 'step', 'series')))
            if prod == mp and len(sy):                # detection limit from the synthetic suite
                for kind_ in cfg.get('kinds', ('ms', 'pct')):
                    d_ = sy[(sy.kind == kind_) & (sy.signal == 'none') & (sy.offsets)].set_index('contrast').scatter
                    d_ = d_[~d_.index.duplicated()]
                    q['synth_scatter_' + kind_] = [d_.get(c, np.nan) for c in q.contrast]
                    q['limit_2sigma_' + kind_] = 2 * np.fmax(q['synth_scatter_' + kind_], q.noise if kind_ == mk else q.pct_noise)
            cols = ['kind_', 'contrast', 'est', 'sd', 'lo95', 'hi95', 'jk_sigma', 'jk_station', 'jk_note', 'estimable_pt', 'noise', 'pct', 'pct_noise', 'n_link_pairs', 'n_link_rows',
                    'n_link_sta', 'n_link_ev_early', 'n_link_ev_late', 'top_station', 'top_share', 'retained_med', 'retained_rows', 'off_x', 'off_y',
                    'off_z', 'off_x_sd', 'off_y_sd', 'off_z_sd', 'synth_scatter_ms', 'limit_2sigma_ms', 'synth_scatter_pct', 'limit_2sigma_pct',
                    'n_link_rows_X', 'link_sta_X']
            if mk == 'pct':
                q = q.drop(columns=['pct', 'pct_noise'])
                print(f'\n== {region}, product {prod}{" (MAIN)" if prod == mp else " (check)"}: change along the S path in the fault zone, '
                      '% Vp/Vs-equivalent at fixed Vp (est, sd, noise in %); a common term per bin takes the source side; '
                      'n_link_rows_X / link_sta_X = link rows and stations with > 0.3 s in the zone')
            else:
                print(f'\n== {region}, product {prod}{" (MAIN)" if prod == mp else " (check)"}: S-P change common to the stations, ms '
                      f'(pct = box-X version, % Vp/Vs-equivalent at fixed Vp; X median {Tr[Tr["product"] == prod].X_med_s.median():.2f} s)')
            print(q[[c for c in cols if c in q]].to_string(index=False))
            summ.append(q.assign(main_product=prod == mp))
        q = Tr[(Tr.kind == mk) & (Tr['product'] == mp) & (Tr.model == 'fine') & ~Tr.contrast.str.startswith('step') & (Tr.variant != 'sta_dev')]
        if region == 'faultcross' and len(Tr):            # review F1-F3: main row with its variants and the other products
            f_ = Tr[(Tr.model == 'fine') & (Tr.kind == 'pct')]
            print('\n== faultcross: the path term is "crossing stations minus the rest" (rows with X > 0.3 s against the others, after the common term): '
                  'a change near BK.JCC / NC.KHMB or anywhere on their paths reads the same. P4 - P2 is NOT an M6.4 effect: about half of it is P3b - P2, '
                  'before the M6.4 (swarm sources 0.3 km deeper); the pre-declared contrast is P4 - P3b.')
            rows_ = []
            for c_ in ['across the M6.4: P4 minus P3b', 'P3b - P2', 'P3a - P2', 'floor: P3b minus P3a', 'P4 - P2']:
                r_ = {'contrast': c_}
                for lab, sel in (('wide', (f_['product'] == mp) & (f_.variant == 'main')), ('cc07', (f_['product'] == 'cc07') & (f_.variant == 'main')),
                                 ('cc08', (f_['product'] == 'cc08') & (f_.variant == 'main')), ('wide no_common', (f_['product'] == mp) & (f_.variant == 'no_common')),
                                 ('wide grad_corr', (f_['product'] == mp) & (f_.variant == 'grad_corr'))):
                    x_ = f_[sel & (f_.contrast == c_)]
                    if not len(x_):
                        r_[lab] = ''
                        continue
                    x_ = x_.iloc[0]
                    r_[lab] = ('not estimable' if not x_.estimable_pt else f'{x_.est:+.2f} ±{x_.noise:.2f}' + (f' ({x_.jk_note})' if x_.jk_note else ''))
                rows_.append(r_)
            print(pd.DataFrame(rows_).to_string(index=False))
        if len(q) and q.variant.nunique() > 1:
            pv = q.assign(v=q.est.map('{:+.1f}'.format) + ' ±' + q.sd.map('{:.1f}'.format)).pivot_table(index='variant', columns='contrast', values='v', aggfunc='first', sort=False)
            print(f'\n== {region}: variants, product {mp}, {mk} (est ± bootstrap sd)')
            print(pv.to_string())
        q = Tr[Tr.model == 'slope']
        if len(q):
            D0 = P['rows'][mp]
            D0 = D0[D0.tj.values < ns(T70)]
            print(f'\n== {region}: slope per decade of time since the M6.4. Pairs with both events before the M7.0 (all bins A1 .. F; pairs inside one bin '
                  'included); event time clipped at 0.01 d (14 min) after the M6.4; column = log10(t_j) - log10(t_i) (ms) or X_j log10 t_j - X_i log10 t_i (%). '
                  f'Main product {mp}: log-time difference of the pairs median {np.median((D0.ltj - D0.lti).drop_duplicates()):.2f}, max {(D0.ltj - D0.lti).max():.2f} decades.')
            print('   The products are nested (cc08 rows are in cc07, cc07 rows are in wide): one data set at three strictness levels, not three confirmations.')
            print('   noise = max(event bootstrap, station jackknife). retained = share of the column left after the position fit; pattern = slope x sqrt(retained) = '
                  'what is seen over the stations; offx_per_decade = along-strike offset of the later event per decade (km)')
            qm = q[q.variant == 'main']
            order = [mp] + [p_ for p_ in PRODUCTS if p_ != mp]
            qm = qm.set_index('product').loc[[p_ for p_ in order if p_ in set(qm['product'])]].reset_index()
            print(qm[['product', 'kind', 'unit', 'est', 'sd', 'lo95', 'hi95', 'jk_sigma', 'jk_station', 'noise', 'retained', 'pattern', 'offx_per_decade', 'n_pairs',
                      'n_rows', 'n_sta', 'n_events']].to_string(index=False))
            qs = q[q.variant.str.startswith('slope:') & (q.kind == 'ms')].copy()
            if len(qs):
                qs['check'] = qs.variant.str[6:] + np.where(qs.contrast.str.startswith('along'), ': along-strike coefficient, ms/km', '')
                qs['v'] = qs.est.map('{:+.2f}'.format) + ' ±' + qs.sd.map('{:.2f}'.format) + ' (' + qs.n_pairs.astype(int).astype(str) + ' pairs, ' + qs.n_events.astype(int).astype(str) + ' ev)'
                pv = qs.pivot_table(index='check', columns='product', values='v', aggfunc='first', sort=False)
                base = qm[qm.kind == 'ms'].set_index('product')
                top = pd.DataFrame({p_: [f'{base.est[p_]:+.2f} ±{base.sd[p_]:.2f} ({int(base.n_pairs[p_])} pairs, {int(base.n_events[p_])} ev)'] for p_ in pv.columns if p_ in base.index},
                                   index=['as run (fixed stations)'])
                print('\n   checks of the slope, ms per decade (± = event bootstrap; one fit each)')
                print(pd.concat([top, pv])[[p_ for p_ in order if p_ in pv.columns]].to_string())
            if len(Sh):
                for prod_, g in Sh[(Sh.region == region)].groupby('product', sort=False):
                    b_ = qm[(qm['product'] == prod_) & (qm.kind == 'ms')]
                    if len(b_):
                        print(f'   shuffled event times, {prod_}: {len(g)} draws, sd {g.est.std():.2f} ms/decade, {int((g.est.abs() >= abs(b_.est.iloc[0])).sum())} of {len(g)} '
                              f'beyond the observed {b_.est.iloc[0]:+.2f} (a null of the time order only; it is not the error of the slope)')
            if len(Dev) and (Dev.kind == 'slope_station').any():
                ds = Dev[(Dev.kind == 'slope_station') & (Dev.region == region)]
                for (prod_, vn), g in ds.groupby(['product', 'bin'], sort=False):
                    if prod_ == mp or prod_ == 'cc07':
                        print(f'   pattern per station, {prod_}, {vn}: slope of the projected data on the projected log-time column (ms per decade) [share of the weight]: '
                              + ', '.join(f'{r.sta.split(".")[1]} {r.dev_ms:+.1f} [{r.weight_share:.2f}]' for r in g.sort_values('weight_share', ascending=False).itertuples()))
            slopes.append(q)
        if region == 'aftershock' and len(Tr):
            w_ = Tr[(Tr.variant == 'west') & (Tr['product'] == mp)].set_index(['kind', 'contrast'])
            e_ = Tr[(Tr.variant == 'east') & (Tr['product'] == mp)].set_index(['kind', 'contrast'])
            for kk in w_.index.intersection(e_.index):
                we.append(dict(region=region, product=mp, kind=kk[0], contrast=kk[1], west=w_.est[kk], west_noise=w_.noise[kk], east=e_.est[kk],
                               east_noise=e_.noise[kk], west_minus_east=w_.est[kk] - e_.est[kk], noise=float(np.hypot(w_.noise[kk], e_.noise[kk])),
                               links_west=w_.n_link_pairs[kk], links_east=e_.n_link_pairs[kk]))
            if we:
                W = pd.DataFrame(we)
                print('\n== aftershock zone: west half minus east half (split at x = 8 km), same stations; a shared station-side change cancels')
                print(W[(W.kind == 'ms') & ~W.contrast.str.startswith('step')].drop(columns=['region', 'product', 'kind']).to_string(index=False))
        if len(Dev) and ((Dev.region == region) & (Dev.kind != 'slope_station')).any():
            dv = Dev[(Dev.region == region) & (Dev.kind != 'slope_station')]
            for (prod, b_), g in dv.groupby(['product', 'bin'], sort=False):
                ok = g.dist_rupture_km.notna()
                sl = np.polyfit(g.dist_rupture_km[ok], g.dev_ms[ok], 1)[0] * 10 if ok.sum() >= 4 else np.nan
                devs.append(dict(region=region, product=prod, bin=b_, n_sta=len(g), scatter_ms=g.dev_ms.std(ddof=1), median_sd_ms=g.sd_ms.median(),
                                 max_abs_ms=g.dev_ms.abs().max(), max_station=g.sta.values[int(g.dev_ms.abs().values.argmax())],
                                 slope_ms_per_10km=sl, corr_dist=float(np.corrcoef(g.dist_rupture_km[ok], g.dev_ms[ok])[0, 1]) if ok.sum() >= 4 else np.nan))
            print(f'\n== {region}: station x bin deviations from the station mean (ms), stations with >= 10 link rows; scatter against the bootstrap sigma')
            print(pd.DataFrame([d for d in devs if d['region'] == region]).drop(columns='region').to_string(index=False))
        O = order_offset(region)
        if len(O):
            for (prod, same, ce), g in O.groupby(['product', 'same_bin', 'cross_era']):
                w = g.weight.values
                mean = float((g.common_ms * w).sum() / w.sum())
                sem = float(np.sqrt(((g.common_ms - mean) ** 2 * w ** 2).sum()) / w.sum())
                sl = sl_e = np.nan
                if region == 'aftershock' and len(g) > 10:      # trend of the pair term with the log-time difference of the pair
                    cf, cv = np.polyfit(g.dlogt, g.common_ms, 1, w=np.sqrt(w), cov=True)
                    sl, sl_e = float(cf[0]), float(np.sqrt(cv[0, 0]))
                orders.append(dict(region=region, product=prod, same_bin=same, cross_era=ce, n_pairs=len(g), mean_common_ms=mean, sem_ms=sem,
                                   median_ms=float(g.common_ms.median()), ms_per_decade=sl, ms_per_decade_err=sl_e))
            print(f'\n== {region}: per-pair common term, later minus earlier (ms; weighted mean +- sem), by same-bin and cross-era (review change 17)')
            print(pd.DataFrame([o for o in orders if o['region'] == region]).drop(columns='region').to_string(index=False))
        if len(sy):
            s0 = sy[(sy.signal == 'none') & (sy.model != 'slope') & ~sy.contrast.str.startswith('step')]
            print(f'\n== {region}: synthetic, no change: mean and scatter per contrast; 0 = exact gradients (a), 20 = 20 % gradient error on corrections + catalogue offsets (d)')
            print(s0.pivot_table(index=['kind', 'contrast'], columns='grad_err_pct', values=['nochange_mean', 'scatter'], sort=False).to_string())
            s1 = sy[(sy.signal != 'none') & ~sy.contrast.str.startswith('step')]
            print(f'\n== {region}: synthetic, response to known signals after the {cfg["step_name"]} (exact; scales with the size). syn_step = -1 % x X; '
                  'syn_log = -1 % at 1 d to 0 at 1000 d; syn_shallow = +5 ms at all stations; syn_shallow8 = +5 ms at the 8 nearest; syn_equal = Vp and Vs both -1 %')
            print(s1.pivot_table(index=['kind', 'model', 'contrast'], columns='signal', values='response', sort=False).to_string())
            ss = sy[(sy.model == 'slope') & (sy.signal == 'none')]
            if len(ss):
                print('   slope model, no change (the synthetic scatter is about half the bootstrap sigma: use the bootstrap):')
                print(ss[['kind', 'grad_err_pct', 'nochange_mean', 'scatter']].to_string(index=False))
            sl_ = sy[(sy.model == 'slope') & sy.signal.isin(['syn_leak12', 'syn_leak25']) & (sy.kind == 'ms')]
            if len(sl_):
                print('   slope produced by a position leak of -12 / -25 ms per km of along-strike offset acting on the observed offsets (ms per decade): '
                      + ', '.join(f'{r.signal[8:]} ms/km -> {r.response:+.2f}' for r in sl_.itertuples()))
    Sm = pd.concat(summ, ignore_index=True) if summ else pd.DataFrame()
    Sm.to_csv(f'{a.out}/ts_{a.tag}_summary.csv', index=False)
    pd.DataFrame(binrows).to_csv(f'{a.out}/ts_{a.tag}_bins.csv', index=False)
    (pd.concat(evrows) if evrows else pd.DataFrame()).to_csv(f'{a.out}/ts_{a.tag}_events.csv', index=False)
    (pd.concat(lprows) if lprows else pd.DataFrame()).to_csv(f'{a.out}/ts_{a.tag}_linkpairs.csv', index=False)
    (pd.concat(strows) if strows else pd.DataFrame()).to_csv(f'{a.out}/ts_{a.tag}_stations.csv', index=False)
    (pd.concat(slopes) if slopes else pd.DataFrame()).to_csv(f'{a.out}/ts_{a.tag}_slope.csv', index=False)
    pd.DataFrame(we).to_csv(f'{a.out}/ts_{a.tag}_westeast.csv', index=False)
    pd.DataFrame(orders).to_csv(f'{a.out}/ts_{a.tag}_order.csv', index=False)
    pd.DataFrame(devs).to_csv(f'{a.out}/ts_{a.tag}_stadev_summary.csv', index=False)
    if len(Sm):
        print(f'\n{"#" * 30} pre-declared contrasts and floors, main product per region (est in ms, pct = box-X version; faultcross: est in %)')
        q = Sm[Sm.main_product & Sm.kind_.isin(['pre-declared', 'floor'])]
        print(q[[c for c in ['region', 'product', 'unit', 'kind_', 'contrast', 'est', 'sd', 'lo95', 'hi95', 'jk_sigma', 'noise', 'limit_2sigma_ms', 'pct', 'pct_noise',
                             'limit_2sigma_pct', 'n_link_pairs', 'n_link_rows', 'n_link_sta', 'n_link_ev_late', 'n_link_rows_X', 'top_station', 'top_share',
                             'retained_med', 'retained_rows'] if c in q]].to_string(index=False))
    json.dump(dict(params=vars(a), regions=meta, blocks={r: REGIONS[r]['block'] for r in a.regions},
                   main={r: REGIONS[r]['main'] for r in a.regions}, main_kind={r: REGIONS[r].get('main_kind', 'ms') for r in a.regions}), open(f'{a.out}/ts_{a.tag}.json', 'w'), indent=1, default=str)
    print(f'\nwritten {a.out}/ts_{a.tag}_*.csv, ts_{a.tag}.json')


if __name__ == '__main__':
    main()
