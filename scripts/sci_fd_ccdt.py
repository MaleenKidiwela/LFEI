#!/usr/bin/env python3
"""Cross-correlation P and S differential times between neighbouring hypoDD events of the Ferndale set
(step 1 of plans/ferndale_vpvs_refine_advice.md, 2026-12-01; revised after plans/ferndale_ccdt_code_review.md,
fixes 1-19).

Data
  events   data/sci/ferndale_hypodd/run_main/reloc.csv (1162 hypoDD events; x, y in m, depth in km). Events without
           waveforms in the arrays (2 events of 2026) are dropped.
  pairs    all event pairs with relocated separation <= --max-sep (1.5 km). No magnitude rule. i = earlier event.
  waveforms data/sci/repeaters_2008_2026/arrays/{NET.STA}.npy (56 stations, 100 Hz, catalogue origin -10 .. +60 s,
           comp 0 = Z, 1 = N/1, 2 = E/2; 18 NC stations are vertical-only) + meta.npz (band and location code per
           event x station). Time axis of every trace = origin time of data/sci/repeaters_2008_2026/ncedc_events.txt.
  predicted times  data/sci/repeaters_2008_2026/tt3d.npz (Furlong 3-D model, tp and ts per event x station).
  channel epochs   data/sci/repeater_stations/cha_*.txt (response-era ids, as in scripts/sci_repeater_delays.py).

Method (per station; one process per station)
  0 eligibility: both events have data at the station with the SAME band code and location code (streams of one
    sensor differ: at CE.89255 the 200 Hz location '' stream arrives 2.9 ms later than the 100 Hz location 10 stream). Response-era ids
    of both events are stored (era_i, era_j); pairs across eras are measured and flagged, not dropped.
  1 per-station pre-alignment (catalogue origin errors, station clock errors such as PB.B046 in 2020):
    long-window lag of every eligible pair (2-8 Hz, all components, P-1 s .. S+3 s, search +-3 s, zero-normalised
    sliding CC). Lags with CC >= 0.6, minus the predicted S difference, go into a robust least-squares fit of one
    term o per event at THIS station (lag_ij = o_j - o_i; residuals > 0.15 s rejected, up to 5 passes, final solve
    with the final pair set). Each connected group of events is anchored to median(o) = 0. Events in no group get
    o = 0 (they are still measured); so do events tied to a group by a single pair if |o| > 0.5 s.
    Events more than 3 s off all their neighbours cannot be found (listed by `test`).
  2 station static: stack of envelopes (causal 2-8 Hz) of all events with SNR >= 5, aligned on predicted time + o;
    half-rise time of the stack within +-1 s (P, Z) / +-1.5 s (S, horizontals; Z at vertical-only stations) of the
    prediction. Used only if the stack SNR >= 5 and the stack is not already above half-rise at the start of the
    search; else 0 (a window offset is common to both events of a pair, so it does not bias the delay).
    Per-group static: every pre-alignment group (step 1) with >= 20 events of SNR >= 5 at the station gets its own
    half-rise time by the same rule (groups are each anchored to their own median, so their onsets differ by up
    to ~1 s); it is used for the events of that group if its stack passes the same test. Smaller groups, groups
    whose stack fails, and events in no group use the station static. Groups that differ by > 0.2 s from the
    station static are listed in stations.csv.
  3 measurement, per pair x phase x band x component set:
      P : Z                         bands 2-8 and 4-12 Hz   window onset -0.4 .. +1.1 s
      S : N, E and NE (both jointly) bands 1-4 and 2-8 Hz    window onset -0.5 .. +2.0 s   (Z at vertical-only stations)
    window of event i at PRE + t_pred(i) + o_i + static_i; event j pre-aligned by the integer-sample shift
    sh = round(t_pred(j) + o_j + static_j - t_pred(i) - o_i - static_i) (static of each event's own group). Sliding zero-normalised CC of i's window over j, +-1 s around
    the pre-aligned position -> integer peak, CC, second-peak ratio (highest other local maximum / main peak; cycle-
    skip flag), edge flag (peak at +-1 s). Then the fine lag of scripts/sci_repeater_delays.py (sqrt-Hann taper,
    FFT CC zero-padded x16, 3-point parabola; search +-30 ms around the integer peak; components summed for NE).
      delay_s  = sh + integer peak + fine lag   (> 0: phase of event j arrives later than that of event i, both
                 measured from their own ARRAY origin times; NOT a travel-time difference, see dt_reloc_s)
      dt_reloc_s = -delay_s + ot_corr_i - ot_corr_j = tt_i - tt_j relative to the reloc.csv / phase.pha origins
      snr_i, snr_j = rms of the measurement window / rms of pre-P noise (P onset -6 .. -1 s), same band and components
      sigma_s  = formal value of sci_repeater_delays (sub-ms); NOT an error estimate (see sp stage)
  The zero-phase band-pass sets +-2 s around data gaps to NaN; a window with any NaN is not measured.

Selection ("gate", then "ok"), used by dtcc, sp and test
  gate: cc >= --cc-min-p (0.8, P) / --cc-min-s (0.8, S); cc_slide >= 0.6; second-peak ratio <= --ratio-max (0.8);
        not at the search edge, fine lag not at its edge; min(snr_i, snr_j) >= --snr-min (3); origins >= 70 s apart.
        Rows with the clip flag (extra stations) fail the gate.
  ok  : gate and the physical cut: with r = delay_s - dpred_hdd_s (prediction from the hypoDD locations, eikonal times
        of data/sci/ferndale_4d_all56 and, for --extra stations, their tt.npz; --pred catalogue restores dpred_s, which
        scatters 3 times more and removed ~6 % P / ~14 % S good rows) and m = median of r over the gated stations of the same
        pair, phase, band and component group (P Z; S NE or Z; S N; S E), |r - m| <= sep / v + 0.05 s (v = 6.0 km/s P,
        3.4 km/s S); needs >= --min-sta-cut (4) stations in the group, else the group is dropped. Removes wrong-phase
        locks and station clock offsets.

Outputs (data/sci/ferndale_ccdt/, or --out / env FD_CCDT_OUT)
  params.json            measurement parameters + hash of the measurement code (--resume refuses a mismatch)
  parts/{NET.STA}.parquet, _pre.parquet, _info.json   per-station results (all parts present are merged)
  measurements.parquet  one row per pair x station x phase x band x comp:
        ki, kj (row in arrays/meta.npz = row of ncedc_events.txt, as i, j of repeater_delays/direct.parquet),
        evid_i, evid_j, sta, phase, band, comp (Z, N, E, NE), chan (HH/EH/SH), sep_km, pre_s (applied shift),
        lag_s (delay - pre), delay_s, dt_reloc_s, dpred_s (3-D model t_j - t_i, catalogue locations: window placement
        only), dpred_hdd_s (same from the hypoDD locations: cuts), loc, eram_i, eram_j (era_major; = era at the base
        stations), cc (tapered fine CC), cc_slide,
        cc2_ratio, edge, fine_edge, snr_i, snr_j, sigma_s, era_i, era_j, close_origin (origins < 70 s apart)
  events.parquet        evid, k, x, y, depth, time (reloc.csv), ot_corr_s = array origin - reloc.csv 'time'
  prealign.parquet      sta, k, evid, o_s, group size, group label, pairs used, coarse pairs, coarse pairs at the edge
  stations.csv          per station: events, eligible pairs, pairs in the pre-alignment, statics, group deviations
  dt.cc                 hypoDD format, from "ok" rows. Per pair x station: P = the ok band with the higher cc;
        S = NE only (no S from vertical-only stations), the ok band with the higher cc. Pairs with >= --min-obs (4)
        observations AFTER all gates and the physical cut are written. HN rows with location code '' (triggered
        records, clock errors 0.1-0.6 s) are left out. dt = dt_reloc_s; weight = cc^2; origin-time
        correction field 0.0. The stage also prints hypoDD.inp lines (IDAT 3, weights) and checks MAXDATA.
  sp_pairs.parquet      S-P product for the Vp/Vs time-lapse: one row per pair x station, P (Z) and S both at 2-8 Hz,
        P ok and at least one S variant ok. delay_P, delay_S_{N,E,NE,Z}, ok_{N,E,NE,Z}, sp_{N,E,NE,Z} = S - P delay
        (origin time and clock free), dsp_pred_s, ne_diff_s, ne_agree (N and E both ok, |N - E| <= --ne-max-ms 15),
        spok_X (ok_X and |sp_X - dsp_pred| <= 0.15 s/km x sep + 0.03 s; dsp_pred from the hypoDD locations),
        same_era (era_i = era_j, every channel-epoch start), same_era_major (era_major of the extra stations: epochs
        that are metadata revisions only do not count), hn, hn_loc_blank (HN row with location code ''), selections
        sel_main (ne_agree and spok_NE), sel_N / sel_E / sel_NE (single variants), sel_Z (vertical-only stations),
        err_S_s (one horizontal) and err_S_NE_s: empirical S error from the N - E difference per separation x cc bin
        (robust sigma / sqrt 2 and / 2), err_P_s: proxy from the P 2-8 minus 4-12 Hz difference / sqrt 2;
        time bins bin_i, bin_j. The N-vs-E offset belongs to the event at a station: bootstrap over events, not rows.
  sp_err_table.csv, sp_selection_stats.csv (per time bin: rows, pairs, stations, separation, cc; for matching),
  sp_bin_pairs.csv (pairs per bin_i x bin_j)
  test_closure.csv, test_agreement.csv, test_repro_direct.csv, test_passrate_sep.csv, test_passrate_year.csv

Stages
  measure  steps 0-3 for all stations (or --stations), merge of all parts
  dtcc     write dt.cc from measurements.parquet; hypoDD.inp lines and MAXDATA check
  sp       write the S-P product and its tables
  test     report: synthetic recovery of a known sub-sample shift; triplet closure (lag_ij + lag_jk - lag_ik) and the
           share of selected rows that sit in mostly failing (> 20 ms) closures, per phase / band / comp, also for
           S with cc >= 0.7; N vs E and band-to-band agreement; reproduction of
           data/sci/repeater_delays/direct.parquet; pass rate vs separation and year; pre-alignment
  all      measure, dtcc, sp, test

Usage
  OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_ccdt.py all --procs 8
  options: --extra DIR (further stations, e.g. the strong-motion set data/sci/ferndale_hn of scripts/sci_fd_hn.py:
           DIR/arrays + meta.npz with era and clip, DIR/snr.npz, DIR/tt.npz; adds a 'clip' column; without --extra the
           script behaves exactly as reviewed), --stations NET.STA ... (subset), --out DIR, --max-sep 1.5, --cc-min-p 0.8, --cc-min-s 0.8,
           --ratio-max 0.8, --snr-min 3, --min-sta-cut 4, --min-obs 4, --ne-max-ms 15,
           --resume (keep finished stations in parts/; refused if params.json differs)
"""
import argparse
import glob
import hashlib
import inspect
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_repeaters_2008_2026 as R                                  # noqa: E402
import sci_repeater_delays as RD                                     # noqa: E402

RELOC = f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv'
HDD_STA = f'{ROOT}/data/sci/ferndale_hypodd/run_main/station.dat'
HDD_CT = f'{ROOT}/data/sci/ferndale_hypodd/run_main/dt.ct'
HDD_INC = f'{ROOT}/tools/HypoDD/include/hypoDD.inc'
DIRECT = f'{ROOT}/data/sci/repeater_delays/direct.parquet'
RAYS56 = f'{ROOT}/data/sci/ferndale_4d_all56/rays_summary.parquet'   # hypoDD-location times, 56 stations
OUT = os.environ.get('FD_CCDT_OUT', f'{ROOT}/data/sci/ferndale_ccdt')
SR, NS, PRE = R.SR, R.NS, R.PRE
UP = RD.UP
WIN = {'P': (-0.4, 1.1, ('2-8', '4-12')), 'S': (-0.5, 2.0, ('1-4', '2-8'))}
SEARCH = 1.0            # s, main search half-width around the pre-aligned position
FINE = 0.03             # s, fine-lag search around the integer peak
COARSE = dict(pre=1.0, post=3.0, maxlag=3.0, band='2-8', cc_min=0.6, res_max=0.15, single_max=0.5)
STATIC = {'P': 1.0, 'S': 1.5}     # half-width (s) of the onset search for the station static
STACK = dict(snr_event=5.0, snr_stack=5.0, group_n=20, group_dev=0.2)
NOISE = (-6.0, -1.0)    # s relative to the P onset: noise window of the per-window SNR
CLOSE_ORIGIN = 70.0     # s
CC_SLIDE_MIN = 0.6
VCUT = {'P': 6.0, 'S': 3.4}       # km/s, physical cut
SP_CUT = (0.15, 0.03)             # s/km, s
TBINS = [('2014-18', '2014-01-01'), ('2019-21', '2019-01-01'), ('doublet-M6.4', '2021-12-20 20:10'),
         ('M6.4+0-30d', '2022-12-20 10:34'), ('M6.4+30-180d', '2023-01-19 10:34'), ('180d-M7.0', '2023-06-18 10:34'),
         ('M7.0+0-90d', '2024-12-05 18:44'), ('later', '2025-03-05 18:44')]
_G = {}


# ------------------------------------------------------------------------------------------------------- helpers
def slide_cc(a, b):
    """zero-normalised CC of template a (c, n) slid over b (c, n + 2L); components summed (joint normalisation).
    Returns the CC vector (2L + 1); index m <-> b shifted by m - L samples relative to a."""
    n = a.shape[1]
    num, ea, eb = 0.0, 0.0, 0.0
    for r, x in zip(a, b):
        r = r - r.mean()
        num = num + np.correlate(x, r, 'valid')
        c1 = np.concatenate([[0.0], np.cumsum(x)])
        c2 = np.concatenate([[0.0], np.cumsum(x * x)])
        eb = eb + np.clip((c2[n:] - c2[:-n]) - (c1[n:] - c1[:-n]) ** 2 / n, 0.0, None)
        ea += float(r @ r)
    return num / np.sqrt(ea * eb + 1e-300)


def second_peak_ratio(v, m):
    """highest other local maximum of the CC vector (end points count) divided by the main peak v[m]."""
    loc = np.zeros(len(v), bool)
    loc[1:-1] = (v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])
    loc[0], loc[-1] = v[0] > v[1], v[-1] > v[-2]
    loc[m] = False
    if not loc.any() or v[m] <= 0:
        return 0.0
    return float(max(0.0, v[loc].max()) / v[m])


def fine_lag_mc(a, b, maxlag):
    """fine lag (s) of b relative to a, both (c, n): RD.fine_lag generalised to several components (cross-spectra
    summed, joint normalisation). Returns (lag, cc, edge). Identical to RD.fine_lag for c = 1."""
    n = a.shape[1]
    w = np.hanning(n) ** 0.5
    a = (a - a.mean(axis=1, keepdims=True)) * w
    b = (b - b.mean(axis=1, keepdims=True)) * w
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan, np.nan, True
    m = 1 << int(np.ceil(np.log2(2 * n)))
    F = (np.fft.rfft(b, m, axis=1) * np.conj(np.fft.rfft(a, m, axis=1))).sum(axis=0)
    cc = np.fft.irfft(F, m * UP) * UP / (na * nb)
    h = int(round(maxlag * SR * UP))
    v = np.r_[cc[-h:], cc[:h + 1]]                       # lags -h .. +h (in 1 / (SR UP) s)
    k = int(np.argmax(v))
    d = 1.0 / (SR * UP)
    if k == 0 or k == len(v) - 1:
        return (k - h) * d, float(v[k]), True
    y0, y1, y2 = v[k - 1:k + 2]
    den = y0 - 2 * y1 + y2
    f = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (k - h + f) * d, float(y1 - 0.25 * (y0 - y2) * f), False


def measure_one(Xi, Xj, w0, n, sh, L, maxfine=FINE):
    """Xi, Xj (c, NS) band-passed traces of events i and j (selected components). Window of i = [w0, w0 + n);
    j searched at w0 + sh + (-L .. L). Returns None if out of bounds / gaps / dead trace, else
    (lag_s relative to sh, cc_fine, cc_slide, ratio, edge, fine_edge, rms of i's window, rms of j's aligned window)."""
    if w0 < 0 or w0 + n > NS or w0 + sh - L < 0 or w0 + sh + n + L > NS:
        return None
    a = Xi[:, w0:w0 + n].astype(np.float64)
    b = Xj[:, w0 + sh - L:w0 + sh + n + L].astype(np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    if (a.std(axis=1) == 0).any() or (b.std(axis=1) == 0).any():
        return None
    v = slide_cc(a, b)
    m = int(np.argmax(v))
    edge = m == 0 or m == len(v) - 1
    ratio = second_peak_ratio(v, m)
    bb = b[:, m:m + n]
    f, cc, fedge = fine_lag_mc(a, bb, maxfine)
    return (m - L) / SR + f, cc, float(v[m]), ratio, edge, fedge, float(np.sqrt((a * a).mean())), \
        float(np.sqrt((bb * bb).mean()))


def event_terms(ne, I, J, lag, w):
    """robust LS of per-event terms o (lag_ij = o_j - o_i). Returns o (median 0 per connected group; 0 for events in
    no group and for events tied by a single pair with |o| > COARSE['single_max']), group size per event, number of
    kept pairs per event, group label (-1 = none)."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    o, size, npr, label = np.zeros(ne), np.zeros(ne, int), np.zeros(ne, int), np.full(ne, -1)
    if len(I) == 0:
        return o, size, npr, label

    def solve(keep):
        q = np.where(keep)[0]
        r = np.arange(len(q))
        A = sparse.coo_matrix((np.r_[np.ones(len(q)), -np.ones(len(q))], (np.r_[r, r], np.r_[J[q], I[q]])),
                              shape=(len(q), ne)).tocsr()
        return spsolve((A.T @ sparse.diags(w[q]) @ A + 1e-6 * sparse.identity(ne)).tocsc(), A.T @ (w[q] * lag[q]))

    keep = np.ones(len(I), bool)
    x = solve(keep)
    for _ in range(5):
        new = np.abs(lag - (x[J] - x[I])) <= COARSE['res_max']
        if new.sum() == 0 or np.array_equal(new, keep):
            break
        keep = new
        x = solve(keep)                                   # x always belongs to the current keep set
    q = np.where(keep)[0]
    g = sparse.coo_matrix((np.ones(len(q)), (I[q], J[q])), shape=(ne, ne))
    _, lab = connected_components(g, directed=False)
    npr = np.bincount(np.r_[I[q], J[q]], minlength=ne)
    for c in np.unique(lab[npr > 0]):
        mm = lab == c
        o[mm] = x[mm] - np.median(x[mm])
        size[mm] = mm.sum()
        label[mm] = c
    weak = (npr == 1) & (np.abs(o) > COARSE['single_max'])
    o[weak], size[weak], label[weak] = 0.0, 0, -1
    return o, size, npr, label


def station_static(Xc, t0s, comps, half):
    """half-rise time of the envelope stack (causal 2-8 Hz) aligned on t0s (s after window start, one per event;
    NaN = skip): first sample within +-half of t0s where the stack exceeds the pre-window median + 50 % of
    (maximum - median). (An AIC pick finds the foot of the stack, i.e. the earliest events, 0.2-0.5 s before the
    typical onset.) Returns (static s relative to t0s, stack SNR, n traces, ok)."""
    from scipy.signal import hilbert
    nseg, k0 = int(round((2 * half + 2.0) * SR)), int(round(2.0 * SR))
    stack, nst = np.zeros(nseg), 0
    for e in np.where(np.isfinite(t0s))[0]:
        w0 = int(round((t0s[e] - half - 2.0) * SR))
        if w0 < 0 or w0 + nseg > NS:
            continue
        for ci in comps:
            seg = Xc[e, ci, w0:w0 + nseg]
            if np.isfinite(seg).all() and seg.any():
                env = np.abs(hilbert(seg.astype(np.float64)))
                stack += env / (np.median(env[:int(1.5 * SR)]) + 1e-20)
                nst += 1
    if nst < 5:
        return 0.0, np.nan, nst, False
    base, mx = float(np.median(stack[:k0])), float(stack[k0:].max())
    snr = mx / (base + 1e-20)
    pk = k0 + int(np.argmax(stack[k0:] > base + 0.5 * (mx - base)))
    ok = bool(snr >= STACK['snr_stack'] and pk > k0)
    return (pk / SR - (half + 2.0)) if ok else 0.0, snr, nst, ok


def noise_ms(X, kP):
    """mean square of the pre-P noise window per event x component (NaN if < 1 s of gap-free samples)."""
    out = np.full(X.shape[:2], np.nan)
    for e in range(X.shape[0]):
        n0, n1 = max(50, kP[e] + int(NOISE[0] * SR)), kP[e] + int(NOISE[1] * SR)
        if n1 - n0 < 100:
            continue
        seg = X[e, :, n0:n1].astype(np.float64)
        fin = np.isfinite(seg)
        cnt = fin.sum(axis=1)
        ms = np.where(fin, seg, 0.0) ** 2
        out[e] = np.where(cnt >= 100, ms.sum(axis=1) / np.maximum(cnt, 1), np.nan)
    return out


def measure_params(max_sep, extra=None):
    src = ''.join(inspect.getsource(f) for f in (slide_cc, second_peak_ratio, fine_lag_mc, measure_one, event_terms,
                                                 station_static, noise_ms, station_job, load_inputs))
    return dict(max_sep=max_sep, WIN={k: list(map(str, v)) for k, v in WIN.items()}, SEARCH=SEARCH, FINE=FINE,
                COARSE=COARSE, STATIC=STATIC, STACK=STACK, NOISE=list(NOISE), UP=UP,
                **({'extra': os.path.abspath(extra)} if extra else {}),
                code_sha1=hashlib.sha1(src.encode()).hexdigest())


# ------------------------------------------------------------------------------------------------------- inputs
def load_extra(extra, M):
    """extra station set (--extra DIR, e.g. data/sci/ferndale_hn from scripts/sci_fd_hn.py): DIR/arrays/{NET.STA}.npy and
    meta.npz in the layout of the base arrays (same 8000 events) with per event x station 'era' (response-era id) and
    'clip' (saturation flag), optional 'era_major' (eras without metadata-only epochs), DIR/snr.npz, DIR/tt.npz (tp, ts
    in place of tt3d.npz; must be from the hypoDD locations, they also serve as dpred_hdd_s)."""
    X = np.load(f'{extra}/arrays/meta.npz')
    assert np.array_equal(X['evid'], M['evid']), 'extra meta.npz events differ from the base arrays'
    assert not set(X['sta']) & set(M['sta']), 'extra stations duplicate base stations'
    T = np.load(f'{extra}/tt.npz')
    S = np.load(f'{extra}/snr.npz')
    assert list(T['sta']) == list(X['sta']) and list(S['sta']) == list(X['sta']), 'extra tt / snr station order'
    return dict(sta=X['sta'], band=X['band'], loc=X['loc'], zonly=X['zonly'], era=X['era'], clip=X['clip'], tp=T['tp'],
                era_major=X['era_major'] if 'era_major' in X.files else X['era'],
                ts=T['ts'], snr=S['snr'])


def load_inputs(max_sep, extra=None):
    from scipy.spatial import cKDTree
    c = R.catalog()
    M = dict(R.check_align(c))
    T = np.load(f'{R.OUT}/tt3d.npz', allow_pickle=True)    # our own file (object-dtype station names); trusted
    assert np.array_equal(T['evid'], M['evid']) and list(T['sta']) == list(M['sta']), 'tt3d.npz / meta.npz mismatch'
    T = dict(tp=T['tp'], ts=T['ts'])                      # in memory (a lazy NpzFile must not be shared by forks)
    rl = pd.read_csv(RELOC)
    pos = {e: k for k, e in enumerate(M['evid'])}
    rl = rl[rl.id.isin(pos)].copy()
    rl['k'] = [pos[e] for e in rl.id]
    rl = rl.sort_values('k').reset_index(drop=True)      # catalogue (time) order: local index i < j = earlier first
    tcat = pd.to_datetime(c.t.values[rl.k.values], utc=True)
    trel = pd.to_datetime(rl.time, utc=True)
    rl['ot_corr_s'] = (tcat.values - trel.values) / np.timedelta64(1, 'us') * 1e-6
    rl['t'] = tcat.tz_localize(None)
    xyz = np.c_[rl.x / 1000.0, rl.y / 1000.0, rl.depth]
    pr = np.array(sorted(cKDTree(xyz).query_pairs(max_sep)), int).reshape(-1, 2)
    sep = np.linalg.norm(xyz[pr[:, 0]] - xyz[pr[:, 1]], axis=1)
    SN = np.load(f'{R.OUT}/snr.npz')['snr']
    M['nbase'] = len(M['sta'])
    if extra:                                              # append the extra stations as further columns
        X = load_extra(extra, M)
        M['arrdir'] = {s: f'{extra}/arrays' for s in X['sta']}
        M['era_extra'], M['clip_extra'], M['eram_extra'] = X['era'], X['clip'], X['era_major']
        for k_ in ('band', 'loc'):
            w = max(M[k_].dtype.itemsize, X[k_].dtype.itemsize) // 4
            M[k_] = np.concatenate([M[k_].astype(f'<U{w}'), X[k_].astype(f'<U{w}')], axis=1)
        M['sta'] = np.r_[M['sta'].astype('<U16'), X['sta'].astype('<U16')]
        T = dict(tp=np.concatenate([T['tp'], X['tp']], axis=1), ts=np.concatenate([T['ts'], X['ts']], axis=1))
        SN = np.concatenate([SN, X['snr']], axis=1)
    return c, M, T, rl, pr, sep, SN


# ------------------------------------------------------------------------------------------------------- measure
def station_job(s):
    M, T, rl, pr, SN, out = _G['M'], _G['T'], _G['rl'], _G['pr'], _G['SN'], _G['out']
    si = list(M['sta']).index(s)
    ks = rl.k.values
    ne = len(ks)
    band, loc = M['band'][ks, si], M['loc'][ks, si]
    tp, ts = T['tp'][ks, si].astype(float), T['ts'][ks, si].astype(float)
    okev = (band != '') & np.isfinite(tp) & np.isfinite(ts)
    I, J = pr[:, 0], pr[:, 1]
    el = np.where(okev[I] & okev[J] & (band[I] == band[J]) & (loc[I] == loc[J]))[0]
    info = dict(sta=s, n_events=int(okev.sum()), n_pairs=len(el), n_pre_pairs=0, n_pre_events=0, P_static=0.0,
                S_static=0.0, P_static_ok=False, S_static_ok=False, P_stack_snr=np.nan, S_stack_snr=np.nan,
                P_group_statics=0, S_group_statics=0, static_group_dev='', n_rows=0)
    if not len(el):
        return info
    X0 = np.asarray(np.load(f"{M.get('arrdir', {}).get(s, R.ARR)}/{s}.npy", mmap_mode='r')[ks], np.float32)
    nc = X0.shape[1]
    Xb = {b: RD.bandpass(X0, b) for b in ('1-4', '2-8', '4-12')}
    Xc = RD.bandpass_causal(X0, '2-8')
    Xc[~np.isfinite(X0)] = np.nan
    del X0
    # 1 pre-alignment terms per event at this station
    X = Xb[COARSE['band']]
    ml = int(COARSE['maxlag'] * SR)
    qi, ql, qc = [], [], []
    ncoarse, nedge = np.zeros(ne, int), np.zeros(ne, int)
    for q in el:
        i, j = I[q], J[q]
        w0, w1 = int((PRE + tp[i] - COARSE['pre']) * SR), int((PRE + ts[i] + COARSE['post']) * SR)
        if w0 - ml < 0 or w1 + ml > NS:
            continue
        a, b = X[i, :, w0:w1].astype(np.float64), X[j, :, w0 - ml:w1 + ml].astype(np.float64)
        cs = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        cs &= (np.nan_to_num(a).std(axis=1) > 0) & (np.nan_to_num(b).std(axis=1) > 0)
        if not cs.any():
            continue
        v = slide_cc(a[cs], b[cs])
        m = int(np.argmax(v))
        ncoarse[[i, j]] += 1
        if m == 0 or m == len(v) - 1:
            if v[m] >= COARSE['cc_min']:
                nedge[[i, j]] += 1
            continue
        qi.append(q); ql.append((m - ml) / SR - (ts[j] - ts[i])); qc.append(v[m])
    qi, ql, qc = np.array(qi, int), np.array(ql), np.array(qc)
    g = qc >= COARSE['cc_min']
    o, gsize, npr, glab = event_terms(ne, I[qi[g]], J[qi[g]], ql[g], qc[g] ** 2)
    info.update(n_pre_pairs=int(g.sum()), n_pre_events=int((gsize > 0).sum()))
    # 2 station statics (+ per-group check)
    stat, dev = {}, []
    use = okev & (SN[ks, si] >= STACK['snr_event'])
    for ph, tt, comps in (('P', tp, [0]), ('S', ts, [1, 2] if nc == 3 else [0])):
        d, snr, nst, ok = station_static(Xc, np.where(use, PRE + tt + o, np.nan), comps, STATIC[ph])
        stat[ph] = np.full(ne, d)
        ngs = 0
        info.update({f'{ph}_static': d, f'{ph}_static_ok': ok, f'{ph}_stack_snr': snr})
        for c in np.unique(glab[use & (glab >= 0)]):
            mm = use & (glab == c)
            if mm.sum() >= STACK['group_n']:
                dg, _, _, okg = station_static(Xc, np.where(mm, PRE + tt + o, np.nan), comps, STATIC[ph])
                if okg:
                    stat[ph][glab == c] = dg              # all events of the group (also those with SNR < 5)
                    ngs += 1
                if okg and abs(dg - d) > STACK['group_dev']:
                    dev.append(f'{ph} group of {int(mm.sum())} events: {dg:+.2f} s (station {d:+.2f})')
        info[f'{ph}_group_statics'] = ngs
    info['static_group_dev'] = '; '.join(dev)
    del Xc
    # per-window SNR: noise mean square per band x event x component before the P onset
    kP = np.round((PRE + np.nan_to_num(tp) + o + stat['P']) * SR).astype(int)   # per-event static
    NZ = {b: noise_ms(Xb[b], kP) for b in Xb}
    # 3 measurements
    L = int(SEARCH * SR)
    rows = []
    for q in el:
        i, j = I[q], J[q]
        for ph, tt in (('P', tp), ('S', ts)):
            t0, t1, bands = WIN[ph]
            n = int(round((t1 - t0) * SR))
            w0 = int(round((PRE + tt[i] + o[i] + stat[ph][i] + t0) * SR))
            sh = int(round((tt[j] + o[j] + stat[ph][j] - tt[i] - o[i] - stat[ph][i]) * SR))
            csets = (('Z', [0]),) if (ph == 'P' or nc == 1) else (('N', [1]), ('E', [2]), ('NE', [1, 2]))
            for b in bands:
                Xi, Xj = Xb[b][i], Xb[b][j]
                for lab, cs in csets:
                    r = measure_one(Xi[cs], Xj[cs], w0, n, sh, L)
                    if r is None:
                        continue
                    lag, cc, ccs, ratio, edge, fedge, ra, rb = r
                    rows.append((ks[i], ks[j], ph, b, lab, sh / SR, lag, sh / SR + lag, tt[j] - tt[i], cc, ccs, ratio,
                                 edge, fedge, ra / np.sqrt(NZ[b][i, cs].mean()), rb / np.sqrt(NZ[b][j, cs].mean()),
                                 RD.sigma_t(cc, b, t1 - t0) if np.isfinite(cc) else np.nan))
    D = pd.DataFrame(rows, columns=['ki', 'kj', 'phase', 'band', 'comp', 'pre_s', 'lag_s', 'delay_s', 'dpred_s', 'cc',
                                    'cc_slide', 'cc2_ratio', 'edge', 'fine_edge', 'snr_i', 'snr_j', 'sigma_s'])
    D.insert(2, 'sta', s)
    for col in ('cc', 'cc_slide', 'cc2_ratio', 'pre_s', 'dpred_s', 'snr_i', 'snr_j'):
        D[col] = D[col].astype(np.float32)
    D.to_parquet(f'{out}/parts/{s}.parquet', index=False)
    pd.DataFrame(dict(sta=s, k=ks, evid=rl.id.values, o_s=o, group=gsize, label=glab, n_pairs=npr, n_coarse=ncoarse,
                      n_edge=nedge))[okev].to_parquet(f'{out}/parts/{s}_pre.parquet', index=False)
    info['n_rows'] = len(D)
    with open(f'{out}/parts/{s}_info.json', 'w') as f:
        json.dump(info, f)
    return info


def stage_measure(a):
    c, M, T, rl, pr, sep, SN = load_inputs(a.max_sep, a.extra)
    os.makedirs(f'{a.out}/parts', exist_ok=True)
    stas = a.stations or list(M['sta'])
    bad = [s for s in stas if s not in list(M['sta'])]
    assert not bad, f'unknown stations {bad}'
    par, pf = measure_params(a.max_sep, a.extra), f'{a.out}/params.json'
    old = glob.glob(f'{a.out}/parts/*')
    if old and (not os.path.exists(pf) or json.load(open(pf)) != par):
        if a.resume:
            sys.exit(f'--resume refused: {pf} is missing or differs from the current measurement parameters / code')
        print(f'parameters or measurement code changed: removing {len(old)} old files in parts/', flush=True)
        for f in old:
            os.remove(f)
    with open(pf, 'w') as f:
        json.dump(par, f, indent=1)
    print(f'{len(rl)} events with waveforms; {len(pr)} pairs within {a.max_sep} km; {len(stas)} stations; '
          f'|array origin - reloc time| > 10 ms for {int((rl.ot_corr_s.abs() > 0.01).sum())} events', flush=True)
    _G.update(M=M, T=T, rl=rl, pr=pr, SN=SN, out=a.out)
    todo = [s for s in stas if not (a.resume and os.path.exists(f'{a.out}/parts/{s}_info.json'))]
    nav = {s: int((M['band'][rl.k.values, list(M['sta']).index(s)] != '').sum()) for s in todo}
    todo.sort(key=lambda s: -nav[s])                      # big stations first
    if todo:
        with Pool(min(a.procs, len(todo))) as p:
            for info in p.imap_unordered(station_job, todo, chunksize=1):
                print(f"measure {info['sta']:8s} events {info['n_events']:5d} pairs {info['n_pairs']:6d} pre-aligned "
                      f"pairs {info['n_pre_pairs']:6d} statics P {info['P_static']:+.2f} S {info['S_static']:+.2f} s "
                      f"rows {info['n_rows']}", flush=True)
    # merge ALL parts present (same parameters, checked above)
    parts = sorted(f for f in glob.glob(f'{a.out}/parts/*.parquet') if not f.endswith('_pre.parquet'))
    if not parts:
        sys.exit('no measurements')
    D = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    Pr = pd.concat([pd.read_parquet(f.replace('.parquet', '_pre.parquet')) for f in parts], ignore_index=True)
    E = RD.era_ids(c, M, RD.epochs_lookup())
    if a.extra:                                           # extra stations: era ids (and clip flag) from their own meta.npz
        E[:, M['nbase']:] = M['era_extra']
    col = {s: k for k, s in enumerate(M['sta'])}
    jj = D.sta.map(col).values
    D['era_i'], D['era_j'] = E[D.ki.values, jj], E[D.kj.values, jj]
    EM = E.copy()                                         # era_major: = era for the base stations
    if a.extra:
        EM[:, M['nbase']:] = M['eram_extra']
    D['eram_i'], D['eram_j'] = EM[D.ki.values, jj], EM[D.kj.values, jj]
    D['loc'] = M['loc'][D.ki.values, jj]
    # predicted delay from the hypoDD locations (review H3): base stations from the all-event rays, extra from tt.npz
    H = {ph: np.full(M['band'].shape, np.nan) for ph in 'PS'}
    if os.path.exists(a.rays56):
        S56 = pd.read_parquet(a.rays56, columns=['eid', 'code', 'phase', 'T_eik'])
        code = {s_.split('.')[1]: n_ for n_, s_ in enumerate(M['sta'][:M['nbase']])}
        assert len(code) == M['nbase'], 'station codes of the base set are not unique'
        ke = pd.Series(np.arange(len(M['evid'])), index=M['evid']).reindex(S56.eid.values).values
        js = S56.code.astype(str).map(code).values
        m_ = np.isfinite(ke) & np.isfinite(js)
        for ph in 'PS':
            q_ = m_ & (S56.phase == ph).values
            H[ph][ke[q_].astype(int), js[q_].astype(int)] = S56.T_eik.values[q_]
    else:
        print(f'WARNING: {a.rays56} not found: no hypoDD-location prediction for the base stations', flush=True)
    if a.extra:
        H['P'][:, M['nbase']:], H['S'][:, M['nbase']:] = T['tp'][:, M['nbase']:], T['ts'][:, M['nbase']:]
    isP_ = (D.phase == 'P').values
    D['dpred_hdd_s'] = np.where(isP_, H['P'][D.kj.values, jj] - H['P'][D.ki.values, jj],
                                H['S'][D.kj.values, jj] - H['S'][D.ki.values, jj]).astype(np.float32)
    print(f'hypoDD-location prediction missing for {int(D.dpred_hdd_s.isna().sum())} of {len(D)} rows', flush=True)
    if a.extra:
        CL = np.concatenate([np.zeros((len(M['evid']), M['nbase']), bool), M['clip_extra']], axis=1)
        D['clip'] = CL[D.ki.values, jj] | CL[D.kj.values, jj]
    D['chan'] = M['band'][D.ki.values, jj]
    D.insert(2, 'evid_i', M['evid'][D.ki.values])
    D.insert(3, 'evid_j', M['evid'][D.kj.values])
    sp = pd.Series(sep, index=pd.MultiIndex.from_arrays([rl.k.values[pr[:, 0]], rl.k.values[pr[:, 1]]]))
    D['sep_km'] = sp.reindex(pd.MultiIndex.from_arrays([D.ki, D.kj])).values.astype(np.float32)
    assert D.sep_km.notna().all()
    oc = pd.Series(rl.ot_corr_s.values, index=rl.k.values)
    D['dt_reloc_s'] = -D.delay_s.values + oc.reindex(D.ki).values - oc.reindex(D.kj).values
    tc = pd.to_datetime(c.t.values).tz_localize(None) if getattr(pd.to_datetime(c.t.values), 'tz', None) is not None \
        else pd.to_datetime(c.t.values)
    D['close_origin'] = ((tc[D.kj.values] - tc[D.ki.values]) / np.timedelta64(1, 's')) < CLOSE_ORIGIN
    for col_ in ('sta', 'phase', 'band', 'comp', 'chan', 'loc'):
        D[col_] = D[col_].astype('category')
    D.to_parquet(f'{a.out}/measurements.parquet', index=False)
    Pr.to_parquet(f'{a.out}/prealign.parquet', index=False)
    rl[['id', 'k', 'x', 'y', 'depth', 'mag', 'time', 'ot_corr_s']].rename(columns={'id': 'evid'}).to_parquet(
        f'{a.out}/events.parquet', index=False)
    infos = [json.load(open(f)) for f in sorted(glob.glob(f'{a.out}/parts/*_info.json'))]
    pd.DataFrame(infos).sort_values('sta').to_csv(f'{a.out}/stations.csv', index=False)
    print(f'{len(D)} measurements at {D.sta.nunique()} stations ({len(parts)} parts) -> {a.out}/measurements.parquet; '
          f'pairs with origins < {CLOSE_ORIGIN:.0f} s apart: {D[D.close_origin].groupby(["ki", "kj"]).ngroups}',
          flush=True)


# ------------------------------------------------------------------------------------------------------ selection
def load_meas(a):
    D = pd.read_parquet(f'{a.out}/measurements.parquet')
    for c_ in ('sta', 'phase', 'band', 'comp', 'chan', 'loc'):
        if c_ in D:
            D[c_] = D[c_].astype(str)
    return D


def pred(D, a):
    """predicted delay t_j - t_i used by the physical cut and the S-P cut: from the hypoDD locations (dpred_hdd_s;
    default, review H3), the catalogue-location value dpred_s where that is missing or with --pred catalogue."""
    if getattr(a, 'pred', 'hypodd') == 'hypodd' and 'dpred_hdd_s' in D:
        return np.where(np.isfinite(D.dpred_hdd_s.values), D.dpred_hdd_s.values, D.dpred_s.values).astype(float)
    return D.dpred_s.values.astype(float)


def selection(D, a, cc_min_s=None):
    """returns (gate, ok) boolean arrays (see docstring)."""
    isP = (D.phase == 'P').values
    cmin = np.where(isP, a.cc_min_p, a.cc_min_s if cc_min_s is None else cc_min_s)
    snr = np.minimum(D.snr_i.values, D.snr_j.values)
    gate = ((D.cc.values >= cmin) & (D.cc_slide.values >= CC_SLIDE_MIN) & (D.cc2_ratio.values <= a.ratio_max)
            & ~D.edge.values & ~D.fine_edge.values & (snr >= a.snr_min) & ~D.close_origin.values)
    if 'clip' in D:
        gate &= ~D['clip'].values.astype(bool)
    G = D.loc[gate, ['ki', 'kj', 'phase', 'band']].copy()
    G['cg'] = D.comp[gate].replace({'NE': 'c', 'Z': 'c'}).values
    G['r'] = (D.delay_s.values - pred(D, a))[gate]
    gb = G.groupby(['ki', 'kj', 'phase', 'band', 'cg']).r
    m, n = gb.transform('median').values, gb.transform('size').values
    lim = D.sep_km.values[gate] / np.where(isP[gate], VCUT['P'], VCUT['S']) + 0.05
    ok = gate.copy()
    ok[gate] = (n >= a.min_sta_cut) & (np.abs(G.r.values - m) <= lim)
    return gate, ok


def best_per_phase(D, ok):
    """ok rows reduced to one P (Z) and one S (NE; no vertical-only stations) per pair x station: higher-cc band."""
    G = D[ok & (((D.phase == 'P') & (D.comp == 'Z')) | ((D.phase == 'S') & (D.comp == 'NE'))).values]
    return G.sort_values('cc', ascending=False).drop_duplicates(['ki', 'kj', 'sta', 'phase'])


# ---------------------------------------------------------------------------------------------------------- dt.cc
def hdd_lines(a, ncc=None):
    """print hypoDD.inp lines for a run with catalogue + cross-correlation data, and the MAXDATA check."""
    if ncc is None:
        ncc = sum(1 for l in open(f'{a.out}/dt.cc') if not l.startswith('#'))
    nct = sum(1 for l in open(HDD_CT) if not l.startswith('#')) if os.path.exists(HDD_CT) else -1
    mx = re.search(r'^\s+parameter\(MAXEVE=\s*(\d+),\s*\n\s*&\s*MAXDATA=\s*(\d+)', open(HDD_INC).read(), re.M)
    maxdata = int(mx.group(2)) if mx else -1
    print(f'\n== hypoDD: dt.cc {ncc} observations + run_main/dt.ct {nct} = {ncc + nct}; compiled MAXDATA {maxdata} '
          f'({HDD_INC}): {"OK" if ncc + nct <= maxdata else "TOO SMALL - recompile"}')
    print("""recommended hypoDD.inp lines (for scripts/hdd_run.py; catalogue sets as in run_main, then two cc-weighted sets):
* IDAT IPHA MAXDIST
    3  3  200
* OBSCC OBSCT MINDIST MAXDIST MAXGAP
    0     8    -999   -999   -999          (unchanged: clusters defined by the catalogue links, as in run_main)
* ISTART ISOLV IAQ NSET
    2     2     1    5
* NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP
   4    0.01  0.005   -9    -9   1.0   0.5    -9    -9  <damp1>
   4    0.01  0.005   -9    -9   1.0   0.5     6    10  <damp2>
   4    0.01  0.005   -9    -9   1.0   0.5     4     6  <damp3>
   4    1.0   0.5      6     2   0.01  0.005   4     6  <damp3>
   4    1.0   0.5      4   1.5   0.01  0.005   4     6  <damp3>
notes: WTCCS = half of WTCCP (S error for separated pairs is ~5-10 ms from N - E, P ~3 ms); WDCC 2 then 1.5 km
(all cc pairs are within the 1.5 km of this script); WRCC 6 then 4 (residual cut in units of the robust sigma);
check that the condition number of the two cc sets stays at 40-80 and adjust the damping if not.""")


def stage_dtcc(a):
    D = load_meas(a)
    gate, ok = selection(D, a)
    G = best_per_phase(D, ok).copy()
    if 'loc' in G:                                        # triggered strong-motion records (loc ''): clock errors 0.1-0.6 s
        bad = ((G.chan == 'HN') & (G['loc'] == '')).values
        if bad.any():
            print(f"dt.cc: {int(bad.sum())} HN rows with location code '' left out (clock errors; review H5)")
        G = G[~bad]
    known = set(pd.read_csv(HDD_STA, sep=r'\s+', header=None, dtype=str)[0])
    G['code'] = G.sta.str.split('.').str[1]
    miss = sorted(set(G.code) - known)
    if miss:
        print('stations not in hypoDD station.dat (dropped from dt.cc):', miss)
        G = G[G.code.isin(known)]
    G['w'] = G.cc.astype(float) ** 2
    n = G.groupby(['ki', 'kj']).size()
    nany = len(n)
    n = n[n >= a.min_obs]
    K = G.set_index(['ki', 'kj']).loc[n.index].sort_values(['sta', 'phase'])
    with open(f'{a.out}/dt.cc', 'w') as f:
        for _, g in K.groupby(level=[0, 1]):
            f.write(f'# {int(g.evid_i.iloc[0]):9d} {int(g.evid_j.iloc[0]):9d} 0.0\n')
            for r in g.itertuples():
                f.write(f'{r.code:<7s} {r.dt_reloc_s:10.5f} {r.w:6.4f} {r.phase}\n')
    npp = K.groupby(level=[0, 1]).phase.agg(lambda v: (v == 'P').sum())
    nps = K.groupby(level=[0, 1]).phase.agg(lambda v: (v == 'S').sum())
    print(f'selection: gate {gate.mean() * 100:.1f} % of rows, after the physical cut {ok.mean() * 100:.1f} % '
          f'(cut removes {(gate & ~ok).sum()} gated rows)')
    print(f'dt.cc: {len(n)} pairs with >= {a.min_obs} observations after all gates (of {nany} pairs with any; '
          f'{D.groupby(["ki", "kj"]).ngroups} measured), {len(K)} observations (P {int((K.phase == "P").sum())}, '
          f'S {int((K.phase == "S").sum())}); per pair median P {npp.median():.0f}, S {nps.median():.0f}; pairs with '
          f'>= 4 P {int((npp >= 4).sum())}, >= 4 S {int((nps >= 4).sum())}; events linked '
          f'{len(set(K.evid_i) | set(K.evid_j))}; thresholds cc >= {a.cc_min_p} (P) / {a.cc_min_s} (S), second-peak '
          f'ratio <= {a.ratio_max}, window SNR >= {a.snr_min}, S from NE only', flush=True)
    hdd_lines(a, len(K))


# ------------------------------------------------------------------------------------------------------------ S-P
def rs(x):
    """robust sigma (1.4826 MAD about the median)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def time_bin(t):
    edges = np.array([pd.Timestamp(b[1]).to_datetime64() for b in TBINS], 'datetime64[ns]')
    k = np.searchsorted(edges, np.asarray(t, 'datetime64[ns]'), side='right') - 1
    return np.array([b[0] for b in TBINS])[np.clip(k, 0, None)]


def stage_sp(a):
    pd.set_option('display.width', 220, 'display.max_rows', 500, 'display.float_format', lambda v: f'{v:.3g}')
    D = load_meas(a)
    Ev = pd.read_parquet(f'{a.out}/events.parquet').set_index('k')
    D['gate'], D['ok'] = selection(D, a)
    D['dpred_cat_s'] = D.dpred_s
    D['dpred_s'] = pred(D, a)                             # prediction of the S-P cut (hypoDD locations by default)
    for c_ in ('eram_i', 'eram_j'):
        if c_ not in D:
            D[c_] = D[c_.replace('eram', 'era')]
    if 'loc' not in D:
        D['loc'] = ''
    key = ['ki', 'kj', 'sta']
    B = D[D.band == '2-8']
    P = B[(B.phase == 'P') & B.ok][key + ['evid_i', 'evid_j', 'sep_km', 'chan', 'loc', 'era_i', 'era_j', 'eram_i', 'eram_j',
                                          'delay_s', 'dpred_s', 'cc', 'snr_i', 'snr_j']].rename(
        columns=dict(delay_s='delay_P', dpred_s='dpred_P', cc='cc_P'))
    P['snr_P'] = np.minimum(P.snr_i, P.snr_j)
    P = P.drop(columns=['snr_i', 'snr_j'])
    dpS = B[B.phase == 'S'].drop_duplicates(key)[key + ['dpred_s']].rename(columns=dict(dpred_s='dpred_S'))
    Q = P.merge(dpS, on=key)
    for cm in ('N', 'E', 'NE', 'Z'):
        S = B[(B.phase == 'S') & (B.comp == cm)][key + ['delay_s', 'cc', 'ok']].rename(
            columns=dict(delay_s=f'delay_S_{cm}', cc=f'cc_S_{cm}', ok=f'ok_{cm}'))
        Q = Q.merge(S, on=key, how='left')
        Q[f'ok_{cm}'] = Q[f'ok_{cm}'].fillna(False).astype(bool)
        Q[f'sp_{cm}'] = Q[f'delay_S_{cm}'] - Q.delay_P
    Q = Q[Q.ok_N | Q.ok_E | Q.ok_NE | Q.ok_Z].reset_index(drop=True)
    Q['dsp_pred_s'] = Q.dpred_S - Q.dpred_P
    Q['same_era'] = (Q.era_i == Q.era_j) & (Q.era_i >= 0)
    Q['same_era_major'] = (Q.eram_i == Q.eram_j) & (Q.eram_i >= 0)      # = same_era for stations without era_major
    Q['hn'] = Q.chan == 'HN'
    Q['hn_loc_blank'] = Q.hn & (Q['loc'] == '')           # triggered records: S-P is clock-free, timing is not
    Q['ne_diff_s'] = Q.delay_S_N - Q.delay_S_E
    both = Q.ok_N & Q.ok_E
    Q['ne_agree'] = both & (Q.ne_diff_s.abs() <= a.ne_max_ms / 1e3)
    lim = SP_CUT[0] * Q.sep_km + SP_CUT[1]
    for cm in ('N', 'E', 'NE', 'Z'):
        Q[f'spok_{cm}'] = Q[f'ok_{cm}'] & ((Q[f'sp_{cm}'] - Q.dsp_pred_s).abs() <= lim)
        Q[f'sel_{cm}'] = Q[f'spok_{cm}']
    Q['sel_main'] = Q.ne_agree & Q.spok_NE
    t = pd.to_datetime(Ev.time, utc=True).dt.tz_localize(None)
    Q['t_i'], Q['t_j'] = t.reindex(Q.ki).values, t.reindex(Q.kj).values
    Q['bin_i'], Q['bin_j'] = time_bin(Q.t_i.values), time_bin(Q.t_j.values)
    # empirical errors: S from N - E (both ok, before the agreement limit), P proxy from 2-8 minus 4-12 Hz
    sb = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5001]
    cb = [0, 0.85, 0.9, 0.95, 1.0001]
    Q['sepbin'] = pd.cut(Q.sep_km, sb, labels=False, include_lowest=True)
    Q['ccbin'] = pd.cut(Q[['cc_S_N', 'cc_S_E']].min(axis=1).fillna(Q.cc_S_NE).fillna(Q.cc_S_Z), cb, labels=False,
                        include_lowest=True)
    P2 = D[(D.phase == 'P') & D.ok]
    pp = P2[P2.band == '2-8'][key + ['delay_s', 'cc', 'sep_km']].merge(
        P2[P2.band == '4-12'][key + ['delay_s', 'cc']], on=key, suffixes=('', '_b'))
    pp['d'] = pp.delay_s - pp.delay_s_b
    pp['sepbin'] = pd.cut(pp.sep_km, sb, labels=False, include_lowest=True)
    pp['ccbin'] = pd.cut(pp[['cc', 'cc_b']].min(axis=1), cb, labels=False, include_lowest=True)
    gS, gP = rs(Q.ne_diff_s[both]), rs(pp.d)
    rows = []
    for i_ in range(len(sb) - 1):
        for j_ in range(len(cb) - 1):
            x = Q.ne_diff_s[both & (Q.sepbin == i_) & (Q.ccbin == j_)]
            y = pp.d[(pp.sepbin == i_) & (pp.ccbin == j_)]
            rows.append(dict(sepbin=i_, ccbin=j_, sep_lo=sb[i_], sep_hi=round(sb[i_ + 1], 2), cc_lo=cb[j_],
                             cc_hi=round(cb[j_ + 1], 2), n_NE=len(x), ne_sigma_ms=(rs(x) if len(x) >= 30 else gS) * 1e3,
                             ne_gt15=float((x.abs() > 0.015).mean()) if len(x) else np.nan, n_P=len(y),
                             p_band_sigma_ms=(rs(y) if len(y) >= 30 else gP) * 1e3))
    Et = pd.DataFrame(rows)
    Et['err_S_ms'], Et['err_S_NE_ms'], Et['err_P_ms'] = Et.ne_sigma_ms / np.sqrt(2), Et.ne_sigma_ms / 2, \
        Et.p_band_sigma_ms / np.sqrt(2)
    Et.to_csv(f'{a.out}/sp_err_table.csv', index=False)
    Q = Q.merge(Et[['sepbin', 'ccbin', 'err_S_ms', 'err_S_NE_ms', 'err_P_ms']], on=['sepbin', 'ccbin'], how='left')
    for c_ in ('err_S', 'err_S_NE', 'err_P'):
        Q[f'{c_}_s'] = Q.pop(f'{c_}_ms') / 1e3
    Q = Q.drop(columns=['sepbin', 'ccbin'])
    Q.to_parquet(f'{a.out}/sp_pairs.parquet', index=False)

    print('note: the selection depends on the station set (pair medians and the >= 4-station rule of the physical cut); '
          'compare products of different station sets on rows that are ok in both (review H4)')
    print(f'\n== S-P product (2-8 Hz for P and S): {len(Q)} pair x station rows, {Q.groupby(["ki", "kj"]).ngroups} pairs, '
          f'{Q.sta.nunique()} stations -> {a.out}/sp_pairs.parquet')
    print(f'N and E both ok: {int(both.sum())} rows; |N - E| <= {a.ne_max_ms:.0f} ms: {int(Q.ne_agree.sum())} '
          f'({Q.ne_agree.sum() / max(1, both.sum()) * 100:.0f} %); N - E robust sigma {gS * 1e3:.1f} ms')
    rows = []
    for nm in ('sel_main', 'sel_NE', 'sel_N', 'sel_E', 'sel_Z'):
        vs = [('all', Q[nm]), ('same era', Q[nm] & Q.same_era), ('cross era', Q[nm] & ~Q.same_era)]
        if Q.hn.any():
            vs += [('same era_major', Q[nm] & Q.same_era_major), ('all, HN left out', Q[nm] & ~Q.hn),
                   ('same era, HN left out', Q[nm] & Q.same_era & ~Q.hn)]
        for era, mm in vs:
            q = Q[mm]
            rows.append(dict(selection=nm, eras=era, rows=len(q), pairs=q.groupby(['ki', 'kj']).ngroups,
                             pairs_ge5sta=int((q.groupby(['ki', 'kj']).size() >= 5).sum()), stations=q.sta.nunique()))
    print(pd.DataFrame(rows).to_string(index=False))
    cut = {cm: int((Q[f'ok_{cm}'] & ~Q[f'spok_{cm}']).sum()) for cm in ('N', 'E', 'NE', 'Z')}
    print(f'S-P outlier cut (|sp - predicted| > {SP_CUT[0]} s/km x sep + {SP_CUT[1]} s) removes rows:', cut)
    m = Q[Q.sel_main]
    d = (m.sp_NE - m.dsp_pred_s) * 1e3
    med = {}
    for s_, q in m.groupby('sta'):
        x, y = (q.sp_NE - q.dsp_pred_s)[~q.same_era] * 1e3, (q.sp_NE - q.dsp_pred_s)[q.same_era] * 1e3
        if len(x) >= 30 and len(y) >= 30:
            med[s_] = x.median() - y.median()
    print(f'sel_main: S-P minus predicted, robust sigma {rs(d):.1f} ms; cross-era minus same-era station medians (ms, '
          f'unsigned pair order): ' + ', '.join(f'{k} {v:+.1f}' for k, v in sorted(med.items(), key=lambda kv: kv[1])))
    print('\nempirical errors (ms) per separation x cc bin: S one horizontal = sigma(N - E) / sqrt 2; P proxy = '
          'sigma(2-8 minus 4-12 Hz) / sqrt 2')
    print(Et[['sep_lo', 'sep_hi', 'cc_lo', 'cc_hi', 'n_NE', 'ne_sigma_ms', 'ne_gt15', 'err_S_ms', 'err_S_NE_ms', 'n_P',
              'err_P_ms']].to_string(index=False))
    print('\nN - E robust sigma by separation (all cc >= threshold):')
    for i_ in range(len(sb) - 1):
        x = Q.ne_diff_s[both & (Q.sep_km > sb[i_]) & (Q.sep_km <= sb[i_ + 1])]
        print(f'  {sb[i_]:.2f}-{sb[i_ + 1]:.2f} km: n {len(x):6d}  sigma {rs(x) * 1e3:5.1f} ms  |N-E| > 15 ms '
              f'{(x.abs() > 0.015).mean() * 100:4.1f} %')
    # per time bin selection statistics (for matching downstream)
    rows = []
    order = [b[0] for b in TBINS]
    for nm, mm in (('sel_main', Q.sel_main), ('sel_main same era', Q.sel_main & Q.same_era)):
        for b in order:
            q = Q[mm & (Q.bin_j == b)]
            if not len(q):
                rows.append(dict(selection=nm, bin_j=b, rows=0))
                continue
            rows.append(dict(selection=nm, bin_j=b, rows=len(q), pairs=q.groupby(['ki', 'kj']).ngroups,
                             events_j=q.kj.nunique(), stations=q.sta.nunique(),
                             sta_per_pair=q.groupby(['ki', 'kj']).size().median(), sep_q25=q.sep_km.quantile(.25),
                             sep_med=q.sep_km.median(), sep_q75=q.sep_km.quantile(.75), ccP_med=q.cc_P.median(),
                             ccS_med=q.cc_S_NE.median(), same_bin_frac=(q.bin_i == q.bin_j).mean()))
    St = pd.DataFrame(rows)
    St.to_csv(f'{a.out}/sp_selection_stats.csv', index=False)
    print('\nselection statistics per time bin of the later event (match separation, cc and stations before comparing):')
    print(St.to_string(index=False))
    q = Q[Q.sel_main].drop_duplicates(['ki', 'kj'])
    X = pd.crosstab(q.bin_i, q.bin_j).reindex(index=order, columns=order, fill_value=0)
    q2 = Q[Q.sel_main & Q.same_era].drop_duplicates(['ki', 'kj'])
    X2 = pd.crosstab(q2.bin_i, q2.bin_j).reindex(index=order, columns=order, fill_value=0)
    pd.concat({'sel_main': X, 'sel_main_same_era': X2}).to_csv(f'{a.out}/sp_bin_pairs.csv')
    print('\npairs per bin of earlier (rows) x later (columns) event, sel_main:')
    print(X.to_string())
    print('same, with >= 1 same-era station:')
    print(X2.to_string())
    for nm, tq in (('M6.4', '2022-12-20 10:34'), ('M7.0', '2024-12-05 18:44'), ('doublet', '2021-12-20 20:10')):
        tq = pd.Timestamp(tq)
        st = (Q.t_i < tq) & (Q.t_j >= tq)
        vs = [('sel_main', Q.sel_main), ('sel_main same era', Q.sel_main & Q.same_era)]
        if Q.hn.any():
            vs += [('sel_main same era_major', Q.sel_main & Q.same_era_major), ('sel_main, HN left out', Q.sel_main & ~Q.hn),
                   ('sel_main same era, HN left out', Q.sel_main & Q.same_era & ~Q.hn)]
        for lab, mm in vs:
            q = Q[st & mm]
            g = q.groupby(['ki', 'kj']).size()
            print(f'pairs straddling the {nm}, {lab}: {len(g)} pairs ({int((g >= 5).sum())} with >= 5 stations), '
                  f'{len(q)} rows, {q.ki.nunique()} events before, {q.kj.nunique()} after, {q.sta.nunique()} stations')


# ----------------------------------------------------------------------------------------------------------- test
def closures(i, j, d, maxdeg=60, seed=0):
    """triplet closures d_ij + d_jk - d_ik over i < j < k with all three pairs present (neighbour lists > maxdeg are
    randomly thinned). Returns (closure values, (n, 3) row positions of the three pairs)."""
    rng = np.random.default_rng(seed)
    ix = {k: n for n, k in enumerate(zip(i.tolist(), j.tolist()))}
    nb = defaultdict(list)
    for x, y in ix:
        nb[x].append(y)
    out, rows = [], []
    for x, js in nb.items():
        js = sorted(js) if len(js) <= maxdeg else sorted(rng.choice(js, maxdeg, replace=False).tolist())
        for n_, y in enumerate(js):
            a_ = ix[(x, y)]
            for z in js[n_ + 1:]:
                b_ = ix.get((y, z))
                if b_ is not None:
                    c_ = ix[(x, z)]
                    out.append(d[a_] + d[b_] - d[c_])
                    rows.append((a_, b_, c_))
    return np.array(out), np.array(rows, int).reshape(-1, 3)


def closure_job(args):
    """per group: closure values, and per row the number of closures and of failing (> 20 ms) closures."""
    key, ki, kj, d = args
    cl, rw = closures(ki, kj, d)
    tot = np.bincount(rw.ravel(), minlength=len(d))
    fail = np.bincount(rw[np.abs(cl) > 20].ravel(), minlength=len(d))
    return key, cl, tot, fail


def closure_table(D, ok, procs, comps=None):
    """closure statistics of the selected rows per station / phase / band / comp."""
    P = D[ok]
    if comps is not None:
        P = P[P.comp.isin(comps)]
    jobs = [(k, q.ki.values, q.kj.values, q.delay_s.values * 1e3) for k, q in P.groupby(['sta', 'phase', 'band', 'comp'])]
    rows, allc = [], defaultdict(list)
    with Pool(max(1, min(procs, len(jobs)))) as p:
        for (s, ph, b, cm), cl, tot, fail in p.imap_unordered(closure_job, jobs, chunksize=4):
            if len(cl):
                allc[(ph, b, cm)].append(cl)
            inn = tot > 0
            rows.append(dict(sta=s, phase=ph, band=b, comp=cm, n_rows=len(tot), n_triplets=len(cl),
                             sigma1_ms=rs(cl) / np.sqrt(3) if len(cl) >= 10 else np.nan,
                             skip_frac=float((np.abs(cl) > 20).mean()) if len(cl) >= 10 else np.nan,
                             rows_in_triplets=int(inn.sum()), rows_mostly_failing=int((fail[inn] > 0.5 * tot[inn]).sum())))
    return pd.DataFrame(rows).sort_values(['sta', 'phase', 'band', 'comp']), allc


def fail_share(C, by=('phase', 'band', 'comp')):
    g = C.groupby(list(by))[['n_rows', 'rows_in_triplets', 'rows_mostly_failing', 'n_triplets']].sum()
    g['fail_share_pct'] = 100 * g.rows_mostly_failing / g.rows_in_triplets.clip(lower=1)
    return g


def synthetic_check():
    """known sub-sample shift through measure_one; fine_lag_mc against RD.fine_lag."""
    rng = np.random.default_rng(1)
    x = RD.bandpass(rng.standard_normal((1, 1, NS)).astype(np.float32), '2-8')[0, 0].astype(np.float64)
    x = np.nan_to_num(x)
    true = 0.2137
    f = np.fft.rfftfreq(NS, 1 / SR)
    y = np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * f * true), NS)
    w0, n = 3000, 150
    for sh, lab in ((0, 'no pre-alignment'), (20, 'pre-aligned by 0.20 s')):
        r = measure_one(x[None], y[None], w0, n, sh, int(SEARCH * SR))
        print(f'  synthetic recovery ({lab}): true {true * 1e3:.2f} ms, measured {(sh / SR + r[0]) * 1e3:.3f} ms, '
              f'cc {r[1]:.4f}, second-peak ratio {r[3]:.2f}, edge {r[4]}')
    a, b = x[w0:w0 + n], y[w0 + 21:w0 + 21 + n]
    l1, c1, _ = RD.fine_lag(a, b, FINE)
    l2, c2, _ = fine_lag_mc(a[None], b[None], FINE)
    print(f'  fine lag, this script vs sci_repeater_delays.fine_lag: {l2 * 1e3:.4f} vs {l1 * 1e3:.4f} ms, '
          f'cc {c2:.5f} vs {c1:.5f}')
    r2 = measure_one(np.vstack([x, x[::-1]]), np.vstack([y, y[::-1]]), w0, n, 0, int(SEARCH * SR))
    print(f'  two components with opposite shifts (+{true * 1e3:.0f} / -{true * 1e3:.0f} ms): cc {r2[1]:.2f}, '
          f'second-peak ratio {r2[3]:.2f} (expected: low cc, ratio near 1)')


def stage_test(a):
    pd.set_option('display.width', 220, 'display.max_rows', 500, 'display.float_format', lambda v: f'{v:.3g}')
    print('\n== synthetic check')
    synthetic_check()
    D = load_meas(a)
    Ev = pd.read_parquet(f'{a.out}/events.parquet').set_index('k')
    D['gate'], D['ok'] = selection(D, a)
    snr = np.minimum(D.snr_i, D.snr_j)
    print(f'\n== measurements: {len(D)} rows, {D.sta.nunique()} stations, {D.groupby(["ki", "kj"]).ngroups} pairs')
    print(f'gate = cc >= {a.cc_min_p} (P) / {a.cc_min_s} (S), cc_slide >= {CC_SLIDE_MIN}, second-peak ratio <= '
          f'{a.ratio_max}, no edge, window SNR >= {a.snr_min}, origins >= {CLOSE_ORIGIN:.0f} s apart; ok = gate + '
          f'physical cut (>= {a.min_sta_cut} stations)')
    g = D.assign(snr=snr).groupby(['phase', 'band', 'comp'])
    print(pd.DataFrame(dict(n=g.size(), cc_median=g.cc.median(), edge=g.edge.mean(), fine_edge=g.fine_edge.mean(),
                            ratio_gt=g.cc2_ratio.apply(lambda v: (v > a.ratio_max).mean()),
                            snr_lt=g.snr.apply(lambda v: (~(v >= a.snr_min)).mean()), gate=g.gate.mean(),
                            ok=g.ok.mean())))
    print('cross-era pairs (era_i != era_j):', f'{(D.era_i != D.era_j).mean() * 100:.1f} % of rows, '
          f'{(D.era_i != D.era_j)[D.ok].mean() * 100:.1f} % of ok rows;',
          'no epoch info:', f'{((D.era_i < 0) | (D.era_j < 0)).mean() * 100:.1f} %;',
          'rows of pairs with close origins:', int(D.close_origin.sum()))

    # 1 triplet closure
    print('\n== 1 triplet closure of the ok rows (ms): sigma1 = 1.4826 MAD / sqrt(3) = error of one measurement; '
          'skip = |closure| > 20 ms.\n   Closure is a LOWER bound: it does not see errors that belong to an event at a '
          'station (e.g. the N-vs-E offset of S).')
    C, allc = closure_table(D, D.ok.values, a.procs)
    C.to_csv(f'{a.out}/test_closure.csv', index=False)
    for k, v in sorted(allc.items()):
        v = np.concatenate(v)
        print(f'  {k[0]} {k[1]:5s} {k[2]:2s}: {len(v):8d} triplets, sigma1 {rs(v) / np.sqrt(3):6.2f} ms, '
              f'|closure| > 20 ms {(np.abs(v) > 20).mean() * 100:5.1f} %, > 5 ms {(np.abs(v) > 5).mean() * 100:5.1f} %')
    print('\nclosure-failure share = ok rows whose closures mostly (> 50 %) fail by > 20 ms / ok rows in >= 1 triplet:')
    print(fail_share(C).to_string())
    dsel = C[((C.phase == 'P') & (C.comp == 'Z')) | ((C.phase == 'S') & (C.comp == 'NE'))]
    print('rows of the kind written to dt.cc (P Z, S NE; both bands):')
    print(fail_share(dsel, by=('phase',)).to_string())
    if a.cc_min_s > 0.7:
        _, ok7 = selection(D, a, cc_min_s=0.7)
        C7, _ = closure_table(D[D.phase == 'S'], ok7[(D.phase == 'S').values], a.procs)
        print(f'for comparison, S with cc >= 0.7 instead of {a.cc_min_s} (other gates unchanged):')
        print(fail_share(C7).to_string())
    print('per station (sigma1 in ms / share of failing closures), phase band comp in columns:')
    C['key'] = C.phase + ' ' + C.band + ' ' + C.comp
    C['val'] = [f'{x:.1f}/{y:.2f}' if np.isfinite(x) else '-' for x, y in zip(C.sigma1_ms, C.skip_frac)]
    print(C.pivot(index='sta', columns='key', values='val').fillna('-').to_string())
    st = C.groupby('sta')[['rows_in_triplets', 'rows_mostly_failing']].sum()
    st['pct'] = 100 * st.rows_mostly_failing / st.rows_in_triplets.clip(lower=1)
    print('stations with closure-failure share > 5 %:', ', '.join(f'{s} {v:.0f} %' for s, v in st.pct[st.pct > 5].items())
          or 'none')

    # 2 N vs E, band to band
    print('\n== 2 agreement between components and bands (both ok; difference of delay, ms)')
    key = ['ki', 'kj', 'sta']
    rows = []
    P = D[D.ok]

    def cmp(A, B, label):
        m = A.merge(B, on=key, suffixes=('_a', '_b'))
        d = (m.delay_s_a - m.delay_s_b).values * 1e3
        if len(d):
            rows.append(dict(test=label, n=len(d), median_ms=np.median(d), sigma_ms=rs(d),
                             frac_gt5=(np.abs(d) > 5).mean(), frac_gt20=(np.abs(d) > 20).mean()))
    for b in WIN['S'][2]:
        cmp(P[(P.phase == 'S') & (P.comp == 'N') & (P.band == b)], P[(P.phase == 'S') & (P.comp == 'E') & (P.band == b)],
            f'S N - E, {b} Hz')
    cmp(P[(P.phase == 'P') & (P.band == '2-8')], P[(P.phase == 'P') & (P.band == '4-12')], 'P Z, 2-8 - 4-12 Hz')
    for cm in ('NE', 'N', 'E', 'Z'):
        cmp(P[(P.phase == 'S') & (P.comp == cm) & (P.band == '1-4')], P[(P.phase == 'S') & (P.comp == cm) & (P.band == '2-8')],
            f'S {cm}, 1-4 - 2-8 Hz')
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]
    for lo, hi in zip(bins[:-1], bins[1:]):
        q = P[(P.phase == 'S') & (P.band == '2-8') & (P.sep_km > lo) & (P.sep_km <= hi)]
        cmp(q[q.comp == 'N'], q[q.comp == 'E'], f'S N - E, 2-8 Hz, separation {lo}-{hi} km')
    q = P[(P.phase == 'S') & (P.band == '2-8') & (P.cc >= 0.9)]
    cmp(q[q.comp == 'N'], q[q.comp == 'E'], 'S N - E, 2-8 Hz, cc >= 0.9')
    A = pd.DataFrame(rows)
    A.to_csv(f'{a.out}/test_agreement.csv', index=False)
    print(A.to_string(index=False))

    # 3 reproduction of the repeater delays
    print('\n== 3 reproduction of repeater_delays/direct.parquet (this - direct, ms; direct cc >= 0.9, not edge; this: gate)')
    if os.path.exists(DIRECT):
        Q = pd.read_parquet(DIRECT, columns=['i', 'j', 'sta', 'comp', 'phase', 'band', 'delay_ms', 'cc', 'edge'])
        Q = Q[Q.i.isin(Ev.index) & Q.j.isin(Ev.index) & Q.sta.isin(D.sta.unique())]
        npair = Q.groupby(['i', 'j']).ngroups
        Q = Q[(Q.cc >= 0.9) & ~Q.edge]
        Q['comp'] = Q.comp.map({0: 'Z', 1: 'N', 2: 'E'})
        m = Q.rename(columns={'i': 'ki', 'j': 'kj', 'cc': 'cc_direct'}).merge(
            D, on=['ki', 'kj', 'sta', 'comp', 'phase', 'band'])
        print(f'repeater pairs with both events in the set (these stations): {npair}; within {a.max_sep} km and measured '
              f'here: {m.groupby(["ki", "kj"]).ngroups}; common rows {len(m)}, of which gate here {int(m.gate.sum())} '
              f'({m.gate.mean() * 100:.0f} %), ok {int(m.ok.sum())} ({m.ok.mean() * 100:.0f} %)')
        m = m[m.gate]
        m['d'] = m.delay_s * 1e3 - m.delay_ms
        rows = []
        for (ph, b, cm), q in m.groupby(['phase', 'band', 'comp']):
            rows.append(dict(phase=ph, band=b, comp=cm, n=len(q), median_ms=q.d.median(), sigma_ms=rs(q.d),
                             within_2ms=(q.d.abs() <= 2).mean(), within_5ms=(q.d.abs() <= 5).mean(),
                             gt20ms=(q.d.abs() > 20).mean()))
        Rr = pd.DataFrame(rows)
        Rr.to_csv(f'{a.out}/test_repro_direct.csv', index=False)
        print(Rr.to_string(index=False))
    else:
        print('direct.parquet not found')

    # 4 pass rate vs separation and year
    print('\n== 4 pass rate (ok) vs separation and vs year of the later event (P: Z 2-8 Hz; S: NE or Z, 2-8 Hz)')
    B = D[(D.band == '2-8') & (((D.phase == 'P') & (D.comp == 'Z')) | ((D.phase == 'S') & D.comp.isin(['NE', 'Z'])))].copy()
    B['sepbin'] = pd.cut(B.sep_km, [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 99])
    B['year'] = pd.to_datetime(Ev.time.reindex(B.kj).values, utc=True).year
    for colname, f in (('sepbin', 'test_passrate_sep.csv'), ('year', 'test_passrate_year.csv')):
        g = B.groupby([colname, 'phase'], observed=True)
        t = pd.DataFrame(dict(n=g.size(), gate=g.gate.mean(), ok=g.ok.mean(), cc_median=g.cc.median())).unstack('phase')
        if colname == 'year':
            t[('stations', '')] = B.groupby('year').sta.nunique()
            t[('stations_ok', '')] = B[B.ok].groupby('year').sta.nunique()
        t.to_csv(f'{a.out}/{f}')
        print(t.to_string(), '\n')
    G = best_per_phase(D, D.ok.values)
    w = G.pivot_table(index=['ki', 'kj', 'sta'], columns='phase', values='cc', aggfunc='first')
    for ph in ('P', 'S'):
        if ph not in w:
            w[ph] = np.nan
    nb = w.dropna().groupby(level=[0, 1]).size()
    print(f'pairs measured {D.groupby(["ki", "kj"]).ngroups}; with P and S (NE) ok at >= 1 station: {len(nb)}; at >= 4: '
          f'{int((nb >= 4).sum())}; at >= 8: {int((nb >= 8).sum())}')

    # 5 pre-alignment
    print('\n== 5 per-station pre-alignment terms o (s)')
    Pr = pd.read_parquet(f'{a.out}/prealign.parquet')
    Pr['year'] = pd.to_datetime(Ev.time.reindex(Pr.k).values, utc=True).year
    print(f'events x stations {len(Pr)}; in a pre-alignment group {(Pr.group > 0).mean() * 100:.0f} %; |o| median '
          f'{Pr.o_s[Pr.group > 0].abs().median() * 1e3:.0f} ms, 95 % {Pr.o_s[Pr.group > 0].abs().quantile(.95) * 1e3:.0f} ms')
    big = Pr[Pr.o_s.abs() > 0.5].groupby(['sta', 'year']).o_s.agg(['size', 'median', 'min', 'max'])
    big = big[big['size'] >= 3]
    print('station x year with >= 3 events of |o| > 0.5 s:')
    print(big.to_string() if len(big) else '  none')
    miss = Pr[(Pr.group == 0) & (Pr.n_edge >= 2) & (Pr.n_edge >= 0.5 * Pr.n_coarse)]
    print(f'events possibly > {COARSE["maxlag"]:.0f} s off at a station (no group; >= 2 and >= half of their coarse lags '
          f'at the search edge with cc >= {COARSE["cc_min"]}): {len(miss)}')
    if len(miss):
        print(miss.groupby(['sta', 'year']).size().rename('events').to_frame().T.to_string())
    f = f'{a.out}/stations.csv'
    if os.path.exists(f):
        S = pd.read_csv(f)
        print('\nstation statics (s):')
        print(S.drop(columns=['static_group_dev']).to_string(index=False))
        dv = S[S.static_group_dev.fillna('') != '']
        print(f'groups (>= {STACK["group_n"]} events) whose half-rise differs by > {STACK["group_dev"]} s from the station static:')
        for r in dv.itertuples():
            print(f'  {r.sta}: {r.static_group_dev}')
        if not len(dv):
            print('  none')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['measure', 'dtcc', 'sp', 'test', 'all'])
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--stations', nargs='*')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--max-sep', type=float, default=1.5)
    ap.add_argument('--cc-min-p', type=float, default=0.8)
    ap.add_argument('--cc-min-s', type=float, default=0.8)
    ap.add_argument('--ratio-max', type=float, default=0.8)
    ap.add_argument('--snr-min', type=float, default=3.0)
    ap.add_argument('--min-sta-cut', type=int, default=4)
    ap.add_argument('--min-obs', type=int, default=4)
    ap.add_argument('--ne-max-ms', type=float, default=15.0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--pred', choices=['hypodd', 'catalogue'], default='hypodd',
                    help='prediction used by the physical cut and the S-P cut (hypodd = dpred_hdd_s, review H3)')
    ap.add_argument('--rays56', default=RAYS56, help='rays_summary.parquet with hypoDD-location times of the base stations')
    ap.add_argument('--extra', help='directory with an extra station set (arrays/, snr.npz, tt.npz; see load_extra)')
    a = ap.parse_args()
    if os.environ.get('OMP_NUM_THREADS') != '1':
        print('warning: set OMP_NUM_THREADS=1 (shared machine; one process per station)', flush=True)
    if a.stage in ('measure', 'all'):
        stage_measure(a)
    if a.stage in ('dtcc', 'all'):
        stage_dtcc(a)
    if a.stage in ('sp', 'all'):
        stage_sp(a)
    if a.stage in ('test', 'all'):
        stage_test(a)


if __name__ == '__main__':
    main()
