"""Station / source separation of repeater coda dv/v near the 2022 M6.4 Ferndale fault
(plan plans/ferndale_coda_srcrcv_plan.md + Fable plan review plans/ferndale_coda_srcrcv_review.md, 2026-12-02; user: 'use repeating
earthquakes').

Data (as scripts/sci_steps_allquakes.py): data/sci/repeater_coda_all/station_fit.parquet, band 2-4 Hz, var c8, sep < 100 m, both
events in the same fixed_90 family, finite dvv; stations with >= 20 rows; data sd sqrt(se^2 + (S0 sfac(sep))^2), Huber IRLS (5 it).
Model (one joint fit, all stations, all families; review item 2: NO free common term in the fit):
  d_{ij,s} = [R_s(tj) - R_s(ti)] + [F_g(tj) - F_g(ti)] + noise
  R_s(t) per station exactly as steps8: monthly nodes, random walk SRW 0.008 %/sqrt(quarter), soft mean-zero level row, free steps at
         the 8 quake times (EQ list of steps8).  C(t) is computed AFTERWARDS as a description only: data-weighted station mean of the
         R_s increments and steps (weight = station rows whose interval covers the node interval / spans the step).
  F_g(t) source term of a family group (relative to the data-weighted reference families at the same stations; review item 3):
         steps at the 2021-12 doublet, 2022-12 M6.4, 2024 M7.0; healing a_g log10(1 + (t - T64)/1 d), t > T64; linear trend
         2014-01-01..T64 (%/yr; families with >= 2 distinct pre-M6.4 events). A component is FITTED ONLY IF IT PASSES THE GATE
         (steps8 gate on distinct pairs: >= 5 exclusive pairs, >= 3 pre and >= 3 post distinct events, >= 2 families; healing:
         >= 5 pairs with both events after T64 from >= 2 families; trend: >= 5 pairs inside 2014..T64 spanning >= 1 yr from >= 2
         families); otherwise 'not measurable' (NaN). Tiny 1e-3 ridge on source/step columns (numerical only).
  Groups (fault coordinates of scripts/poster_ferndale_fault_slip.py, family median of cc-v2 hypoDD positions where relocated, else
         catalogue): box x -15..45, y -10..8, 12-28 km: on_E (|y| <= 3, x >= 25, Fortuna end), on_W (|y| <= 3, x < 25), south (y < -3),
         north (y > 3); 'buffer' = families outside the box within 8 km of it horizontally (fault coordinates) and 8-32 km depth: own
         source terms, never reference, never in the label pool (review item 4). 8 km, not 12: at 10-12 km the buffer would take
         the Cape families (9500 of 23500 rows; 15 of the 36 families with exclusive M7.0 pairs) -> variant buf12. Every other family = reference ('').
         config 'pooled': on = on_E + on_W (Q1, Q2); 'split': on_E / on_W separately (healing; Fortuna step fails the gate).
Configs of the main fit: pooled (raw F), pooled_heal0 (a_on fixed 0), pooled_healSP (a_on fixed at the S-P-implied +0.015 %/decade),
  pooled_dcov (review item 3a: source-side M7.0 step covariate b * log10(max(r, 10 km)/60 km) for ALL families, r = epicentral
  distance of the family to the M7.0; F_on is then the Ferndale residual from the distance trend), split,
  stanf (on:s_M7.0 split into stations < 60 km / >= 60 km from the on-fault centroid), stasta (on:s_M7.0 per station, for the
  chi2 homogeneity and the trend with station distance; review item 8), famdev (split + per-family deviation columns, ridge sd 0.02 %
  towards the group value; shrinkage = posterior sd / prior sd, > 0.7 -> 'not interpretable'; review item 12).
Two-stage check (item 9): R_s from the reference families alone, held fixed, then F (pooled grouping) from the box + buffer rows
  (rows whose station has no reference step column at a spanned quake are dropped).
Quantities: Q1 'on:s_M7.0' (pooled; primary; raw and distance-corrected; with a_on free / 0 / S-P value); Q2 'on:heal' (only a
  source-LOCAL healing; a healing common to all sources lives in R_s); Q3 'south:s_M6.4' (limit only / not measurable);
  Q4 'south:trend' (expected not measurable).
Errors (item 10): delete-one-family jackknife over the box families (leave-one-out values saved), delete-20 %-of-box-events
  jackknife, delete-20 %-of-reference-families jackknife; sd = max of the three; Gaussian posterior sd as a check; posterior
  correlation of on:s_M7.0 with on:heal (formal and from the family jackknife).
Tests (item 11): PRIMARY: random family-label test (pooled raw config): as many reference families straddling the M7.0 as on-fault
  families pass it, matched on (pre, post) distinct-event class (capped at 3) and on epicentral distance to the M7.0 (|dr| <= 15 km,
  widened to 30 km if empty), become group 'lab' (removed from the reference); statistic lab:s_M7.0.
  Random-date null (pooled): dates as steps8 (one per NBIN-d bin, 2010-01..2026-06, > 120 d from any quake); the same model (real
  steps, real F terms incl. the M7.0 step and a_g kept) + one extra step time tr in every R_s and every source group; a group's value
  is used when its s_null column passes the gate; usable dates counted and printed before the fits; < 15 dates -> descriptive.
Synthetic (item 6), each on the real data + injection ('real': fit(d + inj) - fit(d)) and on NSYN noise realisations ('noise':
  prediction of the main fit + N(0, sd) + inj, minus the main-fit value), configs pooled / pooled_heal0 / pooled_dcov; reading in %:
  a_src_step   -0.03 % M7.0 step in the on-fault families only (code check: unpenalised column);
  b_ref_near   -0.03 % M7.0 step in the REFERENCE families < 30 km from the M7.0 epicentre, all their rows (gauge confound);
  b2_regional  M7.0 step decaying with distance from the M7.0 epicentre, mean of source and station value,
               A(r) = -0.16 % for r <= 50 km, -0.16 exp(-(r - 50)/53.8) beyond (-0.03 % at 140 km; noise-like shape);
  c_src_ramp   gradual -0.03 % over the year after the M7.0 in the on-fault families -> apparent step;
  d_heal_only  S-P-scaled healing +0.015 %/decade in the on-fault families, no step -> apparent M7.0 step.
Variants (pooled + formal sd + delete-one-family jackknife): sep150, srw0.25, srw4, c15, b12 (1-2 Hz band, report only),
  y2 / y4 (|y| boundary 2 / 4 km), x23 / x27 (Fortuna boundary), near70 (stations < 70 km from the on-fault centroid),
  ref40_90 (distance-matched reference: reference families 40-90 km from the M7.0 epicentre only; item 3b), buf12 (12 km buffer).
Outputs (OUT, default data/sci/ferndale_coda_srcrcv/): fits.csv, jk.csv (all jackknife draws), family_terms.csv, null.csv
  (random dates + label draws), synth.csv, C_R_series.csv, stations.csv (per-station M7.0 source step), twostage.csv,
  families.csv (group table incl. boundary-variant switches).
Code-review fixes (plans/ferndale_coda_srcrcv_code_review.md, 2026-12-02): (1) real source components are gated on the quake
  times only (same component set in every null fit; only s_null is gated against QT + tr); null dates restricted to the declared
  windows 2023-04..2024-08 and 2025-04..2026-06; the random-date null is DESCRIPTIVE only (one window, shared events; its trend
  is printed). (2) label test: pool diversity printed; label draws rerun on data + b2_regional, + d_heal_only, + e_heal_exp1 and for
  pooled_heal0 (labels' healing also fixed 0); label mean evaluated at the on-fault median distance (regression within draws); z
  also with the on-fault sd in quadrature -> label_summary.csv. The label test measures family-to-family scatter of the M7.0 step
  at ~50 km, NOT the distance effect (covered by dcov, ref40_90, b2). (3) A_SP = +0.015 %/decade is an UPPER bound (slope-based
  dv/v with per-station intercepts is insensitive to a compact near-source change); pooled_healLo uses A_LO = +0.005.
  (4) synthetic e_heal_expTAU: exponential recovery +0.03 % with tau 0.5 / 1 / 2 yr in the on-fault families. (5) event
  jackknife also for the variants (famjk over all 77 box families: ~9 % conservative). (6) per-station chi2 / slope with formal
  sds: descriptive only. (7) syn_*_noise_se = sd / sqrt(NSYN).
Usage: python -I scripts/sci_fd_coda_srcrcv.py [--smoke] [--out DIR] [--nproc 24] [--njk 40] [--nlabel 200] [--nsyn 20]
       [--variants sep150,srw0.25,...]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402
from multiprocessing import Pool  # noqa: E402

R0 = '/home/seismic/LFE'; DATA = f'{R0}/data/sci/repeater_coda_all'
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true'); ap.add_argument('--out', default=None)
ap.add_argument('--nproc', type=int, default=24); ap.add_argument('--njk', type=int, default=40)
ap.add_argument('--nlabel', type=int, default=200); ap.add_argument('--nsyn', type=int, default=20)
ap.add_argument('--nullbin', type=int, default=30)
ap.add_argument('--variants', default='sep150,srw0.25,srw4,c15,b12,y2,y4,x23,x27,near70,ref40_90,buf12')
ARGS = ap.parse_args()
if ARGS.smoke:
    ARGS.njk, ARGS.nlabel, ARGS.nsyn = 3, 6, 2
OUT = ARGS.out or (f'{R0}/data/sci/ferndale_coda_srcrcv/smoke' if ARGS.smoke else f'{R0}/data/sci/ferndale_coda_srcrcv')
os.makedirs(OUT, exist_ok=True)
NPROC = min(ARGS.nproc, 24)

# ---------------------------------------------------------------- constants (as scripts/sci_steps_allquakes.py)
SRW0 = 0.008; S0 = 0.03; MINROWS = 20; SYN = -0.03; RIDGE = 1e-3; DEVSD = 0.02; A_SP = 0.015; A_LO = 0.005   # A_SP = UPPER bound (code review fix 3)
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])  # noqa: E731
EQ = [('2010-01 M6.5', '2010-01-10 00:27:39'), ('2014 M6.8', '2014-03-10 05:18:13'), ('2015 M5.7', '2015-01-28 21:08:54'),
      ('2019 M5.6', '2019-06-23 03:53:03'), ('2020-03 M5.8+5.2', '2020-03-09 02:59:09'), ('2021-12 M6.2+5.7', '2021-12-20 20:10:20'),
      ('2022-12 M6.4+5.4', '2022-12-20 10:34:25'), ('2024 M7.0', '2024-12-05 18:44:21')]       # copied from sci_steps_allquakes.py
QN = [e[0] for e in EQ]; QT = pd.to_datetime([e[1] for e in EQ]).values; NQ = len(QN)
T64 = QT[6]; T70 = QT[7]; TR0 = np.datetime64('2014-01-01'); EPI70 = (40.374, -125.022)
TRYR = (T64 - TR0) / np.timedelta64(1, 'D') / 365.25
SRC_STEPS = {'s_doublet': QT[5], 's_M6.4': QT[6], 's_M7.0': QT[7]}
COMPS = ['s_doublet', 's_M6.4', 's_M7.0', 'heal', 'trend']
DEVW = {'s_doublet': 1 / DEVSD, 's_M6.4': 1 / DEVSD, 's_M7.0': 1 / DEVSD, 'heal': 1 / DEVSD, 'trend': TRYR / DEVSD}
nodes = pd.date_range('2008-01-01', '2027-01-01', freq='MS').values; K = len(nodes)
XN = (nodes - nodes[0]) / np.timedelta64(1, 'D')
YR = np.timedelta64(365, 'D')

C = pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv'); TT = pd.to_datetime(C.Time).values
FAMC = C.fixed_90.values


def dist_km(lat, lon, la2, lo2): return 111.2 * np.hypot(np.asarray(lat) - la2, (np.asarray(lon) - lo2) * np.cos(np.radians(40.3)))


# ---------------------------------------------------------------- fault coordinates, family groups, stations
sys.path.insert(0, f'{R0}/scripts'); _argv = sys.argv; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
sys.argv = _argv
_R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv').set_index('id')
_C = C[C.fixed_90 >= 0].copy()
_C['lat'] = _C.EventID.map(_R.lat).fillna(_C.Latitude); _C['lon'] = _C.EventID.map(_R.lon).fillna(_C.Longitude)
_C['z'] = _C.EventID.map(_R.depth).fillna(_C.depth); _C['x'], _C['y'] = xy(_C.lat.values, _C.lon.values)
_C['reloc'] = _C.EventID.isin(_R.index)
FPOS = _C.groupby('fixed_90').agg(n_ev=('x', 'size'), x=('x', 'median'), y=('y', 'median'), z=('z', 'median'),
                                  lat=('lat', 'median'), lon=('lon', 'median'), frac_reloc=('reloc', 'mean'))
FPOS['r70'] = dist_km(FPOS.lat, FPOS.lon, *EPI70)


def assign_groups(yon=3.0, xE=25.0, bufw=8.0):
    box = FPOS.x.between(-15, 45) & FPOS.y.between(-10, 8) & FPOS.z.between(12, 28)
    dh = np.hypot(np.maximum(np.maximum(-15 - FPOS.x, FPOS.x - 45), 0), np.maximum(np.maximum(-10 - FPOS.y, FPOS.y - 8), 0))
    buf = ~box & (dh <= bufw) & FPOS.z.between(8, 32)
    g = np.where(box, np.where(FPOS.y.abs() <= yon, np.where(FPOS.x >= xE, 'on_E', 'on_W'),
                               np.where(FPOS.y < -yon, 'south', 'north')), np.where(buf, 'buffer', ''))
    return pd.Series(g, index=FPOS.index)


GRP_MAIN = assign_groups()
POOL = {'on_E': 'on', 'on_W': 'on'}
_st = pd.concat([pd.read_csv(f'{R0}/data/stations/{f}', sep='|', comment=None) for f in ('sta_ncedc.txt', 'sta_iris.txt', 'sta_ncedc_wide.txt', 'sta_iris_wide.txt')])
_st.columns = [c.strip('# ').strip() for c in _st.columns]
_st['code'] = _st.Network.str.strip() + '.' + _st.Station.str.strip()
STA = _st.drop_duplicates('code').set_index('code')[['Latitude', 'Longitude']]


def load(var='c8', sepmax=100.0, band='2-4', grpmap=None, sta_maxdist=None, refwin=None):
    grpmap = GRP_MAIN if grpmap is None else grpmap
    S = pd.read_parquet(f'{DATA}/station_fit.parquet')
    S = S[(S.band == band) & (S['var'] == var) & (S.sep < sepmax) & np.isfinite(S.dvv)].copy()
    S['fam'] = FAMC[S.i]; S = S[(S.fam >= 0) & (FAMC[S.j] == S.fam)]
    S['grp0'] = grpmap.reindex(S.fam).fillna('').to_numpy()
    if refwin is not None:                                                     # distance-matched reference (item 3b)
        r = FPOS.r70.reindex(S.fam).to_numpy(); S = S[(S.grp0 != '') | ((r >= refwin[0]) & (r <= refwin[1]))]
    if sta_maxdist is not None:
        S = S[S.sta.map(lambda s: STA_DON.get(s, 1e9)) < sta_maxdist]
    cnt = S.groupby('sta').size(); S = S[S.sta.isin(cnt[cnt >= MINROWS].index)].reset_index(drop=True)
    stas = np.array(sorted(S.sta.unique()))
    D = dict(i=S.i.to_numpy(), j=S.j.to_numpy(), d=S.dvv.to_numpy(), se=S.dvv_se.to_numpy(), sep=S.sep.to_numpy(),
             fam=S.fam.to_numpy(), sidx=np.searchsorted(stas, S.sta.to_numpy()), stas=stas, grp0=S.grp0.to_numpy().astype(object))
    D['sig'] = np.sqrt(D['se'] ** 2 + (S0 * sfac(D['sep'])) ** 2)
    ev = pd.DataFrame(dict(ev=np.r_[D['i'], D['j']], fam=np.r_[D['fam'], D['fam']])).drop_duplicates('ev')
    npre = ev[TT[ev.ev.values] < T64].groupby('fam').size()
    D['trend_ok'] = npre.reindex(D['fam']).fillna(0).to_numpy() >= 2
    D['r70'] = FPOS.r70.reindex(D['fam']).to_numpy()
    return D


def subset(D, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and k != 'stas' and len(v) == len(D['d']) else v) for k, v in D.items()}


# on-fault centroid and station distances
_on = FPOS[GRP_MAIN.isin(['on_E', 'on_W'])]
ONC = (_on.lat.median(), _on.lon.median())
STA_DON = {s: float(dist_km(STA.Latitude[s], STA.Longitude[s], *ONC)) for s in STA.index}
STA_D70 = {s: float(dist_km(STA.Latitude[s], STA.Longitude[s], *EPI70)) for s in STA.index}
STA_AZ = {s: float(np.degrees(np.arctan2((STA.Longitude[s] - ONC[1]) * np.cos(np.radians(40.5)), STA.Latitude[s] - ONC[0])) % 360)
          for s in STA.index}


# ---------------------------------------------------------------- columns
def interp_row(t):
    x = (t - nodes[0]) / np.timedelta64(1, 'D'); k = np.clip(np.searchsorted(XN, x) - 1, 0, K - 2)
    return k, (x - XN[k]) / (XN[k + 1] - XN[k])


def hcol(i, j, tq): return (TT[j] > tq).astype(float) - (TT[i] > tq).astype(float)


def healf(t): return np.log10(1 + np.clip((t - T64) / np.timedelta64(1, 'D'), 0, None))


def trendf(t): return (np.clip(t, TR0, T64) - TR0) / np.timedelta64(1, 'D') / 365.25


def ramp(i, j, t0, t1, amp=SYN):
    f = lambda t: amp * np.clip((t - t0) / (t1 - t0), 0, 1)  # noqa: E731
    return f(TT[j]) - f(TT[i])


def comp_col(D, comp, tr=None):
    i, j = D['i'], D['j']
    if comp in SRC_STEPS: return hcol(i, j, SRC_STEPS[comp])
    if comp == 's_null': return hcol(i, j, tr)
    if comp == 'heal': return healf(TT[j]) - healf(TT[i])
    if comp == 'trend': return (trendf(TT[j]) - trendf(TT[i])) * D['trend_ok']
    raise ValueError(comp)


def gate_counts(D, gm, comp, qt):
    """distinct-pair counts behind a source component of rows gm; qt = all step times of the model (for exclusivity)"""
    i, j = D['i'], D['j']; ti, tj = TT[i], TT[j]
    if comp.startswith('s_'):
        tq = SRC_STEPS.get(comp, qt[-1] if comp == 's_null' else None)
        span = np.array([(ti < q) & (tj > q) for q in qt]); k = np.where(qt == tq)[0][0]
        sel = gm & span[k] & (span.sum(0) == 1)
    elif comp == 'heal': sel = gm & (ti > T64)
    elif comp == 'trend': sel = gm & D['trend_ok'] & (ti >= TR0) & (tj < T64) & ((tj - ti) >= YR)
    else: raise ValueError(comp)
    P = pd.DataFrame(dict(i=i[sel], j=j[sel], f=D['fam'][sel])).drop_duplicates(['i', 'j'])
    c = dict(n_excl=len(P), n_pre=P.i.nunique(), n_post=P.j.nunique(), n_fam=P.f.nunique(), n_rows=int(sel.sum()),
             n_sta=len(np.unique(D['sidx'][sel])))
    c['ok'] = bool((c['n_excl'] >= 5) & (c['n_pre'] >= 3) & (c['n_post'] >= 3) & (c['n_fam'] >= 2)) if comp.startswith('s_') \
        else bool((c['n_excl'] >= 5) & (c['n_fam'] >= 2))
    return c


class Model:
    """grp: per-row source-group label ('' = reference); tr: extra step time (random-date null); famdev: per-family deviation
    columns; dcov: M7.0 source-step distance covariate for all families; heal_fix {group: a}: healing fixed (offset, no column);
    stasplit (param, labels per station index): split that source column by station label."""
    def __init__(self, D, grp, srw=SRW0, tr=None, famdev=False, dcov=False, heal_fix=None, stasplit=None):
        self.D, self.grp, self.tr = D, grp, tr; heal_fix = heal_fix or {}
        qt = np.r_[QT, tr] if tr is not None else QT; nq = len(qt); self.nq = nq; self.qt = qt
        i, j, sidx = D['i'], D['j'], D['sidx']; n = len(i); S = len(D['stas']); r = np.arange(n)
        blk = K + nq; self.blk = blk; base = blk * S; self.base = base; self.S = S
        ki, wi = interp_row(TT[i]); kj, wj = interp_row(TT[j])
        H = np.array([hcol(i, j, tq) for tq in qt])
        off = blk * sidx; rows = [r] * 4; cols = [off + kj, off + kj + 1, off + ki, off + ki + 1]; vals = [1 - wj, wj, -(1 - wi), -wi]
        for q in range(nq):
            m = H[q] != 0; rows.append(r[m]); cols.append(off[m] + K + q); vals.append(H[q][m])
        names = []
        for s in D['stas']: names += [f'{s}:node{k}' for k in range(K)] + [f'{s}:{QN[q] if q < NQ else "null"}' for q in range(nq)]
        groups = [g for g in sorted(set(grp)) if g]; comps = COMPS + (['s_null'] if tr is not None else [])
        ccache = {c: comp_col(D, c, tr) for c in comps}; ridge = {}; nc = base; self.gates = {}
        self.offset = np.zeros(n)

        def addcol(v, nm, rw=None):
            nonlocal nc
            m = v != 0; rows.append(r[m]); cols.append(np.full(m.sum(), nc)); vals.append(v[m]); names.append(nm)
            if rw is not None: ridge[nc] = rw
            nc += 1
        for g in groups:
            gm = grp == g
            for c in comps:
                gc = gate_counts(D, gm, c, qt if c == 's_null' else QT); self.gates[f'{g}:{c}'] = gc   # real comps gated on QT only (fix 1)
                if c == 'heal' and g in heal_fix:
                    self.offset += heal_fix[g] * ccache[c] * gm; gc['fixed'] = heal_fix[g]; continue
                if not gc['ok']: continue
                if stasplit is not None and f'{g}:{c}' == stasplit[0]:
                    lab = stasplit[1]
                    for L in sorted(set(lab[np.unique(sidx[gm])])):
                        addcol(ccache[c] * gm * (lab[sidx] == L), f'{g}:{c}@{L}')
                    continue
                addcol(ccache[c] * gm, f'{g}:{c}')
                if famdev:
                    for f in np.unique(D['fam'][gm]): addcol(ccache[c] * (D['fam'] == f), f'dev{f}:{c}', DEVW[c])
        if dcov:
            feat = np.log10(np.maximum(D['r70'], 10.0) / 60.0); addcol(ccache['s_M7.0'] * feat, 'dcov:s_M7.0')
        self.A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, nc))
        self.AT = self.A.T.tocsr(); self.names = np.array(names); self.nc = nc
        self.col = {nm: k for k, nm in enumerate(names)}
        self.isnode = np.zeros(nc, bool)
        for b in range(S): self.isnode[b * blk:b * blk + K] = True
        pr, pc, pv = [], [], []; w = 1 / (srw * np.sqrt(1 / 3)); row = 0
        for b in range(S):                                                       # random walk + soft level row per station
            o = b * blk; kk = np.arange(K - 1)
            pr += [row + kk, row + kk]; pc += [o + kk, o + kk + 1]; pv += [np.full(K - 1, -w), np.full(K - 1, w)]; row += K - 1
            pr.append(np.full(K, row)); pc.append(o + np.arange(K)); pv.append(np.full(K, 100 / K)); row += 1
        nn = np.where(~self.isnode)[0]; rw = np.array([ridge.get(c, RIDGE) for c in nn])
        pr.append(row + np.arange(len(nn))); pc.append(nn); pv.append(rw); row += len(nn)
        P = sp.csr_matrix((np.concatenate(pv), (np.concatenate(pr), np.concatenate(pc))), shape=(row, nc))
        self.PtP = (P.T @ P).tocsr()

    def fit(self, d=None, mult=None, it=5, cov_cols=None):
        """Huber IRLS; full parameter vector (NaN where no data); formal covariance of cov_cols (names) if asked"""
        D = self.D; d = (D['d'] if d is None else d) - self.offset; n = len(d)
        mult = np.ones(n) if mult is None else mult
        keep = self.isnode | ((abs(self.AT) @ (mult > 0).astype(float)) > 0); idx = np.where(keep)[0]
        A = self.A[:, idx]; AT = self.AT[idx]; PtP = self.PtP[idx][:, idx]
        hub = np.ones(n); sm = np.sqrt(mult)
        for _ in range(it):
            W2 = (sm * hub / D['sig']) ** 2
            lu = splu(((AT @ sp.diags(W2) @ A) + PtP).tocsc())
            m = lu.solve(AT @ (W2 * d))
            res = np.abs(d - A @ m) / D['sig']; hub = np.where(res < 1.5, 1, np.sqrt(1.5 / np.maximum(res, 1e-12)))
        out = np.full(self.nc, np.nan); out[idx] = m; self.last_hub = hub; cov = None
        if cov_cols is not None:
            pos = {c: k for k, c in enumerate(idx)}
            want = [nm for nm in cov_cols if nm in self.col and self.col[nm] in pos]
            cov = pd.DataFrame(np.nan, index=cov_cols, columns=cov_cols)
            if want:
                E = np.zeros((len(idx), len(want)))
                for k, nm in enumerate(want): E[pos[self.col[nm]], k] = 1
                X = lu.solve(E); cov.loc[want, want] = E.T @ X
        return out, cov

    def get(self, m, nm): return m[self.col[nm]] if nm in self.col else np.nan

    def pred(self, m, src=True):
        mm = np.nan_to_num(m.copy())
        if not src: mm[self.base:] = 0
        return self.A @ mm + (self.offset if src else 0)


# ---------------------------------------------------------------- helpers
def grp_for(D, cfg, label_fams=None):
    g = D['grp0'].copy()
    if cfg.startswith('pooled') or cfg in ('stanf', 'stasta'): g = np.array([POOL.get(x, x) for x in g], dtype=object)
    if label_fams is not None: g[np.isin(D['fam'], label_fams)] = 'lab'
    return g


def make_model(D, cfg, srw, **kw):
    g = grp_for(D, cfg, kw.pop('label_fams', None)); o = dict(srw=srw)
    if cfg == 'pooled_heal0': o['heal_fix'] = {'on': 0.0, 'lab': 0.0}
    if cfg == 'pooled_healSP': o['heal_fix'] = {'on': A_SP}
    if cfg == 'pooled_healLo': o['heal_fix'] = {'on': A_LO}
    if cfg == 'pooled_dcov': o['dcov'] = True
    if cfg == 'famdev': o['famdev'] = True
    if cfg == 'stanf': o['stasplit'] = ('on:s_M7.0', np.array(['near' if STA_DON[s] < 60 else 'far' for s in D['stas']]))
    if cfg == 'stasta': o['stasplit'] = ('on:s_M7.0', np.array(list(D['stas'])))
    o.update(kw); return Model(D, g, **o)


def src_params(M): return [nm for nm in M.names[M.base:] if not nm.startswith('dev')]


def jk_sd(B, fac):
    B = np.asarray(B, float); B = B[np.isfinite(B)]
    return np.sqrt(fac * np.mean((B - B.mean()) ** 2)) if len(B) > 1 else np.nan


def dates_null():
    rng = np.random.default_rng(7); lo, hi = np.datetime64('2010-01-01'), np.datetime64('2026-06-01'); out = []
    for e in np.arange(lo, hi, np.timedelta64(ARGS.nullbin, 'D')):
        tr = e + np.timedelta64(int(rng.uniform(0, ARGS.nullbin)), 'D')
        if tr < hi and not (np.abs((QT - tr) / np.timedelta64(1, 'D')) < 120).any(): out.append(tr)
    return out


def syn_inj(D, name):
    i, j = D['i'], D['j']; on = np.isin(D['grp0'], ['on_E', 'on_W']); h70 = hcol(i, j, T70)
    if name == 'a_src_step': return SYN * h70 * on
    if name == 'b_ref_near': return SYN * h70 * ((D['grp0'] == '') & (D['r70'] < 30))
    if name == 'b2_regional':
        A = lambda r: np.where(r <= 50, -0.16, -0.16 * np.exp(-(np.asarray(r) - 50) / 53.8))  # noqa: E731
        rs = np.array([STA_D70[s] for s in D['stas']])[D['sidx']]
        return h70 * 0.5 * (A(D['r70']) + A(rs))
    if name == 'c_src_ramp': return ramp(i, j, T70, T70 + YR) * on
    if name == 'd_heal_only': return A_SP * (healf(TT[j]) - healf(TT[i])) * on
    if name.startswith('e_heal_exp'):                                         # exponential recovery +0.03 %, tau yr (fix 4)
        tau = float(name[10:]) * 365.25; g_ = lambda t: 0.03 * (1 - np.exp(-np.clip((t - T64) / np.timedelta64(1, 'D'), 0, None) / tau))  # noqa: E731
        return (g_(TT[j]) - g_(TT[i])) * on
    raise ValueError(name)


SYNTHS = ['a_src_step', 'b_ref_near', 'b2_regional', 'c_src_ramp', 'd_heal_only', 'e_heal_exp0.5', 'e_heal_exp1', 'e_heal_exp2']
SYNCFG = ['pooled', 'pooled_heal0', 'pooled_dcov']
JKCFG = ['pooled', 'pooled_heal0', 'pooled_healSP', 'pooled_healLo', 'pooled_dcov', 'split']
NULLWIN = [(np.datetime64('2023-04-01'), np.datetime64('2024-09-01')), (np.datetime64('2025-04-01'), np.datetime64('2026-07-01'))]
LABRUNS = [('pooled', None), ('pooled', 'b2_regional'), ('pooled', 'd_heal_only'), ('pooled', 'e_heal_exp1'),
           ('pooled_heal0', None), ('pooled_heal0', 'd_heal_only')]


# ---------------------------------------------------------------- workers (state in module globals, set before fork)
ST = {}


def w_job(a):
    kind, cfg, arg = a; D = ST['D']
    if kind in ('famjk', 'evjk', 'refjk'):
        M = ST['M'][cfg]
        if kind == 'famjk': mult = (D['fam'] != arg).astype(float)
        elif kind == 'evjk':
            rng = np.random.default_rng(500 + arg); ev = ST['boxev']; drop = rng.choice(ev, max(1, int(0.2 * len(ev))), replace=False)
            mult = (~(np.isin(D['i'], drop) | np.isin(D['j'], drop))).astype(float)
        else:
            rng = np.random.default_rng(900 + arg); rf = ST['reffams']; drop = rng.choice(rf, max(1, int(0.2 * len(rf))), replace=False)
            mult = (~np.isin(D['fam'], drop)).astype(float)
        m, _ = M.fit(mult=mult); return (kind, cfg, arg, {nm: M.get(m, nm) for nm in ST['P'][cfg]})
    if kind == 'null':
        M = make_model(D, cfg, ST['srw'], tr=arg); m, _ = M.fit(); out = dict(t=arg, cfg=cfg)
        for nm, gc in M.gates.items():
            if nm.endswith(':s_null'):
                out[nm] = M.get(m, nm); out[nm.replace(':s_null', ':ok')] = gc['ok']; out[nm.replace(':s_null', ':nfam')] = gc['n_fam']
        for nm in ('on:s_M7.0', 'on:heal'): out[f'real_{nm}'] = M.get(m, nm)
        return (kind, cfg, str(arg)[:10], out)
    if kind == 'label':
        seed, inj = arg; rng = np.random.default_rng(2000 + seed); pool = ST['lab_pool']; pick = []
        for _, f in ST['lab_on'].iterrows():
            avail = pool[~pool.index.isin(pick)]; cand = []
            for dr, samecls in ((15, True), (30, True), (30, False)):
                c = avail[(np.abs(avail.r70 - f.r70) <= dr) & ((avail.cls == f.cls) if samecls else (avail.npre_c == f.npre_c))]
                if len(c): cand = c.index; break
            if not len(cand): cand = avail.iloc[np.argsort(np.abs(avail.r70.to_numpy() - f.r70))[:5]].index
            pick.append(rng.choice(cand))
        M = make_model(D, cfg, ST['srw'], label_fams=np.array(pick)); m, _ = M.fit(d=None if inj is None else D['d'] + syn_inj(D, inj))
        return (kind, cfg, arg, {'inj': inj or 'none', 'lab:s_M7.0': M.get(m, 'lab:s_M7.0'), 'lab:heal': M.get(m, 'lab:heal'),
                                      'on:s_M7.0': M.get(m, 'on:s_M7.0'), 'lab_ok': M.gates.get('lab:s_M7.0', {}).get('ok'),
                                      'lab_r70_med': float(np.median(FPOS.r70[pick])), 'fams': ' '.join(map(str, pick))})
    if kind == 'synth':
        name, rep = arg; M = ST['M'][cfg]; m0 = ST['m'][cfg]; inj = syn_inj(D, name)
        if rep < 0: base = D['d']; ref, _ = (ST['m'][cfg], None)
        else:
            rng = np.random.default_rng(3000 + rep); base = M.pred(m0) + rng.normal(0, D['sig']); ref = m0
        m, _ = M.fit(d=base + inj)
        return (kind, cfg, (name, rep), {nm: M.get(m, nm) - M.get(ref, nm) for nm in ST['P'][cfg]})
    raise ValueError(kind)


def counts_box(D):
    for g in ('on_E', 'on_W', 'south', 'north', 'buffer', ''):
        gm = D['grp0'] == g
        print(f'    {g or "reference":9s}: {len(np.unique(D["fam"][gm])):4d} fams, {len(set(zip(D["i"][gm], D["j"][gm]))):5d} pairs, '
              f'{gm.sum():6d} rows; M7.0 excl pairs/fams/pre/post: '
              + '/'.join(str(gate_counts(D, gm, 's_M7.0', QT)[k]) for k in ('n_excl', 'n_fam', 'n_pre', 'n_post'))
              + '; M6.4: ' + '/'.join(str(gate_counts(D, gm, 's_M6.4', QT)[k]) for k in ('n_excl', 'n_fam', 'n_pre', 'n_post')), flush=True)


def fit_table(vname, cfg, M, m, cov, D):
    rows = []
    for nm in src_params(M) + [nm for nm in M.gates if nm not in M.col]:
        gname, comp = nm.split(':', 1); gc = M.gates.get(nm.split('@')[0], {})
        r = dict(variant=vname, config=cfg, param=nm, group=gname, comp=comp, value=M.get(m, nm),
                 sd_formal=np.sqrt(cov.loc[nm, nm]) if nm in cov.index else np.nan,
                 measurable=(nm in M.col) or any(c.startswith(nm + '@') for c in M.col), **{k: v for k, v in gc.items()})
        rows.append(r)
    F = pd.DataFrame(rows)
    if 'on:s_M7.0' in cov.index and 'on:heal' in cov.index:
        c = cov.loc['on:s_M7.0', 'on:heal'] / np.sqrt(cov.loc['on:s_M7.0', 'on:s_M7.0'] * cov.loc['on:heal', 'on:heal'])
        F.loc[F.param == 'on:s_M7.0', 'corr_heal_formal'] = c
    return F


# ---------------------------------------------------------------- one data set
def run_set(vname, D, srw, full):
    t0 = time.time(); boxm = np.isin(D['grp0'], ['on_E', 'on_W', 'south', 'north'])
    boxfams = np.unique(D['fam'][boxm]); boxev = np.unique(np.r_[D['i'][boxm], D['j'][boxm]])
    reffams = np.unique(D['fam'][D['grp0'] == ''])
    print(f'[{vname}] {len(D["d"])} rows, {len(D["stas"])} stations, {len(np.unique(D["fam"]))} families; box {len(boxfams)} families, '
          f'{len(boxev)} events', flush=True)
    counts_box(D)
    cfgs = (JKCFG + ['stanf', 'stasta', 'famdev']) if full else ['pooled']
    Ms, ms, Ps, Fs = {}, {}, {}, []
    for cfg in cfgs:
        t1 = time.time(); M = make_model(D, cfg, srw); tb = time.time() - t1
        P = src_params(M); want = P + ([nm for nm in M.names if nm.startswith('dev')] if cfg == 'famdev' else [])
        m, cov = M.fit(cov_cols=want); Ms[cfg], ms[cfg], Ps[cfg] = M, m, P
        print(f'  [{vname}/{cfg}] {M.A.shape[0]} x {M.nc}; build {tb:.1f} s, fit {time.time() - t1 - tb:.1f} s; '
              f'Huber-downweighted {np.mean(M.last_hub < 1):.1%}; on:s_M7.0 {M.get(m, "on:s_M7.0"):+.4f}', flush=True)
        if cfg != 'famdev': Fs.append(fit_table(vname, cfg, M, m, cov, D))
        else: ST['famdev_cov'] = cov
    F = pd.concat(Fs, ignore_index=True)
    ST.update(D=D, M=Ms, m=ms, P=Ps, srw=srw, boxev=boxev, reffams=reffams)
    jcfg = [c for c in JKCFG if c in Ms]
    tasks = [('famjk', c, f) for c in jcfg for f in (boxfams[::max(1, len(boxfams) // 4)] if ARGS.smoke else boxfams)]
    tasks += [('evjk', c, s) for c in jcfg for s in range(ARGS.njk)]                 # event jackknife for the variants too (fix 5)
    if full:
        tasks += [('refjk', c, s) for c in jcfg for s in range(ARGS.njk)]
        # random-date null: count usable dates first (gate of the s_null column of 'on' and 'south')
        nd = dates_null(); g = grp_for(D, 'pooled'); use = []
        for tr in nd:
            qt = np.r_[QT, tr]; ok = {G: gate_counts(D, g == G, 's_null', qt)['ok'] for G in ('on', 'south')}
            inwin = any((tr >= a) & (tr < b) for a, b in NULLWIN)                  # declared windows only (fix 1)
            if ok['on'] and inwin: use.append((tr, ok))
        print(f'  random-date null: {len(nd)} dates; usable for on (gate passed, declared windows): {len(use)} '
              f'({", ".join(str(t)[:10] for t, _ in use)}) -> DESCRIPTIVE ONLY (one window, neighbouring dates share events)', flush=True)
        if ARGS.smoke: use = use[::max(1, len(use) // 6)]
        tasks += [('null', 'pooled', tr) for tr, _ in use]
        tasks += [('synth', c, (s, rep)) for c in SYNCFG for s in SYNTHS for rep in range(-1, ARGS.nsyn)]
        # label pool: reference families with pairs spanning the M7.0 (exclusive), class + distance
        i, j = D['i'], D['j']; span = np.array([(TT[i] < q) & (TT[j] > q) for q in QT]); ex = span[7] & (span.sum(0) == 1)
        X = pd.DataFrame(dict(fam=D['fam'][ex], i=i[ex], j=j[ex], g=grp_for(D, 'pooled')[ex]))
        Fc = X.groupby('fam').agg(npre=('i', 'nunique'), npost=('j', 'nunique'), g=('g', 'first'))
        Fc['npre_c'] = Fc.npre.clip(upper=3); Fc['cls'] = list(zip(Fc.npre_c, Fc.npost.clip(upper=3))); Fc['r70'] = FPOS.r70.reindex(Fc.index)
        ST['lab_pool'] = Fc[Fc.g == '']; ST['lab_on'] = Fc[Fc.g == 'on']
        print(f'  label test: {len(ST["lab_on"])} on-fault families straddle the M7.0 (r70 {ST["lab_on"].r70.round(0).tolist()} km, '
              f'classes {ST["lab_on"].cls.tolist()}); pool {len(ST["lab_pool"])} reference families '
              f'(r70 within 15 km of an on family: {int(sum((np.abs(ST["lab_pool"].r70 - r) <= 15).sum() for r in ST["lab_on"].r70))} '
              f'family-slots)', flush=True)
        tasks += [('label', c, (s, inj)) for c, inj in LABRUNS for s in range(ARGS.nlabel)]
        # pool diversity (fix 2a): candidates per slot in the first non-empty tier
        pool = ST['lab_pool']
        for f, r_ in ST['lab_on'].iterrows():
            nc_ = 0
            for dr, samecls in ((15, True), (30, True), (30, False)):
                c = pool[(np.abs(pool.r70 - r_.r70) <= dr) & ((pool.cls == r_.cls) if samecls else (pool.npre_c == r_.npre_c))]
                if len(c): nc_ = len(c); tier = (dr, samecls); break
            print(f'    slot fam {f} (r70 {r_.r70:.0f} km, class {r_.cls}): {nc_} candidates in tier {tier if nc_ else "nearest-5"}'
                  + ('  <- FIXED' if nc_ == 1 else ''), flush=True)
        print(f'    pool beyond 50 km: {int((pool.r70 > 50).sum())}, beyond 60 km: {int((pool.r70 > 60).sum())}', flush=True)
    t2 = time.time()
    with Pool(NPROC) as p: res = p.map(w_job, tasks, chunksize=1)
    print(f'  [{vname}] {len(tasks)} refits on {NPROC} processes: {time.time() - t2:.0f} s', flush=True)
    J = pd.DataFrame([dict(kind=k, config=c, draw=a, **v) for k, c, a, v in res if k in ('famjk', 'evjk', 'refjk')])
    nb = len(boxfams); nbe = len(boxev); de = max(1, int(0.2 * nbe)); nr = len(reffams); dr = max(1, int(0.2 * nr))
    fac = dict(famjk=nb - 1, evjk=(nbe - de) / de, refjk=(nr - dr) / dr)
    for cfg in jcfg:
        for nm in Ps[cfg]:
            sel = (F.config == cfg) & (F.param == nm)
            for kind in ('famjk', 'evjk', 'refjk'):
                x = J[(J.kind == kind) & (J.config == cfg)]
                if len(x) and nm in x: F.loc[sel, f'sd_{kind}'] = jk_sd(x[nm], fac[kind])
        x = J[(J.kind == 'famjk') & (J.config == cfg)]
        if 'on:s_M7.0' in Ps[cfg] and 'on:heal' in Ps[cfg] and len(x) > 2:
            a, b = x['on:s_M7.0'].to_numpy(float), x['on:heal'].to_numpy(float); ok = np.isfinite(a) & np.isfinite(b)
            F.loc[(F.config == cfg) & (F.param == 'on:s_M7.0'), 'corr_heal_famjk'] = np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 else np.nan
    F['sd'] = F[[c for c in ('sd_famjk', 'sd_evjk', 'sd_refjk') if c in F]].max(axis=1, skipna=True)
    out = dict(F=F, J=J.assign(variant=vname), D=D, M=Ms, m=ms, boxfams=boxfams)
    if full:
        N = pd.DataFrame([v for k, c, a, v in res if k == 'null'])
        Lb = pd.DataFrame([dict(config=c, draw=a[0], **v) for k, c, a, v in res if k == 'label'])
        Sy = pd.DataFrame([dict(config=c, test=a[0], rep=a[1], **v) for k, c, a, v in res if k == 'synth'])
        for G in ('on', 'south', 'north', 'buffer'):
            if f'{G}:s_null' not in N: continue
            v = N.loc[N[f'{G}:ok'].astype(bool) & np.isfinite(N[f'{G}:s_null'].astype(float)), f'{G}:s_null'].to_numpy(float)
            ok_ = N[f'{G}:ok'].astype(bool) & np.isfinite(N[f'{G}:s_null'].astype(float))
            tyr = (pd.to_datetime(N.t[ok_]).values - np.datetime64('2024-01-01')) / np.timedelta64(1, 'D') / 365.25
            for comp in SRC_STEPS:
                sel = (F.config == 'pooled') & (F.param == f'{G}:{comp}')
                if not sel.any() or len(v) < 3 or not np.isfinite(F.loc[sel, 'value'].iloc[0]): continue
                x = float(F.loc[sel, 'value'].iloc[0]); mu, sd = v.mean(), v.std(ddof=1)
                F.loc[sel, ['null_n', 'null_mean', 'null_sd', 'z_null_descriptive', 'null_trend_per_yr']] = [
                    len(v), mu, sd, (x - mu) / sd, np.polyfit(tyr, v, 1)[0]]
                print(f'  random-date steps ({G}, descriptive): n {len(v)}, mean {mu:+.4f}, sd {sd:.4f}, trend {np.polyfit(tyr, v, 1)[0]:+.4f} %/yr', flush=True)
        LS = []
        if len(Lb):
            fu = pd.Series(' '.join(Lb[(Lb.config == 'pooled') & (Lb.inj == 'none')].fams).split()).value_counts()
            nd_ = (Lb.config == 'pooled').sum() and ((Lb.config == 'pooled') & (Lb.inj == 'none')).sum()
            print(f'  label draws: {len(fu)} distinct families; in every draw: {list(fu.index[fu == nd_])}', flush=True)
            ron = float(ST['lab_on'].r70.median())
        for (cfg, inj), y in (Lb.groupby(['config', 'inj']) if len(Lb) else []):
            y = y[y.lab_ok.astype(bool) & np.isfinite(y['lab:s_M7.0'].astype(float))]; v = y['lab:s_M7.0'].to_numpy(float)
            sel = (F.config == cfg) & (F.param == 'on:s_M7.0')
            if len(v) < 3 or not sel.any(): continue
            x = float(F.loc[sel, 'value'].iloc[0]); sx = float(F.loc[sel, 'sd'].iloc[0])
            if inj != 'none':
                yy = Sy[(Sy.config == cfg) & (Sy.test == inj) & (Sy.rep < 0)]; x += float(yy['on:s_M7.0'].iloc[0]) if len(yy) else np.nan
            b = np.polyfit(y.lab_r70_med.to_numpy(float), v, 1); mu, sd = v.mean(), v.std(ddof=1)
            r_ = dict(config=cfg, inj=inj, n=len(v), on_value=x, on_sd=sx, label_mean=mu, label_sd=sd, z_label=(x - mu) / sd,
                      z_comb=(x - mu) / np.hypot(sd, sx), frac2_label=np.mean(np.abs(v - mu) >= abs(x - mu)),
                      label_r70_med=float(y.lab_r70_med.median()), on_r70_med=ron, label_slope_per_km=b[0],
                      label_mean_at_on_r70=np.polyval(b, ron), n_distinct=len(set(' '.join(y.fams).split())))
            LS.append(r_)
            print(f'  label test [{cfg}, injected {inj}]: on {x:+.4f} +- {sx:.4f}; labels {mu:+.4f} sd {sd:.4f} (n {len(v)}, median r70 '
                  f'{r_["label_r70_med"]:.0f} km; at on r70 {ron:.0f} km: {r_["label_mean_at_on_r70"]:+.4f}); z vs label sd {r_["z_label"]:+.2f}, '
                  f'z with on sd in quadrature {r_["z_comb"]:+.2f}', flush=True)
            if inj == 'none':
                F.loc[sel, ['label_n', 'label_mean', 'label_sd', 'z_label', 'z_label_comb', 'frac2_label', 'label_r70_med', 'label_mean_at_on_r70']] = [
                    len(v), mu, sd, r_['z_label'], r_['z_comb'], r_['frac2_label'], r_['label_r70_med'], r_['label_mean_at_on_r70']]
        out['LS'] = pd.DataFrame(LS)
        for cfg in SYNCFG:
            for t in SYNTHS:
                y = Sy[(Sy.config == cfg) & (Sy.test == t)]
                for nm in Ps[cfg]:
                    sel = (F.config == cfg) & (F.param == nm)
                    if nm not in y: continue
                    F.loc[sel, f'syn_{t}_real'] = y.loc[y.rep < 0, nm].mean()
                    yn = y.loc[y.rep >= 0, nm].to_numpy(float)
                    F.loc[sel, f'syn_{t}_noise'] = np.nanmean(yn) if len(yn) else np.nan
                    F.loc[sel, f'syn_{t}_noise_sd'] = np.nanstd(yn, ddof=1) if len(yn) > 1 else np.nan
                    F.loc[sel, f'syn_{t}_noise_se'] = np.nanstd(yn, ddof=1) / np.sqrt(np.isfinite(yn).sum()) if len(yn) > 1 else np.nan  # fix 7
        out.update(N=N, L=Lb, Sy=Sy)
    print(f'  [{vname}] done in {time.time() - t0:.0f} s', flush=True)
    return out


# ---------------------------------------------------------------- products of the main fit
def family_terms(D, M, m, cov):
    """famdev fit: family totals, formal sd, shrinkage ratio, model-free residuals after removing R_s"""
    r0 = D['d'] - M.pred(m, src=False); rows = []; g = M.grp
    for f in np.unique(D['fam'][g != '']):
        fm = D['fam'] == f; G = g[fm][0]; p = FPOS.loc[f]
        r = dict(fam=f, group=G, x=p.x, y=p.y, z=p.z, lat=p.lat, lon=p.lon, r70=p.r70, frac_reloc=p.frac_reloc, n_ev_cat=p.n_ev,
                 n_rows=int(fm.sum()), n_pairs=len(set(zip(D['i'][fm], D['j'][fm]))),
                 n_ev=len(np.unique(np.r_[D['i'][fm], D['j'][fm]])), n_sta=len(np.unique(D['sidx'][fm])))
        for c in COMPS:
            nm = f'dev{f}:{c}'; dv = M.get(m, nm)
            r[c] = M.get(m, f'{G}:{c}') + dv if np.isfinite(dv) else np.nan; r[f'{c}_dev'] = dv
            sd = np.sqrt(cov.loc[nm, nm]) if nm in cov.index and np.isfinite(cov.loc[nm, nm]) else np.nan
            r[f'{c}_sd'] = sd; r[f'{c}_shrink'] = sd * DEVW[c] if np.isfinite(sd) else np.nan
            r[f'{c}_interpretable'] = bool(np.isfinite(sd) and sd * DEVW[c] <= 0.7)
        for c, tq in SRC_STEPS.items():
            sel = fm & (TT[D['i']] < tq) & (TT[D['j']] > tq)
            r[f'{c}_npairs'] = len(set(zip(D['i'][sel], D['j'][sel]))); r[f'{c}_mf'] = np.median(r0[sel]) if sel.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def station_table(D, M, m, cov):
    """per-station on:s_M7.0 (stasta config): chi2 homogeneity, weighted trend with station distance, sectors"""
    rows = []
    for nm in [n for n in M.col if n.startswith('on:s_M7.0@')]:
        s = nm.split('@')[1]; sd = np.sqrt(cov.loc[nm, nm]) if nm in cov.index else np.nan
        rows.append(dict(sta=s, value=M.get(m, nm), sd_formal=sd, dist_on=STA_DON[s], dist_m70=STA_D70[s], az_on=STA_AZ[s],
                         n_rows=int(((M.A[:, M.col[nm]]).toarray().ravel() != 0).sum())))
    T = pd.DataFrame(rows); T = T[np.isfinite(T.value) & np.isfinite(T.sd_formal) & (T.sd_formal > 0)].reset_index(drop=True)
    if len(T) > 1:
        w = 1 / T.sd_formal ** 2; mu = np.sum(w * T.value) / np.sum(w); chi2 = float(np.sum(w * (T.value - mu) ** 2))
        X = np.c_[np.ones(len(T)), T.dist_on / 100]; Wm = np.diag(w); cv = np.linalg.inv(X.T @ Wm @ X); b = cv @ X.T @ Wm @ T.value
        T.attrs = dict(wmean=mu, chi2=chi2, dof=len(T) - 1, slope_per100km=b[1], slope_sd=np.sqrt(cv[1, 1]))
        print(f'  per-station on:s_M7.0 (FORMAL sds, descriptive only; fix 6): {len(T)} stations, weighted mean {mu:+.4f}, chi2 {chi2:.1f}/{len(T) - 1}, slope with station '
              f'distance {b[1]:+.4f} +- {np.sqrt(cv[1, 1]):.4f} % per 100 km (formal sds)', flush=True)
    return T


def two_stage(D, srw):
    """R_s from the reference families alone, held fixed; then F (pooled grouping) from the box + buffer rows"""
    ref = D['grp0'] == ''; Dr = subset(D, ref); Mr = Model(Dr, np.array([''] * ref.sum(), dtype=object), srw=srw); mr, _ = Mr.fit()
    Db = subset(D, ~ref); g = grp_for(Db, 'pooled'); Mb = Model(Db, g, srw=srw)
    A0 = Mb.A[:, :Mb.base]; R = mr[:Mr.base]
    # drop rows touching a station step column without reference support
    stepcols = np.where(~Mr.isnode[:Mr.base] & ~np.isfinite(R))[0]
    bad = (abs(A0[:, stepcols]).sum(1).A.ravel() > 0) if len(stepcols) else np.zeros(len(Db['d']), bool)
    y = Db['d'] - A0 @ np.nan_to_num(R); keep = ~bad
    As = Mb.A[:, Mb.base:].tocsc()[keep]; ys = y[keep]; sig = Db['sig'][keep]
    act = np.where(abs(As).sum(0).A.ravel() > 0)[0]; As = As[:, act].toarray(); hub = np.ones(len(ys))
    for _ in range(5):
        W = hub / sig; Aw = As * W[:, None]; Hm = Aw.T @ Aw + RIDGE ** 2 * np.eye(len(act))
        mm = np.linalg.solve(Hm, Aw.T @ (ys * W)); res = np.abs(ys - As @ mm) / sig; hub = np.where(res < 1.5, 1, np.sqrt(1.5 / np.maximum(res, 1e-12)))
    cv = np.linalg.inv(Hm); names = Mb.names[Mb.base:][act]
    print(f'  two-stage: {keep.sum()}/{len(keep)} box+buffer rows kept; '
          + ', '.join(f'{n} {v:+.4f}+-{np.sqrt(cv[k, k]):.4f}' for k, (n, v) in enumerate(zip(names, mm)) if n.startswith('on:')), flush=True)
    return pd.DataFrame(dict(param=names, value=mm, sd_formal=np.sqrt(np.diag(cv)), rows_kept=int(keep.sum()), rows_all=len(keep)))


def cr_series(M, m, D):
    """R_s at the nodes (steps included) and the descriptive C: data-weighted station mean of increments and steps"""
    S = M.S; ti, tj = TT[D['i']], TT[D['j']]; rows = []; inc = np.zeros(K - 1); wsum = np.zeros(K - 1); stc = np.zeros(NQ); sw = np.zeros(NQ)
    for b, s in enumerate(D['stas']):
        o = b * M.blk; v = m[o:o + K]; st = m[o + K:o + K + NQ]; sm = D['sidx'] == b
        w = np.array([np.sum(sm & (ti < nodes[k + 1]) & (tj > nodes[k])) for k in range(K - 1)], float)
        inc += w * np.diff(v); wsum += w
        for q in range(NQ):
            if np.isfinite(st[q]): n_ = np.sum(sm & (ti < QT[q]) & (tj > QT[q])); stc[q] += n_ * st[q]; sw[q] += n_
        rows.append(pd.DataFrame(dict(t=nodes, term=s, value=v + (nodes[:, None] > QT[None, :]).astype(float) @ np.nan_to_num(st), value_rw=v)))
    cinc = np.where(wsum > 0, inc / np.maximum(wsum, 1e-9), 0); cst = np.where(sw > 0, stc / np.maximum(sw, 1e-9), 0)
    crw = np.r_[0, np.cumsum(cinc)]
    rows.append(pd.DataFrame(dict(t=nodes, term='C_desc', value=crw + (nodes[:, None] > QT[None, :]).astype(float) @ cst, value_rw=crw)))
    print('  descriptive C steps (data-weighted station mean): ' + ', '.join(f'{QN[q]} {cst[q]:+.4f}' for q in range(NQ)), flush=True)
    return pd.concat(rows)


if __name__ == '__main__':
    T0 = time.time()
    sw = []
    for lab, (yon, xE) in dict(y2=(2, 25), y4=(4, 25), x23=(3, 23), x27=(3, 27)).items():
        g2 = assign_groups(yon, xE); d = FPOS.index[(g2 != GRP_MAIN) & ((g2 != '') | (GRP_MAIN != ''))]
        for f in d: sw.append(dict(variant=lab, fam=f, main=GRP_MAIN[f], variant_group=g2[f], x=FPOS.x[f], y=FPOS.y[f]))
    SW = pd.DataFrame(sw); print('boundary variants, families that switch group:\n' + (SW.round(2).to_string(index=False) if len(SW) else ' none'))
    Fam = FPOS[GRP_MAIN != ''].assign(group=GRP_MAIN[GRP_MAIN != '']); Fam.to_csv(f'{OUT}/families.csv')
    SW.to_csv(f'{OUT}/families_boundary_switch.csv', index=False)
    print(f'on-fault centroid {ONC[0]:.3f} {ONC[1]:.3f}')

    D = load(); o = run_set('main', D, SRW0, True)
    allF, allJ = [o['F']], [o['J']]
    o['N'].assign(kind='random_date').to_csv(f'{OUT}/null.csv', index=False)
    o['L'].assign(kind='label').to_csv(f'{OUT}/null_label.csv', index=False); o['LS'].to_csv(f'{OUT}/label_summary.csv', index=False)
    o['Sy'].to_csv(f'{OUT}/synth.csv', index=False)
    cr_series(o['M']['pooled'], o['m']['pooled'], D).to_csv(f'{OUT}/C_R_series.csv', index=False)
    FT = family_terms(D, o['M']['famdev'], o['m']['famdev'], ST['famdev_cov']); FT.to_csv(f'{OUT}/family_terms.csv', index=False)
    print(f'  family terms: {len(FT)} families; M7.0 interpretable (shrink <= 0.7): {int(FT["s_M7.0_interpretable"].sum())}', flush=True)
    Ms = o['M']['stasta']; _, cvs = Ms.fit(cov_cols=[n for n in Ms.col if '@' in n]); ms_ = o['m']['stasta']
    STT = station_table(D, Ms, ms_, cvs); STT.to_csv(f'{OUT}/stations.csv', index=False)
    pd.DataFrame([STT.attrs]).to_csv(f'{OUT}/stations_summary.csv', index=False)
    TS = two_stage(D, SRW0); TS.to_csv(f'{OUT}/twostage.csv', index=False)
    pd.concat(allF).to_csv(f'{OUT}/fits.csv', index=False); pd.concat(allJ).to_csv(f'{OUT}/jk.csv', index=False)

    VAR = {'sep150': dict(sepmax=150.0), 'srw0.25': dict(srwm=0.25), 'srw4': dict(srwm=4.0), 'c15': dict(var='c15'),
           'b12': dict(band='1-2'), 'y2': dict(grp=(2, 25)), 'y4': dict(grp=(4, 25)), 'x23': dict(grp=(3, 23)), 'x27': dict(grp=(3, 27)),
           'near70': dict(sta_maxdist=70.0), 'ref40_90': dict(refwin=(40, 90)), 'buf12': dict(grp=(3, 25, 12.0))}
    vlist = [v for v in ARGS.variants.split(',') if v]
    if ARGS.smoke: vlist = ['sep150', 'ref40_90']
    for v in vlist:
        kw = dict(VAR[v]); srwm = kw.pop('srwm', 1.0); gm = kw.pop('grp', None)
        Dv = load(**kw, grpmap=assign_groups(*gm) if gm else None)
        ov = run_set(v, Dv, SRW0 * srwm, False); allF.append(ov['F']); allJ.append(ov['J'])
        pd.concat(allF).to_csv(f'{OUT}/fits.csv', index=False); pd.concat(allJ).to_csv(f'{OUT}/jk.csv', index=False)
    F = pd.concat(allF)
    show = ['on:s_M7.0', 'on:heal', 'on_E:heal', 'on_W:heal', 'on_E:s_M7.0', 'on_W:s_M7.0', 'south:s_M6.4', 'south:trend',
            'south:s_M7.0', 'dcov:s_M7.0', 'on:s_M7.0@near', 'on:s_M7.0@far', 'buffer:s_M7.0', 'north:s_M7.0']
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
    cols = [c for c in ['variant', 'config', 'param', 'measurable', 'value', 'sd', 'sd_famjk', 'sd_evjk', 'sd_refjk', 'sd_formal',
                        'n_excl', 'n_fam', 'n_pre', 'n_post', 'corr_heal_formal', 'corr_heal_famjk', 'null_n', 'z_null', 'label_n',
                        'label_mean', 'label_sd', 'z_label'] if c in F]
    print(F[F.param.isin(show)][cols].round(4).to_string(index=False))
    sc = [c for c in F if c.startswith('syn_') and not c.endswith('_sd')]
    print(F[(F.variant == 'main') & (F.param == 'on:s_M7.0')][['config'] + sc].round(4).to_string(index=False))
    print(f'total {time.time() - T0:.0f} s -> {OUT}')
