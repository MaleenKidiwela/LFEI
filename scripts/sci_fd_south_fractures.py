#!/usr/bin/env python3
"""Interseismic clusters 4-8 km SOUTH of the 2022 M6.4 Ferndale fault: do they show fractures developing on the southern side?
(user hypothesis 2026-12-01; neutral quantitative test; Fable agent; independent review to follow)

PLAN (written before the code)
Data: cross-correlation hypoDD relocations data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv (flagged 'moved>3km'/'few-links' dropped);
the 28 robustness re-runs run_ccv2chk_*/reloc.csv for location-uncertainty bootstraps (same event IDs, positions from each run).
Fault coordinates from scripts/poster_ferndale_fault_slip.py (via sci_fd_stress, which execs its header): x along az 72.3 from the
M6.4 epicentre's foot, y across (+NNW, so the clusters have y < 0), z depth (km, down).
Zone: x 2.5..13.5, y -10..-3, z 14..23.5 km (the user's region x 5-10.5, y -8.5..-3.5, z 15-22 plus a margin; all times 2014-2026).
1. Sub-clusters: DBSCAN in 3-D (own implementation, scipy cKDTree), min_samples 4, eps 0.4 km (primary). eps chosen from the
   3rd-nearest-neighbour distances (k = min_samples counting the point itself; first look, 2026-12-01: within-cluster values 0.05-0.35 km, then a gap 0.43 -> 0.61 km (a similar one at 0.77 -> 0.96); eps 0.25-0.4
   give identical clusters; eps >= 0.5 chains the recurring spot and the 2021-22 swarm into one cluster -> reported as the
   alternative level, its plane fitted too). The first draft of this script used eps 0.5 (changed after seeing that). Sensitivity: eps 0.25-0.8,
   min_samples 3-6 (number of clusters, adjusted Rand index vs primary) and DBSCAN re-run on each of the 28 re-runs (ARI). Time info:
   each cluster's span, counts per period (pre-Petrolia 2014-01-01..2021-12-20 20:10; Petrolia doublet..M6.4; M6.4..M7.0; after M7.0),
   episodes (events < 7 d apart merged), magnitudes, repeating-family membership (slip_history events.csv allM; clusters.csv fixed_95).
2. Plane per cluster (n >= 5): PCA of positions (lam1 >= lam2 >= lam3), normal = e3; strike/dip (right-hand rule); planarity
   (lam2-lam3)/lam1, linearity (lam1-lam2)/lam1, length/width/thickness sqrt(12 lam). Uncertainty: bootstrap over events (2000),
   over the 28 re-runs (same IDs), and combined (random run + resampled events); 95 % normal cone. Relative location error = scatter
   of each event about its cluster centroid over the 29 runs. Is the plane resolved? (a) random-shape null: Gaussian cloud with
   lam2 = lam3 (= their mean), same n -> P(lam3/lam2 <= observed); (b) synthetic recovery test: a zero-thickness rectangle with the
   cluster's L and W, same n, + the measured relative error -> 95th pct normal error.
   Compare with the M6.4 plane (strike 72.3, vertical) and the expected secondary set for LEFT-lateral slip on it (sigma1 at 45 deg
   -> az 27.3; vertical planes): Y 72.3 (sinistral), R 57.3 (sinistral), P 87.3 (sinistral), R' 357.3 (dextral), tension/opening
   fracture 27.3 (parallel to sigma1), Coulomb conjugate 13.3 (dextral; main fault at 29.5 deg from sigma1, mu 0.6). Baseline: the
   probability that an isotropically random plane lies at least as close to SOME member of the set (it is dense in strike, so this
   is large). NCSN focal mechanisms (data/faults/cat/focal_mechanisms.csv; quality fields are all empty there; the file holds only nsta >= 25, so
   every matched NCSN mechanism has nsta >= 25; no further filter) and
   Shelly DS2 (2022-23) matched by event ID / origin time: angle of each nodal plane to the cluster plane, slip sense on the closer
   nodal plane, P axes.
3. Growth in time: within each cluster (n >= 8): distance from the first event vs time (Spearman; slope vs log10 and vs linear
   time), position along the cluster's long axis vs time; random-date null = times shuffled among the cluster's events (5000) ;
   the same statistic over the 28 re-runs. Across clusters 2014 -> M6.4: distance to the M6.4 plane (-y) and along-strike x vs time,
   event-level shuffle (anti-conservative: events are clustered) and cluster-level exact permutation of the cluster median times.
4. Stress: M6.4 static stress (sci_fd_stress build/mesh/slips_cutde/stress; Shelly depth-constrained and unconstrained models,
   gauss smoothing, h 0.4 km, mu 58 GPa, nu 0.25) at every zone event; dCFS (mu' 0.4; tension +) on each cluster's own plane for
   rake 0 (left-lateral), rake 180 (right-lateral) and the mechanism-informed rake (mean slip vector of the matched mechanisms
   projected on the plane); spread over the combined-bootstrap normals and over a +-0.5 km cube around the centroid; dCFS on the
   matched mechanisms' closer nodal plane. Rates per cluster and for the whole zone before vs after the M6.4 (events and episodes;
   binomial test conditional on the total; the 2014-Petrolia interseismic period as a second baseline; M >= 2.0 check).
   Petrolia doublet static stress: out of scope (no slip model on disk).
Outputs data/sci/ferndale_south/{events.csv, clusters.csv, planes.csv, mechanisms.csv, migration.csv, rates.csv, dcfs.csv,
boot_normals.npz, results.json}; figure by scripts/fig_fd_south_fractures.py.
REVIEW (plans/ferndale_south_fractures_review.md, GO-with-fixes, no number-changing bug) -> applied 2026-12-01:
plane status (resolved: planar-vs-cigar p < 0.05, combined cone < 30 deg and synthetic recovery < 30 deg even with 100 m errors;
conditional: resolved only if relative errors are ~10 m; unresolved) -> only C1, C4 reportable, C2 conditional, C3 unresolved;
C1 depth step and its repeating families' drift + catalogue-wide repeater drift rate in results.json; rate test flagged
'informative' only for recurring clusters (events in >= 5 calendar years before the M6.4; defined after the review) and the zone;
cluster-to-cluster progression reported as centroid offsets, not as migration; orientation spread of dCFS uses bootstrap normals
aligned with the main normal (keeps the rake meaning); dCFS stated for the clusters' own mechanism slip sense.
Usage: OMP_NUM_THREADS=1 python -I scripts/sci_fd_south_fractures.py [procs=12]"""
import os, sys, json, glob
os.environ['OMP_NUM_THREADS'] = '1'
from itertools import permutations
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy import stats

R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_south'; HDD = f'{R0}/data/sci/ferndale_hypodd'
PROCS = int(sys.argv[1]) if len(sys.argv) > 1 else 12; sys.argv = sys.argv[:1]
sys.path.insert(0, f'{R0}/scripts')
import sci_fd_stress as FS                                                   # noqa: E402  (execs the fault-coordinate header)
FS.PROCS = PROCS
xy, AZF, U, V, O, EPI, KX, KY = FS.xy, FS.AZF, FS.U, FS.V, FS.O, FS.EPI, FS.KX, FS.KY
MUF = 0.4
T0, T_PET, T64, T70 = pd.Timestamp('2014-01-01'), pd.Timestamp('2021-12-20 20:10:00'), FS.T64, FS.T70
T_END = pd.Timestamp('2026-11-28')                                           # end of the hypoDD selection (ComCat to 2026-11-28)
BOX = dict(x=(2.5, 13.5), y=(-10.0, -3.0), z=(14.0, 23.5)); UBOX = dict(x=(5, 10.5), y=(-8.5, -3.5), z=(15, 22))
EPS, MS = 0.4, 4
NAMED = {'2015-16 swarm': (9.1, -4.3, 18.1), '2017 burst': (7.3, -3.8, 18.2), 'recurring spot A': (7.6, -5.6, 19.0),
         '2021-22 swarm B': (6.6, -6.2, 18.6), '2021 group D': (9.5, -5.0, 18.1)}
SIG1 = AZF - 45.0
EXPECT = {'Y (M6.4-parallel)': (AZF, 'LL'), 'R': (AZF - 15.0, 'LL'), 'P': (AZF + 15.0, 'LL'), "R'": ((AZF - 75.0) % 360, 'RL'),
          'T (opening, || sigma1)': (SIG1, 'open'), 'conjugate': ((AZF - 59.0) % 360, 'RL')}
RNG = np.random.default_rng(20261201)


# ---------------- geometry helpers ----------------
def f2geo(v):
    """fault-frame vector(s) (x along, y across +NNW, z down) -> (E, N, Up)"""
    v = np.atleast_2d(v)
    return np.c_[v[:, 0] * U[0] + v[:, 1] * V[0], v[:, 0] * U[1] + v[:, 1] * V[1], -v[:, 2]]


def sd_from_normal(n, ref=None):
    """normal(s) (E,N,Up) -> strike, dip (RHR, Aki-Richards as FS.resolve). Without ref: upward normal (dip 0-90).
    With ref: normal sign aligned with ref, dip may exceed 90 (= dipping the other way than ref) so bootstrap spreads stay continuous."""
    n = np.atleast_2d(n).astype(float); n = n / np.linalg.norm(n, axis=1)[:, None]
    if ref is None:
        n = n * np.where(n[:, 2] < 0, -1, 1)[:, None]
    else:
        n = n * np.sign(n @ ref + 1e-12)[:, None]
    dip = np.degrees(np.arccos(np.clip(n[:, 2], -1, 1))); stk = np.degrees(np.arctan2(-n[:, 1], n[:, 0])) % 360
    return stk, dip


def normal_sd(stk, dip):
    st, di = np.radians(np.atleast_1d(stk).astype(float)), np.radians(np.atleast_1d(dip).astype(float))
    return np.stack([np.cos(st) * np.sin(di), -np.sin(st) * np.sin(di), np.cos(di) * np.ones_like(st)], -1)


def slipvec(stk, dip, rake):
    st, di, rk = (np.radians(np.atleast_1d(q).astype(float)) for q in (stk, dip, rake))
    return np.stack([np.sin(st) * np.cos(rk) - np.cos(st) * np.cos(di) * np.sin(rk), np.cos(st) * np.cos(rk) + np.sin(st) * np.cos(di) * np.sin(rk),
                     np.sin(di) * np.sin(rk) * np.ones_like(st)], -1)


def rake_on(n_c, stk_c, dip_c, u):
    """rake of slip vector u (E,N,Up) on the plane (stk_c, dip_c) with upward normal n_c"""
    st, di = np.radians(stk_c), np.radians(dip_c)
    s_hat = np.array([np.sin(st), np.cos(st), 0.]); d_up = np.array([-np.cos(st) * np.cos(di), np.sin(st) * np.cos(di), np.sin(di)])
    u = u - (u @ n_c) * n_c
    return float(np.degrees(np.arctan2(u @ d_up, u @ s_hat)))


def ang(n1, n2):
    """axial angle (deg) between unit normals; broadcasts"""
    n1 = np.atleast_2d(n1); n2 = np.atleast_2d(n2)
    c = np.abs(np.sum(n1 / np.linalg.norm(n1, axis=1)[:, None] * n2 / np.linalg.norm(n2, axis=1)[:, None], 1))
    return np.degrees(np.arccos(np.clip(c, 0, 1)))


def pca(P):
    C = np.cov((P - P.mean(0)).T); w, v = np.linalg.eigh(C); o = np.argsort(w)[::-1]
    return w[o], v[:, o]


def sense(rake):
    r = (rake + 180) % 360 - 180
    return 'LL' if abs(r) <= 45 else 'RL' if abs(r) >= 135 else 'reverse' if r > 0 else 'normal'


# ---------------- clustering ----------------
def dbscan(P, eps, ms):
    T = cKDTree(P); nb = T.query_ball_point(P, eps); core = np.array([len(a) >= ms for a in nb]); lab = -np.ones(len(P), int); c = 0
    for i in range(len(P)):
        if lab[i] >= 0 or not core[i]:
            continue
        lab[i] = c; st = [i]
        while st:
            j = st.pop()
            for k in nb[j]:
                if lab[k] < 0:
                    lab[k] = c
                    if core[k]:
                        st.append(k)
        c += 1
    return lab


def ari(a, b):
    """adjusted Rand index; noise points (-1) each treated as their own singleton"""
    a = np.where(a < 0, -np.arange(1, len(a) + 1), a); b = np.where(b < 0, -np.arange(1, len(b) + 1), b)
    ct = pd.crosstab(a, b).values; c2 = lambda x: x * (x - 1) / 2
    s = c2(ct).sum(); sa = c2(ct.sum(1)).sum(); sb = c2(ct.sum(0)).sum(); e = sa * sb / c2(len(a))
    return float((s - e) / (0.5 * (sa + sb) - e)) if (0.5 * (sa + sb) - e) != 0 else 1.0


# ---------------- data ----------------
def load(path, ids=None):
    R = pd.read_csv(path)
    R['t'] = pd.to_datetime(R.time.str[:23].str.replace('+00:00', '', regex=False))
    R['X'], R['Y'] = xy(R.lat.values, R.lon.values); R['Z'] = R.depth
    if ids is not None:
        R = R[R.id.isin(ids)]
    return R.set_index('id')


def inbox(d, B):
    return d.X.between(*B['x']) & d.Y.between(*B['y']) & d.Z.between(*B['z'])


def main():
    os.makedirs(OUT, exist_ok=True); res = dict(box=BOX, user_box=UBOX, eps=EPS, min_samples=MS, mu_eff=MUF)
    M = load(f'{HDD}/run_cc_v2_main/reloc.csv')
    flagged = M.flag.notna() & (M.flag.astype(str).str.strip() != '')
    Zall = M[inbox(M, BOX)]; Z = Zall[~flagged.loc[Zall.index]].sort_values('t').copy()
    res['n_zone'] = int(len(Z)); res['n_zone_flagged_dropped'] = int(len(Zall) - len(Z))
    P = Z[['X', 'Y', 'Z']].values
    kd = cKDTree(P).query(P, k=MS)[0][:, MS - 1]; res['kdist_sorted'] = np.sort(kd).round(3).tolist()     # distance to the (MS-1)th neighbour (core rule counts the point)
    print('k-distance (3rd neighbour) sorted, values 0.2-1.0 km:', np.sort(kd)[(np.sort(kd) > 0.2) & (np.sort(kd) < 1.0)].round(2).tolist(), flush=True)
    Z['lab0'] = dbscan(P, EPS, MS)
    # renumber clusters by first event time
    first = Z[Z.lab0 >= 0].groupby('lab0').t.min().sort_values(); mp = {k: i + 1 for i, k in enumerate(first.index)}
    Z['cl'] = Z.lab0.map(mp).fillna(0).astype(int); Z = Z.drop(columns='lab0')
    K = sorted(Z.cl[Z.cl > 0].unique())
    print(f'zone events {len(Z)} (flagged dropped {res["n_zone_flagged_dropped"]}); DBSCAN eps {EPS} ms {MS}: {len(K)} clusters, '
          f'{(Z.cl > 0).sum()} clustered, {(Z.cl == 0).sum()} unclustered', flush=True)

    # ---- sensitivity of clustering ----
    sens = []
    for e in (0.25, 0.3, 0.4, 0.5, 0.6, 0.8):
        for m in (3, 4, 5, 6):
            lb = dbscan(P, e, m); sens.append(dict(eps=e, ms=m, n_clusters=int(lb.max() + 1), n_clustered=int((lb >= 0).sum()),
                                                    ari_vs_primary=ari(lb, Z.cl.values - 1)))
    res['cluster_sensitivity'] = sens
    runs = sorted(glob.glob(f'{HDD}/run_ccv2chk_*/reloc.csv')); RUN = {}
    ari_runs = []
    for r in runs:
        name = r.split('/')[-2].replace('run_ccv2chk_', ''); D = load(r, Z.index)
        RUN[name] = D
        cm = Z.index.isin(D.index); lb = dbscan(D.loc[Z.index[cm], ['X', 'Y', 'Z']].values, EPS, MS)
        ari_runs.append(dict(run=name, n=int(cm.sum()), n_clusters=int(lb.max() + 1), ari=ari(lb, Z.cl.values[cm] - 1)))
    res['cluster_runs'] = ari_runs
    print('cluster ARI over 28 re-runs: min %.2f median %.2f; n clusters %s' % (min(a['ari'] for a in ari_runs), np.median([a['ari'] for a in ari_runs]),
          sorted(set(a['n_clusters'] for a in ari_runs))), flush=True)

    # ---- repeaters, mechanisms ----
    E = pd.read_csv(f'{R0}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
    famsize = E.groupby('fam').size(); E = E[E.fam.map(famsize) >= 2]
    Z['rep_fam'] = Z.index.map(E.drop_duplicates('EventID').set_index('EventID').fam).astype('Int64')
    C9 = pd.read_csv(f'{R0}/data/sci/repeaters_2008_2026/clusters.csv').drop_duplicates('EventID').set_index('EventID')
    Z['fixed_95'] = Z.index.map(C9.fixed_95).fillna(-1).astype(int)
    FM = pd.read_csv(f'{R0}/data/faults/cat/focal_mechanisms.csv'); FM['eid'] = FM.id.str.replace('nc', '', regex=False)
    FM = FM[FM.eid.str.isdigit()]; FM['eid'] = FM.eid.astype(int); FM = FM.drop_duplicates('eid').set_index('eid')
    D2 = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/DS2-MTJ_2022_mechanisms.csv'); D2.columns = ['yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'lat', 'lon', 'z', 'mag', 'strike', 'dip', 'rake', 'cl', 'eid']
    D2['t'] = pd.to_datetime(dict(year=D2.yr, month=D2.mo, day=D2.dy, hour=D2.hr, minute=D2.mi)) + pd.to_timedelta(D2.sc, unit='s')
    mech = []
    for i, r in Z.iterrows():
        if i in FM.index:
            f = FM.loc[i]; mech.append(dict(id=i, src='NCSN', cl=r.cl, t=r.t, mag=r.mag, s1=f.strike1, d1=f.dip1, r1=f.rake1, nsta=f.nsta))
        dt = np.abs((D2.t - r.t).dt.total_seconds())
        if dt.min() < 2.0:
            f = D2.loc[dt.idxmin()]; mech.append(dict(id=i, src=f'Shelly DS2 cl{int(f.cl)}', cl=r.cl, t=r.t, mag=r.mag, s1=f.strike, d1=f.dip, r1=f.rake, nsta=np.nan))
    MC = pd.DataFrame(mech)
    if len(MC):
        a2 = np.array([FS.aux_plane(*v) for v in MC[['s1', 'd1', 'r1']].values]); MC['s2'], MC['d2'], MC['r2'] = a2.T
        n1 = normal_sd(MC.s1.values, MC.d1.values); u1 = slipvec(MC.s1.values, MC.d1.values, MC.r1.values)
        Pa = n1 - u1; Pa *= np.where(Pa[:, 2] > 0, -1, 1)[:, None]; Ta = n1 + u1; Ta *= np.where(Ta[:, 2] > 0, -1, 1)[:, None]
        MC['P_trend'] = np.degrees(np.arctan2(Pa[:, 0], Pa[:, 1])) % 360; MC['P_plunge'] = np.degrees(np.arcsin(-Pa[:, 2] / np.linalg.norm(Pa, axis=1)))
        MC['T_trend'] = np.degrees(np.arctan2(Ta[:, 0], Ta[:, 1])) % 360; MC['T_plunge'] = np.degrees(np.arcsin(-Ta[:, 2] / np.linalg.norm(Ta, axis=1)))
    print(f'mechanisms matched to zone events: {len(MC)} ({(MC.cl > 0).sum() if len(MC) else 0} in clusters)', flush=True)

    # ---- per-cluster summary ----
    def episodes(t, gap=7):
        t = np.sort(t.values); return int(1 + np.sum(np.diff(t) > np.timedelta64(gap, 'D'))) if len(t) else 0
    per = [('pre_Petrolia', T0, T_PET), ('Petrolia_M64', T_PET, T64), ('M64_M70', T64, T70), ('post_M70', T70, T_END)]
    rows = []
    for k in [0] + K:
        g = Z[Z.cl == k]; c = g[['X', 'Y', 'Z']].mean()
        nm = min(NAMED, key=lambda q: np.linalg.norm(np.array(NAMED[q]) - c.values)); dn = np.linalg.norm(np.array(NAMED[nm]) - c.values)
        d = dict(cl=k, n=len(g), t_first=g.t.min(), t_last=g.t.max(), M_min=g.mag.min(), M_max=g.mag.max(),
                 x=c.X, y=c.Y, z=c.Z, in_user_box=bool(inbox(pd.DataFrame(dict(X=[c.X], Y=[c.Y], Z=[c.Z])), UBOX)[0]),
                 name=(nm if dn < 1.0 else '') if k > 0 else 'unclustered', name_dist_km=dn if k > 0 else np.nan,
                 n_episodes=episodes(g.t), n_rep_family=int(g.rep_fam.notna().sum()), rep_families=','.join(map(str, sorted(g.rep_fam.dropna().unique()))),
                 n_mech=int((MC.cl == k).sum()) if len(MC) else 0)
        for p, a, b in per:
            d[f'n_{p}'] = int(g.t.between(a, b, inclusive='left').sum())
        rows.append(d)
    CL = pd.DataFrame(rows)
    print(CL[['cl', 'name', 'n', 't_first', 't_last', 'M_max', 'x', 'y', 'z', 'n_episodes', 'n_rep_family', 'n_mech', 'n_pre_Petrolia', 'n_Petrolia_M64',
              'n_M64_M70', 'n_post_M70']].to_string(float_format=lambda v: f'{v:.2f}'), flush=True)

    # ---- planes ----
    POS = {'main': Z[['X', 'Y', 'Z']]}; POS.update({k: v[['X', 'Y', 'Z']] for k, v in RUN.items()})
    nf = normal_sd(AZF, 90.)[0]
    exp_n = {k: normal_sd(v[0], 90.)[0] for k, v in EXPECT.items()}
    iso = RNG.normal(size=(200000, 3)); iso /= np.linalg.norm(iso, axis=1)[:, None]
    iso_near = np.min(np.stack([ang(iso, np.broadcast_to(e, iso.shape)) for e in exp_n.values()]), 0)
    PL, BOOT = [], {}
    for k in K:
        ids = Z.index[Z.cl == k]; n = len(ids)
        if n < 5:
            continue
        X0 = POS['main'].loc[ids].values; w, v = pca(X0); nrm = f2geo(v[:, 2])[0]; ax1 = f2geo(v[:, 0])[0]
        stk, dip = sd_from_normal(nrm); stk, dip = stk[0], dip[0]; nrm = normal_sd(stk, dip)[0]
        # relative location error over the 29 runs (event position about the cluster centroid in that run)
        rel = []
        for nm_, D in POS.items():
            ii = ids[ids.isin(D.index)]; Q = D.loc[ii].values; rel.append(pd.DataFrame(Q - Q.mean(0), index=ii))
        Rr = pd.concat(rel); sig = np.sqrt((Rr.groupby(level=0).std() ** 2).mean(axis=1)).median()
        lsqr = Z.loc[ids, ['ex', 'ey', 'ez']].median().values / 1e3
        # bootstraps
        nb_ev = []
        for _ in range(2000):
            nb_ev.append(f2geo(pca(X0[RNG.integers(0, n, n)])[1][:, 2])[0])
        nb_run = []
        for nm_, D in POS.items():
            if nm_ == 'main':
                continue
            ii = ids[ids.isin(D.index)]; nb_run.append(f2geo(pca(D.loc[ii].values)[1][:, 2])[0])
        names_run = [q for q in POS if q != 'main']; nb_cmb = []
        for _ in range(2000):
            D = POS[names_run[RNG.integers(len(names_run))]]; ii = ids[ids.isin(D.index)]; Q = D.loc[ii].values
            nb_cmb.append(f2geo(pca(Q[RNG.integers(0, len(Q), len(Q))])[1][:, 2])[0])
        nb_ev, nb_run, nb_cmb = map(np.array, (nb_ev, nb_run, nb_cmb)); BOOT[f'cl{k}_events'] = nb_ev; BOOT[f'cl{k}_runs'] = nb_run; BOOT[f'cl{k}_combined'] = nb_cmb
        cone = {q: float(np.percentile(ang(b, np.broadcast_to(nrm, b.shape)), 95)) for q, b in (('events', nb_ev), ('runs', nb_run), ('combined', nb_cmb))}
        sb, db = sd_from_normal(nb_cmb, ref=nrm); sb = (sb - stk + 180) % 360 - 180 + stk
        # resolved-plane tests
        l23 = 0.5 * (w[1] + w[2]); rnull = []
        for _ in range(2000):
            Q = RNG.normal(size=(n, 3)) * np.sqrt([w[0], l23, l23]); ww = pca(Q)[0]; rnull.append(ww[2] / ww[1])
        p_planar = float(np.mean(np.array(rnull) <= w[2] / w[1]))
        Lp, Wp = np.sqrt(12 * max(w[0] - sig ** 2, 1e-4)), np.sqrt(12 * max(w[1] - sig ** 2, 1e-4)); rec = []
        for _ in range(500):
            Rm = np.linalg.qr(RNG.normal(size=(3, 3)))[0]
            Q = np.c_[RNG.uniform(-Lp / 2, Lp / 2, n), RNG.uniform(-Wp / 2, Wp / 2, n), np.zeros(n)] @ Rm.T + RNG.normal(0, sig, (n, 3))
            rec.append(ang(pca(Q)[1][:, 2], Rm[:, 2])[0])
        rec95 = float(np.percentile(rec, 95)); rec = []
        for _ in range(500):
            Rm = np.linalg.qr(RNG.normal(size=(3, 3)))[0]; s100 = max(sig, 0.1)
            Lq, Wq = np.sqrt(12 * max(w[0] - s100 ** 2, 1e-4)), np.sqrt(12 * max(w[1] - s100 ** 2, 1e-4))
            Q = np.c_[RNG.uniform(-Lq / 2, Lq / 2, n), RNG.uniform(-Wq / 2, Wq / 2, n), np.zeros(n)] @ Rm.T + RNG.normal(0, s100, (n, 3))
            rec.append(ang(pca(Q)[1][:, 2], Rm[:, 2])[0])
        rec95_100 = float(np.percentile(rec, 95))
        d = dict(cl=k, n=n, strike=stk, dip=dip, strike_ci=np.percentile(sb, [2.5, 97.5]).tolist(), dip_ci=np.percentile(db, [2.5, 97.5]).tolist(),
                 cone95_events=cone['events'], cone95_runs=cone['runs'], cone95_combined=cone['combined'],
                 L_km=np.sqrt(12 * w[0]), W_km=np.sqrt(12 * w[1]), T_km=np.sqrt(12 * w[2]), sd1=np.sqrt(w[0]), sd2=np.sqrt(w[1]), sd3=np.sqrt(w[2]),
                 planarity=(w[1] - w[2]) / w[0], linearity=(w[0] - w[1]) / w[0], lam3_over_lam2=w[2] / w[1], p_planar_vs_cigar=p_planar,
                 sig_rel_km=sig, lsqr_err_km=float(np.median(lsqr)), synth_recovery95_deg=rec95, synth_recovery95_deg_sig100m=rec95_100,
                 axis1_trend=float(np.degrees(np.arctan2(ax1[0], ax1[1])) % 360), axis1_plunge=float(np.degrees(np.arcsin(abs(ax1[2])))),
                 angle_to_M64=float(ang(nrm, nf)[0]))
        dd = {q: float(ang(nrm, e)[0]) for q, e in exp_n.items()}; best = min(dd, key=dd.get)
        d.update({f'ang_{q}': a_ for q, a_ in dd.items()}); d['nearest_expected'] = best; d['ang_nearest'] = dd[best]
        d['p_random_as_close'] = float(np.mean(iso_near <= dd[best]))
        ok = (p_planar < 0.05) and (cone['combined'] < 30)
        d['status'] = 'resolved' if ok and rec95_100 < 30 else 'conditional (needs ~10 m errors)' if ok and rec95 < 30 else 'unresolved'
        # mechanisms on this cluster
        if len(MC) and (MC.cl == k).any():
            mk = MC[MC.cl == k]; a1 = ang(normal_sd(mk.s1.values, mk.d1.values), np.broadcast_to(nrm, (len(mk), 3)))
            a2_ = ang(normal_sd(mk.s2.values, mk.d2.values), np.broadcast_to(nrm, (len(mk), 3)))
            cl_s = np.where(a1 <= a2_, mk.s1, mk.s2); cl_d = np.where(a1 <= a2_, mk.d1, mk.d2); cl_r = np.where(a1 <= a2_, mk.r1, mk.r2)
            MC.loc[mk.index, 'ang_np1'] = a1; MC.loc[mk.index, 'ang_np2'] = a2_; MC.loc[mk.index, 'ang_closer'] = np.minimum(a1, a2_)
            MC.loc[mk.index, 'closer_strike'] = cl_s; MC.loc[mk.index, 'closer_dip'] = cl_d; MC.loc[mk.index, 'closer_rake'] = cl_r
            MC.loc[mk.index, 'closer_sense'] = [sense(r_) for r_ in cl_r]
            uu = []
            for s_, d_, r_ in zip(cl_s, cl_d, cl_r):
                nm = normal_sd(s_, d_)[0]; u = slipvec(s_, d_, r_)[0]; sg = np.sign(nm @ nrm); uu.append(sg * u)
            rk = [rake_on(nrm, stk, dip, u) for u in uu]; MC.loc[mk.index, 'rake_on_cluster_plane'] = rk
            d['mech_rake'] = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(rk))))))
            d['mech_rake_resultant'] = float(np.abs(np.mean(np.exp(1j * np.radians(rk)))))
            d['mech_median_ang_closer'] = float(np.median(np.minimum(a1, a2_))); d['mech_frac_within30'] = float(np.mean(np.minimum(a1, a2_) <= 30))
            d['mech_senses'] = ','.join(f'{s_}:{c_}' for s_, c_ in pd.Series([sense(r_) for r_ in rk]).value_counts().items())
            pt = np.radians(2 * mk.P_trend.values); d['mech_P_trend_axialmean'] = float((np.degrees(np.angle(np.mean(np.exp(1j * pt)))) / 2) % 180)
        PL.append(d)
        print(f'C{k} [{d["status"]}] n {n}: strike {stk:.0f} dip {dip:.0f} (strike 95% {np.round(d["strike_ci"]).astype(int).tolist()}, dip {np.round(d["dip_ci"]).astype(int).tolist()}), '
              f'cone95 ev/runs/comb {cone["events"]:.0f}/{cone["runs"]:.0f}/{cone["combined"]:.0f} deg; L/W/T {d["L_km"]:.2f}/{d["W_km"]:.2f}/{d["T_km"]:.2f} km; '
              f'sig_rel {sig * 1e3:.0f} m; p(planar vs cigar) {p_planar:.3f}; synth rec95 {rec95:.0f} deg ({rec95_100:.0f} with 100 m); nearest {best} {dd[best]:.0f} deg '
              f'(random plane as close: {d["p_random_as_close"]:.2f}); to M6.4 {d["angle_to_M64"]:.0f} deg'
              + (f'; mechs {int((MC.cl == k).sum())} closer-plane median ang {d["mech_median_ang_closer"]:.0f}, rake on plane {d["mech_rake"]:.0f} ({d["mech_senses"]})'
                 if 'mech_rake' in d else ''), flush=True)
    lb6 = dbscan(P, 0.6, MS); alt = []
    for q in range(lb6.max() + 1):
        mem = lb6 == q; parts = sorted(set(Z.cl.values[mem]) - {0})
        if len(parts) > 1:
            X0 = P[mem]; w, v = pca(X0); s6, d6 = sd_from_normal(f2geo(v[:, 2])[0]); n6 = normal_sd(s6, d6)[0]
            bb = np.array([f2geo(pca(X0[RNG.integers(0, mem.sum(), mem.sum())])[1][:, 2])[0] for _ in range(1000)])
            alt.append(dict(eps=0.6, merges=parts, n=int(mem.sum()), strike=float(s6[0]), dip=float(d6[0]), cone95_events=float(np.percentile(ang(bb, np.broadcast_to(n6, bb.shape)), 95)),
                            L_km=float(np.sqrt(12 * w[0])), W_km=float(np.sqrt(12 * w[1])), T_km=float(np.sqrt(12 * w[2])), angle_to_M64=float(ang(n6, nf)[0])))
            print(f'alternative level eps 0.6 merges clusters {parts}: n {mem.sum()} strike {s6[0]:.0f} dip {d6[0]:.0f} L/W/T {alt[-1]["L_km"]:.2f}/{alt[-1]["W_km"]:.2f}/{alt[-1]["T_km"]:.2f} km '
                  f'(cone95 {alt[-1]["cone95_events"]:.0f} deg) -- the plane through two separate groups', flush=True)
    res['alternative_level_eps0.6'] = alt
    # regional stress from the zone's own mechanisms: axial mean P trend -> Coulomb-optimal planes (mu 0.6: 29.5 deg from sigma1)
    if len(MC):
        pt = np.radians(2 * MC.P_trend.values); s1r = float((np.degrees(np.angle(np.mean(np.exp(1j * pt)))) / 2) % 180)
        Rbar = float(np.abs(np.mean(np.exp(1j * pt)))); REG = {'mech LL optimal (sigma1+29.5)': (s1r + 29.5) % 360, 'mech RL optimal (sigma1-29.5)': (s1r - 29.5) % 360}
        res['mech_P_axial_mean'] = dict(trend=s1r, R=Rbar, n=int(len(MC)), median_plunge=float(MC.P_plunge.median()))
        print(f'zone mechanisms (n {len(MC)}): axial-mean P trend {s1r:.0f} deg (R {Rbar:.2f}, median plunge {MC.P_plunge.median():.0f}); '
              f'Coulomb-optimal vertical planes: LL {REG["mech LL optimal (sigma1+29.5)"]:.0f}, RL {REG["mech RL optimal (sigma1-29.5)"]:.0f}; '
              f'M6.4 plane at {((AZF - s1r + 90) % 180) - 90:.0f} deg from that P trend', flush=True)
        reg_n = {k: normal_sd(v, 90.)[0] for k, v in REG.items()}
        iso_reg = np.min(np.stack([ang(iso, np.broadcast_to(e, iso.shape)) for e in reg_n.values()]), 0)
        for d in PL:
            nrm = normal_sd(d['strike'], d['dip'])[0]; dd = {q: float(ang(nrm, e)[0]) for q, e in reg_n.items()}; b = min(dd, key=dd.get)
            d.update({f'ang_{q}': a_ for q, a_ in dd.items()}); d['nearest_mech_optimal'] = b; d['ang_nearest_mech_optimal'] = dd[b]
            d['p_random_as_close_mech_optimal'] = float(np.mean(iso_reg <= dd[b]))
            print(f'   C{d["cl"]}: nearest regional-optimal plane {b} {dd[b]:.0f} deg (random plane as close {d["p_random_as_close_mech_optimal"]:.2f}); '
                  f'nearest M6.4-Riedel-set member {d["nearest_expected"]} {d["ang_nearest"]:.0f} deg (random {d["p_random_as_close"]:.2f})', flush=True)
    PLd = pd.DataFrame(PL); res['expected'] = {k: dict(strike=v[0], sense=v[1]) for k, v in EXPECT.items()}
    np.savez(f'{OUT}/boot_normals.npz', **BOOT)

    # ---- time-dependent location bias check: repeating-family members (same source patch) over the whole relocated catalogue ----
    Rf = M[~flagged].copy(); Rf['fam'] = Rf.index.map(E.drop_duplicates('EventID').set_index('EventID').fam); pairs = []
    for f, g in Rf[Rf.fam.notna()].groupby('fam'):
        g = g.sort_values('t'); A = g[['X', 'Y', 'Z']].values; tt_ = g.t.values
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                pairs.append(dict(fam=f, t1=tt_[i], t2=tt_[j], dt_yr=(tt_[j] - tt_[i]) / np.timedelta64(1, 'D') / 365.25, dz=A[j, 2] - A[i, 2], dh=float(np.hypot(*(A[j, :2] - A[i, :2])))))
    PRd = pd.DataFrame(pairs); rb = {}
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 5), (5, 20)):
        q = PRd[(PRd.dt_yr >= lo) & (PRd.dt_yr < hi)]
        rb[f'dt_{lo}-{hi}yr'] = dict(n_pairs=int(len(q)), dz_median=float(q.dz.median()), absdz_median=float(q.dz.abs().median()), dh_median=float(q.dh.median()))
    q = PRd[(PRd.t1 < np.datetime64('2021-07-01')) & (PRd.t2 > np.datetime64('2022-01-01'))]
    rb['straddle_2021'] = dict(n_pairs=int(len(q)), n_fam=int(q.fam.nunique()), dz_median=float(q.dz.median()) if len(q) else None)
    slopes = []
    for f, g in Rf[Rf.fam.notna()].groupby('fam'):
        ty_ = (g.t - g.t.min()).dt.total_seconds().values / 3.15576e7
        if len(g) >= 2 and ty_.max() > 1:
            slopes.append(stats.linregress(ty_, g.Z.values).slope)
    rb['families_span_gt1yr'] = dict(n=len(slopes), dz_dt_median_km_per_yr=float(np.median(slopes)), iqr=np.percentile(slopes, [25, 75]).tolist())
    c1 = {}
    for k in K:
        g = Z[(Z.cl == k) & Z.rep_fam.notna()]
        for f, h in g.groupby('rep_fam'):
            if len(h) >= 2:
                c1[f'cl{k}_fam{int(f)}'] = dict(n=int(len(h)), t0=str(h.t.min().date()), t1=str(h.t.max().date()), z_first=float(h.sort_values('t').Z.iloc[0]),
                                               z_last=float(h.sort_values('t').Z.iloc[-1]), dz=float(h.sort_values('t').Z.iloc[-1] - h.sort_values('t').Z.iloc[0]))
    rb['cluster_families'] = c1
    g1 = Z[Z.cl == 1]
    if len(g1):
        e_, l_ = g1[g1.t < pd.Timestamp('2022-01-01')], g1[g1.t >= pd.Timestamp('2022-01-01')]
        rb['C1_depth_step'] = dict(n_2015_21=int(len(e_)), z_median_2015_21=float(e_.Z.median()), n_2022_24=int(len(l_)), z_median_2022_24=float(l_.Z.median()),
                                   step_km=float(l_.Z.median() - e_.Z.median()), spearman_depth_time=float(stats.spearmanr(g1.t.values.astype(float), g1.Z)[0]),
                                   drift_bound_km_2015_24=float(np.median(slopes) * 9), note='up to ~0.1 km of the step may be time-dependent location drift')
    res['repeater_colocation'] = rb; print('repeating-family pairs (whole relocated catalogue): ' + json.dumps(rb, default=float), flush=True)

    # ---- migration within clusters ----
    MG = []
    for k in K:
        ids = Z.index[Z.cl == k]; n = len(ids)
        if n < 8:
            continue
        tt = (Z.loc[ids, 't'] - Z.loc[ids, 't'].min()).dt.total_seconds().values / 86400.
        pr = PLd[PLd.cl == k]

        def stats_for(Q, tt):
            o = np.argsort(tt, kind='stable'); Q, tq = Q[o], tt[o]; r = np.linalg.norm(Q - Q[0], axis=1)[1:]; t1 = tq[1:] - tq[0]
            w, v = pca(Q); a1 = (Q - Q.mean(0)) @ v[:, 0]
            rho_r = stats.spearmanr(t1, r)[0]; rho_a = abs(stats.spearmanr(tq, a1)[0])
            return rho_r, rho_a, r, t1, a1, tq
        Q0 = POS['main'].loc[ids].values; rho_r, rho_a, r, t1, a1, tq = stats_for(Q0, tt)
        nr, na = [], []
        for _ in range(5000):
            a_, b_ = stats_for(Q0, RNG.permutation(tt))[:2]; nr.append(a_); na.append(b_)
        pr_r = float(np.mean(np.array(nr) >= rho_r)); pr_a = float(np.mean(np.array(na) >= rho_a))
        lt = np.log10(t1 + 1.0); sl_log = stats.linregress(lt, r); sl_lin = stats.linregress(t1 / 365.25, r)
        rr = []
        for nm_, D in POS.items():
            if nm_ == 'main':
                continue
            ii = ids[ids.isin(D.index)]; t_ = (Z.loc[ii, 't'] - Z.loc[ii, 't'].min()).dt.total_seconds().values / 86400.
            rr.append(stats_for(D.loc[ii].values, t_)[0])
        # direction: last third minus first third centroid, in the cluster's plane frame
        o = np.argsort(tt); m3 = max(2, n // 3); dvec = Q0[o[-m3:]].mean(0) - Q0[o[:m3]].mean(0)
        dg = f2geo(dvec)[0]
        MG.append(dict(cl=k, n=n, span_days=float(tt.max()), rho_dist_time=rho_r, p_shuffle_dist=pr_r, rho_axis_time_abs=rho_a, p_shuffle_axis=pr_a,
                       rho_dist_runs_min=float(np.min(rr)), rho_dist_runs_max=float(np.max(rr)),
                       slope_km_per_log10day=sl_log.slope, r2_log=sl_log.rvalue ** 2, slope_km_per_yr=sl_lin.slope, r2_lin=sl_lin.rvalue ** 2,
                       max_dist_km=float(r.max()), shift_first_to_last_third_km=float(np.linalg.norm(dvec)),
                       shift_dx=float(dvec[0]), shift_dy=float(dvec[1]), shift_dz=float(dvec[2]),
                       shift_trend=float(np.degrees(np.arctan2(dg[0], dg[1])) % 360)))
        print(f'C{k} migration: rho(dist from 1st, time) {rho_r:+.2f} p {pr_r:.3f} (runs {np.min(rr):+.2f}..{np.max(rr):+.2f}); |rho(axis, time)| {rho_a:.2f} p {pr_a:.3f}; '
              f'slope {sl_log.slope:.2f} km/log10 d (R2 {sl_log.rvalue ** 2:.2f}) vs {sl_lin.slope:.2f} km/yr (R2 {sl_lin.rvalue ** 2:.2f}); '
              f'first->last third {np.linalg.norm(dvec):.2f} km (dx {dvec[0]:+.2f} dy {dvec[1]:+.2f} dz {dvec[2]:+.2f})', flush=True)
    MGd = pd.DataFrame(MG)

    # ---- progression across clusters, 2014 -> M6.4 ----
    pre = Z[Z.t < T64]; ty = (pre.t - T0).dt.total_seconds().values / 3.15576e7 + 2014
    prog = {}
    for lab, sel in (('all_zone', np.ones(len(pre), bool)), ('clustered', pre.cl.values > 0)):
        for q in ('Y', 'X'):
            v_ = pre[q].values[sel]; t_ = ty[sel]; rho = stats.spearmanr(t_, v_)[0]
            nul = np.array([stats.spearmanr(RNG.permutation(t_), v_)[0] for _ in range(5000)])
            prog[f'{lab}_{q}'] = dict(n=int(sel.sum()), rho=float(rho), p_two_sided_event_shuffle=float(np.mean(np.abs(nul) >= abs(rho))),
                                      slope_km_per_yr=float(stats.linregress(t_, v_).slope))
    cc = pre[pre.cl > 0].groupby('cl').agg(t=('t', 'median'), X=('X', 'mean'), Y=('Y', 'mean'), n=('t', 'size'))
    cc = cc[cc.n >= 3]; tm = (cc.t - T0).dt.total_seconds().values
    for q in ('Y', 'X'):
        rho = stats.spearmanr(tm, cc[q].values)[0]; allp = [stats.spearmanr(np.array(p_), cc[q].values)[0] for p_ in permutations(tm)]
        prog[f'cluster_level_{q}'] = dict(k=int(len(cc)), rho=float(rho), p_exact_two_sided=float(np.mean(np.abs(allp) >= abs(rho) - 1e-12)))
    yr = []
    for nm_, D in POS.items():
        ii = pre.index[pre.index.isin(D.index)]; yr.append(stats.spearmanr(ty[pre.index.isin(D.index)], D.loc[ii, 'Y'].values)[0])
    prog['all_zone_Y_rho_over_runs'] = [float(np.min(yr)), float(np.max(yr))]
    cen = Z[Z.cl > 0].groupby('cl')[['X', 'Y', 'Z']].mean()
    if 2 in cen.index and 4 in cen.index:
        dv = cen.loc[4] - cen.loc[2]
        prog['C4_minus_C2_centroid'] = dict(dx=float(dv.X), dy=float(dv.Y), dz=float(dv.Z), dist_km=float(np.linalg.norm(dv.values)),
                                            note='2021-22 swarm vs 2015-16 swarm: offset, not tested as migration (k = 4 clusters: min exact p 0.083)')
    res['progression'] = prog
    print('progression 2014->M6.4 (Y = signed distance, negative = south; rho > 0 = toward the fault):', json.dumps(prog, default=float), flush=True)

    # ---- rates ----
    durs = {p: (b - a).total_seconds() / 3.15576e7 for p, a, b in per}
    RT = []
    for k in [0] + K + ['all']:
        for mmin in (1.5, 2.0):
            g = Z[(Z.mag >= mmin) & ((Z.cl == k) if k != 'all' else True)]
            d = dict(cl=k, Mmin=mmin)
            for p, a, b in per:
                gg = g[g.t.between(a, b, inclusive='left')]; d[f'n_{p}'] = len(gg); d[f'ep_{p}'] = episodes(gg.t); d[f'rate_{p}'] = len(gg) / durs[p]
            n_pre = len(g[g.t.between(T0, T64, inclusive='left')]); n_post = len(g[g.t.between(T64, T_END, inclusive='left')])
            e_pre = episodes(g[g.t.between(T0, T64, inclusive='left')].t); e_post = episodes(g[g.t.between(T64, T_END, inclusive='left')].t)
            Tpre, Tpost = (T64 - T0).total_seconds() / 3.15576e7, (T_END - T64).total_seconds() / 3.15576e7
            fpost = Tpost / (Tpre + Tpost)
            d.update(n_pre_M64=n_pre, n_post_M64=n_post, ep_pre_M64=e_pre, ep_post_M64=e_post,
                     ratio_post_pre=(n_post / Tpost) / (n_pre / Tpre) if n_pre else np.nan,
                     p_lower_events=float(stats.binom.cdf(n_post, n_pre + n_post, fpost)) if n_pre + n_post else np.nan,
                     p_lower_episodes=float(stats.binom.cdf(e_post, e_pre + e_post, fpost)) if e_pre + e_post else np.nan)
            n_ip = d['n_pre_Petrolia']; Tip = durs['pre_Petrolia']; f2 = Tpost / (Tip + Tpost)
            d.update(ratio_post_vs_prePetrolia=(n_post / Tpost) / (n_ip / Tip) if n_ip else np.nan,
                     p_lower_vs_prePetrolia_events=float(stats.binom.cdf(n_post, n_ip + n_post, f2)) if n_ip + n_post else np.nan,
                     p_lower_vs_prePetrolia_episodes=float(stats.binom.cdf(e_post, d['ep_pre_Petrolia'] + e_post, f2)) if d['ep_pre_Petrolia'] + e_post else np.nan)
            yrs = g[(g.t < T64)].t.dt.year.nunique() if k != 'all' else 99
            d['informative'] = bool(k == 'all' or (k != 0 and yrs >= 5)); d['n_years_active_pre_M64'] = int(yrs)
            RT.append(d)
    RTd = pd.DataFrame(RT); res['durations_yr'] = durs
    print(RTd[RTd.Mmin == 1.5][['cl', 'n_pre_Petrolia', 'n_Petrolia_M64', 'n_M64_M70', 'n_post_M70', 'ep_pre_M64', 'ep_post_M64', 'ratio_post_pre', 'p_lower_events',
                                'p_lower_episodes', 'ratio_post_vs_prePetrolia', 'p_lower_vs_prePetrolia_episodes']].round(3).to_string(), flush=True)
    # long-term ComCat context (catalogue locations, user box)
    Cc = FS._C.copy() if hasattr(FS, '_C') else None
    if Cc is not None:
        Cc['X'], Cc['Y'] = xy(Cc.latitude.values, Cc.longitude.values); Cc['Z'] = Cc.depth
        cz = Cc[inbox(Cc, UBOX) & (Cc.mag >= 1.5)]
        res['comcat_userbox_M15_per_year'] = {int(k): int(v) for k, v in cz.groupby(cz.t.dt.year).size().items()}
        res['comcat_coverage'] = [str(Cc.t.min()), str(Cc.t.max())]
        cz2 = cz[cz.mag >= 2.0]; res['comcat_userbox_M20_per_year'] = {int(k): int(v) for k, v in cz2.groupby(cz2.t.dt.year).size().items()}
        print('ComCat user box M>=2.0 per year:', res['comcat_userbox_M20_per_year'], flush=True)
        print('ComCat (catalogue locations) user box M>=1.5 per year:', res['comcat_userbox_M15_per_year'], flush=True)

    # ---- stress ----
    DC = []
    e_ = (Z.lon.values - EPI[1]) * KX; n_ = (Z.lat.values - EPI[0]) * KY
    for m in ('Model_Depth_Constrained', 'Model_Unconstrained'):
        a, zs, ends, SS, DS = FS.build(m); tris, ss, ds, su, info = FS.mesh(zs, ends, SS, DS, h=0.4, smooth='gauss')
        FS._W['tris'], FS._W['sl'] = tris, FS.slips_cutde(tris, ss, ds, su)
        Sev = FS.stress(np.c_[e_, n_, -Z.Z.values])
        pr = FS.project_en(e_, n_, Z.Z.values, ends)
        tf, sf = FS.resolve(Sev, AZF)                                            # fault-parallel LL receiver for reference
        Z[f'dcfs_faultpar_{m[6:11]}'] = (tf + MUF * sf) / 1e6; Z[f'd_model_{m[6:11]}'] = pr.d.values
        for _, pl in PLd.iterrows():
            k = int(pl.cl); sel = (Z.cl == k).values; nrm = normal_sd(pl.strike, pl.dip)[0]
            cen = Z.loc[sel, ['lat', 'lon', 'Z']].mean(); ce = (cen.lon - EPI[1]) * KX; cn = (cen.lat - EPI[0]) * KY
            g = np.arange(-0.5, 0.51, 0.5); GX, GY, GZ = np.meshgrid(g, g, g); Sc = FS.stress(np.c_[ce + GX.ravel(), cn + GY.ravel(), -(cen.Z + GZ.ravel())])
            S0 = Sc[13:14]                                                       # centre of the cube
            bn = BOOT[f'cl{k}_combined']; bs, bd = sd_from_normal(bn, ref=nrm)     # aligned: dip may pass 90, rake meaning kept (review fix 6)
            rakes = {'LL (rake 0)': 0.0, 'RL (rake 180)': 180.0}
            if 'mech_rake' in pl and np.isfinite(pl.get('mech_rake', np.nan)):
                rakes['mechanism'] = float(pl.mech_rake)
            for rn, rk in rakes.items():
                t_, s_ = FS.resolve(Sev[sel], pl.strike, pl.dip, rk); c_ = (t_ + MUF * s_) / 1e6
                tb, sbb = FS.resolve(np.repeat(S0, len(bs), 0), bs, bd, rk)       # orientation spread (rake kept relative to each plane's strike)
                tcu, scu = FS.resolve(Sc, pl.strike, pl.dip, rk)
                DC.append(dict(cl=k, plane_status=pl.status, model=m, rake_name=rn, rake=rk, n=int(sel.sum()), dcfs_median=float(np.median(c_)), dcfs_min=float(c_.min()), dcfs_max=float(c_.max()),
                               dtau_median=float(np.median(t_ / 1e6)), dsn_median=float(np.median(s_ / 1e6)), frac_pos=float(np.mean(c_ > 0)),
                               dcfs_orient_p2_5=float(np.percentile((tb + MUF * sbb) / 1e6, 2.5)), dcfs_orient_p97_5=float(np.percentile((tb + MUF * sbb) / 1e6, 97.5)),
                               dcfs_cube_min=float(((tcu + MUF * scu) / 1e6).min()), dcfs_cube_max=float(((tcu + MUF * scu) / 1e6).max()),
                               dcfs_faultpar_median=float(np.median(Z.loc[sel, f'dcfs_faultpar_{m[6:11]}'])), dist_to_model_plane_km=float(np.median(np.abs(pr.d.values[sel])))))
            print(f'{m[6:]:>17s} C{k}: ' + '; '.join(f'{q["rake_name"]} dCFS {q["dcfs_median"]:+.3f} MPa (orient {q["dcfs_orient_p2_5"]:+.3f}..{q["dcfs_orient_p97_5"]:+.3f}, '
                  f'cube {q["dcfs_cube_min"]:+.3f}..{q["dcfs_cube_max"]:+.3f}; dtau {q["dtau_median"]:+.3f} dsn {q["dsn_median"]:+.3f})' for q in DC if q['cl'] == k and q['model'] == m), flush=True)
        if len(MC):
            mm = MC[MC.cl > 0].copy()
            if len(mm) and 'closer_strike' in mm:
                ix = [Z.index.get_loc(i) for i in mm.id]; t_, s_ = FS.resolve(Sev[ix], mm.closer_strike.values, mm.closer_dip.values, mm.closer_rake.values)
                MC.loc[mm.index, f'dcfs_closer_{m[6:11]}'] = (t_ + MUF * s_) / 1e6
                o_s = np.array([FS.aux_plane(*v) for v in mm[['closer_strike', 'closer_dip', 'closer_rake']].values])
                t2, s2 = FS.resolve(Sev[ix], o_s[:, 0], o_s[:, 1], o_s[:, 2]); MC.loc[mm.index, f'dcfs_other_{m[6:11]}'] = (t2 + MUF * s2) / 1e6
    DCd = pd.DataFrame(DC)
    if len(MC) and 'dcfs_closer_Depth' in MC:
        print(MC[MC.cl > 0].groupby('cl')[['ang_closer', 'P_trend', 'dcfs_closer_Depth', 'dcfs_other_Depth', 'dcfs_closer_Uncon', 'dcfs_other_Uncon']].median().round(3).to_string(), flush=True)

    # ---- save ----
    Z.reset_index().drop(columns=['x', 'y', 'z']).to_csv(f'{OUT}/events.csv', index=False)
    CL.to_csv(f'{OUT}/clusters.csv', index=False); PLd.to_csv(f'{OUT}/planes.csv', index=False); MC.to_csv(f'{OUT}/mechanisms.csv', index=False)
    MGd.to_csv(f'{OUT}/migration.csv', index=False); RTd.to_csv(f'{OUT}/rates.csv', index=False); DCd.to_csv(f'{OUT}/dcfs.csv', index=False)
    json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1, default=str)
    print('saved', OUT, flush=True)


if __name__ == '__main__':
    main()
