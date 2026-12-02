#!/usr/bin/env python3
"""East end of the 2022 Ferndale rupture: does Vp/Vs at the Fortuna 2014 swarm patch differ from the 2022 slip box?
(user approved 2026-12-01; follows the reviewed static model scripts/sci_fd_static3d.py, plans/ferndale_static3d_code_review.md)

Question: the static model gives Fortuna box 1.777 vs slip box 1.75 and an east-west difference of 1-2 % that shrinks as the
hypocentres are freed. Is the Fortuna-patch value different from the slip box, or is it location trade-off?

PART T  (tomography; the reviewed main system of sci_fd_static3d.py: v2 cc product, fault grid, smoothing 20, damping 10,
  the same IRLS weights; reproduced first and checked against data/sci/ferndale_static3d/model.csv)
  Blocks (fault coordinates, km): fortuna x 26-31, |y| <= 2, z 16-20; slip_box x 0-16, |y| <= 2, z 14-22; slip_1620 (slip box at
  the Fortuna depth, z 16-20); west_match = mean of two blocks of the Fortuna size at the slip-box clusters (x 2-7 and 7-12,
  |y| <= 2, z 16-20); along_nbr = mean of x 20-25 and 33-38 (|y| <= 2, z 16-20: is Fortuna local or part of an eastern level?).
  Contrasts (d ln Vp/Vs, %): F_minus_slip, F_minus_slip1620, F_minus_west, F_minus_along, east_minus_west (as the reviewed run).
  Location handling (configurations):
    free_<s>      every event its own location term, prior sd s = 0.2 / 0.3 (main) / 0.5 / 1 / 2 km
    rigidF_<s>    Fortuna cluster (reloc grp 'Fortuna 2014', 76 events) held at its cc-hypoDD RELATIVE positions: penalty
                  (dx_e - mean_cluster dx)^2 / 0.02 km^2 (one common shift of the cluster stays free, prior s); others free
    rigidFS_<s>   as rigidF and the slip-box events (x 0-16, |y| <= 3, z 14-22) held as a second rigid cluster
    fixedF_0.3    Fortuna events not moved at all (prior 0.01 km), others 0.3 km
  Depth-bias check (review finding A: eastern shallow events move ~0.4 km deeper when freed): the reference positions of the
    events with x >= 18 km and z < 22 km are moved 0.4 km deeper (deepE+0.4) or shallower (deepE-0.4), or only the Fortuna
    events (deepF+-0.4), by d -> d - G_dx shift; then inverted free_0.3 and rigidF_0.3. If the contrast is a depth artefact
    it should follow the shift.
  Data-type variants under rigidF_0.3: catalogue only, cc only.
  Errors: delete-one-station jackknife (stations with >= 300 rows) for free_0.3, rigidF_0.3, rigidF_1.0, deepE+0.4 free_0.3;
    real final residuals of the configuration with a random sign per station code (24 draws).
  Recovery (each configuration's own factor; synthetic data on the 1-km lattice, no noise): +2 % Vp/Vs in the Fortuna box;
    +2 % in an east patch (x 24-34, |y| <= 3, z 14-22); -2 % in the slip box; +2 % Vp (not Vp/Vs) in the Fortuna box (leak);
    location error only (Fortuna events 0.4 km deeper in truth; eastern shallow events 0.4 km deeper);
    +2 % Fortuna Vp/Vs together with the Fortuna events 0.4 km deeper.
PART L  (local, relative; cc times only, no ray model, no absolute location)
  Lin & Shearer slope dtS ~ (Vp/Vs) dtP over stations for event pairs inside one cluster (estimator class Fit of
  scripts/sci_fd_insitu_cc.py, used unchanged: per-pair median demeaning, effective-variance Huber misfit, event bootstrap).
  Fortuna cluster vs the slip-box aftershocks (slip_patch block; and its west / east halves), cc v2 S-P product
  (data/sci/ferndale_ccdt_v2/sp_pairs.parquet, sel_main & same_era; rule R5), positions = cc hypoDD (run_cc_main).
  The absolute slope is not usable (reviewed: depends on the P:S noise ratio and separation); only the DIFFERENCE with the same
  estimator, the SAME stations (codes with >= 8 rows in both clusters) and matched separation bins is compared.
  Bootstrap over events of each cluster (disjoint events: difference sd from independent draws, 300 each).
  Variants: separation 0.3-1.0 km (main), 0-0.3, 0.6-1.0, all <= 1.0; components N, E (not NE); cc >= 0.85; all stations.
  Synthetic: true slope 1.78 for both clusters on their real geometry, observed residual scatter (and 'excess on P'),
  skip rate 0.02, 20 realisations: the difference of the recovered slopes is the estimator's own bias of the comparison.
Outputs data/sci/ferndale_static3d/eastend/: configs.csv, jackknife.csv, signflip.csv, recovery.csv, local_insitu.csv,
  local_synth.csv, summary.json.
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_eastend.py [--procs 16] [--nboot 300]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, argparse, pickle, types, zlib
from multiprocessing import Pool
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_static3d as S3          # noqa: E402  (reviewed static model; used unchanged)
import sci_fd_insitu_cc as IS         # noqa: E402  (in-situ estimator; used unchanged)

OUT = f'{ROOT}/data/sci/ferndale_static3d/eastend'
EB = dict(fortuna=((26, 31), (-2, 2), (16, 20)), slip_box=((0, 16), (-2, 2), (14, 22)), slip_1620=((0, 16), (-2, 2), (16, 20)),
          west_a=((2, 7), (-2, 2), (16, 20)), west_b=((7, 12), (-2, 2), (16, 20)), along_w=((20, 25), (-2, 2), (16, 20)),
          along_e=((33, 38), (-2, 2), (16, 20)), east=S3.BLOCKS['east'], west=S3.BLOCKS['west'])
CON = dict(F_minus_slip=('fortuna', ['slip_box']), F_minus_slip1620=('fortuna', ['slip_1620']), F_minus_west=('fortuna', ['west_a', 'west_b']),
           F_minus_along=('fortuna', ['along_w', 'along_e']), east_minus_west=('east', ['west']))
G = S3.GL
W_RIGID = 1 / 0.02                     # km^-1
NSF = 24
SYN = {}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def blocks(mc, kind='r'):
    """block means (%) of a cell vector (u or r part) and the contrasts."""
    o = {b: 100 * S3.block_mean(mc, bx)[0] for b, bx in EB.items()}
    for c, (a, bs) in CON.items():
        o[c] = o[a] - np.mean([o[b] for b in bs])
    return o


def contrasts(m):
    nc = G['off']['nc']
    r = blocks(m[nc:2 * nc]); u = blocks(m[:nc])
    return {**{f'{k}_VpVs': v for k, v in r.items()}, **{f'{k}_Vp': v for k, v in u.items() if k in CON or k in ('fortuna', 'slip_box')}}


def shift_vec(kind, dz):
    """location shift (km; TM east, north, depth) of the reference positions for the depth-bias check."""
    EV = G['P']['EV']; s = np.zeros((len(EV), 3))
    sel = dict(E=(EV.x.values >= 18) & (EV.z.values < 22), F=G['fort'])[kind]
    s[sel, 2] = dz
    return s.ravel()


def config_A(cfg, drop_code=None):
    """dense regularised normal matrix and rhs for a configuration."""
    off, P = G['off'], G['P']
    groups = cfg.get('groups', (0, 1, 2, 3)); sigx = cfg['sigx']
    A = np.zeros((off['N'], off['N']))
    for k in groups:
        A += G['A'][k]
    use = np.isin(G['grp'], groups)
    if drop_code is not None:
        r = np.flatnonzero(use & (G['cid'] == drop_code)); Gs = G['Gw'][r]
        A -= (Gs.T @ Gs).toarray(); use[r] = False
    S3.reg_add(A, S3.GL['lam_s'], S3.GL['lam_d'], sigx, off, P)
    dx0 = off['dx']
    for cl in cfg.get('rigid', []):                    # rigid cluster: penalty on deviation from the cluster-mean shift
        ev = G[cl]; n = len(ev); Mproj = (np.eye(n) - 1.0 / n) * W_RIGID ** 2
        for k in range(3):
            I = dx0 + 3 * ev + k; A[np.ix_(I, I)] += Mproj
    if cfg.get('fixF'):
        for k in range(3):
            I = dx0 + 3 * G['fortidx'] + k; A[I, I] += 0.01 ** -2 - max(sigx, 1e-3) ** -2
    d = G['d'].copy()
    if cfg.get('shift'):
        d = d - G['Gdx'] @ shift_vec(*cfg['shift'])
    dw = G['wrow'] * d
    b = G['Gw'][use].T @ dw[use]
    return A, b, use, d


def run_cfg(task):
    """main solve of one configuration + sign-flip errors + recovery tests (all with this configuration's factor)."""
    name, cfg, full = task
    A, b, use, d = config_A(cfg)
    cf = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
    m = cho_solve(cf, b, check_finite=False)
    res = d - G['G'] @ m
    out = dict(name=name, m=m, chi2=float(((G['wrow'] * res)[use] ** 2).sum()), rms_dx_fort_km=float(np.sqrt(np.mean(m[G['off']['dx']:G['off']['st']].reshape(-1, 3)[G['fortidx']] ** 2))),
               dz_fort_mean_km=float(m[G['off']['dx']:G['off']['st']].reshape(-1, 3)[G['fortidx'], 2].mean()),
               dz_east_mean_km=float(m[G['off']['dx']:G['off']['st']].reshape(-1, 3)[G['eastidx'], 2].mean()))
    if not full:
        return out
    rng = np.random.default_rng(1234)
    sf = []
    for _ in range(NSF):
        dd = res * rng.choice([-1.0, 1.0], len(G['P']['codes']))[G['cid']]
        sf.append(contrasts(cho_solve(cf, G['Gw'][use].T @ (G['wrow'] * dd)[use], check_finite=False)))
    out['signflip'] = sf
    rec = {}
    for sn, dd in SYN.items():
        rec[sn] = contrasts(cho_solve(cf, G['Gw'][use].T @ (G['wrow'] * dd)[use], check_finite=False))
    out['recovery'] = rec
    return out


def run_jk(task):
    name, cfg, code = task
    A, b, use, d = config_A(cfg, drop_code=code)
    m = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), b, check_finite=False)
    return name, code, contrasts(m)


# ------------------------------------------------------------------------------------------------------------ part L
def local_job(t):
    """one (variant, cluster) estimate: slope, bootstrap draws, synthetic recoveries."""
    var, cl, nboot, nsyn = t
    q = G['LQ'][var][cl]
    F = IS.Fit(q, 4)
    if not F.ok or F.npairs < 10:
        return var, cl, None
    rng = np.random.default_rng(zlib.crc32(f'{var}|{cl}'.encode()))
    r = F.slope(); u, dres = F.resid(r)
    b = F.boot(nboot, rng)
    syn = {}
    if nsyn:
        for lab, kw in (('obs', dict(noise=1.0, obs_sigma=IS.rs(dres))), ('obs, excess on P', dict(noise=1.0, obs_sigma=IS.rs(dres), all_on_p=True))):
            syn[lab] = np.array([F.synth(rng, skip_rate=0.02, **kw) for _ in range(nsyn)])
    return var, cl, dict(slope=r, boot=b, n_pairs=F.npairs, n_events=len(F.events), n_rows=F.nrows, n_sta=F.nsta, sep_med=F.sep_med,
                         res_ms=IS.rs(dres) * 1e3, lever_ms=F.lever_obs * 1e3, syn=syn)


def prep_local():
    a = types.SimpleNamespace(sp=f'{ROOT}/data/sci/ferndale_ccdt_v2', sel='sel_main', all_eras=False,
                              reloc=f'{ROOT}/data/sci/ferndale_hypodd/run_cc_main/reloc.csv', max_sep_load=1.5)
    Rv = IS.load_events(a.reloc)
    cl = dict(fortuna=Rv.fortuna_2014, slip=Rv.slip_patch, slip_W=Rv.slip_patch_W, slip_E=Rv.slip_patch_E)
    rows = {s: IS.load_rows(a, sel=s) for s in ('sel_main', 'sel_N', 'sel_E')}

    def sub(Q, c):
        m = cl[c].reindex(Q.evid_i).fillna(False).values.astype(bool) & cl[c].reindex(Q.evid_j).fillna(False).values.astype(bool)
        return Q[m]
    LQ = {}
    for var, (sel, s0, s1, ccmin, common) in dict(main=('sel_main', 0.3, 1.0, 0, True), sep_0_03=('sel_main', 0.0, 0.3, 0, True),
                                                   sep_06_10=('sel_main', 0.6, 1.0, 0, True), sep_all=('sel_main', 0.0, 1.0, 0, True),
                                                   comp_N=('sel_N', 0.3, 1.0, 0, True), comp_E=('sel_E', 0.3, 1.0, 0, True),
                                                   cc085=('sel_main', 0.3, 1.0, 0.85, True), all_stations=('sel_main', 0.3, 1.0, 0, False)).items():
        Q = rows[sel]; Q = Q[(Q.sep_km > s0) & (Q.sep_km <= s1) & (Q.cc_P >= ccmin) & (Q.ccS >= ccmin)]
        per = {c: sub(Q, c) for c in cl}
        if common:                                     # same stations for both clusters (>= 8 rows in each)
            nF = per['fortuna'].sta.value_counts(); nS = per['slip'].sta.value_counts()
            keep = set(nF[nF >= 8].index) & set(nS[nS >= 8].index)
            per = {c: q[q.sta.isin(keep)] for c, q in per.items()}
        LQ[var] = per
    return LQ, int(cl['fortuna'].sum()), int(cl['slip'].sum())


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=16); ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nsyn', type=int, default=20)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True); t00 = time.time()
    base = S3.OUT
    P = pickle.load(open(f'{base}/prep.pkl', 'rb'))                  # cache written by sci_fd_static3d.py prep() (main reviewed run)
    assert P['grid'] == S3.GRID and P['cc']['dir'].endswith('ferndale_ccdt_v2'), 'prep.pkl is not the main v2 run'
    S3.CC_DIR, S3.RAY_DIRS = P['cc']['dir'], P['cc']['ray_dirs']
    Gm, DT, off = S3.build_G(P); DAT = P['DAT']
    G.update(P=P, G=Gm, DT=DT, off=off, grp=DAT.grp.values, cid=DAT.cid.values, grows=[np.flatnonzero(DAT.grp.values == k) for k in range(4)],
             lam_s=20.0, lam_d=10.0, sigx=0.3)
    G['xyz'] = S3.lattice_xyz()
    # ---- reproduce the main run's weights exactly as sci_fd_static3d.main (IRLS 3 x, then 2 x at the final smoothing)
    S3.irls_weights(None)
    for _ in range(3):
        S3.assemble(a.procs); o = S3.solve(); S3.irls_weights(o['m'])
    S3.assemble(a.procs)
    for _ in range(2):
        o = S3.solve(); S3.irls_weights(o['m']); S3.assemble(a.procs)
    o = S3.solve(); m0 = o['m']
    C = pd.read_csv(f'{base}/model.csv'); nc = off['nc']
    dmax = float(np.abs(m0[nc:2 * nc] - C.dlnVpVs.values).max())
    log(f'main run reproduced: max |d ln Vp/Vs - model.csv| = {dmax:.2e}, chi2 {o["chi2"]:.1f}')
    assert dmax < 1e-6
    G['d'] = DAT.d.values.copy(); G['Gdx'] = Gm[:, off['dx']:off['st']]
    R = pd.read_csv(f'{S3.D}/ferndale_hypodd/run_cc_main/reloc.csv'); assert (R.id.values == P['EV'].id.values).all()
    EV = P['EV']
    G['fort'] = (R.grp == 'Fortuna 2014').values; G['fortidx'] = np.flatnonzero(G['fort'])
    G['slipev'] = np.flatnonzero((EV.x.values >= 0) & (EV.x.values < 16) & (np.abs(EV.y.values) <= 3) & (EV.z.values >= 14) & (EV.z.values < 22))
    G['eastidx'] = np.flatnonzero((EV.x.values >= 18) & (EV.z.values < 22))
    G['F'] = G['fortidx']; G['S'] = G['slipev']
    fx = EV[G['fort']]
    log(f'Fortuna cluster: {len(fx)} events, centre x {fx.x.median():.1f}, y {fx.y.median():.2f}, z {fx.z.median():.1f} km; '
        f'robust size x {IS.rs(fx.x):.2f} y {IS.rs(fx.y):.2f} z {IS.rs(fx.z):.2f} km; slip-box events {len(G["slipev"])}; eastern shallow {len(G["eastidx"])}')
    # ---- synthetic data sets (lattice anomalies / location errors)
    x, y, z = G['xyz']; zero = np.zeros_like(x)
    inb = lambda b: S3.in_block(x, y, z, b).astype(float)
    SYN.update(F_VpVs_p2=S3.synth_data(zero, 0.02 * inb(EB['fortuna']), None),
               eastpatch_VpVs_p2=S3.synth_data(zero, 0.02 * inb(((24, 34), (-3, 3), (14, 22))), None),
               slip_VpVs_m2=S3.synth_data(zero, -0.02 * inb(EB['slip_box']), None),
               F_Vp_p2=S3.synth_data(0.02 * inb(EB['fortuna']), zero, None),
               loc_F_deeper04=G['Gdx'] @ shift_vec('F', 0.4), loc_E_deeper04=G['Gdx'] @ shift_vec('E', 0.4))
    SYN['F_VpVs_p2_and_F_deeper04'] = SYN['F_VpVs_p2'] + SYN['loc_F_deeper04']
    # ---- configurations
    CF = {}
    for s in (0.2, 0.3, 0.5, 1.0, 2.0):
        CF[f'free_{s}'] = dict(sigx=s); CF[f'rigidF_{s}'] = dict(sigx=s, rigid=['F']); CF[f'rigidFS_{s}'] = dict(sigx=s, rigid=['F', 'S'])
    CF['fixedF_0.3'] = dict(sigx=0.3, fixF=True)
    for k, dz in (('E', 0.4), ('E', -0.4), ('F', 0.4), ('F', -0.4)):
        CF[f'deep{k}{dz:+.1f}_free_0.3'] = dict(sigx=0.3, shift=(k, dz)); CF[f'deep{k}{dz:+.1f}_rigidF_0.3'] = dict(sigx=0.3, rigid=['F'], shift=(k, dz))
    CF['deepE+0.4_free_1.0'] = dict(sigx=1.0, shift=('E', 0.4))
    CF['catalogue_only_rigidF_0.3'] = dict(sigx=0.3, rigid=['F'], groups=(0, 1)); CF['cc_only_rigidF_0.3'] = dict(sigx=0.3, rigid=['F'], groups=(2, 3))
    CF['catalogue_only_free_0.3'] = dict(sigx=0.3, groups=(0, 1)); CF['cc_only_free_0.3'] = dict(sigx=0.3, groups=(2, 3))
    FULL = {'free_0.3', 'rigidF_0.3', 'rigidF_1.0', 'rigidFS_0.3', 'free_1.0', 'deepE+0.4_free_0.3', 'deepE+0.4_rigidF_0.3', 'fixedF_0.3'}
    JKC = ['free_0.3', 'rigidF_0.3', 'rigidF_1.0', 'deepE+0.4_free_0.3']
    nrow = np.bincount(G['cid'], minlength=len(P['codes'])); jk = [int(c) for c in np.flatnonzero(nrow >= S3.JKMIN)]
    # ---- part L inputs (built before the fork)
    LQ, nF, nS = prep_local(); G['LQ'] = LQ
    ltasks = [(v, c, a.nboot, a.nsyn if v == 'main' else 0) for v in LQ for c in ('fortuna', 'slip', 'slip_W', 'slip_E')]
    log(f'part L: {len(LQ)} variants; Fortuna {nF} events, slip-box {nS}; main rows ' + ', '.join(f'{c} {len(q)}' for c, q in LQ['main'].items()))
    log(f'configurations {len(CF)} ({len(FULL)} with sign-flip and recovery), jackknife {len(JKC)} x {len(jk)} stations, local tasks {len(ltasks)}')
    with Pool(a.procs) as p:
        rL = p.map_async(local_job, ltasks, chunksize=1)
        rC = p.map_async(run_cfg, [(n, c, n in FULL) for n, c in CF.items()], chunksize=1)
        rJ = p.map_async(run_jk, [(n, CF[n], c) for n in JKC for c in jk], chunksize=2)
        rC, rJ, rL = rC.get(), rJ.get(), rL.get()
    log(f'solves done ({time.time() - t00:.0f} s)')
    # ---- tables
    JK = pd.DataFrame([dict(config=n, station=P['codes'][c], **v) for n, c, v in rJ]); JK.to_csv(f'{OUT}/jackknife.csv', index=False)
    rows, sfr, rec = [], [], []
    keys = [f'{c}_VpVs' for c in CON]
    for o in rC:
        row = dict(config=o['name'], chi2=o['chi2'], rms_dx_fortuna_km=o['rms_dx_fort_km'], dz_fortuna_mean_km=o['dz_fort_mean_km'], dz_east_mean_km=o['dz_east_mean_km'],
                   **contrasts(o['m']))
        j = JK[JK.config == o['name']]
        if len(j):
            nj = len(j)
            for k in keys:
                row[f'{k}_jk_sd'] = float(np.sqrt((nj - 1) / nj * ((j[k] - j[k].mean()) ** 2).sum())); row[f'{k}_jk_min'] = float(j[k].min()); row[f'{k}_jk_max'] = float(j[k].max())
                row[f'{k}_jk_station_min'] = j.station.values[np.argmin(j[k].values)]; row[f'{k}_jk_station_max'] = j.station.values[np.argmax(j[k].values)]
        if 'signflip' in o:
            sf = pd.DataFrame(o['signflip'])
            for k in keys:
                row[f'{k}_sf_rms'] = float(np.sqrt((sf[k] ** 2).mean()))
            sfr.append(sf.assign(config=o['name']))
            for sn, v in o['recovery'].items():
                rec.append(dict(config=o['name'], synthetic=sn, **v))
        rows.append(row)
    CT = pd.DataFrame(rows); CT.to_csv(f'{OUT}/configs.csv', index=False)
    pd.concat(sfr).to_csv(f'{OUT}/signflip.csv', index=False)
    RC = pd.DataFrame(rec); RC.to_csv(f'{OUT}/recovery.csv', index=False)
    pd.set_option('display.width', 250)
    log('contrasts (d ln Vp/Vs %) by configuration:\n' + CT[['config', 'chi2', 'dz_fortuna_mean_km', 'dz_east_mean_km', 'fortuna_VpVs', 'slip_box_VpVs'] + keys].round(2).to_string(index=False))
    ec = [f'{k}_VpVs_{e}' for k in ('F_minus_slip', 'F_minus_west', 'F_minus_along', 'east_minus_west') for e in ('jk_sd', 'sf_rms') if f'{k}_VpVs_{e}' in CT]
    log('errors (jackknife sd, sign-flip rms; %):\n' + CT[['config'] + ec].dropna(how='all', subset=ec).round(2).to_string(index=False))
    log('recovery (contrasts, %):\n' + RC[['config', 'synthetic'] + keys + ['fortuna_VpVs', 'slip_box_VpVs']].round(2).to_string(index=False))
    # ---- part L table
    LR, LS = [], []
    res = {(v, c): o for v, c, o in rL}
    for v in LQ:
        for c in ('slip', 'slip_W', 'slip_E'):
            f, s = res.get((v, 'fortuna')), res.get((v, c))
            if f is None or s is None:
                LR.append(dict(variant=v, compare=f'fortuna-{c}', note='too few pairs')); continue
            n = min(len(f['boot']), len(s['boot'])); db = f['boot'][:n] - s['boot'][:n]
            LR.append(dict(variant=v, compare=f'fortuna-{c}', slope_F=f['slope'], slope_other=s['slope'], diff=f['slope'] - s['slope'],
                           diff_pct=100 * np.log(f['slope'] / s['slope']), sd_boot=float(np.std(db)), lo95=float(np.quantile(db, 0.025)), hi95=float(np.quantile(db, 0.975)),
                           sd_F=float(np.std(f['boot'])), sd_other=float(np.std(s['boot'])), pairs_F=f['n_pairs'], pairs_other=s['n_pairs'], events_F=f['n_events'],
                           events_other=s['n_events'], sta_F=f['n_sta'], sta_other=s['n_sta'], sep_med_F=f['sep_med'], sep_med_other=s['sep_med'],
                           res_ms_F=f['res_ms'], res_ms_other=s['res_ms'], lever_ms_F=f['lever_ms'], lever_ms_other=s['lever_ms']))
            if f['syn'] and s['syn']:
                for lab in f['syn']:
                    LS.append(dict(compare=f'fortuna-{c}', noise=lab, rec_F=f['syn'][lab].mean(), rec_other=s['syn'][lab].mean(),
                                   diff_mean=f['syn'][lab].mean() - s['syn'][lab].mean(), diff_sd=float(np.sqrt(f['syn'][lab].var() + s['syn'][lab].var()))))
    LR = pd.DataFrame(LR); LR.to_csv(f'{OUT}/local_insitu.csv', index=False); LS = pd.DataFrame(LS); LS.to_csv(f'{OUT}/local_synth.csv', index=False)
    log('part L (local, relative):\n' + LR.round(3).to_string(index=False)); log('part L synthetic (true 1.78 both):\n' + LS.round(3).to_string(index=False))
    S = dict(reproduced_max_diff=dmax, fortuna_events=int(len(fx)), blocks={k: [list(map(float, v[0])), list(map(float, v[1])), list(map(float, v[2]))] for k, v in EB.items()},
             contrasts={k: [v[0], v[1]] for k, v in CON.items()}, configs=CT.set_index('config')[[c for c in CT.columns if c.startswith(tuple(CON)) or c in ('chi2',)]].to_dict(orient='index'),
             local=LR.to_dict(orient='records'), local_synth=LS.to_dict(orient='records'), runtime_s=time.time() - t00)
    json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v))
    log(f'done in {time.time() - t00:.0f} s')


if __name__ == '__main__':
    main()
