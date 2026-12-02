#!/usr/bin/env python3
"""Static stress change of the 2022 M6.4 Ferndale earthquake from the Shelly et al. (2024) WASP slip models vs the aftershocks
(plans/ferndale_slip_stress_plan.md + Fable review plans/ferndale_slip_stress_review.md; mesh / cutde conventions follow the
reviewer's tested prototype).
- Geometry from FSP lat/lon (not X/Y); 3 vertical segments as distributed (they overlap ~1 cell at the junctions); variant 'e2e' places
  segments 2 and 3 end to end. Slip components (ss = slip cos rake, ds = slip sin rake) on one continuous along-strike coordinate,
  zero-padded one cell beyond the outer ends, bottom and top (taper), then smoothed: 'gauss' (sigma 1.6 km, primary), 'lin', 'raw';
  'rake0' = gauss with pure strike-slip. Moment rescaled to the cell moment after interpolation (printed).
- cutde half-space TDE (scratchpad install), mu 58 GPa (amplitudes +-20 %), nu 0.25.
- On-plane: dtau (left-lateral, rake 0, the segment's own strike) on each segment's plane at +-0.5 km (mean), 0.5 km grid.
  Events projected onto their nearest segment plane (along-strike s, depth); events within 3 km (along our x) of a junction flagged.
  Shift curves: fraction of on-plane events in dtau > 0 vs rigid shift of the events (depth, along strike, +-6 km).
- Off-fault (3-15 km from the plane): dCFS (mu' 0.4) on fault-parallel left-lateral receivers (strike AZF, dip 90, rake 0) and, for
  Shelly DS2 events, on their own mechanism (nodal plane 1, plane 2, max); nulls: background positions, uniform volume points, and
  mechanism shuffles (same rule applied to the comparison).
- Along strike: potency profile vs aftershock counts per 1 km of x.
Samples: our hypoDD aftershocks (M6.4 -> M7.0; first 30 d), Shelly DS1 aftershocks (to 2023-01-20), our 2014-2021 background (context).
Usage: python -I scripts/sci_fd_stress.py [procs] -> data/sci/ferndale_stress/*.npz/csv/json"""
import os, sys, json
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
sys.path.append('/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/pylib')
import cutde.halfspace as HS                                     # noqa: E402
R0 = '/home/seismic/LFE'; F0 = f'{R0}/data/faults/ffm/shelly2024'; OUT = f'{R0}/data/sci/ferndale_stress'
PROCS = int(sys.argv[1]) if len(sys.argv) > 1 else 8; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())   # xy(), AZF, EPI, KX, KY
MU, NU, MUF = 58e9, 0.25, 0.4
T64, T70 = pd.Timestamp('2022-12-20 10:34:24'), pd.Timestamp('2024-12-05 18:44')


# ---------------- slip model -> triangle mesh ----------------
def read_fsp(m):
    rows, seg, segs = [], -1, []
    for ln in open(f'{F0}/{m}/{m}/73821036.fsp'):
        if ln.startswith('% SEGMENT'):
            seg += 1; segs.append(float(ln.split('STRIKE =')[1].split()[0]))
        elif not ln.startswith('%') and ln.strip():
            rows.append([seg] + [float(v) for v in ln.split()])
    a = pd.DataFrame(rows, columns=['seg', 'lat', 'lon', 'X', 'Y', 'z', 'slip', 'rake', 'trup', 'rise', 'mo'])
    a['e'] = (a.lon - EPI[1]) * KX; a['n'] = (a.lat - EPI[0]) * KY             # km east/north of the NCSN epicentre (our xy origin frame)
    return a, segs


def build(m, e2e=False):
    a, segs = read_fsp(m); zs = np.sort(a.z.unique()); nz = len(zs); SSc, DSc, SL, ends = [], [], [], []
    shift = np.zeros(2)
    for s in range(len(segs)):
        u = np.array([np.sin(np.radians(segs[s])), np.cos(np.radians(segs[s]))]); G = a[a.seg == s]
        top = G[G.z == zs[0]]; o = np.argsort(top[['e', 'n']].values @ u); c = top[['e', 'n']].values[o]
        p0, p1 = c[0] - 1.6 * u, c[-1] + 1.6 * u
        if e2e and s > 0:                                                   # place this segment's W end at the previous E end
            shift = ends[-1][1] - p0
        p0, p1 = p0 + shift, p1 + shift
        nx = len(top); S = np.zeros((nz, nx)); Rk = np.zeros((nz, nx))
        for iz, z in enumerate(zs):
            r = G[G.z == z]; oo = np.argsort(r[['e', 'n']].values @ u); S[iz] = r.slip.values[oo]; Rk[iz] = np.radians(r.rake.values[oo])
        SSc.append(S * np.cos(Rk)); DSc.append(S * np.sin(Rk)); SL.append(S); ends.append((p0, p1, u, nx, segs[s]))
    return a, zs, ends, np.hstack(SSc), np.hstack(DSc)


def mesh(zs, ends, SS, DS, h=0.4, smooth='gauss', rake0=False):
    nxs = [e[3] for e in ends]; L = np.cumsum([0] + [3.2 * n for n in nxs]); ncol = sum(nxs)
    ztop, zbot = zs[0] - 1.6, zs[-1] + 1.6
    if rake0:
        SS, DS = np.hypot(SS, DS), np.zeros_like(DS)
    Mcell = MU * 3.2e3 ** 2 * np.hypot(SS, DS).sum()
    if smooth == 'raw':
        def f(s, z, A):
            return A[np.clip(((z - ztop) // 3.2).astype(int), 0, len(zs) - 1), np.clip((s // 3.2).astype(int), 0, ncol - 1)]
    else:
        Ap = lambda A: np.pad(A, 1)                                         # one zero cell beyond outer ends, top and bottom
        sc = np.r_[-1.6, np.arange(ncol) * 3.2 + 1.6, ncol * 3.2 + 1.6]; zc = np.r_[zs[0] - 3.2, zs, zs[-1] + 3.2]
        if smooth == 'lin':
            def f(s, z, A):
                return RegularGridInterpolator((zc, sc), Ap(A), bounds_error=False, fill_value=0.)(np.c_[z, s])
        else:                                                               # gauss: fine raw raster -> Gaussian sigma 1.6 km
            dh = 0.2; fs = np.arange(-3.2, ncol * 3.2 + 3.2 + dh / 2, dh); fz = np.arange(ztop - 3.2, zbot + 3.2 + dh / 2, dh)
            FS, FZ = np.meshgrid(fs, fz)
            ci = np.floor(FS / 3.2).astype(int); zi = np.floor((FZ - ztop) / 3.2).astype(int)
            ok = (ci >= 0) & (ci < ncol) & (zi >= 0) & (zi < len(zs))
            def f(s, z, A):
                Rr = np.where(ok, A[np.clip(zi, 0, len(zs) - 1), np.clip(ci, 0, ncol - 1)], 0.)
                Rr = gaussian_filter(Rr, 1.6 / dh, mode='constant')
                return RegularGridInterpolator((fz, fs), Rr, bounds_error=False, fill_value=0.)(np.c_[z, s])
    tris, meta, su = [], [], []
    for i, (p0, p1, u, nx, stk) in enumerate(ends):
        n_s = int(round(3.2 * nx / h)); n_z = int(round((zbot - ztop) / h))
        for a_ in range(n_s):
            for b_ in range(n_z):
                s0, s1 = a_ * h, (a_ + 1) * h; z0, z1 = ztop + b_ * h, ztop + (b_ + 1) * h
                A = np.r_[p0 + s0 * u, -z0]; B = np.r_[p0 + s1 * u, -z0]; C = np.r_[p0 + s1 * u, -z1]; Dd = np.r_[p0 + s0 * u, -z1]
                tris += [[A, B, C], [A, C, Dd]]; meta += [(L[i] + s0 + h / 2, z0 + h / 2)] * 2; su += [u, u]
    tris = np.ascontiguousarray(np.array(tris) * 1e3); meta = np.array(meta); su = np.array(su)
    ss = f(meta[:, 0], meta[:, 1], SS); ds = f(meta[:, 0], meta[:, 1], DS)
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    Mm = (MU * area * np.hypot(ss, ds)).sum(); k = Mcell / Mm if Mm > 0 else 1.0
    return tris, ss * k, ds * k, su, dict(M_cell=Mcell, M_mesh=Mm, rescale=k, ntri=len(tris))


def slips_cutde(tris, ss, ds, su):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]
    s = np.cross([0, 0, 1.], n); s /= np.linalg.norm(s, axis=1)[:, None]; d = np.cross(n, s)
    st = np.c_[su[:, 0], su[:, 1], np.zeros(len(tris))]; hw = np.c_[su[:, 1], -su[:, 0], np.zeros(len(tris))]
    b = ss[:, None] * st + ds[:, None] * np.array([0, 0, 1.]); b *= np.sign(np.sum(n * hw, 1))[:, None]
    return np.ascontiguousarray(np.c_[np.sum(b * s, 1), np.sum(b * d, 1), np.sum(b * n, 1)])


_W = {}


def _chunk(obs):
    e = HS.strain_free(np.ascontiguousarray(obs * 1e3), _W['tris'], _W['sl'], NU); return HS.strain_to_stress(e, MU, NU)


def stress(obs):
    if len(obs) == 0:
        return np.zeros((0, 3, 3))
    ch = np.array_split(obs, max(1, min(len(obs) // 200, PROCS * 4)))
    with Pool(PROCS) as p:
        s = np.vstack(p.map(_chunk, ch))
    S = np.zeros((len(obs), 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        S[:, i, j] = S[:, j, i] = s[:, k]
    return S


def resolve(S, strike, dip=90., rake=0.):
    """shear along the receiver slip vector and normal (tension +); (E,N,U); vectors broadcast per point if arrays given"""
    st, di, rk = np.radians(strike), np.radians(dip), np.radians(rake)
    n = np.stack([np.cos(st) * np.sin(di), -np.sin(st) * np.sin(di), np.cos(di) * np.ones_like(st)], -1)
    sv = np.stack([np.sin(st) * np.cos(rk) - np.cos(st) * np.cos(di) * np.sin(rk), np.cos(st) * np.cos(rk) + np.sin(st) * np.cos(di) * np.sin(rk),
                   np.sin(di) * np.sin(rk) * np.ones_like(st)], -1)
    n = np.broadcast_to(n, (len(S), 3)); sv = np.broadcast_to(sv, (len(S), 3))
    t = np.einsum('kij,kj->ki', S, n); return np.einsum('ki,ki->k', t, sv), np.einsum('ki,ki->k', t, n)


def aux_plane(strike, dip, rake):
    """auxiliary nodal plane (Aki & Richards)"""
    st, di, rk = np.radians(strike), np.radians(dip), np.radians(rake)
    n = np.array([-np.sin(di) * np.sin(st), np.sin(di) * np.cos(st), -np.cos(di)])          # N,E,D
    u = np.array([np.cos(rk) * np.cos(st) + np.sin(rk) * np.cos(di) * np.sin(st), np.cos(rk) * np.sin(st) - np.sin(rk) * np.cos(di) * np.cos(st),
                  -np.sin(rk) * np.sin(di)])
    n2, u2 = u.copy(), n.copy()
    if n2[2] > 0:
        n2, u2 = -n2, -u2
    di2 = np.arccos(-n2[2]); st2 = np.arctan2(-n2[0], n2[1])
    rk2 = np.arctan2(-u2[2] / np.sin(di2), u2[0] * np.cos(st2) + u2[1] * np.sin(st2)) if np.sin(di2) > 1e-6 else 0.
    return np.degrees(st2) % 360, np.degrees(di2), np.degrees(rk2)


# ---------------- events ----------------
def events():
    R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv')
    R['t'] = pd.to_datetime(R.time.str[:19]); R = R.drop(columns=['x', 'y', 'z']).rename(columns={'depth': 'z'})
    R = R[R.flag.isna() | (R.flag.astype(str).str.strip() == '')]                    # drop 'moved>3km' / 'few-links' relocations (code review)
    TA = T64 + pd.Timedelta('5s')                                                     # exclude the mainshock itself
    out = {'ours_aft': R[(R.t >= TA) & (R.t < T70)], 'ours_aft30': R[(R.t >= TA) & (R.t < T64 + pd.Timedelta('30D'))],
           'ours_bg1421': R[R.t < pd.Timestamp('2021-12-20 20:10')],
           'ours_bg1421_noFortuna': R[(R.t < pd.Timestamp('2021-12-20 20:10')) & (R.grp != 'Fortuna 2014')]}
    S1 = pd.read_csv(f'{F0}/DS1-MTJ_2022_relocations.csv', comment=None)
    S1.columns = ['yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'lat', 'lon', 'z', 'x', 'y', 'zm', 'mag', 'eid']
    S1['t'] = pd.to_datetime(dict(year=S1.yr, month=S1.mo, day=S1.dy, hour=S1.hr, minute=S1.mi)) + pd.to_timedelta(S1.sc, unit='s')
    out['shelly_aft'] = S1[S1.t >= TA]; out['shelly_aft_M15'] = S1[(S1.t >= TA) & (S1.mag >= 1.5)]
    return {k: v[['lat', 'lon', 'z', 't', 'mag']].reset_index(drop=True) for k, v in out.items()}


def project(ev, ends, dx=0.0, dz=0.0):
    e = (ev.lon.values - EPI[1]) * KX; n = (ev.lat.values - EPI[0]) * KY
    return project_en(e + dx * U[0], n + dx * U[1], ev.z.values + dz, ends)


def project_en(e, n, z, ends):
    """nearest segment plane (distance to the finite segment line in map view); s = along that segment from its W end, d = signed
    distance (> 0 = right of strike, SSE); x, y = our fault coordinates"""
    P = np.c_[e, n]
    S_, D_, Q_ = [], [], []
    for k, (p0, p1, u, nx, stk) in enumerate(ends):
        L = 3.2 * nx; s = (P - p0) @ u; d = (P - p0) @ np.array([u[1], -u[0]])
        S_.append(s); D_.append(d); Q_.append(np.hypot(s - np.clip(s, 0, L), d))
    k = np.argmin(np.array(Q_), 0); i = np.arange(len(e))
    x = (e - O[0]) * U[0] + (n - O[1]) * U[1]; y = (e - O[0]) * V[0] + (n - O[1]) * V[1]
    Ls = np.array([3.2 * en[3] for en in ends])
    return pd.DataFrame(dict(seg=k, s=np.array(S_)[k, i], d=np.array(D_)[k, i], z=np.asarray(z, float), x=x, y=y, L=Ls[k]))


def on_plane_grids(ends, off=0.5, h=0.5):
    G = []
    for k, (p0, p1, u, nx, stk) in enumerate(ends):
        L = 3.2 * nx; sg = np.arange(-12, L + 12 + h / 2, h); zg = np.arange(2, 38 + h / 2, h); SG, ZG = np.meshgrid(sg, zg)
        nrm = np.array([u[1], -u[0]]); vals = []
        for sgn in (1, -1):
            ob = np.c_[p0[0] + SG.ravel() * u[0] + sgn * off * nrm[0], p0[1] + SG.ravel() * u[1] + sgn * off * nrm[1], -ZG.ravel()]
            vals.append(resolve(stress(ob), stk)[0])
        tau = 0.5 * (vals[0] + vals[1]).reshape(SG.shape) / 1e6
        G.append(dict(sg=sg, zg=zg, tau=tau, f=RegularGridInterpolator((zg, sg), tau, bounds_error=False, fill_value=np.nan)))
    return G


def tau_at(G, pr):
    v = np.full(len(pr), np.nan)
    for k, g in enumerate(G):
        m = pr.seg.values == k
        v[m] = g['f'](np.c_[pr.z.values[m], pr.s.values[m]])
    return v


def excl_zones(ends):
    """junction exclusion (code review fix 5): from 3 km W of each overlap's W end to 3 km E of its E end, in our x"""
    Z = []
    for k in (1, 2):
        xw = (ends[k][0][0] - O[0]) * U[0] + (ends[k][0][1] - O[1]) * U[1]; xe = (ends[k - 1][1][0] - O[0]) * U[0] + (ends[k - 1][1][1] - O[1]) * U[1]
        Z.append((min(xw, xe) - 3, max(xw, xe) + 3))
    return Z


def onplane_mask(pr, Z):
    ok = (np.abs(pr.d) <= 3) & pr.z.between(8, 32) & (pr.s >= -3) & (pr.s <= pr.L + 3)
    for a, b in Z:
        ok &= ~pr.x.between(a, b)
    return ok.values


def frac_pos(t):
    t = t[np.isfinite(t)]
    return float(np.mean(t > 0)) if len(t) else np.nan


def block_ci(x, frac, nb=1000, bl=5.0, seed=0):
    """block bootstrap (5-km blocks along x) of a fraction"""
    if len(x) < 2:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed); b = np.floor(x / bl).astype(int); ub = np.unique(b); out = []
    idx = {k: np.where(b == k)[0] for k in ub}
    for _ in range(nb):
        pick = np.concatenate([idx[k] for k in rng.choice(ub, len(ub))]); out.append(np.nanmean(frac[pick]))
    return np.percentile(out, [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True)
    EV = events(); res = {}
    VARS = [('Model_Depth_Constrained', 'gauss', False, False, 0.4), ('Model_Depth_Constrained', 'gauss', False, True, 0.4),
            ('Model_Unconstrained', 'gauss', False, False, 0.4), ('Model_Unconstrained', 'gauss', False, True, 0.8),
            ('Model_Depth_Constrained', 'raw', False, False, 0.8), ('Model_Depth_Constrained', 'lin', False, False, 0.8),
            ('Model_Depth_Constrained', 'gauss', True, False, 0.8)]
    SH = np.arange(-6, 6.1, 1.0)
    for m, sm, r0, e2e, h in VARS:
        tag = f'{m.split("_")[1][:5]}_{sm}' + ('_rake0' if r0 else '') + ('_e2e' if e2e else '') + f'_h{h}'
        a, zs, ends, SS, DS = build(m, e2e=e2e)
        tris, ss, ds, su, info = mesh(zs, ends, SS, DS, h=h, smooth=sm, rake0=r0)
        _W['tris'], _W['sl'] = tris, slips_cutde(tris, ss, ds, su)
        Z = excl_zones(ends)
        print(tag, 'ntri', info['ntri'], 'M cell %.3g mesh %.3g (rescale %.3f)' % (info['M_cell'], info['M_mesh'], info['rescale']),
              'junction exclusion x', [tuple(np.round(z, 1)) for z in Z], flush=True)
        if h == 0.4 and not e2e:                                             # sign check with disp
            p0, p1, u, nx, stk = ends[0]; nrm = np.array([u[1], -u[0]]); c = p0 + 24 * u
            ob = np.array([np.r_[c - 0.3 * nrm, -18.], np.r_[c + 0.3 * nrm, -18.]])
            dd = HS.disp_free(np.ascontiguousarray(ob * 1e3), tris, _W['sl'], NU)
            print('   disp at x~24 km: NNW side along strike %+.3f m, SSE side %+.3f m (left-lateral: NNW -, SSE +)' % (dd[0, :2] @ u, dd[1, :2] @ u), flush=True)
        G = on_plane_grids(ends, h=0.5 if h <= 0.4 else 1.0)
        R = dict(info=info, exclusion_x=Z, samples={})
        # along-strike potency profile (cells projected on our x; overlaps summed) -> inside/edge/outside classes (review 6a)
        xc = (a.e.values - O[0]) * U[0] + (a.n.values - O[1]) * U[1] if not e2e else None
        if xc is not None:
            xb = np.arange(-20, 52); pot = np.zeros(len(xb) - 1)
            for xi, sl in zip(xc, a.slip.values):                           # spread each 3.2-km cell over the 1-km bins it covers
                lo_, hi_ = xi - 1.6, xi + 1.6; ov = np.clip(np.minimum(xb[1:], hi_) - np.maximum(xb[:-1], lo_), 0, None); pot += sl * 3.2 * ov
            prof = pot / pot.max(); R['profile'] = dict(x=(xb[:-1] + 0.5).tolist(), potency_rel=prof.tolist())
            fprof = lambda x: np.interp(x, xb[:-1] + 0.5, prof, left=0, right=0)
        for name, ev in EV.items():
            pr = project(ev, ends); use = onplane_mask(pr, Z); tau = tau_at(G, pr)
            fr = np.where(np.isfinite(tau[use]), (tau[use] > 0).astype(float), np.nan)
            sh = {}
            for dz in SH:
                for dxv in SH:
                    p2 = project(ev, ends, dx=dxv, dz=dz); u2 = onplane_mask(p2, Z) & use     # shifted events, same events, junction rule re-applied
                    sh[f'{dz:+.0f},{dxv:+.0f}'] = frac_pos(tau_at(G, p2[u2])) if u2.any() else None
            d = dict(n_all=int(len(ev)), n_used=int(use.sum()), frac_pos=frac_pos(tau[use]),
                     ci=block_ci(pr.x.values[use], fr).tolist(), median_tau=float(np.nanmedian(tau[use])) if use.any() else None,
                     shift=sh, z_median=float(pr.z[use].median()) if use.any() else None)
            if xc is not None:
                onp = (np.abs(pr.d) <= 3) & pr.z.between(8, 32); pf = fprof(pr.x.values[onp.values])
                d['alongstrike_class_allonplane'] = dict(n=int(onp.sum()), inside_ge50=float(np.mean(pf >= .5)), edge_10_50=float(np.mean((pf >= .1) & (pf < .5))),
                                                         outside_lt10=float(np.mean(pf < .1)))
                d['counts_per_km'] = np.histogram(pr.x.values[onp.values], xb)[0].tolist()
            R['samples'][name] = d
            print(f'   {name:24s} used {use.sum():4d}  dtau>0 {d["frac_pos"]:.2f} {np.round(d["ci"], 2)}  median {d["median_tau"] if d["median_tau"] is None else round(d["median_tau"], 2)} MPa'
                  f'  | events 3 km shallower {sh["-3,+0"]}, 3 km deeper {sh["+3,+0"]}'
                  + (f'  | along strike: inside {d["alongstrike_class_allonplane"]["inside_ge50"]:.2f} edge {d["alongstrike_class_allonplane"]["edge_10_50"]:.2f} '
                     f'outside {d["alongstrike_class_allonplane"]["outside_lt10"]:.2f}' if xc is not None else ''), flush=True)
            if name == 'ours_aft' and h == 0.4:
                pd.DataFrame(dict(x=pr.x, z=pr.z, s=pr.s, seg=pr.seg, d=pr.d, tau=tau, use=use)).to_csv(f'{OUT}/onplane_{tag}.csv', index=False)
        if h == 0.4:
            np.savez(f'{OUT}/onplane_grid_{tag}.npz', **{f'{k}_{i}': g[k] for i, g in enumerate(G) for k in ('sg', 'zg', 'tau')},
                     ends=np.array([[e[0][0], e[0][1], e[1][0], e[1][1], e[2][0], e[2][1], e[3], e[4]] for e in ends]))
        if h == 0.4 and not e2e:
            # off-fault: one identical mask for events, background and null points (code review fix 4)
            offmask = lambda p: ((np.abs(p.d) > 3) & (np.abs(p.d) <= 15) & p.z.between(12, 30) & p.x.between(-15, 50)).values
            off = {}
            for name in ('ours_aft', 'shelly_aft_M15', 'ours_bg1421'):
                ev = EV[name]; pr = project(ev, ends); o = offmask(pr)
                e_ = (ev.lon.values[o] - EPI[1]) * KX; n_ = (ev.lat.values[o] - EPI[0]) * KY
                tau, sn = resolve(stress(np.c_[e_, n_, -ev.z.values[o]]), AZF); c = (tau + MUF * sn) / 1e6
                off[name] = dict(n=int(o.sum()), frac_pos=float(np.mean(c > 0)), ci=block_ci(pr.x.values[o], (c > 0).astype(float)).tolist(),
                                 median=float(np.median(c)) if len(c) else None)
                print(f'   off-fault {name:16s} n {o.sum():4d}  dCFS(fault-parallel, mu 0.4)>0 {off[name]["frac_pos"]:.2f} {np.round(off[name]["ci"], 2)}', flush=True)
            rng = np.random.default_rng(3); nr = 6000
            xs_ = rng.uniform(-15, 50, nr); ys_ = rng.uniform(-16, 16, nr); zz = rng.uniform(12, 30, nr)
            E_ = O[0] + xs_ * U[0] + ys_ * V[0]; N_ = O[1] + xs_ * U[1] + ys_ * V[1]; pn = project_en(E_, N_, zz, ends); o = offmask(pn)
            c = np.sum(np.array(resolve(stress(np.c_[E_[o], N_[o], -zz[o]]), AZF)) * np.array([[1], [MUF]]), 0) / 1e6
            off['uniform_volume'] = dict(n=int(o.sum()), frac_pos=float(np.mean(c > 0)), median=float(np.median(c)))
            print(f'   off-fault uniform volume   n {o.sum()}  dCFS>0 {np.mean(c > 0):.2f}', flush=True)
            M = pd.read_csv(f'{F0}/DS2-MTJ_2022_mechanisms.csv'); M.columns = ['yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'lat', 'lon', 'z', 'mag', 'strike', 'dip', 'rake', 'cl', 'eid']
            M['t'] = pd.to_datetime(dict(year=M.yr, month=M.mo, day=M.dy, hour=M.hr, minute=M.mi)) + pd.to_timedelta(M.sc, unit='s')
            M = M[M.t > T64 + pd.Timedelta('5s')].reset_index(drop=True); pr = project(M, ends); o = offmask(pr); Mo_ = M[o].reset_index(drop=True)
            e_ = (Mo_.lon.values - EPI[1]) * KX; n_ = (Mo_.lat.values - EPI[0]) * KY; Sx = stress(np.c_[e_, n_, -Mo_.z.values])
            p2 = np.array([aux_plane(*r) for r in Mo_[['strike', 'dip', 'rake']].values])
            def cfs(stk, dip, rk):
                t_, s_ = resolve(Sx, stk, dip, rk); return (t_ + MUF * s_) / 1e6
            c1 = cfs(Mo_.strike.values, Mo_.dip.values, Mo_.rake.values); c2 = cfs(p2[:, 0], p2[:, 1], p2[:, 2]); cm = np.maximum(c1, c2)
            nul = []
            for i in range(200):
                pp = rng.permutation(len(Mo_)); a1 = cfs(Mo_.strike.values[pp], Mo_.dip.values[pp], Mo_.rake.values[pp])
                a2 = cfs(p2[pp, 0], p2[pp, 1], p2[pp, 2]); nul.append([np.mean(a1 > 0), np.mean(a2 > 0), np.mean(np.maximum(a1, a2) > 0)])
            nul = np.array(nul)
            off['own_mech'] = dict(n=int(len(Mo_)), plane1=float(np.mean(c1 > 0)), plane2=float(np.mean(c2 > 0)), max=float(np.mean(cm > 0)),
                                   null_shuffle_mean=nul.mean(0).tolist(), null_shuffle_95pct=np.percentile(nul, 95, 0).tolist(),
                                   note='shuffle has little power if mechanisms are alike; clustered events make the 95th pct too narrow')
            print(f'   own mechanisms (Shelly DS2, off-fault, n {len(Mo_)}): dCFS>0 plane1 {np.mean(c1 > 0):.2f} plane2 {np.mean(c2 > 0):.2f} '
                  f'max {np.mean(cm > 0):.2f} | shuffled-mechanism null mean {np.round(nul.mean(0), 2)} 95th {np.round(np.percentile(nul, 95, 0), 2)}', flush=True)
            R['off'] = off
            gx_, gy_ = np.arange(-20, 55.1, 0.5), np.arange(-15, 10.1, 0.5); GX, GY = np.meshgrid(gx_, gy_)
            E_ = O[0] + GX.ravel() * U[0] + GY.ravel() * V[0]; N_ = O[1] + GX.ravel() * U[1] + GY.ravel() * V[1]
            pm = project_en(E_, N_, 18.0 * np.ones(E_.size), ends); keep = ~((np.abs(pm.d) < 0.5) & (pm.s >= 0) & (pm.s <= pm.L)).values
            t_, s_ = resolve(stress(np.c_[E_, N_, -18.0 * np.ones(E_.size)]), AZF)
            dc = np.where(keep, (t_ + MUF * s_) / 1e6, np.nan); dt = np.where(keep, t_ / 1e6, np.nan)
            np.savez(f'{OUT}/map18_{tag}.npz', gx=gx_, gy=gy_, dcfs=dc.reshape(GX.shape), dtau=dt.reshape(GX.shape))
        res[tag] = R
        json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1, default=float)     # after each variant (code review fix 9)
    print('saved', OUT)


if __name__ == '__main__':
    main()
