#!/usr/bin/env python3
"""Post-processing of scripts/sci_fd_stress.py outputs (Fable re-review fixes 1, 2, 4; plans/ferndale_slip_stress_code_review.md):
(1) shift curves (depth and along strike, +-6 km) from the saved on-plane grids with ONLY the junction rule re-applied to the shifted
    positions (the original events keep their on-plane selection), n per shift stored;
(2) along-strike inside/edge/outside classes with the segment overlap counted once (per 1-km bin: max over segments, not sum);
(4) off-fault null matched to each event's side of the fault, x (+-5 km) and depth (+-3 km): 30 random points per event,
    dCFS on fault-parallel receivers (mu' 0.4) from the same mesh (depth-constrained, gauss, 0.4 km; and unconstrained).
Output data/sci/ferndale_stress/post.json."""
import os, sys, json, importlib.util
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_stress'
PROCS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
sys.argv = [sys.argv[0], str(PROCS)]
spec = importlib.util.spec_from_file_location('fs', f'{R0}/scripts/sci_fd_stress.py'); fs = importlib.util.module_from_spec(spec); sys.modules['fs'] = fs; spec.loader.exec_module(fs)
EV = fs.events(); SH = np.arange(-6, 6.1, 1.0); res = {}
for tag, m, e2e in (('Depth_gauss_h0.4', 'Model_Depth_Constrained', False), ('Depth_gauss_e2e_h0.4', 'Model_Depth_Constrained', True),
                    ('Uncon_gauss_h0.4', 'Model_Unconstrained', False)):
    Z_ = np.load(f'{OUT}/onplane_grid_{tag}.npz'); E = Z_['ends']
    ends = [(np.array(r[0:2]), np.array(r[2:4]), np.array(r[4:6]), int(r[6]), float(r[7])) for r in E]
    G = [dict(f=RegularGridInterpolator((Z_[f'zg_{i}'], Z_[f'sg_{i}']), Z_[f'tau_{i}'], bounds_error=False, fill_value=np.nan)) for i in range(len(ends))]
    Zx = fs.excl_zones(ends)
    def junc_ok(pr):
        ok = np.ones(len(pr), bool)
        for a, b in Zx:
            ok &= ~pr.x.between(a, b).values
        return ok
    R = {'exclusion_x': Zx, 'samples': {}}
    for name, ev in EV.items():
        pr = fs.project(ev, ends); use = fs.onplane_mask(pr, Zx); evu = ev[use].reset_index(drop=True)
        shz, shx = {}, {}
        for d in SH:
            p = fs.project(evu, ends, dz=d); t = fs.tau_at(G, p); shz[f'{d:+.0f}'] = (fs.frac_pos(t), int(np.isfinite(t).sum()))
            p = fs.project(evu, ends, dx=d); k = junc_ok(p); t = fs.tau_at(G, p[k]); shx[f'{d:+.0f}'] = (fs.frac_pos(t), int(np.isfinite(t).sum()))
        R['samples'][name] = dict(n_used=int(use.sum()), shift_depth=shz, shift_along=shx)
    if not e2e:                                                         # (2) classes, overlap counted once
        a, zs, ends_b, SS, DS = fs.build(m)
        xc = (a.e.values - fs.O[0]) * fs.U[0] + (a.n.values - fs.O[1]) * fs.U[1]; xb = np.arange(-20, 52); per = []
        for sgi in sorted(a.seg.unique()):
            pot = np.zeros(len(xb) - 1); q = a.seg.values == sgi
            for xi, sl in zip(xc[q], a.slip.values[q]):
                ov = np.clip(np.minimum(xb[1:], xi + 1.6) - np.maximum(xb[:-1], xi - 1.6), 0, None); pot += sl * 3.2 * ov
            per.append(pot)
        prof = np.max(per, 0); prof = prof / prof.max(); fp = lambda x: np.interp(x, xb[:-1] + 0.5, prof, left=0, right=0)
        R['profile_once'] = dict(x=(xb[:-1] + 0.5).tolist(), potency_rel=prof.tolist())
        for name, ev in EV.items():
            pr = fs.project(ev, ends); onp = ((np.abs(pr.d) <= 3) & pr.z.between(8, 32)).values; pf = fp(pr.x.values[onp])
            R['samples'][name]['classes_once'] = dict(n=int(onp.sum()), inside_ge50=float(np.mean(pf >= .5)), edge_10_50=float(np.mean((pf >= .1) & (pf < .5))),
                                                       outside_lt10=float(np.mean(pf < .1)))
        # (4) matched off-fault null
        tris, ss, ds, su, info = fs.mesh(zs, ends_b, SS, DS, h=0.4, smooth='gauss'); fs._W['tris'], fs._W['sl'] = tris, fs.slips_cutde(tris, ss, ds, su)
        rng = np.random.default_rng(5); offm = lambda p: ((np.abs(p.d) > 3) & (np.abs(p.d) <= 15) & p.z.between(12, 30) & p.x.between(-15, 50)).values
        R['off_matched'] = {}
        for name in ('ours_aft', 'shelly_aft_M15', 'ours_bg1421'):
            ev = EV[name]; pr = fs.project(ev, ends); o = offm(pr); P = pr[o]
            k = 30; xs = np.repeat(P.x.values, k) + rng.uniform(-5, 5, k * len(P)); zz = np.clip(np.repeat(P.z.values, k) + rng.uniform(-3, 3, k * len(P)), 12, 30)
            side = np.sign(np.repeat(P.y.values, k)); ys = side * rng.uniform(3, 15, k * len(P))
            Ee = fs.O[0] + xs * fs.U[0] + ys * fs.V[0]; Nn = fs.O[1] + xs * fs.U[1] + ys * fs.V[1]; pn = fs.project_en(Ee, Nn, zz, ends); ok = offm(pn)
            t_, s_ = fs.resolve(fs.stress(np.c_[Ee[ok], Nn[ok], -zz[ok]]), fs.AZF); c = (t_ + fs.MUF * s_) / 1e6
            R['off_matched'][name] = dict(n_events=int(o.sum()), n_null=int(ok.sum()), null_frac_pos=float(np.mean(c > 0)))
            print(tag, 'matched off-fault null for', name, 'n', o.sum(), '->', round(float(np.mean(c > 0)), 3), flush=True)
    res[tag] = R
    for name in ('ours_aft', 'shelly_aft', 'ours_aft30'):
        s = R['samples'][name]
        print(tag, name, 'depth shift', {k: round(v[0], 2) for k, v in s['shift_depth'].items()}, '| along', {k: (round(v[0], 2), v[1]) for k, v in s['shift_along'].items()},
              '| classes once', {k: round(v, 2) if isinstance(v, float) else v for k, v in s.get('classes_once', {}).items()}, flush=True)
    json.dump(res, open(f'{OUT}/post.json', 'w'), indent=1, default=float)
print('saved post.json')
