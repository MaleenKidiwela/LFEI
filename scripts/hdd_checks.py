"""Robustness checks for the Ferndale-fault hypoDD relocation (plan review items 9-12; code-reviewed base scripts).
make: builds variant inputs + runs them in parallel (hdd_run.py tags chk_*); metrics: per-run summary metrics vs the main run.
Variants: Vp/Vs 1.73 / 1.85; P only; ph2dt MAXDIST 150; common stations only (picks both before 2019 and from 2019);
start depths +-3 km (uniform, seed 1); start horizontal +-1 km (seed 2); ISTART 1 (single centroid start);
station jackknife (20 most-used stations, one at a time).
Metrics (fault coordinates of the fitted trace, scripts/poster_ferndale_fault_slip.py):
  plane: M6.4 aftershocks with x 0..30 km, |y| <= 4 km: robust width (1.4826 MAD of y), mean y, dip from PCA of (x, y, z);
  swarm2015: 2015-16 swarm centroid y, z and distance to the plane (centroid y minus plane y at its depth);
  fortuna: Fortuna 2014 centroid y, z; floor: 98th pct depth and count deeper than 27.5 km;
  relative shift vs main: per event |d(position)| after removing each group's mean shift (median, 90th pct)."""
import os, sys, subprocess, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
R0 = '/home/seismic/LFE'; B = f'{R0}/data/sci/ferndale_hypodd'; PY = '/home/seismic/anaconda3/envs/lfe/bin/python'
mode = sys.argv[1] if len(sys.argv) > 1 else 'metrics'; NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
CC = len(sys.argv) > 3 and sys.argv[3] == 'cc'          # cross-correlation variant set (dt.cc + catalogue), tags ccchk_*, reference run_cc_main
PFX, MAIN = ('ccchk_', 'cc_main') if CC else ('chk_', 'main')
CCARGS = ['--cc', os.environ.get('HDD_CCFILE', f'{R0}/data/sci/ferndale_ccdt/dt.cc'), '--damp', os.environ.get('HDD_DAMP', '200,200,200,300,300')] if CC else []
PFX, MAIN = (os.environ.get('HDD_PFX', PFX), os.environ.get('HDD_MAIN', MAIN))
sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
exec(src[:src.index('Ev = pd.read_csv')], globals())          # fitted trace, xy()


def perturb(fn_out, dz=0.0, dh=0.0, seed=0):
    rng = np.random.default_rng(seed)
    with open(f'{B}/run/phase.pha') as fi, open(fn_out, 'w') as fo:
        for ln in fi:
            if ln.startswith('#'):
                p = ln.split()
                la, lo, z = float(p[7]), float(p[8]), float(p[9])
                z = max(0.5, z + rng.uniform(-dz, dz)); la += rng.uniform(-dh, dh) / 111.195
                lo += rng.uniform(-dh, dh) / (111.195 * np.cos(np.radians(la)))
                ln = ' '.join(p[:7] + [f'{la:9.5f}', f'{lo:11.5f}', f'{z:7.3f}'] + p[10:]) + '\n'
            fo.write(ln)


def variants():
    V = {'chk_vpvs173': ['--ratio', '1.73'], 'chk_vpvs185': ['--ratio', '1.85'], 'chk_Ponly': ['--pha', 'P'],
         'chk_maxdist150': ['--maxdist', '150'], 'chk_istart1': ['--istart', '1']}
    pk = pd.read_csv(f'{B}/run/pick_table.csv', usecols=['code', 'pick_time'])
    yr = pd.to_datetime(pk.pick_time).dt.year
    common = sorted(set(pk.code[yr < 2019]) & set(pk.code[yr >= 2019]))
    open(f'{B}/run/common_stations.txt', 'w').write('\n'.join(common) + '\n')
    V['chk_common'] = ['--sta-keep', f'{B}/run/common_stations.txt']
    perturb(f'{B}/run/phase_dz3.pha', dz=3.0, seed=1); V['chk_dz3'] = ['--phase', f'{B}/run/phase_dz3.pha']
    perturb(f'{B}/run/phase_dh1.pha', dh=1.0, seed=2); V['chk_dh1'] = ['--phase', f'{B}/run/phase_dh1.pha']
    top = pk.code.value_counts().index[:20]
    for c in top:
        V[f'chk_jk_{c}'] = ['--sta-drop', c]
    print(f'common stations {len(common)}; jackknife {list(top)}')
    return V


def run(tag, args):
    r = subprocess.run([PY, '-I', f'{R0}/scripts/hdd_run.py', tag] + args + CCARGS, capture_output=True, text=True,
                       env={**os.environ, 'OMP_NUM_THREADS': '1'})
    return tag, r.returncode, (r.stdout + r.stderr).strip().split('\n')[-6:]


def metrics(D):
    D = D.copy(); D['x'], D['y'] = xy(D.lat, D.lon); D['z'] = D.depth
    m = {}
    A = D[(D.grp == 'M6.4 + aftershocks') & D.x.between(0, 30) & (D.y.abs() <= 4)]
    yv = A.y - A.y.median(); m['plane_n'] = len(A); m['plane_y'] = A.y.median(); m['plane_width'] = 1.4826 * np.median(np.abs(yv))
    X = A[['x', 'y', 'z']].values; X = X - X.mean(0); n = np.linalg.svd(X, full_matrices=False)[2][2]   # plane normal
    m['plane_dip'] = np.degrees(np.arccos(abs(n[2])))                                                 # 90 = vertical
    m['plane_dipdir'] = 'N' if n[1] * n[2] < 0 else 'S'
    # plane y at depth z: y = y0 - (n_x (x-x0) + n_z (z-z0)) / n_y
    x0, y0, z0 = A.x.mean(), A.y.mean(), A.z.mean()
    for g, k in (('2015-16 swarm', 'sw'), ('Fortuna 2014', 'fo')):
        G = D[D.grp == g]
        m[f'{k}_y'], m[f'{k}_z'], m[f'{k}_x'] = G.y.median(), G.z.median(), G.x.median()
        yp = y0 - (n[0] * (G.x.median() - x0) + n[2] * (G.z.median() - z0)) / n[1]
        m[f'{k}_off_plane'] = G.y.median() - yp
        m[f'{k}_size'] = 1.4826 * np.median(np.hypot(np.hypot(G.x - G.x.median(), G.y - G.y.median()), G.z - G.z.median()))
    m['floor98'] = D.z.quantile(.98); m['n_below_27.5'] = int((D.z > 27.5).sum()); m['n'] = len(D)
    return m


if mode == 'make':
    V = variants()
    with ThreadPoolExecutor(NPROC) as ex:
        for tag, rc, tail in ex.map(lambda kv: run(PFX + kv[0][4:], kv[1]), V.items()):
            print(tag, 'OK' if rc == 0 else f'FAILED {rc}', '|', tail[-3] if len(tail) > 2 else tail)
else:
    M0 = pd.read_csv(f'{B}/run_{MAIN}/reloc.csv')
    rows = [dict(run=MAIN, **metrics(M0))]
    tags = sorted(d[4:] for d in os.listdir(B) if d.startswith(f'run_{PFX}') and os.path.exists(f'{B}/{d}/reloc.csv'))
    for t in tags:
        D = pd.read_csv(f'{B}/run_{t}/reloc.csv'); mm = metrics(D)
        J = D.merge(M0[['id', 'lat', 'lon', 'depth', 'grp']], on='id', suffixes=('', '_0'))
        dx = (J.lon - J.lon_0) * 111.195 * np.cos(np.radians(J.lat)); dy = (J.lat - J.lat_0) * 111.195; dz = J.depth - J.depth_0
        for c, v in (('dx', dx), ('dy', dy), ('dz', dz)):
            J[c] = v - v.groupby(J.grp).transform('median')
        r = np.sqrt(J.dx ** 2 + J.dy ** 2 + J.dz ** 2)
        mm['rel_shift_med'] = r.median(); mm['rel_shift_p90'] = r.quantile(.9)
        mm['dz_med_all'] = dz.median()
        rows.append(dict(run=t, **mm))
    T = pd.DataFrame(rows).set_index('run')
    T.to_csv(f'{B}/checks_metrics{"_cc" if CC else ""}.csv')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(T.round(2).drop(columns=['plane_n', 'n']).to_string())
