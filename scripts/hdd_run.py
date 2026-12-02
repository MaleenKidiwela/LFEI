"""Run ph2dt + hypoDD 2.1b for the Ferndale-fault relocation (plans/ferndale_hypodd_plan.md + Fable review
plans/ferndale_hypodd_review.md). Inputs from scripts/hdd_inputs.py in data/sci/ferndale_hypodd/run/.
Usage: hdd_run.py [tag] [--maxdist 100 (ph2dt pair-station distance; hypoDD centroid distance fixed at 200, code review)] [--ratio 1.78] [--damp 70] [--pha P|PS] [--sta-keep file] [--sta-drop CODE] [--istart 2]
Each tag runs in data/sci/ferndale_hypodd/run_<tag>/ (copies of phase/station inputs), so variants never overwrite each other.
Binaries: tools/HypoDD/src/{ph2dt/ph2dt,hypoDD/hypoDD}."""
import os, sys, shutil, argparse, subprocess, numpy as np, pandas as pd

R0 = '/home/seismic/LFE'; BASE = f'{R0}/data/sci/ferndale_hypodd'
BIN = f'{R0}/tools/HypoDD/src'
ap = argparse.ArgumentParser()
ap.add_argument('tag', nargs='?', default='main')
ap.add_argument('--maxdist', type=float, default=100.0)
ap.add_argument('--ratio', type=float, default=1.78)
ap.add_argument('--damp', default='200', help='one value or three comma-separated (per iteration set); 200 -> CND ~56')
ap.add_argument('--pha', default='PS')
ap.add_argument('--sta-keep', default=None, help='file with station codes to keep (one per line)')
ap.add_argument('--sta-drop', default=None, help='comma list of station codes to drop')
ap.add_argument('--istart', type=int, default=2)
ap.add_argument('--maxngh', type=int, default=40)
ap.add_argument('--maxsep', type=float, default=8.0)
ap.add_argument('--model', default=f'{BASE}/run/model.txt')
ap.add_argument('--phase', default=f'{BASE}/run/phase.pha', help='phase file (e.g. perturbed starts)')
ap.add_argument('--cc', default=None, help='dt.cc file (scripts/sci_fd_ccdt.py): IDAT 3, 5 iteration sets (3 catalogue-led, 2 cc-led, as recommended in its run.log)')
a = ap.parse_args()
D = f'{BASE}/run_{a.tag}'; os.makedirs(D, exist_ok=True)

# phase + station files (optionally filtered)
keep = set(open(a.sta_keep).read().split()) if a.sta_keep else None
drop = set(a.sta_drop.split(',')) if a.sta_drop else set()
with open(a.phase) as fi, open(f'{D}/phase.pha', 'w') as fo:
    for ln in fi:
        if ln.startswith('#'):
            fo.write(ln); continue
        c, _, _, ph = ln.split()
        if c in drop or (keep is not None and c not in keep) or (a.pha == 'P' and ph != 'P'):
            continue
        fo.write(ln)
shutil.copy(f'{BASE}/run/station.dat', f'{D}/station.dat')

open(f'{D}/ph2dt.inp', 'w').write(f"""* ph2dt.inp
station.dat
phase.pha
*MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS
   0     {a.maxdist:.0f}     {a.maxsep:.1f}     {a.maxngh}     8      8      60
""")
tops, vp = [ln.split() for ln in open(a.model).read().strip().split('\n')]
if a.cc:      # from scripts/sci_fd_ccdt.py run.log (catalogue-led sets, then cc-led; cc weights 1.0 P / 0.5 S)
    ITER_ROWS = [(4, .01, .005, -9, -9, 1.0, .5, -999, -999), (4, .01, .005, -9, -9, 1.0, .5, 6, 10), (4, .01, .005, -9, -9, 1.0, .5, 4, 6),
                 (4, 1.0, .5, 6, 2, .01, .005, 4, 6), (4, 1.0, .5, 4, 1.5, .01, .005, 4, 6)]
else:
    ITER_ROWS = [(4, -9, -9, -9, -9, 1.0, .5, -999, -999), (4, -9, -9, -9, -9, 1.0, .5, 6, 10), (4, -9, -9, -9, -9, 1.0, .5, 4, 6)]
NS = 5 if a.cc else 3
dl_ = [float(x) for x in str(a.damp).split(',')]; dl_ = dl_ * len(ITER_ROWS) if len(dl_) == 1 else dl_
assert len(dl_) == len(ITER_ROWS), f'--damp needs 1 or {len(ITER_ROWS)} values'
ITER = '\n'.join('   ' + '  '.join(f'{v:g}' for v in r) + f'  {d:.0f}' for r, d in zip(ITER_ROWS, dl_))
open(f'{D}/hypoDD.inp', 'w').write(f"""hypoDD_2
*--- input files: dt.cc, dt.ct, event, station
dt.cc
dt.ct
event.sel
station.sel
*--- outputs: loc, reloc, sta, res, src
hypoDD.loc
hypoDD.reloc
hypoDD.sta
hypoDD.res
hypoDD.src
* IDAT IPHA MAXDIST
    {3 if a.cc else 2}  {3 if a.pha == 'PS' else 1}  200
* OBSCC OBSCT MINDIST MAXDIST MAXGAP
    0     8    -999   -999   -999
* ISTART ISOLV IAQ NSET
    {a.istart}     2     1    {NS}
* NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP
{ITER}
* IMOD
0
* NLAY RATIO
 {len(tops)}  {a.ratio:.2f}
* TOP
{' '.join(tops)}
* VEL
{' '.join(vp)}
* CID
    0
* ID
""")
import glob
for fn in ['dt.ct', 'event.sel', 'station.sel', 'event.dat', 'hypoDD.loc', 'hypoDD.log', 'hypoDD.sta', 'hypoDD.res', 'hypoDD.src',
           'reloc.csv', 'ph2dt.log'] + glob.glob(f'{D}/hypoDD.reloc*'):
    if os.path.exists(os.path.join(D, fn)):
        os.remove(os.path.join(D, fn))                     # code review: hypoDD 'stop's with exit 0 and leaves old outputs
if a.cc:                                                       # code re-review R1/R3: same station filter as phase.pha
    known = {ln.split()[0] for ln in open(f'{D}/station.dat')}; nd = nu = 0
    with open(a.cc) as fi, open(f'{D}/dt.cc', 'w') as fo:
        for ln in fi:
            if not ln.startswith('#'):
                c = ln.split()[0]
                if c in drop or (keep is not None and c not in keep):
                    nd += 1; continue
                if c not in known:
                    nu += 1
            fo.write(ln)
    print(f'dt.cc: {nd} rows dropped by the station filter; {nu} rows at stations not in station.dat (ignored by hypoDD)')
else:
    open(f'{D}/dt.cc', 'w').close()
for prog, inp in (('ph2dt', 'ph2dt.inp'), ('hypoDD', 'hypoDD.inp')):
    r = subprocess.run([f'{BIN}/{prog}/{prog}', inp], cwd=D, capture_output=True, text=True)
    open(f'{D}/{prog}.stdout', 'w').write(r.stdout + r.stderr)
    ok = ('Done.' in r.stdout) if prog == 'ph2dt' else ('Program hypoDD finished' in r.stdout and os.path.exists(f'{D}/hypoDD.reloc') and os.path.getsize(f'{D}/hypoDD.reloc') > 0)
    if r.returncode != 0 or not ok:
        print(r.stdout[-3000:], r.stderr[-2000:]); sys.exit(f'{prog} failed in {D}')

# summary
cols = ['id', 'lat', 'lon', 'depth', 'x', 'y', 'z', 'ex', 'ey', 'ez', 'yr', 'mo', 'dy', 'hr', 'mi', 'sc', 'mag', 'nccp', 'nccs',
        'nctp', 'ncts', 'rcc', 'rct', 'cid']
rl = pd.read_csv(f'{D}/hypoDD.reloc', sep=r'\s+', header=None, names=cols)
S = pd.read_csv(f'{BASE}/selected.csv', dtype={'eid': str})
S['id'] = pd.to_numeric(S.eid, errors='coerce').astype('Int64')
out = rl.merge(S[['id', 'grp', 'latitude', 'longitude', 'depth', 'time']].rename(columns={'depth': 'depth_cat'}), on='id', how='left')
log = open(f'{D}/hypoDD.log', errors='replace').read()
cn = [ln for ln in log.split('\n') if 'CND' in ln or 'cond' in ln.lower()][-6:]
# status of every selected event (code review)
ph_ids = {int(l.split()[-1]) for l in open(f'{D}/phase.pha') if l.startswith('#')}
sel_ids = {int(l.split()[-1]) for l in open(f'{D}/event.sel')} if os.path.exists(f'{D}/event.sel') else set()
st = S[['eid', 'id', 'grp', 'mag']].copy()
st['status'] = np.select([st.id.isin(rl.id), st.id.isin(sel_ids), st.id.isin(ph_ids)],
                         ['relocated', 'linked-not-relocated (weak links / removed)', 'too few picks or links (ph2dt)'], 'no picks')
st.to_csv(f'{D}/event_status.csv', index=False)
out['dh_km'] = np.hypot((out.lat - out.latitude) * 111.195, (out.lon - out.longitude) * 111.195 * np.cos(np.radians(out.lat)))
out['dz_km'] = out.depth - out.depth_cat
out['flag'] = np.where(out.dh_km > 3, 'moved>3km', '') + np.where(out.nctp < 50, ' few-links', '')
out.to_csv(f'{D}/reloc.csv', index=False)
print(f'{a.tag}: relocated {len(out)} of {len(S)} selected; status:', st.status.value_counts().to_dict())
print('per group:', out.grp.value_counts().to_dict())
print(f'moved > 3 km: {(out.dh_km > 3).sum()}, > 5 km: {(out.dh_km > 5).sum()} ({sorted(out.id[out.dh_km > 5].tolist())}); few links (nctp<50): {(out.nctp < 50).sum()}')
print('per-event rms ct (ms) median', round(1000 * out.rct.median(), 1)); print('\n'.join(cn))
