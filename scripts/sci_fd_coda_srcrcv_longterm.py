"""LONG-TERM configuration of the Ferndale coda source/station separation (user 2026-12-02: 'It doesn't need high temporal
resolution, just general longterm is more than enough').  Separate file so that scripts/sci_fd_coda_srcrcv.py (under code review)
stays unchanged; it imports that module for data selection, groups, positions, station distances and helpers.

Model: d_{ij,s} = [R_s(tj) - R_s(ti)] + [F_g(tj) - F_g(ti)] + noise (no free common term, as the main script)
  R_s(t): YEARLY nodes (2008-01-01 .. 2027-01-01), random walk sd SRW * sqrt(4 quarters) per node step (SRW 0.008 %/sqrt(quarter),
          i.e. the same random-walk rate as steps8 at coarser sampling), soft mean-zero level row, + the 8 free quake steps.
          Variant 'monthly': monthly nodes, sd SRW * sqrt(1/3) (exactly the station side of the main script).
  F_g(t): piecewise-constant EPOCHS per source group (no steps / healing / trend):
          E0 2008-2013 | E1 2014-2017 | E2 2018 .. 2021-12-20 doublet | E3 doublet .. 2022-12 M6.4 | E4 M6.4 .. 2024 M7.0 | E5 M7.0 .. end
          (event in epoch k if edge_k < t <= edge_k+1 for quake edges, i.e. aftershocks belong to the epoch after the quake).
          Check: 2-yr bins 2008-09, 2010-11, ..., 2024-25, 2026.
  Gauge per group: its reference epoch = 0. Measured set: start from the earliest epoch from which at least one other epoch can be
          reached; add epoch e while the distinct pairs linking e with the measured set pass the steps8-style gate (>= 5 pairs,
          >= 3 distinct events in e, >= 3 distinct events in the measured epochs, >= 2 families); repeat until nothing is added.
          Every epoch with data has a free column (except the reference); epochs outside the measured set are reported NaN
          ('not measurable'; their free column only absorbs the pairs that touch them). Tiny 1e-3 ridge (numerical only).
  Groups as the main script: on_E, on_W (pooled 'on'), south, north, buffer (8 km); everything else = reference families.
Configs: ep_pooled (main), ep_split, ep_pooled_dcov (M7.0 source-step distance covariate b log10(max(r,10)/60) for ALL families,
  as the main script), ep_pooled_monthly (monthly station nodes), bin2_pooled (2-yr bins), bin2_split.
Contrast of interest (the only on-fault epoch contrast with real data): on: E5 - E4 (M7.0..end minus M6.4..M7.0).
Errors: delete-one-family jackknife (box families), delete-20 %-of-box-events and delete-20 %-of-reference-families jackknives
  (NJK each); sd = max; formal sd as a check. Distance- and class-matched random family-label test for the on contrast (as main
  script: reference families with exclusive M7.0 pairs, matched on (pre, post) class and epicentral distance to the M7.0).
Outputs (same dir as the main run): longterm_fits.csv, longterm_jk.csv, longterm_label.csv, longterm_R_series.csv.
Code-review fixes (plans/ferndale_coda_srcrcv_code_review.md, L1-L4): famjk / evjk resample ALL non-reference groups (box +
  buffer); sd = max(jackknives, formal); label test: pool diversity printed, label mean at the on-fault median distance, z also with
  the contrast's own sd in quadrature (z_comb); config ep_pooled_heal adds a free post-M6.4 log-healing term for 'on' (E5 - E4 of
  ep_pooled = Q1 with healing fixed 0, i.e. it INCLUDES any post-M6.4 recovery between the M6.4-M7.0 and post-M7.0 events).
  Epoch boundaries that are not quake times (2014-01, 2018-01) have no matching R_s step: those differences are relative to the
  station random walk only.
Usage: python -I scripts/sci_fd_coda_srcrcv_longterm.py [--smoke] [--nproc 24] [--njk 40] [--nlabel 200]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true'); ap.add_argument('--nproc', type=int, default=24)
ap.add_argument('--njk', type=int, default=40); ap.add_argument('--nlabel', type=int, default=200)
LA = ap.parse_args()
if LA.smoke: LA.njk, LA.nlabel = 3, 6
_argv = sys.argv; sys.argv = sys.argv[:1]
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_fd_coda_srcrcv as B  # noqa: E402
sys.argv = _argv
import numpy as np, pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402
from multiprocessing import Pool  # noqa: E402

OUT = f'{B.R0}/data/sci/ferndale_coda_srcrcv' + ('/smoke' if LA.smoke else ''); os.makedirs(OUT, exist_ok=True)
NPROC = min(LA.nproc, 24); TT, QT, QN, NQ = B.TT, B.QT, B.QN, B.NQ
END = np.datetime64('2027-01-01')
EPOCHS = dict(edges=np.array([np.datetime64('2008-01-01'), np.datetime64('2014-01-01'), np.datetime64('2018-01-01'), QT[5], QT[6], QT[7], END]),
              labels=['2008-2013', '2014-2017', '2018-doublet', 'doublet-M6.4', 'M6.4-M7.0', 'M7.0-end'])
_b2 = [np.datetime64(f'{y}-01-01') for y in range(2008, 2027, 2)] + [END]
BIN2 = dict(edges=np.array(_b2), labels=[f'{y}-{str(y + 1)[2:]}' for y in range(2008, 2026, 2)] + ['2026'])
NODEF = dict(yearly=('YS', np.sqrt(4.0)), monthly=('MS', np.sqrt(1 / 3)))
CFGS = {'ep_pooled': ('pooled', EPOCHS, 'yearly', False), 'ep_pooled_heal': ('pooled', EPOCHS, 'yearly', 'heal'),
        'ep_split': ('split', EPOCHS, 'yearly', False),
        'ep_pooled_dcov': ('pooled', EPOCHS, 'yearly', True), 'ep_pooled_monthly': ('pooled', EPOCHS, 'monthly', False),
        'bin2_pooled': ('pooled', BIN2, 'yearly', False), 'bin2_split': ('split', BIN2, 'yearly', False)}


def epoch_of(t, edges): return np.clip(np.searchsorted(edges, t, side='left') - 1, 0, len(edges) - 2)


def measured_set(D, gm, ep_i, ep_j):
    """reference epoch + measured epochs of a group (gate on distinct pairs linking an epoch to the measured set)"""
    P = pd.DataFrame(dict(i=D['i'][gm], j=D['j'][gm], f=D['fam'][gm], a=ep_i[gm], b=ep_j[gm])).drop_duplicates(['i', 'j'])
    P = P[P.a != P.b]; eps = sorted(set(P.a) | set(P.b))

    def link(e, M):
        x = P[((P.a == e) & P.b.isin(M)) | ((P.b == e) & P.a.isin(M))]
        ev_e = set(x.i[x.a == e]) | set(x.j[x.b == e]); ev_m = set(x.i[x.a != e]) | set(x.j[x.b != e])
        c = dict(n_pairs=len(x), n_fam=x.f.nunique(), n_ev_e=len(ev_e), n_ev_other=len(ev_m))
        c['ok'] = (c['n_pairs'] >= 5) & (c['n_ev_e'] >= 3) & (c['n_ev_other'] >= 3) & (c['n_fam'] >= 2); return c
    for ref in eps:
        M = [ref]; info = {ref: dict(ref=True)}; grown = True
        while grown:
            grown = False
            for e in eps:
                if e in M: continue
                c = link(e, M)
                if c['ok']: M.append(e); info[e] = c; grown = True
        if len(M) >= 2:
            c = link(ref, [e for e in M if e != ref]); info[ref].update({k: v for k, v in c.items() if k != 'ok'})
            return ref, sorted(M), info, eps
    return None, [], {}, eps


class LTModel:
    def __init__(self, D, grp, ep, nodef='yearly', srw=B.SRW0, dcov=False, heal=False):
        self.D, self.grp, self.ep = D, grp, ep
        freq, rwf = NODEF[nodef]; nodes = pd.date_range('2008-01-01', '2027-01-01', freq=freq).values; K = len(nodes)
        self.nodes, self.K = nodes, K; xn = (nodes - nodes[0]) / np.timedelta64(1, 'D')
        i, j, sidx = D['i'], D['j'], D['sidx']; n = len(i); S = len(D['stas']); r = np.arange(n); nq = NQ
        blk = K + nq; self.blk, self.S, self.base = blk, S, blk * S

        def ip(t):
            x = (t - nodes[0]) / np.timedelta64(1, 'D'); k = np.clip(np.searchsorted(xn, x) - 1, 0, K - 2); return k, (x - xn[k]) / (xn[k + 1] - xn[k])
        ki, wi = ip(TT[i]); kj, wj = ip(TT[j]); off = blk * sidx
        rows = [r] * 4; cols = [off + kj, off + kj + 1, off + ki, off + ki + 1]; vals = [1 - wj, wj, -(1 - wi), -wi]
        for q in range(nq):
            h = B.hcol(i, j, QT[q]); m = h != 0; rows.append(r[m]); cols.append(off[m] + K + q); vals.append(h[m])
        names = []
        for s in D['stas']: names += [f'{s}:node{k}' for k in range(K)] + [f'{s}:{QN[q]}' for q in range(nq)]
        nc = self.base; ei, ej = epoch_of(TT[i], ep['edges']), epoch_of(TT[j], ep['edges']); self.info = {}

        def addcol(v, nm):
            nonlocal nc
            m = v != 0; rows.append(r[m]); cols.append(np.full(m.sum(), nc)); vals.append(v[m]); names.append(nm); nc += 1
        for g in [g for g in sorted(set(grp)) if g]:
            gm = grp == g; ref, M, info, eps = measured_set(D, gm, ei, ej); self.info[g] = (ref, M, info, eps)
            for e in eps:
                if e == ref: continue
                addcol(((ej == e).astype(float) - (ei == e).astype(float)) * gm, f'{g}:E{e}')
        if dcov:
            feat = np.log10(np.maximum(D['r70'], 10.0) / 60.0); addcol(B.hcol(i, j, B.T70) * feat, 'dcov:s_M7.0')
        if heal: addcol((B.healf(TT[j]) - B.healf(TT[i])) * (grp == 'on'), 'on:heal')
        self.A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, nc))
        self.AT = self.A.T.tocsr(); self.names = np.array(names); self.nc = nc; self.col = {nm: k for k, nm in enumerate(names)}
        self.isnode = np.zeros(nc, bool)
        for b in range(S): self.isnode[b * blk:b * blk + K] = True
        pr, pc, pv = [], [], []; w = 1 / (srw * rwf); row = 0
        for b in range(S):
            o = b * blk; kk = np.arange(K - 1)
            pr += [row + kk, row + kk]; pc += [o + kk, o + kk + 1]; pv += [np.full(K - 1, -w), np.full(K - 1, w)]; row += K - 1
            pr.append(np.full(K, row)); pc.append(o + np.arange(K)); pv.append(np.full(K, 100 / K)); row += 1
        nn = np.where(~self.isnode)[0]; pr.append(row + np.arange(len(nn))); pc.append(nn); pv.append(np.full(len(nn), B.RIDGE)); row += len(nn)
        P = sp.csr_matrix((np.concatenate(pv), (np.concatenate(pr), np.concatenate(pc))), shape=(row, nc)); self.PtP = (P.T @ P).tocsr()

    fit = B.Model.fit                                                         # same Huber IRLS / sparse solve / formal covariance
    offset = 0.0

    def get(self, m, nm): return m[self.col[nm]] if nm in self.col else np.nan

    def epoch_values(self, m):
        """{group:E<k>: value} for measured epochs (reference = 0), NaN for the others"""
        out = {}
        for g, (ref, M, info, eps) in self.info.items():
            for e in range(len(self.ep['labels'])):
                out[f'{g}:E{e}'] = (0.0 if e == ref else self.get(m, f'{g}:E{e}')) if e in M else np.nan
        if 'on' in self.info: out['on:E5-E4'] = out.get('on:E5', np.nan) - out.get('on:E4', np.nan) if self.ep is EPOCHS else np.nan
        if 'dcov:s_M7.0' in self.col: out['dcov:s_M7.0'] = self.get(m, 'dcov:s_M7.0')
        if 'on:heal' in self.col: out['on:heal'] = self.get(m, 'on:heal')
        return out


def make(D, cfg, label_fams=None):
    gc, ep, nf, dc = CFGS[cfg]; g = B.grp_for(D, gc, label_fams); return LTModel(D, g, ep, nf, dcov=dc is True, heal=dc == 'heal')


ST = {}


def w_job(a):
    kind, cfg, arg = a; D = ST['D']
    if kind == 'label':
        rng = np.random.default_rng(2000 + arg); pool = ST['lab_pool']; pick = []
        for _, f in ST['lab_on'].iterrows():
            avail = pool[~pool.index.isin(pick)]; cand = []
            for dr, samecls in ((15, True), (30, True), (30, False)):
                c = avail[(np.abs(avail.r70 - f.r70) <= dr) & ((avail.cls == f.cls) if samecls else (avail.npre_c == f.npre_c))]
                if len(c): cand = c.index; break
            if not len(cand): cand = avail.iloc[np.argsort(np.abs(avail.r70.to_numpy() - f.r70))[:5]].index
            pick.append(rng.choice(cand))
        M = make(D, 'ep_pooled', np.array(pick)); m, _ = M.fit(); v = M.epoch_values(m)
        return (kind, cfg, arg, {'lab:E5-E4': v.get('lab:E5', np.nan) - v.get('lab:E4', np.nan), 'on:E5-E4': v['on:E5-E4'],
                                 'lab_r70_med': float(np.median(B.FPOS.r70[pick])), 'fams': ' '.join(map(str, pick))})
    M = ST['M'][cfg]
    if kind == 'famjk': mult = (D['fam'] != arg).astype(float)
    elif kind == 'evjk':
        rng = np.random.default_rng(500 + arg); ev = ST['boxev']; drop = rng.choice(ev, max(1, int(0.2 * len(ev))), replace=False)
        mult = (~(np.isin(D['i'], drop) | np.isin(D['j'], drop))).astype(float)
    else:
        rng = np.random.default_rng(900 + arg); rf = ST['reffams']; drop = rng.choice(rf, max(1, int(0.2 * len(rf))), replace=False)
        mult = (~np.isin(D['fam'], drop)).astype(float)
    m, _ = M.fit(mult=mult); return (kind, cfg, arg, M.epoch_values(m))


if __name__ == '__main__':
    T0 = time.time(); D = B.load(); boxm = D['grp0'] != ''                         # all non-reference groups incl. buffer (L1)
    boxfams = np.unique(D['fam'][boxm]); boxev = np.unique(np.r_[D['i'][boxm], D['j'][boxm]]); reffams = np.unique(D['fam'][D['grp0'] == ''])
    print(f'{len(D["d"])} rows, {len(D["stas"])} stations; box {len(boxfams)} families, {len(boxev)} events; reference {len(reffams)} families', flush=True)
    Ms, ms, rows = {}, {}, []
    for cfg in CFGS:
        t1 = time.time(); M = make(D, cfg); want = [n for n in M.names[M.base:]]
        m, cov = M.fit(cov_cols=want); Ms[cfg], ms[cfg] = M, m; v = M.epoch_values(m)
        print(f'[{cfg}] {M.A.shape[0]} x {M.nc}; {time.time() - t1:.1f} s; Huber-downweighted {np.mean(M.last_hub < 1):.1%}', flush=True)
        ep = CFGS[cfg][1]
        for g, (ref, Mset, info, eps) in M.info.items():
            for e, lab in enumerate(ep['labels']):
                nm = f'{g}:E{e}'; c = info.get(e, {})
                rows.append(dict(config=cfg, group=g, epoch=e, label=lab, param=nm, value=v.get(nm, np.nan), ref=bool(e == ref),
                                 measured=bool(e in Mset), has_data=e in eps,
                                 sd_formal=np.sqrt(cov.loc[nm, nm]) if nm in cov.index and np.isfinite(cov.loc[nm, nm]) else (0.0 if e == ref else np.nan),
                                 **{k: c[k] for k in ('n_pairs', 'n_fam', 'n_ev_e', 'n_ev_other') if k in c}))
        if 'on:E5-E4' in v and ep is EPOCHS:
            a, b = 'on:E5', 'on:E4'
            ca = lambda x, y: cov.loc[x, y] if (x in cov.index and y in cov.index and np.isfinite(cov.loc[x, y])) else 0.0  # noqa: E731
            sdf = np.sqrt(ca(a, a) + ca(b, b) - 2 * ca(a, b)) if np.isfinite(v['on:E5-E4']) else np.nan
            rows.append(dict(config=cfg, group='on', epoch=-1, label='M7.0-end minus M6.4-M7.0', param='on:E5-E4', value=v['on:E5-E4'],
                             measured=bool(np.isfinite(v['on:E5-E4'])), ref=False, sd_formal=sdf))
        if 'on:heal' in v:
            rows.append(dict(config=cfg, group='on', epoch=-1, label='post-M6.4 log-healing (%/decade)', param='on:heal',
                             value=v['on:heal'], measured=True, ref=False, sd_formal=np.sqrt(cov.loc['on:heal', 'on:heal'])))
        if 'dcov:s_M7.0' in v:
            rows.append(dict(config=cfg, group='dcov', epoch=-1, label='M7.0 step distance covariate', param='dcov:s_M7.0',
                             value=v['dcov:s_M7.0'], measured=True, ref=False, sd_formal=np.sqrt(cov.loc['dcov:s_M7.0', 'dcov:s_M7.0'])))
    F = pd.DataFrame(rows)
    ST.update(D=D, M=Ms, m=ms, boxev=boxev, reffams=reffams)
    fj = boxfams[::max(1, len(boxfams) // 4)] if LA.smoke else boxfams
    tasks = [(k, c, a) for c in CFGS for k, a in [('famjk', f) for f in fj] + [('evjk', s) for s in range(LA.njk)] + [('refjk', s) for s in range(LA.njk)]]
    i, j = D['i'], D['j']; span = np.array([(TT[i] < q) & (TT[j] > q) for q in QT]); ex = span[7] & (span.sum(0) == 1)
    X = pd.DataFrame(dict(fam=D['fam'][ex], i=i[ex], j=j[ex], g=B.grp_for(D, 'pooled')[ex]))
    Fc = X.groupby('fam').agg(npre=('i', 'nunique'), npost=('j', 'nunique'), g=('g', 'first'))
    Fc['npre_c'] = Fc.npre.clip(upper=3); Fc['cls'] = list(zip(Fc.npre_c, Fc.npost.clip(upper=3))); Fc['r70'] = B.FPOS.r70.reindex(Fc.index)
    ST['lab_pool'] = Fc[Fc.g == '']; ST['lab_on'] = Fc[Fc.g == 'on']
    tasks += [('label', 'ep_pooled', s) for s in range(LA.nlabel)]
    t2 = time.time()
    with Pool(NPROC) as p: res = p.map(w_job, tasks, chunksize=2)
    print(f'{len(tasks)} refits on {NPROC} processes: {time.time() - t2:.0f} s', flush=True)
    J = pd.DataFrame([dict(kind=k, config=c, draw=a, **v) for k, c, a, v in res if k != 'label'])
    L = pd.DataFrame([dict(draw=a, **v) for k, c, a, v in res if k == 'label'])
    nb, nbe, nr = len(boxfams), len(boxev), len(reffams); de, dr = max(1, int(0.2 * nbe)), max(1, int(0.2 * nr))
    fac = dict(famjk=nb - 1, evjk=(nbe - de) / de, refjk=(nr - dr) / dr)
    for idx, r in F.iterrows():
        x = J[J.config == r.config]
        for kind in fac:
            y = x[x.kind == kind]
            if r.param in y and bool(r.measured) and not bool(r.ref): F.loc[idx, f'sd_{kind}'] = B.jk_sd(y[r.param], fac[kind])
    F['sd'] = F[['sd_famjk', 'sd_evjk', 'sd_refjk', 'sd_formal']].max(axis=1, skipna=True)                  # L1
    F.loc[F.ref == True, 'sd'] = 0.0  # noqa: E712
    sel = (F.config == 'ep_pooled') & (F.param == 'on:E5-E4'); lv = L['lab:E5-E4'].to_numpy(float); lv = lv[np.isfinite(lv)]
    if sel.any() and len(lv) > 1:
        x0 = float(F.loc[sel, 'value'].iloc[0]); sx = float(F.loc[sel, 'sd'].iloc[0]); mu, sd = lv.mean(), lv.std(ddof=1)
        ok = np.isfinite(L['lab:E5-E4'].to_numpy(float)); ron = float(ST['lab_on'].r70.median())
        b = np.polyfit(L.lab_r70_med.to_numpy(float)[ok], L['lab:E5-E4'].to_numpy(float)[ok], 1)
        fu = pd.Series(' '.join(L.fams).split()).value_counts()
        F.loc[sel, ['label_n', 'label_mean', 'label_sd', 'z_label', 'z_label_own', 'z_label_comb', 'frac2_label', 'label_r70_med',
                    'label_mean_at_on_r70', 'label_n_distinct']] = [
            len(lv), mu, sd, (x0 - mu) / sd, (x0 - mu) / sx, (x0 - mu) / np.hypot(sd, sx), np.mean(np.abs(lv - mu) >= abs(x0 - mu)),
            L.lab_r70_med.median(), np.polyval(b, ron), len(fu)]
        print(f'label draws: {len(fu)} distinct families; in every draw: {list(fu.index[fu == len(L)])}; on median r70 {ron:.0f} km', flush=True)
    F.to_csv(f'{OUT}/longterm_fits.csv', index=False); J.to_csv(f'{OUT}/longterm_jk.csv', index=False); L.to_csv(f'{OUT}/longterm_label.csv', index=False)
    M = Ms['ep_pooled']; m = ms['ep_pooled']; rr = []
    for b, s in enumerate(D['stas']):
        o = b * M.blk; v = m[o:o + M.K]; st = np.nan_to_num(m[o + M.K:o + M.K + NQ])
        rr.append(pd.DataFrame(dict(t=M.nodes, term=s, value=v + (M.nodes[:, None] > QT[None, :]).astype(float) @ st, value_rw=v)))
    pd.concat(rr).to_csv(f'{OUT}/longterm_R_series.csv', index=False)
    pd.set_option('display.width', 250)
    for cfg in CFGS:
        x = F[(F.config == cfg) & (F.has_data != False)]  # noqa: E712
        print(f'\n== {cfg}: value +- sd (formal) [pairs/families linking]; ref = gauge epoch (0); nm = not measurable')
        for g, y in x.groupby('group', sort=False):
            cells = []
            for _, r in y.iterrows():
                if r.epoch < 0: cells.append(f'{r.label}: {r.value:+.4f} +- {r.sd:.4f} ({r.sd_formal:.4f})'); continue
                if r.ref: cells.append(f'{r.label}: ref'); continue
                cells.append(f'{r.label}: ' + (f'{r.value:+.4f} +- {r.sd:.4f} ({r.sd_formal:.4f}) [{int(r.n_pairs)}/{int(r.n_fam)}]' if r.measured else 'nm'))
            print(f'  {g:7s} ' + ' | '.join(cells))
    r = F[sel]
    if len(r) and 'z_label' in r:
        r = r.iloc[0]; print(f'\non: M7.0-end minus M6.4-M7.0 = {r.value:+.4f} +- {r.sd:.4f} (includes any post-M6.4 recovery); matched labels '
                             f'{int(r.label_n)} draws ({int(r.label_n_distinct)} distinct families): mean {r.label_mean:+.4f} sd {r.label_sd:.4f} '
                             f'(median r70 {r.label_r70_med:.0f} km; at on-fault r70: {r.label_mean_at_on_r70:+.4f}); z vs label sd {r.z_label:+.2f}, '
                             f'vs own sd {r.z_label_own:+.2f}, combined {r.z_label_comb:+.2f} (not a significance: shared pool, distance not matched)')
    print(f'total {time.time() - T0:.0f} s -> {OUT}')
