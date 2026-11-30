#!/usr/bin/env python3
"""C9 step 6c, v2 (after Fable code review 2026-11-29, GO-after-fixes A-F). Question: does the same small patch break
again within hours-days more often than close neighbouring patches do? (Fast re-rupture within about one source radius
-> the patch is reloaded fast, e.g. by local slip.)  v1 (pair-level shares) is kept in scratchpad sci_repeat_timing_v1.py;
its pair-level land/offshore contrast was diluted by pair combinatorics of long-lived families and must not be reported.

Inputs: data/sci/repeaters_2008_2026/{clusters.csv (row = catalog order = pair index), pairs_cc.parquet, tt3d.npz},
        data/sci/repeater_stations/final_stations.csv, data/faults/cat/comcat_nc_*.csv (NCSN catalog, median M 2.1;
        adequate for M >= 2 triggers).
Pairs: catalog 3-D separation <= 2 km, |dM| <= 0.3, >= 2 eligible stations (base, same band, SNR >= 5 both, co-located
       sites once). For threshold thr in (0.85, 0.90, 0.95): R = votes >= 2 and >= 50 % of eligible at CC >= thr;
       C = not R and median eligible CC in [0.70, thr); N = median CC < 0.50.
Region: land if both events east of the coastline, offshore if both west.
Groups: connected components of the R + C pair graph (per region). Short = 10 min - 1 d, ref = > 1 yr (< 10 min skipped:
       coda overlap).
Statistics (primary, thr 0.90):
  1. group-paired: for groups with both short and ref pairs, d_g = R share(short) - R share(ref); mean, up/down counts,
     group bootstrap 95 %, null = permute the time labels among pairs WITHIN each group (2000).
  2. per event: fraction of events whose next R partner / next C partner follows within 1 d.
  3. by magnitude class (max M < 2.5 / >= 2.5) and threshold (0.85 / 0.90 / 0.95).
  4. triggers: one pair per first event and class (its earliest later partner), dt < 30 d; triggered if a larger event
     (M >= max(Mi, Mj) + 0.5) lies within 3-D distance max(5 km, 2 L) of the first event in the 1 d before it,
     L = 10**(-2.44 + 0.59 M) km (Wells & Coppersmith 1994, subsurface length).
  5. measured separation (control E): per pair, least squares lag_k = tau0 + gS_k . dx over eligible stations with
     CC >= 0.7 (>= 5 stations; gS = 3-D S travel-time gradient at event i, tt3d.npz; lag = long-window lag, 0.01 s
     samples) -> |dx|; R share short vs ref within measured-separation bins.
  6. decorrelation (control F): per-station CC vs dt for pairs inside the same fixed_90 family.
Outputs: data/sci/fault_link/repeat_timing_pairs.parquet, repeat_timing_v2.json, repeat_timing_v2_tables.csv;
         figures/repeat_timing.png
"""
import glob
import json
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
import scipy.sparse as sp                                               # noqa: E402
from scipy.sparse.csgraph import connected_components                  # noqa: E402

ROOT = '/home/seismic/LFE'
REP = f'{ROOT}/data/sci/repeaters_2008_2026'
O = f'{ROOT}/data/sci/fault_link'
os.makedirs(O, exist_ok=True)
COLOC = [('NC.KPP', 'NC.KPPB'), ('NC.KBS', 'NC.KBSB'), ('NC.KCPB', 'NC.KCPC'), ('PB.B933', 'NC.KTJ')]
COAST = np.array([(39.6, -123.79), (40.02, -124.07), (40.13, -124.20), (40.25, -124.35), (40.44, -124.41), (40.52, -124.39),
                  (40.64, -124.31), (40.77, -124.24), (41.06, -124.15), (41.29, -124.07)])   # as scripts/sci_tidal_stress_ocean.py
SHORT, REF = (10 / 1440, 1.0), 365.25
KMC = 111.195 * np.cos(np.radians(40.3))
rng = np.random.default_rng(11)


def onshore(lat, lon):
    return lon > np.interp(lat, COAST[:, 0], COAST[:, 1])


def load():
    C = pd.read_csv(f'{REP}/clusters.csv')
    C['t'] = pd.to_datetime(C.Time)
    F = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/final_stations.csv')
    base = set(F.station[F.stage.str.startswith('base')])
    D = pd.read_parquet(f'{REP}/pairs_cc.parquet', columns=['cc', 'lag', 'i', 'j', 'sta', 'band_i', 'band_j', 'snr_i', 'snr_j'])
    la, lo, z, m = C.Latitude.values, C.Longitude.values, C.depth.values, C.Magnitude.values
    i, j = D.i.values, D.j.values
    sep = np.sqrt(((la[i] - la[j]) * 111.195) ** 2 + ((lo[i] - lo[j]) * KMC) ** 2 + (z[i] - z[j]) ** 2)
    D = D[(sep <= 2.0) & (np.abs(m[i] - m[j]) <= 0.3)]
    E = D[D.sta.isin(base) & D.cc.notna() & (D.band_i == D.band_j) & (D.snr_i >= 5) & (D.snr_j >= 5)].copy()
    mp = {b: a for a, b in COLOC}
    E['site'] = E.sta.map(lambda s: mp.get(s, s))
    E = E.sort_values('cc').drop_duplicates(['i', 'j', 'site'], keep='last')
    return C, E


def measured_sep(C, E):
    """least-squares relative location from long-window lags and S travel-time gradients at event i (control E)."""
    T = np.load(f'{REP}/tt3d.npz', allow_pickle=True)          # our own file (object 'frame' field)
    assert np.array_equal(T['evid'], C.EventID.values)
    col = {s: k for k, s in enumerate(T['sta'])}
    X = E[(E.cc >= 0.7) & E.lag.notna()].copy()
    X['k'] = X.sta.map(col)
    X = X[X.k.notna()]
    out = {}
    for (i, j), g in X.groupby(['i', 'j']):
        if len(g) < 5:
            continue
        Gm = np.c_[np.ones(len(g)), T['gs'][i, g.k.astype(int).values]]
        if not np.isfinite(Gm).all():
            continue
        sol, *_ = np.linalg.lstsq(Gm, g.lag.values, rcond=None)
        res = g.lag.values - Gm @ sol
        out[(i, j)] = (float(np.linalg.norm(sol[1:])), float(np.sqrt(np.mean(res ** 2))), len(g))
    S = pd.DataFrame([(i, j, *v) for (i, j), v in out.items()], columns=['i', 'j', 'sep_meas', 'lag_rms', 'n_lag'])
    return S


def classify(C, E, thr):
    E = E.assign(v=E.cc >= thr)
    G = E.groupby(['i', 'j']).agg(n_el=('v', 'size'), n_v=('v', 'sum'), ccmed=('cc', 'median')).reset_index()
    G = G[G.n_el >= 2]
    R_ = (G.n_v >= 2) & (G.n_v >= 0.5 * G.n_el)
    G['cls'] = np.select([R_, (G.ccmed >= 0.70) & (G.ccmed < thr), G.ccmed < 0.50], ['R', 'C', 'N'], '')
    G = G[G.cls != ''].copy()
    la, lo, m, t = C.Latitude.values, C.Longitude.values, C.Magnitude.values, C.t.values
    i, j = G.i.values, G.j.values
    G['dt_d'] = np.abs((t[j] - t[i]) / np.timedelta64(1, 's')) / 86400
    G['first'] = np.where(t[i] <= t[j], i, j)
    G['second'] = np.where(t[i] <= t[j], j, i)
    G['Mmax'] = np.maximum(m[i], m[j])
    oi, oj = onshore(la[i], lo[i]), onshore(la[j], lo[j])
    G['region'] = np.select([oi & oj, ~oi & ~oj], ['land', 'offshore'], 'coast')
    G = G[(G.region != 'coast') & (G.dt_d >= SHORT[0])].copy()
    G['tb'] = np.select([G.dt_d < SHORT[1], G.dt_d >= REF], ['short', 'ref'], 'mid')
    # groups: connected components of R + C pairs
    RC = G[G.cls.isin(['R', 'C'])]
    n = len(C)
    M = sp.coo_matrix((np.ones(len(RC)), (RC.i.values, RC.j.values)), shape=(n, n))
    _, lab = connected_components(M, directed=False)
    G['grp'] = lab[G.i.values]
    return G


def group_stat(Y, nperm=2000, nboot=1000):
    """group-paired difference of R share (short - ref) among R + C pairs; within-group permutation of time labels."""
    Y = Y[Y.cls.isin(['R', 'C'])]
    isR = (Y.cls == 'R').values
    tb = Y.tb.values
    grp = Y.grp.values

    def stat(tbv):
        df = pd.DataFrame({'g': grp, 'R': isR, 'tb': tbv})
        s = df[df.tb == 'short'].groupby('g').R.mean()
        r = df[df.tb == 'ref'].groupby('g').R.mean()
        d = (s - r).dropna()
        return d
    d = stat(tb)
    if not len(d):
        return dict(n_groups=0)
    o = np.argsort(grp, kind='stable')
    gs = grp[o]
    null = []
    for _ in range(nperm):
        p_ = o[np.lexsort((rng.random(len(o)), gs))]
        tbp = np.empty_like(tb)
        tbp[o] = tb[p_]
        null.append(stat(tbp).mean())
    null = np.array(null)
    dv = d.values
    boot = [rng.choice(dv, len(dv)).mean() for _ in range(nboot)]
    df = pd.DataFrame({'g': grp, 'R': isR, 'tb': tb})
    gl = df.groupby(['g', 'tb']).R.mean().unstack()
    both = gl.dropna(subset=['short', 'ref']) if {'short', 'ref'} <= set(gl.columns) else gl.iloc[:0]
    return dict(n_groups=int(len(d)), mean_diff=float(dv.mean()), n_up=int((dv > 0).sum()), n_down=int((dv < 0).sum()),
                boot95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                p_perm=float((np.sum(np.abs(null) >= abs(dv.mean())) + 1) / (len(null) + 1)),
                group_mean_share_short=float(both.short.mean()) if len(both) else np.nan,
                group_mean_share_ref=float(both.ref.mean()) if len(both) else np.nan)


def next_partner(Y):
    nx = Y[Y.cls.isin(['R', 'C'])].sort_values('dt_d').drop_duplicates(['first', 'cls'])
    return {c: dict(n=int((nx.cls == c).sum()), frac_lt1d=float((nx[nx.cls == c].dt_d < 1).mean()),
                    frac_lt30d=float((nx[nx.cls == c].dt_d < 30).mean())) for c in ('R', 'C')}


def triggers(C, Y):
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{ROOT}/data/faults/cat/comcat_nc_*.csv'))])
    A['t'] = pd.to_datetime(A.time).dt.tz_localize(None)
    A = A.sort_values('t')
    At, Ala, Alo, Az, Am = A.t.values, A.latitude.values, A.longitude.values, A.depth.values, A.mag.values
    la, lo, z, t = C.Latitude.values, C.Longitude.values, C.depth.values, C.t.values
    U = Y[Y.cls.isin(['R', 'C']) & (Y.dt_d < 30)].sort_values('dt_d').drop_duplicates(['first', 'cls']).copy()
    trig = []
    for f, mm in zip(U['first'].values, U.Mmax.values):
        a0, a1 = np.searchsorted(At, t[f] - np.timedelta64(1, 'D')), np.searchsorted(At, t[f])
        if a1 <= a0:
            trig.append(False)
            continue
        d = np.sqrt(((Ala[a0:a1] - la[f]) * 111.195) ** 2 + ((Alo[a0:a1] - lo[f]) * KMC) ** 2 + (Az[a0:a1] - z[f]) ** 2)
        big = Am[a0:a1] >= mm + 0.5
        rad = np.maximum(5.0, 2 * 10 ** (-2.44 + 0.59 * Am[a0:a1]))
        trig.append(bool((big & (d <= rad)).any()))
    U['trig'] = trig
    U['b'] = np.where(U.dt_d < 1, '<1d', '1-30d')
    return U.groupby(['b', 'cls']).trig.agg(['mean', 'size']).reset_index()


def main():
    C, E = load()
    S = measured_sep(C, E)
    res, tabs = {}, []
    G90 = None
    for thr in (0.85, 0.90, 0.95):
        G = classify(C, E, thr)
        if thr == 0.90:
            G90 = G.merge(S, on=['i', 'j'], how='left')
        for rg in ('land', 'offshore'):
            Y = G[G.region == rg]
            key = f'{rg}_thr{int(thr * 100)}'
            res[key] = dict(all=group_stat(Y, 2000 if thr == 0.90 else 500))
            if thr == 0.90:
                res[key]['M<2.5'] = group_stat(Y[Y.Mmax < 2.5], 1000)
                res[key]['M>=2.5'] = group_stat(Y[Y.Mmax >= 2.5], 1000)
                res[key]['next_partner'] = next_partner(Y)
                tg = triggers(C, Y)
                res[key]['triggers'] = tg.to_dict('records')
                Ym = Y.merge(S, on=['i', 'j'], how='left')
                for a, b in ((0, 0.15), (0.15, 0.4), (0.4, 1.0), (1.0, 5.0)):
                    y = Ym[(Ym.sep_meas >= a) & (Ym.sep_meas < b) & Ym.cls.isin(['R', 'C'])]
                    sh, rf = y[y.tb == 'short'], y[y.tb == 'ref']
                    tabs.append(dict(region=rg, sep_bin=f'{a}-{b} km', n_short=len(sh), shareR_short=float((sh.cls == 'R').mean()) if len(sh) else np.nan,
                                     n_ref=len(rf), shareR_ref=float((rf.cls == 'R').mean()) if len(rf) else np.nan))
            print(key, json.dumps(res[key]['all']), flush=True)
    G90.to_parquet(f'{O}/repeat_timing_pairs.parquet', index=False)
    # control F: decorrelation inside fixed_90 families, per station
    f90 = C.fixed_90.values
    Fm = E[(f90[E.i.values] >= 0) & (f90[E.i.values] == f90[E.j.values])].copy()
    t = C.t.values
    Fm['dt_d'] = np.abs((t[Fm.j.values] - t[Fm.i.values]) / np.timedelta64(1, 's')) / 86400
    Fm['reg'] = np.where(onshore(C.Latitude.values[Fm.i.values], C.Longitude.values[Fm.i.values]), 'land', 'offshore')
    Fm['db'] = pd.cut(Fm.dt_d, [0, 1, 30, 365.25, 5 * 365.25, 1e5], labels=['<1 d', '1-30 d', '30 d-1 yr', '1-5 yr', '>5 yr'])
    dec = Fm.groupby(['reg', 'db'], observed=True).cc.agg(['median', 'size']).reset_index()
    res['decorrelation_in_families'] = dec.astype({'db': str}).to_dict('records')
    T = pd.DataFrame(tabs)
    T.to_csv(f'{O}/repeat_timing_v2_tables.csv', index=False)
    json.dump(res, open(f'{O}/repeat_timing_v2.json', 'w'), indent=1, default=str)
    print(T.round(3).to_string(index=False))
    print(dec.round(3).to_string(index=False))
    for k in ('land_thr90', 'offshore_thr90'):
        print(k, {q: res[k][q] for q in ('M<2.5', 'M>=2.5', 'next_partner')})
        print(pd.DataFrame(res[k]['triggers']).round(2).to_string(index=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    a = ax[0]
    for k, rg in enumerate(('land', 'offshore')):
        for q, thr in enumerate((0.85, 0.90, 0.95)):
            r = res[f'{rg}_thr{int(thr * 100)}']['all']
            if not r.get('n_groups'):
                continue
            x = k * 4 + q
            a.bar(x, r['mean_diff'], color=['#2f7a4b', '#2a5d9a'][k], alpha=[0.5, 1, 0.5][q])
            a.errorbar(x, r['mean_diff'], [[r['mean_diff'] - r['boot95'][0]], [r['boot95'][1] - r['mean_diff']]], color='k', capsize=3)
            a.text(x, r['boot95'][1] + 0.02, f'n={r["n_groups"]}\np={r["p_perm"]:.3f}', ha='center', fontsize=7)
    a.set_xticks([0, 1, 2, 4, 5, 6])
    a.set_xticklabels(['land\n0.85', 'land\n0.90', 'land\n0.95', 'off\n0.85', 'off\n0.90', 'off\n0.95'], fontsize=8)
    a.axhline(0, color='k', lw=0.6)
    a.set_ylabel('R share (10 min-1 d) minus R share (> 1 yr), per group')
    a.set_title('(a) same-patch share of quick re-ruptures, group-paired (CC threshold)', fontsize=9)
    a = ax[1]
    Ts = T.dropna()
    for k, rg in enumerate(('land', 'offshore')):
        s = Ts[Ts.region == rg]
        a.plot(range(len(s)), s.shareR_short, 'o-', color=['#2f7a4b', '#2a5d9a'][k], label=f'{rg} short')
        a.plot(range(len(s)), s.shareR_ref, 's--', color=['#2f7a4b', '#2a5d9a'][k], label=f'{rg} > 1 yr')
        a.set_xticks(range(len(s)))
        a.set_xticklabels(s.sep_bin, fontsize=8)
    a.set_xlabel('measured separation (lags + S gradients)')
    a.set_ylabel('R share among R + C pairs')
    a.legend(fontsize=8)
    a.set_title('(b) control: at fixed measured separation', fontsize=9)
    a = ax[2]
    for k, rg in enumerate(('land', 'offshore')):
        s = dec[dec.reg == rg]
        a.plot(range(len(s)), s['median'], 'o-', color=['#2f7a4b', '#2a5d9a'][k], label=rg)
        a.set_xticks(range(len(s)))
        a.set_xticklabels(s.db.astype(str), fontsize=8)
    a.set_ylabel('median per-station CC inside fixed_90 families')
    a.legend(fontsize=8)
    a.set_title('(c) control: waveform decorrelation with time inside families', fontsize=9)
    fig.suptitle('Does the same patch break again quickly? Pairs <= 2 km, |dM| <= 0.3; R = repeating, C = close neighbour (CC 0.70 to threshold)', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{ROOT}/figures/repeat_timing.png', dpi=90)


if __name__ == '__main__':
    main()
