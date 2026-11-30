#!/usr/bin/env python
"""After the 2021-12-20 Petrolia doublet: how the aftershock zone filled, the two clusters, repeaters after (new vs reactivated), and the
lead-in to the 2022-12-20 M6.4. Plan: scratchpad plan_dynamics_doublet.md (Fable plan review GO-with-changes, 11 changes adopted).

Main window: doublet (ML 5.65 origin) .. strictly before the M6.4 origin. Catalog: ComCat via the slip-history loader. Region: within
60 km (epicentral) of either hypocentre. Clusters: S (ML 5.65, 16.5 km) and D (Mw 6.2, 27.0 km); an event belongs to the nearer
hypocentre (epicentral). Background: quiet years 2012, 2013, 2017, 2018, 2019 (primary; Fable check), variant = 2012..doublet minus
1 yr after M >= 5.5 within 60 km and 1 yr after M >= 5 within 30 km.
Outputs data/sci/doublet_after/*.csv, summary.json; figures/doublet_after.png. Usage: python -I scripts/sci_doublet_after.py [NBOOT]
"""
import sys, json, importlib.util, os
import numpy as np, pandas as pd

R = '/home/seismic/LFE'; OUT = f'{R}/data/sci/doublet_after'; FIG = f'{R}/figures/doublet_after.png'
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 500
rng = np.random.default_rng(20261130)
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sh)
dyr = sh.dyr
TD = float(dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(dyr(['2022-12-20T10:34:24.77'])[0]); DAY = 1 / 365.25
HYP = {'S': (40.297833, -124.626, 16.51), 'D': (40.3901667, -124.298, 27.04)}
H64 = (40.525, -124.423, 17.91)
LAT0 = 40.35; KX = 111.2 * np.cos(np.radians(LAT0))
BINS_D = [0.05, 0.3, 1, 3, 10, 30, 100, 200, (T64 - TD) * 365.25]
BG_YEARS = [2012, 2013, 2017, 2018, 2019]
DBANDS = np.r_[np.arange(0, 30, 2.5), 30, 40, 50, 60.0001]
ZBANDS = np.arange(0, 45.1, 2.5)


def xy(la, lo): return (np.asarray(lo) - HYP['S'][1]) * KX, (np.asarray(la) - HYP['S'][0]) * 111.2


def epi(la, lo, p): x, y = xy(la, lo); px, py = xy(p[0], p[1]); return np.hypot(x - px, y - py)


SX, SY = xy(HYP['S'][0], HYP['S'][1]); DX, DY = xy(HYP['D'][0], HYP['D'][1]); LN = np.hypot(DX - SX, DY - SY)
UX, UY = (DX - SX) / LN, (DY - SY) / LN


def line_coords(la, lo):
    x, y = xy(la, lo); return (x - SX) * UX + (y - SY) * UY, -(x - SX) * UY + (y - SY) * UX     # along (0 at S, 29.6 km at D, epicentral), across


def mcut(d): return 3.0 if d < 1 else 2.5


def annotate(C):
    C = C.copy(); C['dS'] = epi(C.latitude, C.longitude, HYP['S']); C['dD'] = epi(C.latitude, C.longitude, HYP['D'])
    C['clu'] = np.where(C.dS <= C.dD, 'S', 'D'); C['down'] = np.where(C.clu == 'S', C.dS, C.dD)
    C['along'], C['across'] = line_coords(C.latitude, C.longitude); C['d64'] = epi(C.latitude, C.longitude, H64)
    return C[(C.dS <= 60) | (C.dD <= 60)]


def bg_table(C, which='quiet', QS=None):
    """background events (all magnitudes; cut applied later) and their duration in yr."""
    if which == 'quiet':
        B = C[np.floor(C.yr).isin(BG_YEARS)]; dur = float(len(BG_YEARS))
    else:
        iv = [(t, t + 1) for t, la, lo, M in zip(QS.yr, QS.latitude, QS.longitude, QS.mag)
              if (M >= 5.5 and min(epi(la, lo, HYP['S']), epi(la, lo, HYP['D'])) <= 60)
              or (M >= 5.0 and min(epi(la, lo, HYP['S']), epi(la, lo, HYP['D'])) <= 30)]
        g = np.arange(2012, TD, DAY); m = np.zeros(len(g), bool)
        for a, b in iv: m |= (g >= a) & (g < b)
        keep = ~m; dur = keep.sum() * DAY
        ev_m = np.zeros(len(C), bool)
        for a, b in iv: ev_m |= (C.yr.values >= a) & (C.yr.values < b)
        B = C[(C.yr >= 2012) & (C.yr < TD) & ~ev_m]
    return B, dur


def excess_stats(obs_vals, bg_vals, bg_scale, bands):
    """background-corrected percentiles (Fable code review fix 2): cumulative excess curve E(b) = cumsum(observed) - cumsum(expected
    background), NOT clipped per band; the q-quantile is the first crossing of q * (N_obs - N_exp), linearly interpolated inside the band.
    Returns d50, d25, d75, N_obs, N_exp (NaN when the total excess is < 2 events)."""
    ho = np.histogram(obs_vals, bands)[0].astype(float); hb = np.histogram(bg_vals, bands)[0] * bg_scale
    cum = np.r_[0, np.cumsum(ho - hb)]; tot = cum[-1]
    if tot < 2: return np.nan, np.nan, np.nan, ho.sum(), hb.sum()
    def q(p_):
        tgt = p_ * tot; i = int(np.argmax(cum >= tgt))
        if i == 0: return float(bands[0])
        c0, c1 = cum[i - 1], cum[i]; f = (tgt - c0) / (c1 - c0) if c1 != c0 else 0.0
        return float(bands[i - 1] + f * (bands[i] - bands[i - 1]))
    return q(0.5), q(0.25), q(0.75), ho.sum(), hb.sum()


def bin_rows(C, B, bdur, mlow=None, label='primary'):
    rows = []
    for a, b in zip(BINS_D[:-1], BINS_D[1:]):
        mc = mcut(a) if mlow is None else max(mlow, 3.0 if a < 1 else mlow)
        o = C[(C.dt_d >= a) & (C.dt_d < b) & (C.mag >= mc)]; bb = B[B.mag >= mc]; scale = (b - a) / 365.25 / bdur
        for clu in ('S', 'D'):
            oc = o[o.clu == clu]; bc = bb[bb.clu == clu]
            d50, d25, d75, no, nb = excess_stats(oc.down, bc.down, scale, DBANDS)
            z50, z25, z75, _, _ = excess_stats(oc.depth, bc.depth, scale, ZBANDS)
            boot_d, boot_z = [], []
            for _ in range(NB):
                ob = oc.sample(len(oc), replace=True, random_state=rng.integers(1 << 31)) if len(oc) else oc
                bs = bc.sample(rng.poisson(len(bc)), replace=True, random_state=rng.integers(1 << 31)) if len(bc) else bc
                boot_d.append(excess_stats(ob.down, bs.down, scale, DBANDS)[0]); boot_z.append(excess_stats(ob.depth, bs.depth, scale, ZBANDS)[0])
            from scipy.stats import poisson
            small = no < 5                                      # bootstrap degenerate for n < 5 (Fable fix 8): no interval
            rows.append(dict(variant=label, a_d=a, b_d=round(b, 2), M_cut=mc, cluster=clu, n_obs=int(no), n_bg_exp=round(nb, 2),
                             O_over_E=round(no / nb, 2) if nb > 0 else np.inf, P_excess=float(poisson.sf(no - 1, nb)) if nb > 0 else 0.0,
                             excess_d50=d50, excess_d50_lo90=np.nan if small else np.nanpercentile(boot_d, 5),
                             excess_d50_hi90=np.nan if small else np.nanpercentile(boot_d, 95), excess_d25=d25, excess_d75=d75, raw_d50=float(oc.down.median()) if len(oc) else np.nan,
                             excess_z50=z50, excess_z50_lo90=np.nan if small else np.nanpercentile(boot_z, 5), excess_z50_hi90=np.nan if small else np.nanpercentile(boot_z, 95),
                             raw_z50=float(oc.depth.median()) if len(oc) else np.nan))
        rows.append(dict(variant=label, a_d=a, b_d=round(b, 2), M_cut=mc, cluster='frac_nearer_S',
                         n_obs=len(o), O_over_E=np.nan, frac_nearer_S=float((o.clu == 'S').mean()) if len(o) else np.nan))
    return rows


def omori_synthetic(C, B, bdur, nit=200):
    """synthetic recovery test of the front (Fable code review fix 3): NO migration by construction. Per bin and cluster: aftershock count
    = observed count minus a Poisson draw of the expected background (>= 0), locations drawn from a FIXED kernel = that cluster's
    aftershocks in 0.05-10 d (above the bin's cut); plus a Poisson number of background events resampled from B. Same cuts as the
    primary. Returns per-iteration excess/raw d50 per bin."""
    out = []
    for it in range(nit):
        for a, b in zip(BINS_D[:-1], BINS_D[1:]):
            mc = mcut(a); scale = (b - a) / 365.25 / bdur
            for clu in ('S', 'D'):
                k = C[(C.clu == clu) & (C.dt_d >= 0.05) & (C.dt_d < 10) & (C.mag >= mc)]
                nobs = int(((C.clu == clu) & (C.dt_d >= a) & (C.dt_d < b) & (C.mag >= mc)).sum())
                bc = B[(B.clu == clu) & (B.mag >= mc)]; nexp = len(bc) * scale
                na = max(0, nobs - rng.poisson(nexp)) if len(k) else 0
                af = k.down.values[rng.integers(0, len(k), na)] if na else np.array([])
                bg = bc.down.values[rng.integers(0, len(bc), rng.poisson(nexp))] if len(bc) else np.array([])
                allv = np.r_[af, bg]
                d50 = excess_stats(allv, bc.down, scale, DBANDS)[0]
                out.append(dict(it=it, a_d=a, cluster=clu, raw_d50=float(np.median(allv)) if len(allv) else np.nan, excess_d50=d50))
    return pd.DataFrame(out)


def bin_rows_fast(C, B, bdur):
    rows = []
    for a, b in zip(BINS_D[:-1], BINS_D[1:]):
        mc = mcut(a); o = C[(C.dt_d >= a) & (C.dt_d < b) & (C.mag >= mc)]; bb = B[B.mag >= mc]; scale = (b - a) / 365.25 / bdur
        for clu in ('S', 'D'):
            oc = o[o.clu == clu]; bc = bb[bb.clu == clu]; d50, _, _, no, nb = excess_stats(oc.down, bc.down, scale, DBANDS)
            rows.append(dict(a_d=a, cluster=clu, raw_d50=float(oc.down.median()) if len(oc) else np.nan, excess_d50=d50, O_over_E=no / nb if nb else np.inf))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True); summary = {}
    C0 = sh.load_comcat(); QS = C0[C0.mag >= 5.0][['id', 'yr', 'latitude', 'longitude', 'mag']].copy()
    C = annotate(C0[C0.yr >= 2008].reset_index(drop=True))
    C['dt_d'] = (C.yr - TD) * 365.25
    A = C[(C.yr >= TD) & (C.yr < T64)].copy()             # strictly before the M6.4 (Fable 1)
    summary['n_events_doublet_to_M64'] = int(len(A)); summary['n_events_M>=2'] = int((A.mag >= 2).sum())
    print(f'events doublet .. M6.4 (strict): {len(A)}; M>=2: {(A.mag >= 2).sum()}', flush=True)
    # ---- A/B front and depth, background-corrected, per cluster
    rows = []
    for which in ('quiet', 'excl_quakes'):
        B, bdur = bg_table(C, which, QS)
        rows += bin_rows(A, B, bdur, label=f'bg_{which}')
        if which == 'quiet':
            rows += bin_rows(A, B, bdur, mlow=3.0, label='bg_quiet_M3')
            rows += bin_rows(A, B, bdur, mlow=2.0, label='bg_quiet_M2')
            summary['background_quiet'] = dict(years=BG_YEARS, n_M2=int((B.mag >= 2).sum()), median_dist=float(B[B.mag >= 2].down.median()),
                                               median_depth=float(B[B.mag >= 2].depth.median()))
    fr = pd.DataFrame(rows); fr.to_csv(f'{OUT}/front_bins.csv', index=False)
    p = fr[(fr.variant == 'bg_quiet') & fr.cluster.isin(['S', 'D'])]
    print(p[['a_d', 'b_d', 'M_cut', 'cluster', 'n_obs', 'n_bg_exp', 'O_over_E', 'P_excess', 'raw_d50', 'excess_d50', 'excess_d50_lo90', 'excess_d50_hi90', 'raw_z50', 'excess_z50']].round(3).to_string(), flush=True)
    print(fr[(fr.variant == 'bg_quiet') & (fr.cluster == 'frac_nearer_S')][['a_d', 'n_obs', 'frac_nearer_S']].round(2).to_string(), flush=True)
    # excess duration: last bin with O/E >= 2 per cluster
    summary['excess_until_d'] = {c: float(p[(p.cluster == c) & (p.P_excess < 0.01)].b_d.max()) for c in ('S', 'D')}
    summary['excess_rule'] = 'last bin with Poisson P(observed >= n | background) < 0.01 (M >= 3 below 1 d, M >= 2.5 after)'
    for clu in ('S', 'D'):
        g = p[(p.cluster == clu) & (p.a_d >= 30)]; from scipy.stats import poisson as _po
        summary[f'pooled_30_200d_{clu}'] = dict(n_obs=int(g[g.a_d < 200].n_obs.sum()), n_exp=float(g[g.a_d < 200].n_bg_exp.sum()),
                                               P=float(_po.sf(g[g.a_d < 200].n_obs.sum() - 1, g[g.a_d < 200].n_bg_exp.sum())))
    # ---- synthetic recovery test of the front (no migration by construction)
    B, bdur = bg_table(C, 'quiet')
    syn = omori_synthetic(A, B, bdur); syn.to_csv(f'{OUT}/front_synthetic.csv', index=False)
    summary['front_synthetic_median'] = syn.groupby(['cluster', 'a_d'])[['raw_d50', 'excess_d50']].median().round(2).reset_index().values.tolist()
    fs = []
    for (clu, a), g in syn.groupby(['cluster', 'a_d']):
        o = p[(p.cluster == clu) & (p.a_d == a)].excess_d50.iloc[0]
        fs.append([clu, a, None if o != o else round(float(o), 2), round(float(g.excess_d50.quantile(.05)), 2), round(float(g.excess_d50.quantile(.95)), 2),
                   None if o != o else round(float((g.excess_d50 >= o).mean()), 3)])
    summary['front_synthetic_vs_observed'] = dict(cols=['cluster', 'a_d', 'observed_excess_d50', 'synth_p05', 'synth_p95', 'frac_synth_ge_obs'], rows=fs)
    from scipy.stats import spearmanr
    sp = {}
    for clu in ('S', 'D'):
        g = A[(A.clu == clu) & (A.dt_d >= 0.05) & (A.dt_d < 30) & (A.mag >= 2.5)]
        rr_ = spearmanr(np.log10(g.dt_d), g.down); sp[clu] = dict(n=len(g), rho=float(rr_.statistic), P=float(rr_.pvalue))
    summary['spearman_distance_vs_logt_0.05_30d'] = sp
    # ---- location checks: DD catalog (0-30 d) and jitter
    dd = pd.read_csv(f'{R}/data/catalogs/ncedc_DD_studybox_2008_2026.txt', sep='|', comment='#', header=None,
                     names=['EventID', 'Time', 'latitude', 'longitude', 'depth', 'a', 'b', 'c', 'd', 'magtype', 'mag', 'e', 'f', 'g'])
    dd['yr'] = dyr(dd.Time); dd = annotate(dd); dd['dt_d'] = (dd.yr - TD) * 365.25
    Bdd = dd[np.floor(dd.yr).isin(BG_YEARS)]
    ddr = pd.DataFrame(bin_rows(dd[(dd.yr >= TD) & (dd.yr < T64)], Bdd, float(len(BG_YEARS)), label='DD_catalog'))
    ddr.to_csv(f'{OUT}/front_bins_DD.csv', index=False)
    summary['DD_coverage_note'] = ('NCEDC DD extract covers the old repeater box only (39.8-40.8 N, 125.2-123.2 W) and is sparse after the doublet '
                                   '(no S-cluster events until 200 d; M>=2.5 counts fall from 77/yr in 2013 to 20-49/yr in 2020-22): uninformative')
    jit = []
    for it in range(100):
        J = A.copy(); ang = rng.uniform(0, 2 * np.pi, len(J)); rr = np.abs(rng.normal(0, 1.5, len(J)))
        J['latitude'] = J.latitude + rr * np.sin(ang) / 111.2; J['longitude'] = J.longitude + rr * np.cos(ang) / KX
        J['depth'] = J.depth + rng.normal(0, 3.0, len(J)); J = annotate(J)
        for r in bin_rows_fast(J, B, bdur): jit.append(dict(it=it, **r))
    jit = pd.DataFrame(jit); jit.to_csv(f'{OUT}/front_jitter.csv', index=False)
    summary['front_jitter_range'] = jit.groupby(['cluster', 'a_d']).excess_d50.agg(['min', 'median', 'max']).round(2).reset_index().values.tolist()
    # ---- along-line coordinate vs time (for the page) and 0-3 yr variant flagged
    ex = C[(C.yr >= TD - 30 * DAY) & (C.yr < TD + 3) & (C.mag >= 1.5)][['id', 'yr', 'dt_d', 'latitude', 'longitude', 'depth', 'mag', 'clu', 'dS', 'dD', 'down',
                                                                        'along', 'across', 'd64']].copy()
    ex['after_M64'] = ex.yr >= T64; ex.to_csv(f'{OUT}/events_after.csv', index=False)
    # ---- E: lead-in to the M6.4 (random-date null test, same window lengths, dates 2012 .. 2021.9 excluding 1 yr after nearby M>=5)
    B2, _ = bg_table(C, 'excl_quakes', QS)
    def zone_counts(t0, t1, M=2.0):
        z = C[(C.yr >= t0) & (C.yr < t1) & (C.mag >= M)]
        return dict(within15=int((z.d64 <= 15).sum()), within15_outside_D15=int(((z.d64 <= 15) & (z.dD > 15)).sum()), within5=int((z.d64 <= 5).sum()))
    lead = []
    iv = [(t, t + 1) for t, la, lo, M in zip(QS.yr, QS.latitude, QS.longitude, QS.mag)
          if (M >= 5.5 and epi(la, lo, H64) <= 60) or (M >= 5.0 and epi(la, lo, H64) <= 30)]
    for lab, t0, t1 in [('doublet+30d..M6.4', TD + 30 * DAY, T64), ('doublet+100d..M6.4', TD + 100 * DAY, T64),
                        ('last 65 d', T64 - 65 * DAY, T64), ('last 30 d', T64 - 30 * DAY, T64)]:
        L = t1 - t0; obs = zone_counts(t0, t1)
        dates = [s for s in np.arange(2012.0, TD - L, 7 * DAY) if not any((s < b) and (s + L > a) for a, b in iv)]
        null = pd.DataFrame([zone_counts(s, s + L) for s in dates])
        span = sum(1 for _ in dates); n_ind = round(len(set(int((s_ - 2012) / L) for s_ in dates)), 0)
        for k_, v in obs.items():
            lead.append(dict(window=lab, length_d=round(L * 365.25, 1), measure=k_, obs=v, null_median=float(null[k_].median()),
                             null_p90=float(null[k_].quantile(0.9)), frac_null_ge=float((null[k_] >= v).mean()), n_dates=len(null), n_independent=n_ind,
                             use=('evidence' if k_ != 'within15' or lab.startswith('last') else 'not evidence: dominated by Mw 6.2 aftershocks (zone within 18 km of D)')))
    lead = pd.DataFrame(lead); lead.to_csv(f'{OUT}/m64_leadin.csv', index=False); print(lead.to_string(), flush=True)
    # monthly counts within 15 km of the M6.4 hypocentre 2019 .. M6.4 (page)
    z = C[(C.yr >= 2019) & (C.yr < T64) & (C.mag >= 2.0) & (C.d64 <= 15)]
    z.assign(month=pd.to_datetime((z.yr - 1970) * 365.25, unit='D', origin='1970-01-01').dt.to_period('M').astype(str)).groupby('month').size() \
        .to_csv(f'{OUT}/m64_zone_monthly.csv')
    # ---- D: repeaters after the doublet (before the M6.4), new vs reactivated, with random-date null for the new fraction
    E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
    F = pd.read_csv(f'{R}/data/sci/slip_history/families.csv'); F = F[F.n_allM.notna()].set_index('fam')
    E['flat'] = E.fam.map(F.Latitude); E['flon'] = E.fam.map(F.Longitude); E['fz'] = E.fam.map(F.depth)
    E['near'] = (epi(E.flat, E.flon, HYP['S']) <= 60) | (epi(E.flat, E.flon, HYP['D']) <= 60)
    tf = E.groupby('fam').yr.min()
    def new_frac(t0, t1):
        w = E[E.near & (E.yr >= t0) & (E.yr < t1)]; fams = w.fam.unique()
        if len(fams) == 0: return np.nan, 0, 0
        new = (tf.reindex(fams) >= t0).sum(); return new / len(fams), int(new), len(fams)
    obs_nf = new_frac(TD, T64)
    L = T64 - TD; dates = np.arange(2012.0, TD - L, 30 * DAY)
    nulls = pd.DataFrame([dict(t0=s, frac=new_frac(s, s + L)[0], n=new_frac(s, s + L)[2]) for s in dates])
    summary['new_family_fraction'] = dict(obs=obs_nf[0], n_new=obs_nf[1], n_fams=obs_nf[2], null_median=float(nulls.frac.median()),
                                          null_p90=float(nulls.frac.quantile(0.9)), frac_null_ge=float((nulls.frac >= obs_nf[0]).mean()), n_dates=len(nulls),
                                          note='random-date windows of the same length 2012..doublet; post-quake periods included (they also make new families); null windows have 4-13 yr of look-back against 14 yr for the observed, so the null new fraction is biased high')
    # new families born near the future M6.4 hypocentre (<= 15 km, family centre) between the doublet and the M6.4 vs random windows
    fl = F.reindex(tf.index); d64f = epi(fl.Latitude.values, fl.Longitude.values, H64); born = tf[d64f <= 15]
    obs64 = int(((born >= TD) & (born < T64)).sum()); nl = np.array([int(((born >= s_) & (born < s_ + L)).sum()) for s_ in dates])
    # ring test (Fable fix 4): 15 km circles centred on a ring 18.4 km (the D - M6.4 distance) around the Mw 6.2 epicentre, same window
    dDM = float(epi(H64[0], H64[1], HYP['D'])); ring = []
    fx, fy = xy(fl.Latitude.values, fl.Longitude.values)
    for az in range(0, 360, 30):
        cx, cy = DX + dDM * np.sin(np.radians(az)), DY + dDM * np.cos(np.radians(az))
        sel = np.hypot(fx - cx, fy - cy) <= 15; b_ = tf[sel]; ring.append([az, int(((b_ >= TD) & (b_ < T64)).sum())])
    az64 = float(np.degrees(np.arctan2(*(np.array(xy(H64[0], H64[1])) - np.array([DX, DY]))))) % 360
    bD = tf[epi(fl.Latitude.values, fl.Longitude.values, HYP['D']) <= 15]
    summary['new_families_ring_around_D'] = dict(radius_km=round(dDM, 1), az_M64_deg=round(az64, 0), counts_by_azimuth=ring,
                                                 births_within15_of_D_window=int(((bD >= TD) & (bD < T64)).sum()),
                                                 births_within15_of_D_year_before=int(((bD >= TD - L) & (bD < TD)).sum()))
    nfz = fl[(d64f <= 15)]; nb_ = nfz[(tf[d64f <= 15] >= TD).values & (tf[d64f <= 15] < T64).values]
    summary['new_families_M64_zone'] = dict(obs=obs64, null_median=float(np.median(nl)), null_p90=float(np.percentile(nl, 90)), null_max=int(nl.max()),
                                            frac_null_ge=float((nl >= obs64).mean()), n_dates=len(nl), n_independent=int(round((TD - 2012) / L)),
                                            birth_days_after_doublet=sorted([round((t_ - TD) * 365.25, 0) for t_ in tf[d64f <= 15][(tf[d64f <= 15] >= TD) & (tf[d64f <= 15] < T64)]]),
                                            families=[int(f_) for f_ in nb_.index],
                                            note='family centre within 15 km of the 2022 M6.4 hypocentre; windows of the same length every 30 d 2012..doublet; all also within ~10 km of the Mw 6.2')
    # timing of S-cluster vs D-cluster aftershocks (0.05-30 d, within 15 km of own hypocentre), Mann-Whitney (S later)
    from scipy.stats import mannwhitneyu
    tt = {}
    for M in (2.5, 3.0):
        g = A[(A.mag >= M) & (A.dt_d >= 0.05) & (A.dt_d < 30) & (A.down <= 15)]; sv, dv = g[g.clu == 'S'].dt_d, g[g.clu == 'D'].dt_d
        tt[f'M{M}'] = dict(n_S=len(sv), n_D=len(dv), median_S_d=float(sv.median()) if len(sv) else None, median_D_d=float(dv.median()) if len(dv) else None,
                           P_two_sided=float(mannwhitneyu(sv, dv, alternative='two-sided').pvalue) if len(sv) and len(dv) else None)
    summary['S_vs_D_timing'] = tt; print('S vs D timing', tt, 'new families M6.4 zone', summary['new_families_M64_zone'], flush=True)
    w = E[E.near & (E.yr >= TD) & (E.yr < T64)]
    rf = []
    for f, g in w.groupby('fam'):
        la, lo, zz = F.loc[f, ['Latitude', 'Longitude', 'depth']]
        dS, dD, d64 = epi(la, lo, HYP['S']), epi(la, lo, HYP['D']), epi(la, lo, H64)
        region = ('S patch' if (40.27 <= la <= 40.345 and -124.645 <= lo <= -124.455 and 17.5 <= zz <= 25) else
                  'M6.4 zone' if d64 <= 15 else 'D (Mw 6.2) zone' if dD <= 15 else 'S (ML 5.65) zone' if dS <= 15 else 'other')
        allev = E[E.fam == f].sort_values('yr')
        rf.append(dict(fam=int(f), lat=la, lon=lo, depth=zz, region=region, new=bool(tf[f] >= TD), first=float(tf[f]),
                       n_in_window=len(g), n_total=len(allev), times=';'.join(f'{t:.4f}' for t in allev.yr), mags=';'.join(f'{m:.2f}' for m in allev.Magnitude),
                       slip_nj_mm_window=float(10 * allev[(allev.yr >= TD) & (allev.yr < T64) & allev.rep].slip_nj_cm.sum()),
                       dS=dS, dD=dD, d64=d64))
    rf = pd.DataFrame(rf).sort_values(['region', 'depth']); rf.to_csv(f'{OUT}/repeaters_after.csv', index=False)
    summary['repeaters_after_by_region'] = rf.groupby('region').agg(n=('fam', 'size'), new=('new', 'sum'), slip_mm=('slip_nj_mm_window', 'sum')).reset_index().values.tolist()
    print(rf.groupby('region').agg(n=('fam', 'size'), new=('new', 'sum'), slip_mm=('slip_nj_mm_window', 'sum')).to_string(), flush=True)
    print('new-family fraction:', summary['new_family_fraction'], flush=True)
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    fig(fr, syn, ex, rf)
    print('done', flush=True)


def fig(fr, syn, ex, rf):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 2, figsize=(13, 9)); ax = ax.ravel()
    p = fr[fr.variant == 'bg_quiet']
    for clu, c in (('S', 'C0'), ('D', 'C3')):
        x = p[p.cluster == clu]; xm = np.sqrt(x.a_d * x.b_d)
        ok = x.P_excess < 0.01
        ax[0].errorbar(xm[ok], x.excess_d50[ok], yerr=[(x.excess_d50[ok] - x.excess_d50_lo90[ok]).clip(lower=0).fillna(0), (x.excess_d50_hi90[ok] - x.excess_d50[ok]).clip(lower=0).fillna(0)], fmt='o-', c=c, label=f'{clu}: background-corrected median (excess P < 0.01)')
        ax[0].plot(xm, x.raw_d50, ':', c=c, label=f'{clu}: raw median')
        s = syn[syn.cluster == clu].groupby('a_d').excess_d50.quantile([.05, .5, .95]).unstack()
        xs = np.sqrt(s.index * np.r_[s.index[1:], BINS_D[-1]])
        ax[0].plot(xs, s[0.5], '--', c=c, alpha=0.6, label=f'{clu}: synthetic, no migration (median, 5-95 %)'); ax[0].fill_between(xs, s[0.05], s[0.95], color=c, alpha=0.08)
        ax[2].errorbar(xm[ok], x.excess_z50[ok], yerr=[(x.excess_z50[ok] - x.excess_z50_lo90[ok]).clip(lower=0).fillna(0), (x.excess_z50_hi90[ok] - x.excess_z50[ok]).clip(lower=0).fillna(0)], fmt='o-', c=c, label=clu)
    ax[0].set_xscale('log'); ax[0].set_xlabel('days after the doublet'); ax[0].set_ylabel('distance from own hypocentre, km'); ax[0].legend(fontsize=7)
    ax[0].set_title('A  aftershock zone filling (background-corrected, per cluster)')
    ax[2].set_xscale('log'); ax[2].invert_yaxis(); ax[2].set_ylabel('excess median depth, km'); ax[2].set_title('C  depth per cluster (excess)'); ax[2].legend(fontsize=7)
    e = ex[(ex.dt_d >= 0.05) & (ex.yr < T64 + 3)]
    ax[1].scatter(e.dt_d, e.along, s=4, c=np.where(e.after_M64, 'grey', np.where(e.clu == 'S', 'C0', 'C3')))
    ax[1].set_xscale('log'); ax[1].set_xlabel('days after the doublet'); ax[1].set_ylabel('along line S -> D, km'); ax[1].axhline(0, c='C0', lw=.5); ax[1].axhline(LN, c='C3', lw=.5)
    ax[1].axvline((T64 - TD) * 365.25, c='k', lw=1); ax[1].set_title('B  along-line position (grey: after the 2022 M6.4)')
    for reg, mk in zip(rf.region.unique(), 'osd^v'):
        g = rf[rf.region == reg]; ax[3].scatter(g.lon, g.lat, marker=mk, c=np.where(g.new, 'C2', 'k'), label=reg, s=25)
    for k_, (la, lo, _) in list(HYP.items()) + [('M6.4', H64)]: ax[3].plot(lo, la, 'r*', ms=12); ax[3].text(lo, la, ' ' + k_)
    ax[3].legend(fontsize=7); ax[3].set_title('D  families repeating between doublet and M6.4 (green new, black reactivated)')
    plt.tight_layout(); plt.savefig(FIG, dpi=130)


if __name__ == '__main__':
    main()
