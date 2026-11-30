"""Slip-history ATLAS (maps) from the reviewed product data/sci/slip_history/ (scripts/sci_slip_history.py). No new science, plots only.
Pages: (1) overview map: units, Qfaults, families, LFE families, M >= 5.5, finite-fault slip; (2) depth section east of 124.75 W;
(3-6) epoch maps: repeat slip rate per family (mc version; slip of repeats in the epoch / epoch length) over background seismic moment
per 0.1 deg cell; (7..) one page per M >= 5.5 quake (2021 pair together): aftershocks 0-30 d, families repeating 0-30 d and 30-365 d
(allM version; existing vs new families), finite-fault slip (2022, 2024) or a Wells & Coppersmith rupture-length circle, per-unit counts;
then the unit time-series and LFE figures already made by sci_slip_history.
Outputs: figures/atlas/page_NN_*.png and figures/slip_history_atlas.pdf
"""
import os, glob
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

R = '/home/seismic/LFE'; D = f'{R}/data/sci/slip_history'; FO = f'{R}/figures/atlas'; os.makedirs(FO, exist_ok=True)
COAST = np.array([(39.6, -123.79), (40.02, -124.07), (40.13, -124.20), (40.25, -124.35), (40.44, -124.41), (40.52, -124.39),
                  (40.64, -124.31), (40.77, -124.24), (41.06, -124.15), (41.29, -124.07)])
UCOL = {'Far_west': '#8c564b', 'MFZ_M7': '#d62728', 'North_2014': '#7f7f7f', 'Gorda_offshore': '#1f77b4', 'MFZ_E_shallow': '#ff9896',
        'MFZ_E_upper': '#ff7f0e', 'MFZ_E_lower': '#9467bd', 'MFZ_E_deep': '#17becf', 'Offshore_S': '#bcbd22', 'Petrolia_TJ_land': '#2ca02c',
        'Land_N': '#98df8a', 'Land_E': '#006400'}
EXT = (-127.4, -123.0, 39.6, 41.4)
FSP = {'nc73821036': 'nc73821036_complete_inversion.fsp', 'nc75095651': 'nc75095651_complete_inversion.fsp'}


def dyr(t):
    t = pd.to_datetime(pd.Series(t), utc=True).dt.tz_localize(None)
    return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25))


def ydate(y): return pd.Timestamp('1970-01-01') + pd.Timedelta(days=(y - 1970) * 365.25)


def wc_len(M): return 10 ** (-2.44 + 0.59 * M)


def load():
    F = pd.read_csv(f'{D}/families.csv', index_col=0); E = pd.read_csv(f'{D}/events.csv')
    C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv'))], ignore_index=True).drop_duplicates('id')
    C['yr'] = dyr(C.time); C = C[C.yr >= 2008.0].copy(); C['m0'] = 10 ** (1.5 * C.mag + 9.1)
    Q = C[C.mag >= 5.5].sort_values('yr').reset_index(drop=True)
    QF = [pd.read_csv(f) for f in glob.glob(f'{R}/data/faults/qf_*_mtj.csv')]
    LF = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv')
    return F, E, C, Q, QF, LF


def basemap(a, QF, ext=EXT, faults=True):
    if faults:
        for q in QF:
            for _, g in q.groupby(['fid', 'part']): a.plot(g.lon, g.lat, color='0.75', lw=0.4, zorder=1)
    a.plot(COAST[:, 1], COAST[:, 0], 'k-', lw=0.9, zorder=2)
    a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_aspect(1 / np.cos(np.radians(40.4)))
    a.set_xlabel('longitude'); a.set_ylabel('latitude')


def unit_lines(a):
    """boundaries of the unit definitions (sci_slip_history.unit_of); dashed = depth-dependent or onshore-only rules."""
    kw = dict(color='0.35', lw=0.7, ls='--', zorder=2)
    a.plot([-127.4, -124.75], [40.8, 40.8], **kw); a.plot([-125.5, -125.5], [39.6, 40.8], **kw); a.plot([-124.75, -124.75], [39.6, 40.8], **kw)
    a.plot([-124.75, -124.0], [40.22, 40.22], **kw); a.plot([-124.75, -124.0], [40.40, 40.40], **kw)
    a.plot([-123.9, -123.9], [39.6, 41.4], **kw); a.plot([-124.4, -123.9], [40.45, 40.45], **kw)
    for t, x, y in (('Far_west', -126.9, 39.75), ('MFZ_M7', -125.35, 39.75), ('North_2014', -126.0, 41.2), ('Gorda_offshore', -124.73, 40.6),
                    ('MFZ_E_*', -124.73, 40.27), ('Offshore_S', -124.73, 40.0), ('Petrolia_TJ_land', -124.3, 39.9), ('Land_N', -124.2, 41.0), ('Land_E', -123.85, 41.2)):
        a.text(x, y, t, fontsize=6.5, color='0.25', zorder=6, clip_on=True)


def fsp(qid):
    d = np.loadtxt(f'{R}/data/faults/ffm/{FSP[qid]}', comments='%'); return pd.DataFrame(d[:, [0, 1, 4, 5]], columns=['lat', 'lon', 'z', 'slip'])


def save(fig, pdf, name):
    fig.savefig(f'{FO}/{name}.png', dpi=120, bbox_inches='tight'); pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)


def page_overview(pdf, F, Q, QF, LF):
    fig, a = plt.subplots(figsize=(13, 8.5)); basemap(a, QF); unit_lines(a)
    f = F[F.n_allM >= 2]
    for u, g in f.groupby('unit'):
        a.scatter(g.Longitude, g.Latitude, s=6 + 4 * g.n_allM, color=UCOL.get(u, 'k'), edgecolor='k', lw=0.2, alpha=0.8, zorder=4, label=f'{u} ({len(g)})')
    a.scatter(LF.lon, LF.lat, marker='*', s=40, color='gold', edgecolor='k', lw=0.4, zorder=5, label='LFE families (27)')
    for qid, ls in (('nc73821036', 'Blues'), ('nc75095651', 'Reds')):
        s = fsp(qid); s = s[s.slip > 0.05 * s.slip.max()]
        a.scatter(s.lon, s.lat, c=s.slip, cmap=ls, s=10, marker='s', alpha=0.45, zorder=3)
    for _, q in Q.iterrows():
        a.scatter(q.longitude, q.latitude, marker='*', s=30 + 40 * (q.mag - 5.5) ** 2 * 4, color='w', edgecolor='r', lw=1.0, zorder=6)
        a.text(q.longitude + 0.03, q.latitude + (0.03 if q.mag >= 6 else -0.07), f'{ydate(q.yr):%Y-%m} M{q.mag:.1f}', fontsize=6, color='r', zorder=7)
    a.legend(fontsize=6.5, loc='lower left', ncol=2, title='families (size ~ events, all M)', title_fontsize=7)
    a.set_title('MTJ slip-history atlas: units (dashed), Quaternary faults (grey), repeater families, LFE families, M>=5.5 (stars),\n'
                'finite-fault slip of the 2022 M6.4 (blue squares) and 2024 M7.0 (red squares; > 5 % of max slip)', fontsize=9)
    save(fig, pdf, 'page_01_overview')


def page_section(pdf, F, Q):
    fig, a = plt.subplots(figsize=(13, 6)); f = F[(F.n_allM >= 2) & (F.Longitude >= -124.75)]
    for u, g in f.groupby('unit'):
        a.scatter(g.Longitude, g.depth, s=6 + 4 * g.n_allM, color=UCOL.get(u, 'k'), edgecolor='k', lw=0.2, alpha=0.8, label=f'{u} ({len(g)})')
    for z in (10, 17.5, 25): a.axhline(z, color='0.5', ls=':', lw=0.8)
    qq = Q[Q.longitude >= -124.75]
    a.scatter(qq.longitude, qq.depth, marker='*', s=120, color='w', edgecolor='r', zorder=5)
    for _, q in qq.iterrows(): a.text(q.longitude, q.depth - 0.8, f'{ydate(q.yr):%Y} M{q.mag:.1f}', fontsize=7, color='r', ha='center')
    a.invert_yaxis(); a.set_xlabel('longitude'); a.set_ylabel('depth (km)'); a.legend(fontsize=7, ncol=3)
    a.set_title('depth section of families east of 124.75 W (all latitudes; dotted = unit depth bounds 10 / 17.5 / 25 km); stars = M>=5.5', fontsize=9)
    save(fig, pdf, 'page_02_depth_section')


def page_epochs(pdf, F, E, C, Q, QF):
    qt = {i: float(Q.set_index('id').yr[i]) for i in ('nc72182046', 'nc73201181', 'nc75095651')}
    T1 = float(E.yr.max()); EP = [(2012.0, qt['nc72182046'], '2012 to the 2014 M6.8'), (qt['nc72182046'], qt['nc73201181'], '2014 M6.8 to the 2019 M5.6'),
                                  (qt['nc73201181'], qt['nc75095651'], '2019 M5.6 to the 2024 M7.0'), (qt['nc75095651'], T1, '2024 M7.0 to the end')]
    X = E[(E.version == 'mc') & E.rep]; fam_mc = E[E.version == 'mc'].groupby('fam').yr.min()
    for k, (a0, a1, lab) in enumerate(EP):
        fig, a = plt.subplots(figsize=(15, 7.5)); basemap(a, QF); unit_lines(a)
        c = C[(C.yr >= a0) & (C.yr < a1) & (C.mag < 5.5)]
        H, xe, ye = np.histogram2d(c.longitude, c.latitude, bins=[np.arange(-127.4, -122.99, 0.1), np.arange(39.6, 41.41, 0.1)], weights=c.m0)
        H = H / (a1 - a0); H[H <= 0] = np.nan
        im = a.pcolormesh(xe, ye, H.T, cmap='Greys', norm=LogNorm(1e12, 1e16), alpha=0.6, zorder=0)
        at = fam_mc[fam_mc < a1].index                                                # mc families existing during the epoch
        x = X[(X.yr >= a0) & (X.yr < a1)]; v = x.groupby('fam').slip_nj_cm.sum() * 10 / (a1 - a0)
        f = F.loc[at].copy(); f['v'] = v.reindex(at).fillna(0.0); f['new'] = fam_mc.reindex(at) >= a0
        z = f[f.v == 0]; a.scatter(z.Longitude, z.Latitude, s=14, facecolor='none', edgecolor='0.4', lw=0.6, zorder=4, label='mc family, no repeat in epoch')
        p = f[f.v > 0]
        sc = a.scatter(p.Longitude, p.Latitude, c=p.v, cmap='plasma', norm=LogNorm(1, 300), s=25 + 6 * np.sqrt(p.v), marker='o', edgecolor='k', lw=0.4, zorder=5)
        pn = p[p.new]; a.scatter(pn.Longitude, pn.Latitude, s=90, facecolor='none', edgecolor='c', lw=1.2, zorder=6, label='family born in this epoch')
        qq = Q[(Q.yr >= a0 - 1e-6) & (Q.yr < a1)]
        a.scatter(qq.longitude, qq.latitude, marker='*', s=150, color='w', edgecolor='r', lw=1.2, zorder=7)
        for _, q in qq.iterrows(): a.text(q.longitude + 0.03, q.latitude + 0.03, f'{ydate(q.yr):%Y-%m-%d} M{q.mag:.1f}', fontsize=7, color='r', zorder=8)
        plt.colorbar(sc, ax=a, shrink=0.45, orientation='horizontal', pad=0.08, aspect=40, label='repeat slip rate per family (mm/yr, NJ, mc version)')
        plt.colorbar(im, ax=a, shrink=0.45, orientation='horizontal', pad=0.16, aspect=40, label='background seismic moment rate per 0.1 deg cell (N m/yr, M<5.5)')
        a.legend(fontsize=7, loc='lower left')
        a.set_title(f'epoch {k + 1}: {lab} ({ydate(a0):%Y-%m-%d} - {ydate(a1):%Y-%m-%d}); {int((f.v > 0).sum())} of {len(f)} mc families repeated', fontsize=10)
        save(fig, pdf, f'page_{3 + k:02d}_epoch{k + 1}')


def page_quakes(pdf, F, E, C, Q, QF, start):
    RM = pd.read_csv(f'{D}/response_matrix.csv'); A = E[(E.version == 'allM') & E.rep]; famt0 = E[E.version == 'allM'].groupby('fam').yr.min()
    groups = []; used = set()
    for _, q in Q.iterrows():
        if q.id in used: continue
        g = Q[(Q.yr >= q.yr) & (Q.yr < q.yr + 1 / 365.25 / 24)]; used |= set(g.id); groups.append(g)
    n = start
    for g in groups:
        q = g.sort_values('mag').iloc[-1]; t = float(g.yr.min()); L = wc_len(q.mag)
        rad = max(0.6, 3 * L / 111.0 * 1.2)
        ext = (q.longitude - rad * 1.4, q.longitude + rad * 1.4, q.latitude - rad, q.latitude + rad)
        fig = plt.figure(figsize=(14, 7.5)); a = fig.add_axes([0.05, 0.08, 0.58, 0.84]); b = fig.add_axes([0.68, 0.08, 0.3, 0.84]); b.axis('off')
        basemap(a, QF, ext); unit_lines(a)
        af = C[(C.yr >= t) & (C.yr < t + 30 / 365.25) & ~C.id.isin(g.id)]
        a.scatter(af.longitude, af.latitude, s=2 + 2 * np.clip(af.mag, 0, 5) ** 1.5, color='0.55', alpha=0.5, zorder=3, label=f'catalog events 0-30 d ({len(af)})')
        for qid in g.id:
            if qid in FSP:
                s = fsp(qid); s = s[s.slip > 0.05 * s.slip.max()]
                sc = a.scatter(s.lon, s.lat, c=s.slip, cmap='Reds', s=30, marker='s', alpha=0.55, zorder=2)
                plt.colorbar(sc, ax=a, shrink=0.5, label='finite-fault slip (m)')
        if not any(i in FSP for i in g.id):
            th = np.linspace(0, 2 * np.pi, 100); r = L / 2 / 111.2
            a.plot(q.longitude + r * np.cos(th) / np.cos(np.radians(q.latitude)), q.latitude + r * np.sin(th), 'r--', lw=0.8,
                   label=f'W&C rupture length {L:.0f} km (circle, diameter)')
        for (w0, w1, col, lab, zo, sz) in ((30, 365, 'orange', '30-365 d', 6, 45), (0, 30, 'red', '0-30 d', 7, 75)):   # 0-30 d drawn on top
            x = A[(A.yr >= t + w0 / 365.25) & (A.yr < t + w1 / 365.25)]
            if not len(x): continue
            ff = F.loc[x.fam.unique()]; new = famt0.reindex(ff.index) >= t
            o = ff[~new]; nn = ff[new]
            a.scatter(o.Longitude, o.Latitude, s=sz, marker='o', color=col, edgecolor='k', lw=0.6, zorder=zo, label=f'existing families repeating {lab} ({len(o)})')
            a.scatter(nn.Longitude, nn.Latitude, s=sz * 1.2, marker='^', color=col, edgecolor='k', lw=0.6, zorder=zo, label=f'new families repeating {lab} ({len(nn)})')
        for _, qq in g.iterrows():
            a.scatter(qq.longitude, qq.latitude, marker='*', s=300, color='w', edgecolor='r', lw=1.5, zorder=9)
        a.legend(fontsize=7, loc='lower left')
        ttl = ' + '.join(f'{qq.id} M{qq.mag:.2f} {qq.depth:.0f} km' for _, qq in g.iterrows())
        a.set_title(f'{ydate(t):%Y-%m-%d %H:%M} UTC: {ttl}', fontsize=9)
        r = RM[(RM.version == 'allM') & RM.quake.isin(g.id) & (RM.n_fam > 0)].groupby('unit').agg(
            within=('within_radius', 'max'), dist=('dist_km', 'min'), r30=('rep_all_0-30d', 'max'), n30=('rep_newfam_0-30d', 'max'),
            r365=('rep_all_30-365d', 'max'), obs=('rep_obs_0-30d', 'max'), exp=('rep_exp_0-30d', 'max'), P=('rep_P_hi_0-30d', 'min'),
            m0=('coseismic_m0', 'sum'))
        r = r[r.within].sort_values('dist')
        lines = ['units within the affecting radius (allM; repeats in all families):', '',
                 f'{"unit":17s}{"km":>5s}{"0-30d":>7s}{"new":>5s}{"30-365d":>8s}{"mature obs/exp":>16s}{"P":>7s}']
        for u, rr in r.iterrows():
            lines.append(f'{u:17s}{rr.dist:5.0f}{int(rr.r30):7d}{int(rr.n30):5d}{int(rr.r365):8d}{int(rr.obs):>8d}/{rr.exp:<7.2f}{rr.P:7.3f}' if np.isfinite(rr.exp)
                         else f'{u:17s}{rr.dist:5.0f}{int(rr.r30):7d}{int(rr.n30):5d}{int(rr.r365):8d}{"-":>16s}{"-":>7s}')
        co = pd.read_csv(f'{D}/coseismic.csv'); co = co[co.quake.isin(g.id)]
        lines += ['', 'coseismic moment by unit (N m):'] + [f'  {rw.unit:17s}{rw.m0_Nm:9.2e}  ({rw.method})' for rw in co.itertuples()]
        b.text(0, 1, '\n'.join(lines), va='top', family='monospace', fontsize=7.2)
        save(fig, pdf, f'page_{n:02d}_quake_{ydate(t):%Y%m%d}'); n += 1
    return n


def page_images(pdf, n):
    for name in ('slip_history_units', 'slip_history_spacetime', 'slip_history_response', 'slip_history_lfe'):
        img = plt.imread(f'{R}/figures/{name}.png'); h, w = img.shape[:2]
        fig = plt.figure(figsize=(13, 13 * h / w)); a = fig.add_axes([0, 0, 1, 1]); a.imshow(img); a.axis('off')
        pdf.savefig(fig); plt.close(fig); n += 1
    return n


def main():
    F, E, C, Q, QF, LF = load()
    with PdfPages(f'{R}/figures/slip_history_atlas.pdf') as pdf:
        page_overview(pdf, F, Q, QF, LF); page_section(pdf, F, Q); page_epochs(pdf, F, E, C, Q, QF)
        n = page_quakes(pdf, F, E, C, Q, QF, 7); n = page_images(pdf, n)
    print('atlas pages:', n - 1, '->', f'{R}/figures/slip_history_atlas.pdf', flush=True)


if __name__ == '__main__':
    main()
