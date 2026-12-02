#!/usr/bin/env python
"""Draft figure: velocity change of gap-source (G) vs creeping-zone (C) repeater pairs across and after the 2024 M7.0
(user 2026-11-30). Data: data/sci/gap_dvv/rows_fixed_90_primary.parquet (common lapse window per station, 2-4 Hz, coda from
S+8 s), model_fixed_90_primary.npz (joint model; bootstrap B columns L, J, A, ...). Stations restricted as in the model
(>= 3 families of each group).
(a) pairs spanning the M7.0: dv/v relative to the median of C pairs at the same station and post-M7 delay bin, family medians
    vs delay after the M7.0 (G red-brown, C blue), with the model G-minus-C curve J + A log10(t/30 d) and its bootstrap band.
(b) healing: pairs with both events > 30 d after the M7.0, dv/v vs log10(t2'/t1'), binned medians for G and C (station-relative).
(c) map: G and C family locations, stations used, FFM >= 20 % slip hull. Output figures/paper/fig_gap_dvv_draft.pdf/png"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import sci_gap_dvv as G
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

X = G.keep_both(G.rows('fixed_90', 'primary')); M = np.load(f'{G.O}/model_fixed_90_primary.npz')
p, B = M['p'], M['B']; T7, DAY = G.T7, G.DAY
GC, CC = '#a6611a', '#2c7fb8'
P.style()
fig = plt.figure(figsize=(P.COL2, 150 * P.MM))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 0.95], height_ratios=[1.0, 0.8], wspace=0.38, hspace=0.42, left=0.07, right=0.99, bottom=0.16, top=0.96)

# (a) spanning pairs, station-relative
ax = fig.add_subplot(gs[0, 0])
S = X[(X.ti < T7) & (X.tj > T7)].copy(); S['dpost'] = (S.tj - T7) * 365.25
edges = np.array([1, 10, 30, 90, 180, 365, 730, 1200]); S['b'] = np.digitize(S.dpost, edges)
cm = S[S.g == 'C'].groupby(['sta', 'b']).dvv.median(); S['rel'] = S.dvv.values - cm.reindex(list(zip(S.sta, S.b))).values
S = S[np.isfinite(S.rel)]
F = S.groupby(['g', 'fam', 'b']).agg(rel=('rel', 'median'), d=('dpost', 'median'), n=('sta', 'nunique')).reset_index()
for g, c in (('C', CC), ('G', GC)):
    q = F[F.g == g]; ax.scatter(q.d, q.rel, s=6 + 2 * np.minimum(q.n, 10), color=c, alpha=0.45 if g == 'C' else 0.85, lw=0, zorder=3 if g == 'G' else 2)
# same estimator for the summary: family medians binned in post-M7 delay; G median with family-bootstrap 95 % interval, C 5-95 % spread
rng = np.random.default_rng(0); be = [20, 90, 365, 1100]
for k in range(len(be) - 1):
    qg = F[(F.g == 'G') & (F.d >= be[k]) & (F.d < be[k + 1])].rel.values; qc = F[(F.g == 'C') & (F.d >= be[k]) & (F.d < be[k + 1])].rel.values
    xm = np.sqrt(be[k] * be[k + 1])
    if len(qc) >= 5: ax.fill_between([be[k] * 1.05, be[k + 1] / 1.05], *np.percentile(qc, [5, 95]), color=CC, alpha=0.12, lw=0, zorder=1)
    if len(qg) >= 2:
        bs = [np.median(rng.choice(qg, len(qg))) for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        ax.errorbar(xm, np.median(qg), yerr=[[np.median(qg) - lo], [hi - np.median(qg)]], fmt='s', ms=5, color=GC, mec=P.INK, mew=0.6, lw=1.0, capsize=2, zorder=5)
        ax.text(xm, hi + 0.012, f'{len(qg)} G / {len(qc)} C', ha='center', fontsize=5.5, color=P.MUTED)
ax.axhline(0, color=P.MUTED, lw=0.5, ls=(0, (2, 2)))
ax.set_xscale('log'); ax.set_xlim(15, 1000); ax.set_ylim(-0.25, 0.15)
ax.set_xticks([30, 100, 300, 1000]); ax.set_xticklabels(['30', '100', '300', '1000']); ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel('Time after the M7.0 of the second event (days)'); ax.set_ylabel('dv/v relative to creeping-zone pairs (%)')
ax.set_title('Pairs spanning the M7.0', loc='left', pad=3); P.letter(ax, 'a', x=-0.18)
ax.text(0.97, 0.04, f'joint model (all pairs), gap minus creeping zone:\n30 d {p[1]:+.3f} %, 1 yr {p[1] + G.K1 * p[2]:+.3f} % (bootstrap sd 0.028)', transform=ax.transAxes, ha='right', va='bottom', fontsize=6, color=GC)

# (b) healing
ax = fig.add_subplot(gs[0, 1])
H = X[(X.ti > T7 + 30 * DAY)].copy(); H['x'] = np.log10((H.tj - T7) / (H.ti - T7))
cmh = H[H.g == 'C'].groupby('sta').dvv.median(); H['rel'] = H.dvv - cmh.reindex(H.sta).values * 0      # raw dv/v (healing per pair)
bins = np.array([0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.2])
for g, c, off in (('C', CC, -0.006), ('G', GC, 0.006)):
    q = H[H.g == g]; k = np.digitize(q.x, bins)
    xs, ys, es = [], [], []
    for b_ in np.unique(k):
        v = q.dvv[k == b_]
        if len(v) < 8: continue
        xs.append(q.x[k == b_].median()); ys.append(v.median()); es.append(1.2533 * v.std() / np.sqrt(len(v)))
    ax.errorbar(np.array(xs) + off, ys, yerr=es, fmt='o', ms=3.5, color=c, lw=0.8, capsize=0)
    m, *_ = G.robust(q.x.values[:, None], q.dvv.values, 1 / q.sd.values ** 2); xx = np.linspace(0, 1.1, 10); ax.plot(xx, m[0] * xx, color=c, lw=1.0)
ax.axhline(0, color=P.MUTED, lw=0.5, ls=(0, (2, 2)))
ax.text(0.03, 0.97, 'gap minus creeping zone, healing per decade:\njoint model +0.025 % (95 %: +0.010 to +0.043)\npost-M7 pairs only +0.009 % (P 0.14)\nmagnitude-matched +0.003 %', transform=ax.transAxes, ha='left', va='top', fontsize=5.8, color=P.INK)
ax.set_xlabel(r'log$_{10}$(t$_2$ / t$_1$), time after the M7.0'); ax.set_ylabel('dv/v between the two events (%)')
ax.set_title('Healing after the M7.0', loc='left', pad=3); P.letter(ax, 'b', x=-0.2)

# (c) map
ax = fig.add_subplot(gs[0, 2]); C = G.load_cat(); fam = G.groups(C, 'fixed_90', 'primary')
used = X.drop_duplicates('fam')[['fam', 'g']]; fl = fam.loc[used.fam]
kx = np.cos(np.radians(40.4)); hull = G.slip_hull(); v = hull.vertices
ax.fill(v[:, 0], v[:, 1], facecolor='#f4cccc', edgecolor=P.RED, lw=0.8, zorder=4, alpha=0.6)
_kx = 111.2 * kx; _hv = np.c_[v[:, 0] * _kx, v[:, 1] * 111.2]; _A, _Bv = _hv, np.roll(_hv, -1, 0); _ab = _Bv - _A
_gx, _gy = np.meshgrid(np.linspace(-125.5, -124.2, 260) * _kx, np.linspace(40.1, 40.65, 120) * 111.2); _P = np.c_[_gx.ravel(), _gy.ravel()]
_t = np.clip(((_P[:, None, :] - _A[None]) * _ab[None]).sum(-1) / (_ab ** 2).sum(-1)[None], 0, 1)
_dist = np.linalg.norm(_P[:, None, :] - (_A[None] + _t[..., None] * _ab[None]), axis=-1).min(1); _dist[hull.contains_points(_P / np.array([_kx, 111.2]))] = 0
ax.contour(_gx / _kx, _gy / 111.2, _dist.reshape(_gx.shape), levels=[10.0], colors=[P.RED], linewidths=0.6, linestyles=[(0, (3, 2))], zorder=4)
# one true-scale coda ellipse: median gap family to a median-distance station, lapse at the middle of the common window
_r = X[X.g == 'G'].iloc[len(X[X.g == 'G']) // 2]; _s = np.array([C.Longitude.values[_r.i] * _kx, C.Latitude.values[_r.i] * 111.2])
_st = G.stations().loc[_r.sta]; _R = np.array([_st.lon * _kx, _st.lat * 111.2]); _c = (_s + _R) / 2; _d = _R - _s; _L = 3.5 * (_r.Tlo + _r.Thi) / 2
_a = _L / 2; _b = np.sqrt(max(_a ** 2 - (np.linalg.norm(_d) / 2) ** 2, 1)); _th = np.arctan2(_d[1], _d[0]); _u = np.linspace(0, 2 * np.pi, 200)
_E = _c + np.c_[_a * np.cos(_u) * np.cos(_th) - _b * np.sin(_u) * np.sin(_th), _a * np.cos(_u) * np.sin(_th) + _b * np.sin(_u) * np.cos(_th)]
ax.plot(_E[:, 0] / _kx, _E[:, 1] / 111.2, color=P.INK, lw=0.6, ls=(0, (1, 1.5)), zorder=2)
ax.text(0.0, -0.16, 'dotted: coda sampling ellipse of one path (semi-axes %.0f x %.0f km);\na change only inside the slip area would give ~100x less\ncontrast than observed' % (_a, _b), transform=ax.transAxes, fontsize=5.5, va='top', color=P.INK)
for g, c in (('C', CC), ('G', GC)):
    q = fl[used.g.values == g]; ax.scatter(q.lon, q.lat, s=9, color=c, edgecolor='white', lw=0.3, zorder=3)
stn = G.stations().loc[X.sta.unique()]; ax.scatter(stn.lon, stn.lat, marker='^', s=14, color=P.INK, lw=0, zorder=4)
ax.scatter(-125.022, 40.374, marker='*', s=80, color=P.RED, edgecolor='white', lw=0.4, zorder=5)
ax.set_xlim(-125.9, -122.9); ax.set_ylim(39.5, 41.2); ax.set_aspect(1 / kx)
ax.set_xticks([-125, -124, -123]); ax.set_xticklabels(['125°W', '124°W', '123°W'], fontsize=6)
cst = pd.read_csv('/home/seismic/LFE/data/maps/coast_ne10m_mtj.csv'); [ax.plot(q.lon, q.lat, color=P.MUTED, lw=0.6, zorder=0) for _, q in cst.groupby('seg')]
ax.set_yticks([40.0, 40.5]); ax.set_yticklabels(['40.0°N', '40.5°N'], fontsize=6)
ax.set_title('Sources and stations', loc='left', pad=3); P.letter(ax, 'c', x=-0.22)

# (d) cross-section along the fault: how the medium is sampled (true scale, all projected onto an E-W vertical plane)
ax = fig.add_subplot(gs[1, :]); KX = 111.2 * np.cos(np.radians(40.35)); X0L = -125.022            # x = km east of the M7.0 epicentre
xk = lambda lon: (np.asarray(lon) - X0L) * KX
ff = G.sh.read_fsp('/home/seismic/LFE/data/faults/ffm/nc75095651_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.05 * ff.slip_m.max()]
rc = pd.read_parquet('/home/seismic/LFE/data/sci/repeater_4d/rays_cells.parquet', columns=['ix', 'iz', 't_s', 'fam_set', 'family', 'sta', 'phase', 'lon', 'zc'])
rc = rc[(rc.fam_set == 'fixed_90') & (rc.phase == 'S') & rc.sta.isin(X.sta.unique())]
for g, c, ls in (('G', GC, '-'), ('C', CC, '--')):
    q = rc[rc.family.isin(X[X.g == g].fam.unique())]
    dens = q.groupby([np.round(xk(q.lon) / 10) * 10, q.zc]).t_s.sum().unstack(fill_value=0); dens = dens / dens.values.max()
    xx, zz = np.meshgrid(dens.index.values, dens.columns.values, indexing='ij')
    if g == 'G':
        ax.pcolormesh(np.r_[dens.index.values - 5, dens.index.values[-1] + 5], np.r_[dens.columns.values - 2.5, dens.columns.values[-1] + 2.5], dens.values.T,
                      cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list('g', ['#ffffff00', GC]), vmin=0, vmax=0.6, shading='flat', zorder=1, alpha=0.75)
    else:
        ax.contour(xx, zz, dens.values, levels=[0.1, 0.3], colors=[CC], linewidths=0.7, linestyles=ls, zorder=2)
sc_ = ax.scatter(xk(ff.lon), ff.z, c=ff.slip_m, cmap='Reds', s=7, marker='s', lw=0, vmin=0, vmax=ff.slip_m.max(), zorder=3)
Cc = G.load_cat(); dep = Cc[Cc.fixed_90 >= 0].groupby('fixed_90').depth.median()
for g, c in (('G', GC), ('C', CC)):
    fms = X[X.g == g].fam.unique(); ax.scatter(xk(fam.loc[fms].lon), dep.loc[fms], s=9, color=c, edgecolor='white', lw=0.3, zorder=5)
stn2 = G.stations().loc[X.sta.unique()]; ax.scatter(xk(stn2.lon), np.full(len(stn2), -1.2), marker='v', s=14, color=P.INK, lw=0, zorder=6, clip_on=False)
ax.scatter(0, 10, marker='*', s=90, color=P.RED, edgecolor='white', lw=0.4, zorder=7)
# vertical slice of one coda sampling ellipsoid (the same path as in (c)): foci source and station, sum of distances 3.5 km/s x mid-lapse
_sx, _rx = xk(C.Longitude.values[_r.i]), xk(_st.lon); _sz = C.depth.values[_r.i]
_cx, _cz = (_sx + _rx) / 2, _sz / 2; _dv = np.array([_rx - _sx, -_sz]); _hd = np.linalg.norm(_dv) / 2; _aa = _L / 2; _bb = np.sqrt(max(_aa ** 2 - _hd ** 2, 1)); _ph = np.arctan2(_dv[1], _dv[0])
_ex = _cx + _aa * np.cos(_u) * np.cos(_ph) - _bb * np.sin(_u) * np.sin(_ph); _ez = _cz + _aa * np.cos(_u) * np.sin(_ph) + _bb * np.sin(_u) * np.cos(_ph)
ax.plot(_ex, _ez, color=P.INK, lw=0.6, ls=(0, (1, 1.5)), zorder=4)
ax.plot([_sx, _rx], [_sz, 0], color=P.INK, lw=0.5, zorder=4)
ax.set_xlim(-60, 210); ax.set_ylim(70, -3); ax.set_aspect('equal')
ax.set_xlabel('Distance east of the M7.0 epicentre along the fault (km); all points projected onto one east–west section')
ax.set_ylabel('Depth (km)'); ax.set_title('How the medium is sampled: cross-section, true scale', loc='left', pad=3); P.letter(ax, 'd', x=-0.05)
ax.text(205, 66, 'brown shading: direct S-wave ray time of the gap families to the stations used\nblue contours: same for the creeping-zone families (10 %, 30 % of peak)\n'
        'dotted: coda sampling ellipse of one path (the same as in c); red squares: M7.0 slip', ha='right', va='bottom', fontsize=5.8, color=P.INK)
cb = fig.colorbar(sc_, ax=ax, fraction=0.012, pad=0.01); cb.set_label('M7.0 slip (m)', fontsize=6); cb.ax.tick_params(labelsize=5.5)

h = [Line2D([], [], marker='o', ls='', ms=4, color=GC, label=f'gap families (125.10–124.65° W, n = {X[X.g == "G"].fam.nunique()})'),
     Line2D([], [], marker='o', ls='', ms=4, color=CC, label=f'creeping-zone families (124.65–124.45° W, n = {X[X.g == "C"].fam.nunique()})'),
     Line2D([], [], marker='^', ls='', ms=4, color=P.INK, label=f'stations ({X.sta.nunique()}; ▼ in d)'),
     plt.Rectangle((0, 0), 1, 1, facecolor='#f4cccc', edgecolor=P.RED, label='M7.0 slip ≥ 20 % of peak (dashed: +10 km)'),
     Line2D([], [], marker='s', ls='', ms=4, color=GC, mec=P.INK, label='gap family median per delay bin (95 % bootstrap); blue band: creeping-zone 5-95 %'),
     Line2D([], [], marker='*', ls='', ms=7, color=P.RED, label='M7.0 epicentre')]
fig.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.01), columnspacing=1.5, handletextpad=0.4)
P.save(fig, 'fig_gap_dvv_draft')
