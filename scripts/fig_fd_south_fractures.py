#!/usr/bin/env python3
"""Draft figure, one message: the resolved interseismic clusters 4-8 km south of the M6.4 Ferndale fault are planar faults oriented
and slipping as conjugates of the regional N-S compression (the zone's mechanism P axis), not as the Riedel set of left-lateral
slip on the M6.4 plane; activity after the M6.4 is not significantly lower than in 2014-2021 (episodes).
(a) map rotated to the fault (x along az 72.3, y across +NNW), events coloured by time, plane traces of the resolved clusters C1, C4
    (solid) and the conditional C2 (dashed); (b) along-strike and (c) across-strike sections, true scale;
(d) lower-hemisphere equal-area stereonet: poles of C1/C4 (+ C2 open) with combined bootstrap clouds, Coulomb-optimal planes from
    the zone mechanisms' mean P axis (stars; sigma1 = mean P, sigma2 vertical, mu 0.6), the Riedel set for left-lateral slip on the
    M6.4 plane (squares), C1/C4 mechanism nodal planes (dots);
(e) rates (events/yr, Poisson 95 %) for C1 and for the whole zone: 2014-Petrolia doublet, doublet-M6.4, after the M6.4;
(f) reportable statements (from the independent review, numbers from results.json / csv).
Data: data/sci/ferndale_south/* (scripts/sci_fd_south_fractures.py). -> figures/fd_south_fractures.png"""
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; D0 = f'{R0}/data/sci/ferndale_south'
PF.style(); plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
                                 'legend.fontsize': 9})
AZF = 72.3
U = np.array([np.sin(np.radians(AZF)), np.cos(np.radians(AZF))]); V = np.array([-U[1], U[0]])
Z = pd.read_csv(f'{D0}/events.csv', parse_dates=['t']); PL = pd.read_csv(f'{D0}/planes.csv'); CL = pd.read_csv(f'{D0}/clusters.csv')
MC = pd.read_csv(f'{D0}/mechanisms.csv'); RT = pd.read_csv(f'{D0}/rates.csv'); DC = pd.read_csv(f'{D0}/dcfs.csv')
RES = json.load(open(f'{D0}/results.json')); BOOT = np.load(f'{D0}/boot_normals.npz')
COL = {1: '#d55e00', 2: '#0072b2', 3: '#009e73', 4: '#cc79a7'}
NM = {int(r.cl): str(r['name']) for _, r in CL.iterrows() if r.cl > 0}
Z['ty'] = Z.t.dt.year + (Z.t.dt.day_of_year - 1) / 365.25
SHOW = {int(p.cl): p for _, p in PL.iterrows() if p.status == 'resolved' or p.status.startswith('conditional')}


def strike_vec_f(stk):
    s = np.array([np.sin(np.radians(stk)), np.cos(np.radians(stk))]); return s @ U, s @ V


def normal(stk, dip):
    st, di = np.radians(stk), np.radians(dip)
    return np.array([np.cos(st) * np.sin(di), -np.sin(st) * np.sin(di), np.cos(di)])


def stereo(n):
    """normal(s) (E,N,Up) -> lower-hemisphere pole, equal-area (primitive radius 1)"""
    n = np.atleast_2d(n); n = n * np.where(n[:, 2] > 0, -1, 1)[:, None]
    pl = np.arcsin(np.clip(-n[:, 2], -1, 1)); tr = np.arctan2(n[:, 0], n[:, 1]); r = np.sqrt(2) * np.sin((np.pi / 2 - pl) / 2)
    return r * np.sin(tr), r * np.cos(tr)


fig = plt.figure(figsize=(17, 11.5))
gs = fig.add_gridspec(2, 3, height_ratios=[0.8, 1.0], hspace=0.30, wspace=0.28)
cm = plt.get_cmap('viridis'); vmin, vmax = 2014, 2026.9
Zc = Z[Z.cl > 0]; Zn = Z[Z.cl == 0]

# (a)-(c) map and sections
axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[0, 2])
for ax, (u, v) in ((axa, ('X', 'Y')), (axb, ('X', 'Z')), (axc, ('Y', 'Z'))):
    ax.scatter(Zn[u], Zn[v], s=10, c=Zn.ty, cmap=cm, vmin=vmin, vmax=vmax, marker='x', lw=0.8, zorder=2)
    sc = ax.scatter(Zc[u], Zc[v], s=8 + 10 * (Zc.mag - 1.4) ** 2, c=Zc.ty, cmap=cm, vmin=vmin, vmax=vmax, edgecolor='k', lw=0.3, zorder=3)
    ax.set_aspect('equal'); ax.grid(alpha=0.25)
for k, p in SHOW.items():
    g = Z[Z.cl == k]; cx, cy, cz = g.X.mean(), g.Y.mean(), g.Z.mean(); L = p.L_km; ls = '-' if p.status == 'resolved' else '--'
    sx, sy = strike_vec_f(p.strike); h = np.hypot(sx, sy)
    axa.plot([cx - sx / h * L / 2, cx + sx / h * L / 2], [cy - sy / h * L / 2, cy + sy / h * L / 2], ls, c=COL[k], lw=4, alpha=0.9, zorder=4)
    n = normal(p.strike, p.dip); nx, ny = n[0] * U[0] + n[1] * U[1], n[0] * V[0] + n[1] * V[1]; nz = -n[2]
    for ax, (a_, b_), (na, nb) in ((axb, (cx, cz), (nx, nz)), (axc, (cy, cz), (ny, nz))):
        if abs(na) < 0.2:
            continue
        d = np.array([-nb, na]); d = d / np.linalg.norm(d)
        ax.plot([a_ - d[0] * 0.6, a_ + d[0] * 0.6], [b_ - d[1] * 0.6, b_ + d[1] * 0.6], ls, c=COL[k], lw=3.5, alpha=0.9, zorder=4)
for k in sorted(Zc.cl.unique()):
    g = Z[Z.cl == k]; tag = f'C{k}' + ('' if k in SHOW and SHOW[k].status == 'resolved' else ' (cond.)' if k in SHOW else ' (no plane)')
    axa.annotate(tag, (g.X.mean(), g.Y.mean()), xytext=(9, -14 if k != 3 else 8), textcoords='offset points', color=COL[k], fontsize=10.5, weight='bold', zorder=5)
axa.axhline(0, c='k', lw=2); axa.text(13.3, 0.2, 'M6.4 plane (az 72.3, vertical)', ha='right', va='bottom', fontsize=9)
axa.set_xlim(2.5, 13.5); axa.set_ylim(-10, 0.8); axa.set_xlabel('x along fault (km, ENE)'); axa.set_ylabel('y across (km, +NNW)')
axa.set_title('(a) map rotated to the fault', loc='left')
axb.set_xlim(2.5, 13.5); axb.set_ylim(23.5, 15.5); axb.set_xlabel('x along fault (km)'); axb.set_ylabel('depth (km)')
axb.set_title('(b) along-strike section', loc='left')
axc.axvline(0, c='k', lw=2); axc.set_xlim(-10, 0.8); axc.set_ylim(23.5, 15.5); axc.set_xlabel('y across (km, +NNW)'); axc.set_ylabel('depth (km)')
axc.set_title('(c) across-strike section', loc='left')
cax = axb.inset_axes([0.04, 0.17, 0.5, 0.045]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
cb.set_label('event time (yr); x = unclustered', fontsize=8.5); cb.ax.tick_params(labelsize=8)

# (d) stereonet
axd = fig.add_subplot(gs[1, 0]); axd.set_aspect('equal'); axd.axis('off')
th = np.linspace(0, 2 * np.pi, 361); axd.plot(np.cos(th), np.sin(th), c='k', lw=1); axd.text(0, 1.05, 'N', ha='center', fontsize=10)
for a in range(0, 360, 30):
    axd.plot([0.97 * np.sin(np.radians(a)), np.sin(np.radians(a))], [0.97 * np.cos(np.radians(a)), np.cos(np.radians(a))], c='k', lw=0.8)
for _, m in MC[MC.cl.isin([1, 4])].iterrows():
    for s_, d_ in ((m.s1, m.d1), (m.s2, m.d2)):
        x_, y_ = stereo(normal(s_, d_)); axd.plot(x_, y_, '.', c=COL[int(m.cl)], ms=5, alpha=0.7, zorder=2)
for k, p in SHOW.items():
    b = BOOT[f'cl{k}_combined']; x_, y_ = stereo(b); axd.plot(x_, y_, '.', c=COL[k], ms=1.2, alpha=0.10 if p.status == 'resolved' else 0.04, zorder=1)
    x_, y_ = stereo(normal(p.strike, p.dip))
    axd.plot(x_, y_, 'o', mfc=COL[k] if p.status == 'resolved' else 'white', mec=COL[k] if p.status != 'resolved' else 'k', mew=1.5, ms=12, zorder=5)
    axd.annotate(f'C{k}' + ('' if p.status == 'resolved' else ' (cond.)'), (x_[0], y_[0]), xytext=(-70, -20) if k == 2 else (8, 4), textcoords='offset points',
                 fontsize=10, weight='bold', color=COL[k], zorder=6)
for nm, v in RES['expected'].items():
    x_, y_ = stereo(normal(v['strike'], 90.))
    for sg in (1, -1):
        axd.plot(sg * x_, sg * y_, 's', mfc='none', mec='0.35', ms=9, mew=1.3, zorder=4)
    axd.annotate(nm.split(' ')[0], (x_[0], y_[0]), xytext=(4, -12), textcoords='offset points', fontsize=8, color='0.3')
s1 = RES['mech_P_axial_mean']['trend']
for a, lab in ((s1 + 29.5, 'LL-optimal'), (s1 - 29.5, 'RL-optimal')):
    x_, y_ = stereo(normal(a, 90.))
    for sg in (1, -1):
        axd.plot(sg * x_, sg * y_, '*', c='goldenrod', mec='k', ms=17, zorder=4)
    axd.annotate(lab, (-x_[0], -y_[0]), xytext=(6, -4), textcoords='offset points', fontsize=8.5, color='darkgoldenrod', weight='bold')
for sg in (1, -1):
    axd.plot(sg * np.sin(np.radians(s1)) * 1.05, sg * np.cos(np.radians(s1)) * 1.05, 'v' if sg > 0 else '^', c='goldenrod', ms=9, mec='k', clip_on=False)
xm, ym = stereo(normal(AZF, 90.)); axd.plot([xm[0], -xm[0]], [ym[0], -ym[0]], 'D', c='k', ms=8, zorder=5)
axd.annotate('M6.4', (-xm[0], -ym[0]), xytext=(-12, -14), textcoords='offset points', fontsize=8.5)
axd.set_xlim(-1.25, 1.25); axd.set_ylim(-1.2, 1.2)
axd.set_title(f'(d) poles to planes (lower hemisphere)\n stars: Coulomb-optimal planes for sigma1 = mean P of\n the zone mechanisms ({s1:.0f} deg, triangles); '
              'squares: Riedel set\n for LL slip on the M6.4 plane; dots: C1/C4 nodal planes', loc='left', fontsize=9.5)

# (e) rates
axe = fig.add_subplot(gs[1, 1])
dur = RES['durations_yr']; Tpost = dur['M64_M70'] + dur['post_M70']
per = [('2014 - Petrolia', 'pre_Petrolia', dur['pre_Petrolia']), ('Petrolia - M6.4', 'Petrolia_M64', dur['Petrolia_M64']), ('after M6.4', None, Tpost)]
for j, (k, c, lab) in enumerate((('1', COL[1], 'C1 (recurring spot A)'), ('all', 'k', 'whole zone (123 events)'))):
    r = RT[(RT.cl.astype(str) == k) & (RT.Mmin == 1.5)].iloc[0]
    for i, (pl_, key, T) in enumerate(per):
        n = r[f'n_{key}'] if key else r.n_post_M64; ep = r[f'ep_{key}'] if key else r.ep_post_M64
        lo, hi = (stats.chi2.ppf(0.025, 2 * n) / 2 if n else 0), stats.chi2.ppf(0.975, 2 * n + 2) / 2
        x = i + (j - 0.5) * 0.3
        axe.errorbar(x, n / T, yerr=[[n / T - lo / T], [hi / T - n / T]], fmt='o', c=c, ms=9, capsize=4, label=lab if i == 0 else None)
        axe.plot(x + 0.07, ep / T, 'D', mfc='white', mec=c, ms=7, label=('episodes (events < 7 d apart merged)' if (i == 0 and j == 1) else None))
        axe.annotate(f'{int(n)}', (x, n / T), xytext=(-14, 2), textcoords='offset points', fontsize=8.5, color=c)
axe.set_xticks(range(3)); axe.set_xticklabels([p[0] for p in per]); axe.set_ylabel('events per year (M >= 1.5)'); axe.set_yscale('log'); axe.set_ylim(0.3, 100)
axe.grid(alpha=0.25, which='both'); axe.legend(loc='upper left', fontsize=8.5)
za = RT[(RT.cl.astype(str) == 'all') & (RT.Mmin == 1.5)].iloc[0]; c1 = RT[(RT.cl.astype(str) == '1') & (RT.Mmin == 1.5)].iloc[0]
axe.set_title(f'(e) rates; after M6.4 vs 2014-Petrolia: zone {za.ratio_post_vs_prePetrolia:.2f}x\n (episodes p {za.p_lower_vs_prePetrolia_episodes:.2f}), '
              f'C1 {c1.ratio_post_vs_prePetrolia:.2f}x (p {c1.p_lower_vs_prePetrolia_events:.2f} events); C2-C4 had\n ended before the M6.4 (no test)', loc='left', fontsize=9.5)

# (f) reportable statements
axf = fig.add_subplot(gs[1, 2]); axf.axis('off')
p1, p4 = SHOW[1], SHOW[4]; rc = RES['repeater_colocation']['C1_depth_step']
dcm = lambda k, m: DC[(DC.cl == k) & (DC.model == m) & (DC.rake_name == 'mechanism')].dcfs_median.iloc[0]
txt = [f'{len(Z)} relocated events (2014-26); {int((Z.cl > 0).sum())} in 4 clusters',
       '(DBSCAN eps 0.4 km, chosen after seeing the data;', ' eps >= 0.5 joins spot A and the 2021-22 swarm).', '',
       'Resolved planes:',
       f' C1 spot A  n {int(p1.n)}: {p1.strike:.0f}/{p1.dip:.0f}, {p1.L_km:.1f} x {p1.W_km:.1f} km',
       f' C4 swarm B n {int(p4.n)}: {p4.strike:.0f}/{p4.dip:.0f}, {p4.L_km:.1f} x {p4.W_km:.1f} km',
       ' C2: plane only if rel. errors ~10 m; C3: none.', '',
       f'Riedel set (LL on M6.4): no closer than a random',
       f' plane (p {p4.p_random_as_close:.2f}-{p1.p_random_as_close:.2f}).',
       f'Mechanism stress (P {s1:.0f} deg): C1 {p1.ang_nearest_mech_optimal:.0f} deg from',
       f' RL-optimal, 4/4 RL; C4 {p4.ang_nearest_mech_optimal:.0f} deg from LL-optimal,',
       ' 7/7 LL -> conjugate faults of N-S compression.', '',
       'M6.4 dCFS, own mechanism slip sense:',
       f' C1 {dcm(1, "Model_Depth_Constrained"):+.2f} / {dcm(1, "Model_Unconstrained"):+.2f} MPa, '
       f'C4 {dcm(4, "Model_Depth_Constrained"):+.2f} / {dcm(4, "Model_Unconstrained"):+.2f}',
       ' (depth-constrained / unconstrained model)', '',
       f'C1 2022-24 events {rc["step_km"]:.2f} km deeper than 2015-21,',
       ' on new repeating families; <= ~0.1 km may be drift.',
       '2021-22 swarm lies ~2 km SW of and ~2 km farther',
       ' from the fault than the 2015-16 swarm (not tested).']
axf.text(0, 1.0, '\n'.join(txt), va='top', fontsize=9.2, family='monospace')
fig.suptitle('Interseismic clusters 4-8 km south of the M6.4 Ferndale fault: conjugate faults of the regional stress, not M6.4-organised fractures (draft)',
             fontsize=13.5, y=0.955)
fig.savefig(f'{R0}/figures/fd_south_fractures.png', dpi=150, bbox_inches='tight', facecolor='white')
print('saved figures/fd_south_fractures.png')
