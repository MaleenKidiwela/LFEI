"""Along-strike synthesis of the 2022 M6.4 Ferndale fault (user 2026-12-01: 'one figure that makes the case'). Shared x = distance along
the fault (trace fitted to the M6.4 aftershocks, az 72.3; x = 0 at the M6.4 epicentre).
(a) depth section: Shelly et al. (2024) depth-constrained slip (summed raster) + cc-hypoDD relocations (run_cc_v2_main) by group.
(b) time vs x for on/near-fault events (|y| <= 8 km): Fortuna 2014, interseismic clusters, M6.4 aftershocks, repeaters (diamonds).
(c) slip along strike: coseismic potency profile (overlap counted once; both Shelly models) and post-M6.4 repeater afterslip per x bin.
(d) Vp/Vs at 14-22 km along strike (static 3-D model, reviewed): inside the fault band and beside it, jackknife sd.
Data: see each panel; Vp/Vs profile from data/sci/ferndale_static3d/alongstrike_profile.csv. -> figures/fd_alongstrike.{png,pdf}"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy, AZF = _g['xy'], _g['AZF']
PF.style()
XR = (-15, 45); T64 = pd.Timestamp('2022-12-20 10:34'); T70 = pd.Timestamp('2024-12-05 18:44')
COL = {'Fortuna 2014': '#5e3c99', 'interseismic': '#0072B2', 'M6.4 + aftershocks': '#D55E00', 'other': '#bdbdbd'}
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19])
R['x'], R['y'] = xy(R.lat.values, R.lon.values)
R['g'] = R.grp.replace({'patch (other years)': 'interseismic', '2015-16 swarm': 'interseismic'})
fig = plt.figure(figsize=(18, 20)); gs = fig.add_gridspec(4, 1, height_ratios=[1.0, 1.1, 0.7, 0.8], hspace=0.28)
# (a) section with slip
ax = fig.add_subplot(gs[0])
F0 = f'{R0}/data/faults/ffm/shelly2024/Model_Depth_Constrained/Model_Depth_Constrained/73821036.fsp'
rows, seg, segs = [], -1, []
for ln in open(F0):
    if ln.startswith('% SEGMENT'):
        seg += 1; segs.append(float(ln.split('STRIKE =')[1].split()[0]))
    elif not ln.startswith('%') and ln.strip():
        rows.append([seg] + [float(v) for v in ln.split()])
S = pd.DataFrame(rows, columns=['seg', 'lat', 'lon', 'X', 'Y', 'z', 'slip', 'rake', 'trup', 'rise', 'mo'])
S['x'], _ = xy(S.lat.values, S.lon.values); S['h'] = 1.6 * np.cos(np.radians(np.array([segs[int(k)] for k in S.seg]) - AZF))
gx = np.arange(XR[0], XR[1], 0.1); gz = np.arange(10, 32, 0.1); RS = np.zeros((len(gz), len(gx)))
for r in S.itertuples():
    RS[np.ix_((gz >= r.z - 1.6) & (gz < r.z + 1.6), (gx >= r.x - r.h) & (gx < r.x + r.h))] += r.slip
im = ax.imshow(np.ma.masked_less_equal(RS, 0.02), extent=(gx[0], gx[-1], gz[-1], gz[0]), cmap='Reds', alpha=0.5, aspect='auto', vmin=0, vmax=RS.max())
for g in ('other', 'interseismic', 'M6.4 + aftershocks', 'Fortuna 2014'):
    s = R[(R.g == g) & (R.y.abs() <= 8)]
    ax.scatter(s.x, s.depth, s=8 if g != 'other' else 4, c=COL[g], lw=0, alpha=0.8, label=g.replace('M6.4 + aftershocks', 'M6.4 aftershocks (2022-26)'))
ax.plot(0, 17.6, '*', ms=22, mfc=PF.STAR, mec=PF.INK)
ax.set_xlim(*XR); ax.set_ylim(30, 10); ax.set_ylabel('depth (km)'); ax.legend(loc='lower right', fontsize=11, markerscale=2.5, ncol=2)
ax.set_title('(a) Coseismic slip (red, Shelly et al. 2024) and cc-relocated earthquakes within 8 km of the fault', loc='left', fontsize=15, fontweight='bold')
cax = ax.inset_axes([0.01, 0.08, 0.012, 0.55]); cb = fig.colorbar(im, cax=cax); cb.set_label('slip (m)', fontsize=10); cb.ax.tick_params(labelsize=9)
# (b) time vs x
ax = fig.add_subplot(gs[1], sharex=ax)
for g in ('other', 'interseismic', 'M6.4 + aftershocks', 'Fortuna 2014'):
    s = R[(R.g == g) & (R.y.abs() <= 8)]
    ax.scatter(s.x, s.t, s=10 if g != 'other' else 4, c=COL[g], lw=0, alpha=0.8)
E = pd.read_csv(f'{R0}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM'].copy(); E['t'] = pd.to_datetime(E.Time.str[:19])
E['x'], E['y'] = xy(E.Latitude.values, E.Longitude.values); E = E[(E.y.abs() <= 8) & E.depth.between(12, 28) & E.x.between(*XR) & (E.t >= '2014-01-01')]
rep = E[E.rep.astype(str) == 'True']; on = rep.y.abs() <= 3
ax.scatter(rep.x[on], rep.t[on], s=55, marker='D', facecolor='none', edgecolor='k', lw=1.2, label='repeat on the fault (|y| ≤ 3 km)')
ax.scatter(rep.x[~on], rep.t[~on], s=40, marker='D', facecolor='none', edgecolor='#0072B2', lw=1.0, label='repeat beside the fault')
for d, lab in ((T64, 'M6.4'), (T70, 'M7.0'), (pd.Timestamp('2021-12-20'), 'Petrolia doublet')):
    ax.axhline(d, color='#c0392b', ls='--', lw=1); ax.text(XR[1] - 0.3, d, lab, ha='right', va='bottom', color='#c0392b', fontsize=12)
ax.set_ylim(pd.Timestamp('2014-01-01'), pd.Timestamp('2026-12-01')); ax.invert_yaxis(); ax.set_ylabel('time')
ax.legend(loc='lower left', fontsize=11); ax.set_title('(b) When and where: Fortuna 2014 (purple), interseismic clusters 4-8 km south (blue), aftershocks (orange), repeaters (◇)',
                                                     loc='left', fontsize=15, fontweight='bold')
# (c) slip profiles + afterslip
ax = fig.add_subplot(gs[2], sharex=ax); post = json.load(open(f'{R0}/data/sci/ferndale_stress/post.json'))
for tag, ls, lab in (('Depth_gauss_h0.4', '-', 'coseismic, depth-constrained'), ('Uncon_gauss_h0.4', '--', 'coseismic, unconstrained')):
    p = post[tag]['profile_once']; ax.plot(p['x'], p['potency_rel'], ls, color='#b2182b', lw=2.5, label=lab)
ap = rep[on & (rep.t > T64)].copy(); xb = np.arange(XR[0], XR[1] + 1, 2)
fam_slip = ap.groupby('fam').agg(x=('x', 'median'), s=('slip_nj_cm', 'sum'))
h = np.histogram(fam_slip.x, xb, weights=fam_slip.s)[0]; n = np.histogram(fam_slip.x, xb)[0]
a2 = ax.twinx(); a2.bar(0.5 * (xb[1:] + xb[:-1]), np.where(n > 0, h / np.maximum(n, 1), np.nan) * 10, width=1.8, color='k', alpha=0.25,
                         label='post-M6.4 repeater afterslip per family (mm, NJ scale ±×10)')
a2.set_ylabel('afterslip per family (mm)'); ax.set_ylabel('coseismic potency (rel.)'); ax.set_ylim(0, 1.05)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=11)
ax.set_title('(c) Slip along strike: the 2022 slip ends at x ≈ 31-32 km, just past the Fortuna 2014 patch (which slipped again, with afterslip repeats)', loc='left', fontsize=15, fontweight='bold')
# (d) Vp/Vs
ax = fig.add_subplot(gs[3], sharex=ax); fp = f'{R0}/data/sci/ferndale_static3d/alongstrike_profile.csv'
if os.path.exists(fp):
    P = pd.read_csv(fp)
    for b, c, off in (('inside', 'k', 0), ('south', '#b2182b', -0.3), ('north', '#2166ac', 0.3)):
        q = P[P.band == b]; ax.errorbar(q.x_center + off, q.VpVs, yerr=q.jk_sd, color=c, marker='o', ms=6, lw=2, capsize=3,
                                       label={'inside': 'inside the fault band (|y| ≤ 3 km)', 'south': 'beside, south', 'north': 'beside, north'}[b])
    ax.legend(loc='upper left', fontsize=11, ncol=3)
else:
    ax.text(0.5, 0.5, 'Vp/Vs profile pending', transform=ax.transAxes, ha='center')
ax.axhline(1.78, color='0.5', ls=':', lw=1); ax.set_ylabel('Vp/Vs, 14–22 km'); ax.set_xlabel('distance along the fault (km, ENE →), x = 0 at the M6.4 epicentre')
ax.set_title('(d) Static Vp/Vs along the fault (reviewed): rupture box like its surroundings; east end slightly higher (indication only)', loc='left', fontsize=15, fontweight='bold')
for a in fig.axes:
    if a.get_xlabel() == '' and a is not ax:
        plt.setp(a.get_xticklabels(), visible=False)
for a in (fig.axes[0], fig.axes[2], fig.axes[3], ax):
    a.axvspan(26, 31, color='#5e3c99', alpha=0.08, zorder=0)
fig.suptitle('The 2022 M6.4 Ferndale fault along strike, 2014–2026', fontsize=22, fontweight='bold', y=0.945)
fig.text(0.5, 0.922, 'Purple band: Fortuna 2014 swarm patch (on the 2022 plane, 0.06 km off; at the ENE end of the slip). Vp/Vs across the M6.4 in the rupture: '
         '+0.07 ± 0.25 % (2σ limit ≈ 0.5 %).', ha='center', fontsize=13, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_alongstrike')
