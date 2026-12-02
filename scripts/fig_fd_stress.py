"""Figure: static stress change of the 2022 M6.4 Ferndale earthquake (Shelly et al. 2024 slip models) vs the aftershocks.
(a, b) shear stress change on the fault plane (left-lateral, 0.5 km off the plane, mean of both sides), depth-constrained and
unconstrained models, with on-plane hypoDD aftershocks (M6.4 to M7.0) and slip contours; junction/overlap zones hatched.
(c) fraction of aftershocks in dtau > 0 vs a rigid depth shift of the events relative to the slip (ours and Shelly DS1, both models).
(d) dCFS (mu' 0.4, fault-parallel left-lateral receivers) at 18 km depth, map rotated to the fault, with off-fault aftershocks.
Data: data/sci/ferndale_stress/{onplane_grid_*.npz, onplane_*.csv, map18_*.npz, post.json} (scripts/sci_fd_stress.py, _post.py).
-> figures/fd_stress_aftershocks.{png,pdf}"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
R0 = '/home/seismic/LFE'; S0 = f'{R0}/data/sci/ferndale_stress'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g)
O, U, V, xy, AZF = _g['O'], _g['U'], _g['V'], _g['xy'], _g['AZF']
PF.style()
post = json.load(open(f'{S0}/post.json')); res = json.load(open(f'{S0}/results.json'))
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19])
R['x'], R['y'] = xy(R.lat.values, R.lon.values)
A = R[(R.t > pd.Timestamp('2022-12-20 10:34:30')) & (R.t < pd.Timestamp('2024-12-05 18:44'))]
fig = plt.figure(figsize=(22, 17)); gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.95], width_ratios=[2.3, 1], hspace=0.30, wspace=0.22)
norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
for k, (tag, ttl) in enumerate((('Depth_gauss_h0.4', 'depth-constrained model'), ('Uncon_gauss_h0.4', 'unconstrained model'))):
    ax = fig.add_subplot(gs[k, 0]); Z = np.load(f'{S0}/onplane_grid_{tag}.npz'); E = Z['ends']
    for i in range(len(E)):
        p0, u = E[i, 0:2], E[i, 4:6]; sg, zg, tau = Z[f'sg_{i}'], Z[f'zg_{i}'], Z[f'tau_{i}']
        L = 3.2 * E[i, 6]; keep = (sg >= 0) & (sg <= L)                      # draw each segment over its own length
        xg = ((p0[0] + sg[keep] * u[0]) - O[0]) * U[0] + ((p0[1] + sg[keep] * u[1]) - O[1]) * U[1]
        pc = ax.pcolormesh(xg, zg, tau[:, keep], cmap='RdBu_r', norm=norm, shading='nearest', zorder=1)
    for a, b in res[tag]['exclusion_x']:
        ax.axvspan(a, b, facecolor='none', edgecolor='#444444', hatch='//', lw=0, zorder=2)
    a_ = pd.DataFrame(res[tag]['potency_x']) if 'potency_x' in res[tag] else None
    on = pd.read_csv(f'{S0}/onplane_{tag}.csv')
    ax.scatter(on.x[~on.use], on.z[~on.use], s=9, c='#bbbbbb', lw=0, zorder=3)
    ax.scatter(on.x[on.use], on.z[on.use], s=14, c='k', lw=0, zorder=4)
    ax.plot(0, 17.6, '*', ms=22, mfc=PF.STAR, mec=PF.INK, zorder=5)
    if k == 0:
        ax.axhline(16.18, color='#555555', lw=1, ls=':'); ax.text(-24, 15.9, 'top of slip imposed by the model (above: not interpretable)', fontsize=11, color='#555555', va='bottom')
    ax.set_xlim(-25, 52); ax.set_ylim(32, 6); ax.set_aspect('equal'); ax.set_ylabel('depth (km)')
    f = res[tag]['samples']['ours_aft']
    ax.set_title(f'({"ab"[k]}) Δτ on the fault plane, {ttl}: {f["frac_pos"] * 100:.0f} % of aftershocks in Δτ > 0', loc='left', fontsize=16, fontweight='bold')
    cb = fig.colorbar(pc, ax=ax, fraction=0.012, pad=0.01, extend='both'); cb.set_label('Δτ (MPa)')
fig.axes[0].set_xticklabels([]); fig.axes[2].set_xlabel('distance along the fault (km, ENE →)')
# (c) depth-shift curve
ac = fig.add_subplot(gs[0:2, 1])
for tag, ls, lab in (('Depth_gauss_h0.4', '-', 'depth-constrained'), ('Uncon_gauss_h0.4', '--', 'unconstrained')):
    for name, c, nl in (('ours_aft', 'k', 'our hypoDD aftershocks'), ('shelly_aft', '#D55E00', 'Shelly et al. relocations')):
        d = post[tag]['samples'][name]['shift_depth']; sh = np.array([float(k) for k in d]); fr = np.array([v[0] for v in d.values()])
        o = np.argsort(sh); ac.plot(sh[o], fr[o], ls=ls, color=c, lw=2.2, marker='o', ms=5, label=f'{nl}, {lab}')
ac.axhline(0.5, color='#999999', lw=1); ac.axvline(0, color='#999999', lw=1)
ac.set_xlabel('events moved relative to the slip (km; − = shallower)'); ac.set_ylabel('fraction of on-plane aftershocks in Δτ > 0')
ac.set_ylim(0, 1); ac.legend(fontsize=11.5, loc='upper center'); ac.grid(color='#eeeeee')
ac.set_title('(c) Answer vs depth registration', loc='left', fontsize=16, fontweight='bold')
# (d) off-fault map at 18 km
ad = fig.add_subplot(gs[2, 0]); M = np.load(f'{S0}/map18_Depth_gauss_h0.4.npz')
pm = ad.pcolormesh(M['gx'], M['gy'], M['dcfs'], cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), shading='nearest')
Z = np.load(f'{S0}/onplane_grid_Depth_gauss_h0.4.npz'); E = Z['ends']
for i in range(len(E)):
    p0, p1 = E[i, 0:2], E[i, 2:4]; xs_ = [((p - O) @ U) for p in (p0, p1)]; ys_ = [((p - O) @ V) for p in (p0, p1)]
    ad.plot(xs_, ys_, color='k', lw=2)
offa = A[(A.y.abs() > 3) & A.depth.between(12, 30)]
ad.scatter(offa.x, offa.y, s=14, c='k', lw=0, zorder=3)
off = res['Depth_gauss_h0.4']['off']; pm_ = post['Depth_gauss_h0.4']['off_matched']
ad.set_xlim(-20, 55); ad.set_ylim(-15, 10); ad.set_aspect('equal'); ad.set_xlabel('distance along the fault (km)'); ad.set_ylabel('across (km, NNW +)')
ad.set_title('(d) ΔCFS at 18 km off the fault (depth-constrained), off-fault aftershocks', loc='left', fontsize=16, fontweight='bold')
at = fig.add_subplot(gs[2, 1]); at.axis('off')
import textwrap  # noqa: E402
txt = [('Numbers', None),
       (f'On the plane (outside hatched zones): Δτ > 0 for {res["Depth_gauss_h0.4"]["samples"]["ours_aft"]["frac_pos"] * 100:.0f} % of our aftershocks and '
        f'{res["Depth_gauss_h0.4"]["samples"]["shelly_aft"]["frac_pos"] * 100:.0f} % of Shelly\'s (depth-constrained); '
        f'{res["Uncon_gauss_h0.4"]["samples"]["ours_aft"]["frac_pos"] * 100:.0f} % / {res["Uncon_gauss_h0.4"]["samples"]["shelly_aft"]["frac_pos"] * 100:.0f} % (unconstrained). '
        'The aftershocks sit inside the slipped depth band, so the sign flips if the events move ~3 km relative to the slip (c).', 1),
       (f'Off the fault (3–15 km, fault-parallel receivers, μ′ 0.4): ΔCFS > 0 for {off["ours_aft"]["frac_pos"] * 100:.0f} % (ours, n {off["ours_aft"]["n"]}), '
        f'{off["shelly_aft_M15"]["frac_pos"] * 100:.0f} % (Shelly M≥1.5), vs {pm_["ours_aft"]["null_frac_pos"] * 100:.0f} % for random points matched in side, '
        'position and depth: no preference for stress increase.', 1),
       ('Own mechanisms (Shelly, n 94): 70 % vs 65 % for shuffled mechanisms (95th pct 68 %): marginal.', 1)]
yy = 1.0
for t, k_ in txt:
    if k_ is None:
        at.text(0, yy, t, fontsize=17, fontweight='bold', va='top', transform=at.transAxes); yy -= 0.11
    else:
        w = textwrap.fill(t, 48); at.text(0, yy, w, fontsize=12.5, va='top', transform=at.transAxes, linespacing=1.25); yy -= 0.068 * (w.count('\n') + 1) + 0.05
cb = fig.colorbar(pm, ax=ad, fraction=0.012, pad=0.01, extend='both'); cb.set_label('ΔCFS (MPa)')
fig.suptitle('2022 M6.4 Ferndale: do the aftershocks sit where the slip raised the stress?', fontsize=22, fontweight='bold', y=0.955)
fig.text(0.5, 0.93, 'Half-space, μ 58 GPa (amplitudes ±20 %). Hatched: segment junctions where the model segments overlap (slip double-counted), excluded. '
         'Grey dots: on-plane aftershocks in excluded zones.', ha='center', fontsize=13, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_stress_aftershocks')
