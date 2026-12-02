"""Shelly et al. (2024, Sci. Adv.; USGS data release doi:10.5066/P931J78K) WASP slip models of the 2022 M6.4 Ferndale earthquake
(depth-constrained > 15 km = primary, unconstrained = alternative) as a transparent background on the fault plane, with the
hypoDD-relocated seismicity (run_main) within +-3 km of the fault trace on top, coloured by period between major events.
Subfault rectangles projected onto our along-fault axis (trace fitted to the aftershocks, az 72.3). -> figures/hdd_slip_overlay.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
R0 = '/home/seismic/LFE'; YW = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())
PF.style()
F0 = f'{R0}/data/faults/ffm/shelly2024'


def read_fsp(m):
    rows, seg, segs = [], -1, []
    for ln in open(f'{F0}/{m}/{m}/73821036.fsp'):
        if ln.startswith('% SEGMENT'):
            seg += 1; segs.append(float(ln.split('STRIKE =')[1].split()[0]))
        elif ln.startswith('% Invs : Dx'):
            dx = float(ln.split('Dx =')[1].split()[0]); dz = float(ln.split('Dz =')[1].split()[0])
        elif not ln.startswith('%') and ln.strip():
            rows.append([seg] + [float(v) for v in ln.split()])
    a = pd.DataFrame(rows, columns=['seg', 'lat', 'lon', 'X', 'Y', 'z', 'slip', 'rake', 'trup', 'rise', 'mo'])
    a['strike'] = [segs[int(s)] for s in a.seg]; a.attrs.update(dx=dx, dz=dz)
    return a


def patches(a):
    P = []
    xc, yc = xy(a.lat.values, a.lon.values)
    for (x, s, z) in zip(xc, a.strike, a.z):
        h = a.attrs['dx'] / 2 * np.cos(np.radians(s - AZF))            # half length projected on our along-fault axis
        P.append(Polygon([[x - h, z - a.attrs['dz'] / 2], [x + h, z - a.attrs['dz'] / 2], [x + h, z + a.attrs['dz'] / 2], [x - h, z + a.attrs['dz'] / 2]]))
    return P, xc


JX = {}
for m in ('Model_Depth_Constrained', 'Model_Unconstrained'):
    a = read_fsp(m); xc, _ = xy(a.lat.values, a.lon.values); JX[m] = [xc[a.seg == k].min() - a.attrs['dx'] / 2 * np.cos(np.radians(a.strike[a.seg == k].iloc[0] - AZF)) + 1.6 for k in (1, 2)]
D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); D['x'], D['y'] = xy(D.lat, D.lon)
D['t'] = pd.to_datetime(D.time.str[:19]); D = D[D.y.abs() <= YW]
PER = [('2014-01-01', '2021-12-20 20:10', 'Jan 2014 – Petrolia doublet', '#1b7837'),
       ('2021-12-20 20:10', '2022-12-20 10:34', 'doublet – M6.4', '#7a0177'),
       ('2022-12-20 10:34', '2024-12-05 18:44', 'M6.4 – M7.0 (aftershocks)', '#000000'),
       ('2024-12-05 18:44', '2027-01-01', 'after the M7.0', '#9a7400')]
fig, A = plt.subplots(2, 1, figsize=(20, 12.5), sharex=True, gridspec_kw=dict(hspace=0.16))
for k, (m, ttl) in enumerate((('Model_Depth_Constrained', 'depth-constrained model (slip at ~16–23 km; Mw 6.52)'),
                              ('Model_Unconstrained', 'unconstrained model (Mw 6.45)'))):
    a = read_fsp(m); P, xc = patches(a); ax = A[k]
    # rasterise and SUM the subfault slip on the (x, z) plane: the 3 segments overlap by ~1 cell at the junctions (Fable review),
    # so overlapping transparent patches would double-darken there; the summed raster shows the slip as distributed.
    gx = np.arange(-25, 52, 0.1); gz = np.arange(4, 32, 0.1); RS = np.zeros((len(gz), len(gx)))
    for poly, sl in zip(P, a.slip.values):
        v = poly.get_xy(); RS[np.ix_((gz >= v[:, 1].min()) & (gz < v[:, 1].max()), (gx >= v[:, 0].min()) & (gx < v[:, 0].max()))] += sl
    pc = ax.imshow(np.ma.masked_less_equal(RS, 0.005), extent=(gx[0], gx[-1] + 0.1, gz[-1] + 0.1, gz[0]), cmap='Reds', alpha=0.55,
                   vmin=0, vmax=RS.max(), aspect='auto', interpolation='nearest', zorder=1)
    for xj in JX[m]:
        ax.axvspan(xj - 1.6, xj + 1.6, ymin=0, ymax=1, facecolor='none', edgecolor='#555555', hatch='//', lw=0, zorder=2)
    for a_, b_, lab, c in PER:
        s = D[(D.t >= a_) & (D.t < b_)]
        ax.scatter(s.x, s.depth, s=6 + 4 * np.clip(s.mag, 0.5, 4.7) ** 2, c=c, lw=0.3, edgecolor='white', alpha=0.85, zorder=3,
                   label=f'{lab} ({len(s)})')
    ax.plot(0, 17.6, '*', ms=26, mfc=PF.STAR, mec=PF.INK, mew=1.2, zorder=5)
    ax.set_xlim(-25, 52); ax.set_ylim(32, 4); ax.set_aspect('equal'); ax.grid(color='#ececec', lw=.8, zorder=0)
    ax.set_ylabel('depth (km)')
    ax.set_title(f'({"ab"[k]}) Shelly et al. (2024) {ttl}, peak {a.slip.max():.2f} m', loc='left', fontsize=17, fontweight='bold')
    cb = fig.colorbar(pc, ax=ax, fraction=0.015, pad=0.01); cb.set_label('slip (m), summed where segments overlap'); cb.solids.set_alpha(0.55)
    print(m, 'x extent of slip >= 25 % peak:', np.round(xc[a.slip >= .25 * a.slip.max()].min(), 1), np.round(xc[a.slip >= .25 * a.slip.max()].max(), 1))
A[1].set_xlabel('distance along the fault (km, ENE →)')
A[0].legend(loc='lower right', fontsize=12.5, markerscale=1.2, framealpha=.9, frameon=True, edgecolor='none',
            title=f'hypoDD-relocated earthquakes within ±{YW:g} km of the fault', title_fontsize=12.5)
fig.text(0.5, 0.935, 'Hatched: segment junctions (the model segments overlap by ~3 km there; slip summed). Mw from the subfault moments.', ha='center', fontsize=13, color=PF.MUTED)
fig.suptitle('2022 M6.4 Ferndale coseismic slip (background) and relocated seismicity on the fault plane', fontsize=21, fontweight='bold', y=0.97)
PF.OUT = f'{R0}/figures'; PF.save(fig, f'hdd_slip_overlay_y{YW:g}')
