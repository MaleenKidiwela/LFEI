#!/usr/bin/env python3
"""Draft figure of the static 3-D Vp/Vs model around the 2022 M6.4 Ferndale fault (scripts/sci_fd_static3d.py).
Message: Vp/Vs on and beside the fault plane; Vp only as context.
Panels (true-scale geometry, fault coordinates: x along az 72 deg from the foot of the M6.4 epicentre, y across (+NNW), z depth):
  (a) Vp/Vs along the fault (plane band |y| <= 3 km), relocated events within the band, 2022 slip box and Fortuna box outlined;
  (b) d ln Vp (%) relative to Furlong et al. (2024), same section;
  (c) Vp/Vs cross-sections through the fault at several x (incl. the interseismic clusters at x 5-10 km and Fortuna at x ~28 km);
  (d) Vp/Vs map slices at 18 and 25 km depth;
  (e) Vp/Vs at 14-22 km depth along the fault: inside the fault band (its own 3-km cells) and the bands beside it (their own
      5-km cells); bars = delete-one-station jackknife sd OF THE PLOTTED MEAN (from jackknife.npz);
  (f) the same average over |y| <= 7 km for the main run and for the runs that decide how far the east-west difference can be
      trusted (location prior 0.2 and 1.0 km, cc times only, catalogue picks only).
Grey: resolution-matrix diagonal < RMIN (0.3) or jackknife sd > JKMAX (2 %). Vp/Vs = 1.78 exp(d ln Vp/Vs); the colour scale is
centred on the median of the resolved source-region cells (written on the colour bar; 1.78 = starting value marked).
Events are drawn at the cc-hypoDD positions, without the location terms fitted by the inversion (rms ~0.2-0.4 km).
Also writes DIR/alongstrike_profile.csv: the panel-(e) profiles (band inside/south/north, x_center, VpVs, jk_sd).
Usage: ~/anaconda3/envs/lfe/bin/python -I scripts/fig_fd_static3d.py [--dir data/sci/ferndale_static3d] [--rmin 0.3] [--jkmax 0.02] [--out figures/sci_fd_static3d.png]"""
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

ROOT = '/home/seismic/LFE'
ap = argparse.ArgumentParser()
ap.add_argument('--dir', default=f'{ROOT}/data/sci/ferndale_static3d'); ap.add_argument('--rmin', type=float, default=0.3)
ap.add_argument('--jkmax', type=float, default=0.02); ap.add_argument('--out', default=f'{ROOT}/figures/sci_fd_static3d.png')
A = ap.parse_args()
C = pd.read_csv(f'{A.dir}/model.csv'); L = np.load(f'{A.dir}/lattice.npz'); E = pd.read_csv(f'{A.dir}/events.csv'); S = json.load(open(f'{A.dir}/summary.json'))
JK = np.load(f'{A.dir}/jackknife.npz'); nc = len(C)
pid = L['pid_lat'].reshape(L['shp']); lo = L['lo']
XR, YR, ZR = (-16, 50), (-15, 11), (8, 32)
SLIP = ((0, 16), (-2, 2), (14, 22)); FORT = ((26, 31), (-2, 2), (16, 20)); INTER = ((5, 10), (-7, -4), (17, 20))
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
okr = (C.R_VpVs.values >= A.rmin) & (C.jk_sd_VpVs.values <= A.jkmax); oku = (C.R_Vp.values >= A.rmin) & (C.jk_sd_Vp.values <= A.jkmax)
VP0 = float(np.round(np.nanmedian(C.VpVs[C.fine & okr]), 2))
NV = TwoSlopeNorm(VP0, VP0 - 0.07, VP0 + 0.07); NU = TwoSlopeNorm(0, -6, 6)
CM = plt.get_cmap('RdBu_r').copy(); CM.set_bad('0.85')              # red = high Vp/Vs; for Vp the map is reversed (red = slow)
CMU = plt.get_cmap('RdBu').copy(); CMU.set_bad('0.85')
vv = np.r_[np.where(okr, C.VpVs.values, np.nan), np.nan]            # index -1 (no model cell) -> nan
uu = np.r_[np.where(oku, 100 * C.dlnVp.values, np.nan), np.nan]


def img(ax, v, axis, k, norm, cmap):
    """Slice of the 1-km lattice normal to `axis` (0 x, 1 y, 2 z) at coordinate k (km)."""
    i = int(np.floor(k)) - lo[axis]
    p = np.take(pid, i, axis=axis)
    ext = {0: (lo[1], lo[1] + pid.shape[1], lo[2] + pid.shape[2], lo[2]), 1: (lo[0], lo[0] + pid.shape[0], lo[2] + pid.shape[2], lo[2]),
           2: (lo[0], lo[0] + pid.shape[0], lo[1], lo[1] + pid.shape[1])}[axis]
    return ax.imshow(np.ma.masked_invalid(v[p].T), extent=ext, origin='upper' if axis < 2 else 'lower', norm=norm, cmap=cmap, interpolation='nearest', aspect='equal')


def box(ax, b, i, j, **kw):
    ax.add_patch(Rectangle((b[i][0], b[j][0]), b[i][1] - b[i][0], b[j][1] - b[j][0], fill=False, **kw))


def cbar(ax, im, lab, mark=None):
    cax = ax.inset_axes([1.012, 0.0, 0.014, 1.0]); cb = fig.colorbar(im, cax=cax); cb.set_label(lab)
    if mark is not None:
        cax.axhline(mark, color='k', lw=2.5); cax.text(-0.4, mark, f'{mark}', ha='right', va='center', fontsize=10, transform=cax.get_yaxis_transform())


XS = [-8, 2, 8, 14, 21, 28, 38]
fig = plt.figure(figsize=(17, 27))
gs = fig.add_gridspec(6, 1, height_ratios=[1.5, 1.5, 1.05, 0.95, 0.8, 0.8], hspace=0.27, left=0.06, right=0.90, top=0.95, bottom=0.03)
VLAB = f'Vp/Vs (centre {VP0:.2f} = median)'
# (a), (b) along the fault
for row, (v, norm, cmap, ttl, lab, mark) in enumerate(((vv, NV, CM, f'(a) Vp/Vs along the fault plane (band |y| ≤ 3 km); colours centred on {VP0:.2f} = median of resolved cells, 1.78 = starting value', VLAB, 1.78),
                                                       (uu, NU, CMU, '(b) Vp relative to Furlong et al. (2024), same section', 'd ln Vp (%)', None))):
    ax = fig.add_subplot(gs[row]); ax.set_anchor('W')
    im = img(ax, v, 1, 0, norm, cmap)
    e = E[E.y.abs() <= 3]; ax.scatter(e.x, e.z, s=5, c='k', alpha=0.45, lw=0)
    box(ax, SLIP, 0, 2, ec='k', lw=2.5); ax.text(8, 13.5, '2022 slip box', ha='center', va='bottom', fontweight='bold')
    box(ax, FORT, 0, 2, ec='k', lw=1.5, ls='--'); ax.text(28.5, 15.5, 'Fortuna', ha='center', va='bottom')
    if row == 0:
        for x in XS:
            ax.plot([x + 0.5] * 2, [ZR[0], ZR[0] + 1.2], color='k', lw=2); ax.text(x + 0.5, ZR[0] - 0.3, f'{x}', ha='center', va='bottom', fontsize=10)
    ax.set_xlim(*XR); ax.set_ylim(ZR[1], ZR[0]); ax.set_ylabel('depth (km)'); ax.set_title(ttl, pad=24 if row == 0 else 6)
    if row == 1:
        ax.set_xlabel('distance along the fault from the M6.4 epicentre (km, + ENE)')
    cbar(ax, im, lab, mark)
# (c) cross-sections
g2 = gs[2].subgridspec(1, len(XS), wspace=0.08)
for n, x in enumerate(XS):
    ax = fig.add_subplot(g2[n]); im = img(ax, vv, 0, x, NV, CM)
    e = E[(E.x - x - 0.5).abs() <= 2.5]; ax.scatter(e.y, e.z, s=5, c='k', alpha=0.45, lw=0)
    ax.axvline(0, color='k', lw=0.8, ls=':')
    if SLIP[0][0] <= x < SLIP[0][1]:
        box(ax, SLIP, 1, 2, ec='k', lw=2.5)
    if INTER[0][0] <= x < INTER[0][1]:
        box(ax, INTER, 1, 2, ec='k', lw=1.5, ls='--')
    if FORT[0][0] <= x < FORT[0][1]:
        box(ax, FORT, 1, 2, ec='k', lw=1.5, ls='--')
    ax.set_xlim(*YR); ax.set_ylim(ZR[1], ZR[0]); ax.set_title(('(c) Vp/Vs across the fault\n' if n == 0 else '\n') + f'x = {x} km', fontsize=12)
    ax.set_xlabel('y (km, + NNW)')
    if n == 0:
        ax.set_ylabel('depth (km)')
    else:
        ax.set_yticklabels([])
# (d) maps
g3 = gs[3].subgridspec(1, 2, wspace=0.08)
for n, z in enumerate((18, 25)):
    ax = fig.add_subplot(g3[n]); im = img(ax, vv, 2, z, NV, CM)
    e = E[(E.z - z).abs() <= 2]; ax.scatter(e.x, e.y, s=5, c='k', alpha=0.45, lw=0)
    ins = SLIP[2][0] <= z < SLIP[2][1]
    ax.axhline(0, color='k', lw=0.8, ls=':'); box(ax, SLIP, 0, 1, ec='k', lw=2.5 if ins else 1.2, ls='-' if ins else ':')
    ax.set_xlim(*XR); ax.set_ylim(*YR); ax.set_title(('(d) Vp/Vs map, ' if n == 0 else '') + f'depth {z} km (events ± 2 km)'); ax.set_xlabel('x along the fault (km)')
    if n == 0:
        ax.set_ylabel('y across (km)')
    else:
        ax.set_yticklabels([])
# (e), (f) profiles at 14-22 km depth: bin means on the lattice; jackknife sd of the same mean
shp = pid.shape; I, J, K = np.meshgrid(np.arange(shp[0]) + lo[0], np.arange(shp[1]) + lo[1], np.arange(shp[2]) + lo[2], indexing='ij')
RES = np.r_[C.R_VpVs.values >= A.rmin, False][pid]


def profile(r_cells, xe, y0, y1):
    """Mean d ln Vp/Vs per x bin over y0..y1, 14-22 km (bins with < 70 % resolved volume -> nan). r_cells may be (n, nc)."""
    r = np.atleast_2d(r_cells); out = np.full((len(r), len(xe) - 1), np.nan)
    for k in range(len(xe) - 1):
        q = (I >= xe[k]) & (I < xe[k + 1]) & (J >= y0) & (J < y1) & (K >= 14) & (K < 22)
        if RES[q].mean() >= 0.7:
            p = pid[q & RES]; out[:, k] = r[:, p].mean(1)
    return out


XE3, XE5 = np.arange(-16, 51, 3), np.arange(-15, 51, 5)
rj = JK['m'][:, nc:2 * nc]; nj = len(rj)
jsd = lambda pj: np.sqrt((nj - 1) / nj * ((pj - pj.mean(0)) ** 2).sum(0))
ax = fig.add_subplot(gs[4]); PROF = []
for (y0, y1), xe, col, lab, off in (((-3, 3), XE3, 'k', 'inside the fault band (|y| ≤ 3 km; 3-km cells)', 0.0), ((-7, -3), XE5, '#b2182b', 'beside, south (y −7…−3 km; 5-km cells)', -0.3),
                                    ((3, 7), XE5, '#2166ac', 'beside, north (y 3…7 km; 5-km cells)', 0.3)):
    m = 1.78 * np.exp(profile(C.dlnVpVs.values, xe, y0, y1)[0]); sd = m * jsd(profile(rj, xe, y0, y1))
    ax.errorbar(0.5 * (xe[1:] + xe[:-1]) + off, m, yerr=sd, color=col, marker='o', ms=6, lw=2, capsize=3, label=lab)
    PROF.append(pd.DataFrame(dict(band={0.0: 'inside', -0.3: 'south', 0.3: 'north'}[off], y0_km=y0, y1_km=y1, x_center=0.5 * (xe[1:] + xe[:-1]), VpVs=m, jk_sd=sd)))
PR = pd.concat(PROF, ignore_index=True).dropna(subset=['VpVs'])           # panel (e) profiles, 14-22 km (for the along-strike synthesis figure)
PR.to_csv(f'{A.dir}/alongstrike_profile.csv', index=False, float_format='%.5f'); print('wrote', f'{A.dir}/alongstrike_profile.csv', len(PR), 'rows')
ax.axvspan(0, 16, color='0.9', zorder=0); ax.axhline(VP0, color='0.5', lw=1, ls=':')
ax.set_xlim(*XR); ax.set_ylabel('Vp/Vs, 14–22 km'); ax.legend(loc='upper left', frameon=False, ncol=3, fontsize=11)
ax.text(8, ax.get_ylim()[0], '2022 slip box', ha='center', va='bottom', fontweight='bold')
ax.set_title('(e) Vp/Vs inside the fault band and beside it (bars: delete-one-station jackknife sd of each plotted mean)')
ax = fig.add_subplot(gs[5])
m = 1.78 * np.exp(profile(C.dlnVpVs.values, XE5, -7, 7)[0]); sd = m * jsd(profile(rj, XE5, -7, 7)); xc = 0.5 * (XE5[1:] + XE5[:-1])
ax.fill_between(xc, m - sd, m + sd, color='0.8', zorder=1); ax.plot(xc, m, 'k-o', lw=2.5, ms=6, label='main run (location prior 0.3 km) ± jackknife sd', zorder=5)
for v, col, ls, lab in (('sigx_0.2', '#762a83', '-', 'location prior 0.2 km'), ('sigx_1.0', '#762a83', '--', 'location prior 1.0 km'),
                        ('cc_only', '#1b7837', '-', 'cc differential times only'), ('catalogue_only', '#e08214', '-', 'catalogue picks only')):
    if f'v_{v}_dlnVpVs' in C:
        ax.plot(xc, 1.78 * np.exp(profile(C[f'v_{v}_dlnVpVs'].values, XE5, -7, 7)[0]), color=col, ls=ls, marker='s', ms=4, lw=1.8, label=lab)
ax.axvspan(0, 16, color='0.93', zorder=0); ax.set_xlim(*XR); ax.set_xlabel('x along the fault (km)'); ax.set_ylabel('Vp/Vs, 14–22 km, |y| ≤ 7 km')
ax.legend(loc='lower right', frameon=False, ncol=3, fontsize=11)
ax.set_title('(f) East–west difference: size depends on how free the hypocentres are and on the data type')
p = S['params']
fig.suptitle(f'Static 3-D Vp/Vs around the 2022 M6.4 Ferndale fault — DRAFT\nGrey: resolution < {A.rmin} or jackknife sd > {100 * A.jkmax:.0f} %.  '
             f'Events at cc-hypoDD positions (fitted location terms not applied).', fontsize=14, y=0.985, x=0.06, ha='left')
fig.savefig(A.out, dpi=110); print('saved', A.out, 'Vp/Vs colour centre', VP0)
