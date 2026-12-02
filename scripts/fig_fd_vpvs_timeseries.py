#!/usr/bin/env python3
"""DRAFT figure for scripts/sci_fd_vpvs_timeseries.py (layout of plans/ferndale_vpvs_timeseries_review.md, change 16).

Message: how much the S-P time common to the stations changed in each source region through time, next to how much
the data could have seen. One row per region (main product of that region):
  left   time series in ms relative to the reference bin (open square at 0); right-hand scale = the same numbers as
         per cent "Vp/Vs-equivalent at fixed Vp over X s in the box" (ms / 10 / X, X = median S time in the box; a unit
         conversion, valid only under the three conditions in the caption). Point = estimate, thick bar = 1 sigma, thin
         bar = 2 sigma (sigma = max of event bootstrap and station jackknife), horizontal line = extent of the bin.
         Grey band = +- the real-data no-quake contrast of that region (larger of |estimate| and its sigma).
         Dashed lines = 2-sigma detection limit from the synthetic test (median over bins). Thin line (aftershock
         zone) = what a logarithmic recovery of -1 % at 1 day to 0 at 1000 days would look like after the fit.
         Vertical lines: M6.8 2014, Petrolia doublet, M6.4, M7.0. Aftershock zone: log time since the M6.4, with a
         break at the M7.0 (right part: days after the M7.0). No pre-M6.4 point exists there.
  strip  link pairs (>= 5 stations) per bin, events per bin as numbers.
  right  map and section of the sources (true scale, darker = later bin), link pairs as line segments (they show the
         migration), and the stations sized by their link rows with the region box.
Reads data/sci/ferndale_vpvs_ts/ts_{tag}_*.csv; writes figures/fd_vpvs_timeseries_{tag}.png.
Usage: ~/anaconda3/envs/lfe/bin/python -I scripts/fig_fd_vpvs_timeseries.py --tag ccpos
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

ROOT = '/home/seismic/LFE'
TS = pd.Timestamp
EVENTS = [(TS('2014-03-10 05:18'), 'M6.8'), (TS('2021-12-20 20:10'), 'doublet'), (TS('2022-12-20 10:34'), 'M6.4'), (TS('2024-12-05 18:44'), 'M7.0')]
T64, T70 = EVENTS[2][0], EVENTS[3][0]
INK, MUTED, BAND, HUE = '#1f2328', '#6b7280', '#e5e7eb', '#1f5fa8'
TITLE = {'aftershock': 'Aftershock zone on the M6.4 plane (events after the M6.4; the M6.4 step itself is not measured)',
         'interseismic': 'Interseismic clusters south of the plane (a migrating source)',
         'fortuna': 'Fortuna cluster before the M6.4 — no large earthquake: floor',
         'faultcross': 'Fault-crossing paths: sources 4-8 km south (dashed box), S path through the fault zone (solid box); source-side term removed'}

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='ccpos')
ap.add_argument('--dir', default=f'{ROOT}/data/sci/ferndale_vpvs_ts')
ap.add_argument('--out', default='')
ap.add_argument('--regions', nargs='+', default=None)
a = ap.parse_args()
meta = json.load(open(f'{a.dir}/ts_{a.tag}.json'))
rd = lambda n, **k: pd.read_csv(f'{a.dir}/ts_{a.tag}_{n}.csv', **k)   # noqa: E731
S, B, E, LP, ST, SY = rd('summary'), rd('bins'), rd('events', parse_dates=['t']), rd('linkpairs'), rd('stations'), rd('synth')
regions = [r for r in meta['regions'] if a.regions is None or r in a.regions]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(14, 5.2 * len(regions)))
outer = fig.add_gridspec(len(regions), 2, width_ratios=[2.1, 1], hspace=0.42, wspace=0.36)


def draw_series(ax, ax2, q, bins, ref, tx, xmask, Xmed, floor, limit, curve):
    ax.axhspan(-floor, floor, color=BAND, zorder=0) if np.isfinite(floor) else None
    ax.axhline(0, color=MUTED, lw=0.6)
    if np.isfinite(limit):
        for sgn in (-1, 1):
            ax.axhline(sgn * limit, color=MUTED, lw=0.8, ls=(0, (2, 3)))
    cx, cy = [], []
    for b in bins.itertuples():
        if not xmask(b):
            continue
        x0, x1 = tx(b.start), tx(b.end)
        xm = tx(b.mid) if isinstance(b.mid, str) and b.mid else x0
        ax2.fill_between([x0, x1], 0, b.n_link_pairs, color=MUTED, alpha=0.5, lw=0)
        ax2.plot([x0, x0], [0, b.n_link_pairs], color='white', lw=1.5)
        ax2.text(xm, b.n_link_pairs, f'{b.n_events} ev', ha='center', va='bottom', fontsize=7, color=MUTED)
        if b.bin == ref:
            ax.plot([x0, x1], [0, 0], color=INK, lw=1)
            ax.plot([xm], [0], 's', mfc='white', mec=INK, ms=6, zorder=4)
            cx.append(xm), cy.append(0.0)
            continue
        k = f'{b.bin} - {ref}'
        if k not in q.index or not np.isfinite(q.est[k]) or ('estimable_pt' in q and not bool(q.estimable_pt[k])):
            continue
        y, s = q.est[k], q.noise[k]
        ax.plot([x0, x1], [y, y], color=HUE, lw=1, alpha=0.5)
        ax.plot([xm, xm], [y - 2 * s, y + 2 * s], color=HUE, lw=0.8)
        ax.plot([xm, xm], [y - s, y + s], color=HUE, lw=2.6, solid_capstyle='round')
        ax.plot([xm], [y], 'o', color=HUE, mec='white', mew=1, ms=7, zorder=5)
        if curve is not None and k in curve.index:
            cx.append(xm), cy.append(curve[k])
    if curve is not None and len(cx) > 1:
        o = np.argsort(np.array(cx, dtype='float64') if not isinstance(cx[0], pd.Timestamp) else [c.value for c in cx])
        ax.plot(np.array(cx)[o], np.array(cy)[o], color=INK, lw=0.8, zorder=2)
    ax.grid(axis='y', color=BAND, lw=0.6)
    ax.tick_params(labelbottom=False)


for ir, region in enumerate(regions):
    mp = meta['main'][region]
    info = meta['regions'][region][mp]
    ref = info['ref'][0]
    bins = B[(B.region == region) & (B['product'] == mp)]
    q = S[(S.region == region) & S.main_product & (S.kind_ == 'series')].set_index('contrast')
    fl = S[(S.region == region) & S.main_product & (S.kind_ == 'floor')]
    fl = fl[fl.estimable_pt] if 'estimable_pt' in fl else fl
    if len(fl):                                         # the no-quake contrast whose size max(|est|, noise) is the median
        sz = np.fmax(fl.est.abs(), fl.noise).values
        kf = int(np.argsort(sz)[len(sz) // 2])
        floor, floor_name = float(sz[kf]), fl.contrast.values[kf].replace('floor: ', '')
    else:
        floor, floor_name = np.nan, ''
    mk = meta.get('main_kind', {}).get(region, 'ms')
    lc = 'limit_2sigma_' + mk
    limit = float(np.nanmedian(q[lc])) if lc in q and q[lc].notna().any() else np.nan
    Xmed = float(SY[(SY.region == region)].shape[0] and S[(S.region == region) & S.main_product].X_med_s.median()) if 'X_med_s' in S else np.nan
    curve = None
    if region == 'aftershock':
        c_ = SY[(SY.region == region) & (SY.kind == 'ms') & (SY.signal == 'syn_log') & (SY.model == 'fine')].set_index('contrast').response
        curve = c_[~c_.index.duplicated()]
    lim = float(np.clip(np.nanmax(np.r_[(q.est.abs() + 2 * q.noise).values, floor, limit if np.isfinite(limit) else 0]) * 1.1, 3, 60)) if len(q) else 10
    if mk == 'pct':
        lim = 2.0
    if mk == 'pct':
        Xmed = np.nan
    left = outer[ir, 0].subgridspec(2, 2 if region == 'aftershock' else 1, height_ratios=[3, 1], hspace=0.08, wspace=0.04,
                                    width_ratios=[3, 1] if region == 'aftershock' else None)
    if region == 'aftershock':
        parts = [(lambda t: np.maximum((pd.to_datetime(t) - T64) / pd.Timedelta('1D'), 0.05), lambda b: TS(b.start) < T70, 'days after the M6.4 (log)', (0.05, 716)),
                 (lambda t: np.clip((pd.to_datetime(t) - T70) / pd.Timedelta('1D'), 20, 800), lambda b: TS(b.start) >= T70, 'days after the M7.0 (log)', (20, 800))]
    else:
        t0, t1 = E[E.region == region].t.min() - pd.Timedelta('200D'), E[E.region == region].t.max() + pd.Timedelta('200D')
        parts = [(lambda t, t1=t1: pd.to_datetime(min(TS(t), TS(t1))) if isinstance(t, str) else pd.to_datetime(t), lambda b: True, 'year', (t0, t1))]
    axes = []
    for ip, (tx, xmask, xl, xlim) in enumerate(parts):
        ax = fig.add_subplot(left[0, ip], sharey=axes[0][0] if axes else None)
        ax2 = fig.add_subplot(left[1, ip], sharex=ax, sharey=axes[0][1] if axes else None)
        draw_series(ax, ax2, q, bins, ref, tx, xmask, Xmed, floor, limit, curve)
        if region == 'aftershock':
            ax.set_xscale('log')
            ticks = [0.1, 1, 10, 100] if not ip else [30, 100, 300]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{t:g}' for t in ticks])
            ax.minorticks_off()
        ax.set_xlim(*xlim)
        ax2.set_xlabel(xl)
        if ip:
            ax.tick_params(labelleft=False)
            ax2.tick_params(labelleft=False)
            ax.spines['left'].set_visible(False)
            ax2.spines['left'].set_visible(False)
            ax.text(0.0, 1.02, 'M7.0', transform=ax.transAxes, ha='center', va='bottom', fontsize=8, color=INK)
            ax.axvline(xlim[0], color=INK, lw=0.8, ls=(0, (4, 3)))
        else:
            ax.set_ylabel(f'S-P change common to stations, ms\n(relative to bin {ref})' if mk == 'ms' else
                          f'% Vp/Vs-equivalent at fixed Vp\nalong the S path in the fault zone (rel. to {ref})')
            ax2.set_ylabel('link pairs')
            ax.set_title(f'{TITLE.get(region, region)}  ·  product {mp}, {a.tag}', loc='left', color=INK, fontsize=10, pad=16)
            if region != 'aftershock':
                for t, name in EVENTS:
                    if xlim[0] < t < xlim[1]:
                        ax.axvline(t, color=INK, lw=0.8, ls=(0, (4, 3)))
                        ax2.axvline(t, color=INK, lw=0.8, ls=(0, (4, 3)))
                        ax.text(t, 1.02, name, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8, color=INK)
        axes.append((ax, ax2))
    axes[0][0].set_ylim(-lim, lim)
    axes[0][1].set_ylim(0, bins.n_link_pairs.max() * 1.35 + 1)
    if np.isfinite(Xmed) and Xmed > 0:
        sec = axes[-1][0].secondary_yaxis('right', functions=(lambda y, X=Xmed: y / 10 / X, lambda p, X=Xmed: p * 10 * X))
        sec.set_ylabel(f'% Vp/Vs-equivalent at fixed Vp\nover X = {Xmed:.2f} s in the box')
    note = []
    if np.isfinite(floor):
        note.append(f'grey band: one no-quake contrast ({floor_name}), max(|est|, noise) = ±{floor:.2g} {"ms" if mk == "ms" else "%"}')
    if np.isfinite(limit):
        note.append(f'dashed: 2σ detection limit ±{limit:.2g} {"ms" if mk == "ms" else "%"}')
    if curve is not None:
        note.append('thin line: −1 % log recovery as recovered')
    axes[0][0].text(0.01, 0.03, '\n'.join(note), transform=axes[0][0].transAxes, ha='left', va='bottom', color=MUTED, fontsize=7.5)
    # right: map, section, stations
    blk = meta['blocks'][region]
    right = outer[ir, 1].subgridspec(3, 1, hspace=0.85, height_ratios=[1, 1, 1.3])
    am, asx, ast = (fig.add_subplot(right[i]) for i in range(3))
    ev, lp = E[E.region == region], LP[LP.region == region]
    order = [l for l in info['labels'] if not l.startswith('_')]
    cmap = plt.get_cmap('Blues')
    col = {l: cmap(0.3 + 0.65 * i / max(len(order) - 1, 1)) for i, l in enumerate(order)}
    for r in lp.itertuples():
        am.plot([r.fx_i, r.fx_j], [r.fy_i, r.fy_j], color=MUTED, lw=0.3, alpha=0.5, zorder=1)
        asx.plot([r.fx_i, r.fx_j], [r.depth_i, r.depth_j], color=MUTED, lw=0.3, alpha=0.5, zorder=1)
    for l in order:
        e_ = ev[ev.bin == l]
        am.scatter(e_.fx, e_.fy, s=9, color=col[l], lw=0, zorder=2, label=l)
        asx.scatter(e_.fx, e_.depth, s=9, color=col[l], lw=0, zorder=2)
    (x0, x1), (y0, y1), (z0, z1) = blk['x'], blk['y'], blk['z']
    if region == 'faultcross':                         # sources lie south of the fault zone: show both boxes
        sb = dict(x=(5, 10.5), y=(-8.5, -3.5), z=(15, 22))
        am.plot([sb['x'][0], sb['x'][1], sb['x'][1], sb['x'][0], sb['x'][0]], [sb['y'][0]] * 2 + [sb['y'][1]] * 2 + [sb['y'][0]], color=MUTED, lw=0.8, ls='--')
        asx.plot([sb['x'][0], sb['x'][1], sb['x'][1], sb['x'][0], sb['x'][0]], [sb['z'][0]] * 2 + [sb['z'][1]] * 2 + [sb['z'][0]], color=MUTED, lw=0.8, ls='--')
        y0, z1 = min(y0, sb['y'][0]), max(z1, sb['z'][1])
    am.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=INK, lw=0.8)
    asx.plot([x0, x1, x1, x0, x0], [z0, z0, z1, z1, z0], color=INK, lw=0.8)
    for x_ in (am, asx):
        x_.set_aspect('equal')
        x_.set_xlim(x0 - 0.5, x1 + 0.5)
    am.set_ylim(y0 - 0.5, y1 + 0.5)
    asx.set_ylim(z1 + 0.5, z0 - 0.5)
    am.set_ylabel('across, km')
    asx.set_ylabel('depth, km')
    asx.set_xlabel('along fault, km')
    am.legend(ncol=min(len(order), 8), fontsize=6.5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), handletextpad=0.1, columnspacing=0.6)
    st = ST[ST.region == region].dropna(subset=['fx'])
    ast.scatter(st.fx, st.fy, s=4 + 60 * st.n_link_rows / max(st.n_link_rows.max(), 1), facecolor='none', edgecolor=INK, lw=0.7)
    for r in st.nlargest(6, 'n_link_rows').itertuples():
        ast.text(r.fx, r.fy, ' ' + r.sta.split('.')[1], fontsize=6.5, color=MUTED, va='center')
    ast.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=HUE, lw=1.2)
    ast.set_aspect('equal')
    ast.set_xlabel('along fault, km')
    ast.set_ylabel('across, km')
    ast.set_title('stations (size = link rows) and the region box', loc='left', fontsize=8, color=MUTED)

fig.text(0.01, 0.995, 'DRAFT — S-P change common to the stations, sources inside each region. Equals a Vp/Vs change in the box only if '
         '(i) the change lies in the box, (ii) Vp did not change, (iii) no shallow change is shared by the stations.', va='top', color=INK, fontsize=9.5)
out = a.out or f'{ROOT}/figures/fd_vpvs_timeseries_{a.tag}.png'
fig.savefig(out, dpi=130, bbox_inches='tight')
print(out)
