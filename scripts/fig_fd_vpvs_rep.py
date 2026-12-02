#!/usr/bin/env python3
"""DRAFT figure for scripts/sci_fd_vpvs_rep.py: repeater-only S-P time-lapse on the Ferndale fault, 2022-26.

Message: with repeating-family pairs only, the S-P time common to the stations decreases with log time since the
M6.4 by about 1.5 ms per decade; the panels show the support and the checks next to the region-1 candidate.
  (a) map and section (fault coordinates, true scale): events of the repeating families used, coloured by family,
      the on-fault box and the 2022 slip box.
  (b) slope per decade of time since the M6.4 (ms; top axis % Vp/Vs-equivalent over the median S time in the on-fault
      box) for the products and checks, ± 1 sigma (thick) and 2 sigma (thin); grey = ± 2 sd of the shuffled-time null;
      open symbols = the region-1 (all aftershock pairs) values for comparison.
  (c) time bins relative to 90-365 d (ms), main product, with the fitted slope; M7.0 line.
Reads data/sci/ferndale_vpvs_rep/rep_*.csv and data/sci/ferndale_vpvs_ts/ts_v2_ccpos_f_slope.csv, ts_v2hn_mainpos_results.csv.
Writes figures/fd_vpvs_rep.png.  Usage: ~/anaconda3/envs/lfe/bin/python -I scripts/fig_fd_vpvs_rep.py
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import matplotlib.transforms as mtr                                   # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_insitu_cc as IS                                        # noqa: E402

TS = pd.Timestamp
T64, T70 = TS('2022-12-20 10:34'), TS('2024-12-05 18:44')
D = f'{ROOT}/data/sci/ferndale_vpvs_rep'
INK, MUTED, BAND, HUE = '#1f2328', '#6b7280', '#e5e7eb', '#1f5fa8'
MS_PER_PCT = 13.5                                                    # 1 % over 1.35 s (median S time in the on-fault box, rep log)
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
S = pd.read_csv(f'{D}/rep_results.csv')
Sh = pd.read_csv(f'{D}/rep_shuffle.csv')
B = pd.read_csv(f'{D}/rep_bins.csv')
P = pd.read_csv(f'{D}/rep_pairs.csv', parse_dates=['ti', 'tj'])
Rf = pd.read_csv(f'{D}/rep_reference.csv')
xy = IS.fault_xy()
R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv').set_index('id')
R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)

fig = plt.figure(figsize=(15, 9.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.45, wspace=0.75)
ga = gs[0, 0].subgridspec(2, 1, hspace=0.45)
am, asx = fig.add_subplot(ga[0]), fig.add_subplot(ga[1])
ev = pd.DataFrame(dict(evid=np.r_[P.evid_i, P.evid_j], fam=np.r_[P.fam, P.fam])).drop_duplicates('evid').join(R[['fx', 'fy', 'depth']], on='evid')
cm = plt.get_cmap('tab20')
fams = ev.groupby('fam').fx.mean().sort_values()
col = {f: cm(i % 20) for i, f in enumerate(fams.index)}
for ax, yc in ((am, 'fy'), (asx, 'depth')):
    ax.scatter(R.fx, R[yc], s=2, color='#e5e7eb', lw=0, zorder=0)
    ax.scatter(ev.fx, ev[yc], s=10, c=[col[f] for f in ev.fam], lw=0, zorder=2)
am.plot([-10, 35, 35, -10, -10], [-3, -3, 3, 3, -3], color=INK, lw=0.8, ls='--')
am.plot([0, 16, 16, 0, 0], [-2, -2, 2, 2, -2], color=INK, lw=1.2)
asx.plot([-10, 35, 35, -10, -10], [12, 12, 28, 28, 12], color=INK, lw=0.8, ls='--')
asx.plot([0, 16, 16, 0, 0], [14, 14, 22, 22, 14], color=INK, lw=1.2)
for ax in (am, asx):
    ax.set_xlim(-12, 37)
    ax.set_aspect('equal')
am.set_ylim(-8, 8)
asx.set_ylim(30, 8)
am.set_ylabel('across, km')
asx.set_ylabel('depth, km')
asx.set_xlabel('along the M6.4 fault, km')
am.set_title(f'(a) {P.fam.nunique()} repeating families, {len(ev)} events, {len(P)} pairs after the M6.4\n    (colour = family; dashed = on-fault box, '
             'solid = 2022 slip box)', loc='left', fontsize=9.5)

# (b) slopes
ab = fig.add_subplot(gs[:, 1])
m0 = S[(S.name == 'main') & (S['product'] == 'hn_NE_major') & (S.famset == 'fixed_90')].iloc[0]
rows = [('main: fixed_90 families, co-located, prior 0.03 km', m0, HUE)]
pick = [('main', 'hn_NE_strict', 'fixed_90', 'strict response eras'), ('main', 'NE_noHN', 'fixed_90', 'strong motion left out'),
        ('main', 'main_sameera_cc07', 'fixed_90', 'same era, N-E agreement (cc0.7)'), ('main', 'main_sameera_cc08', 'fixed_90', 'same era, cc0.8'),
        ('main', 'hn_NE_major', 'fixed_95', 'fixed_95 families'), ('main', 'hn_NE_major', 'allM', 'allM families'),
        ('catalogue reference, prior 0.1 km', 'hn_NE_major', 'fixed_90', 'catalogue positions, prior 0.1 km'),
        ('position free, >= 5 stations', 'hn_NE_major', 'fixed_90', 'position free'),
        ('magnitude-difference term', 'hn_NE_major', 'fixed_90', 'with a magnitude term'),
        ('log + linear time (log term; Y = ms per year)', 'hn_NE_major', 'fixed_90', 'with a linear-time term'),
        ('before the M7.0 only', 'hn_NE_major', 'fixed_90', 'before the M7.0 only'),
        ('east (family x >= 8 km)', 'hn_NE_major', 'fixed_90', 'east half (x >= 8 km)'), ('west (family x < 8 km)', 'hn_NE_major', 'fixed_90', 'west half'),
        ('without the Fortuna-end families (x >= 25 km)', 'hn_NE_major', 'fixed_90', 'without the families at x >= 25 km'),
        ('later event east of the earlier', 'hn_NE_major', 'fixed_90', 'later event east of the earlier'),
        ('later event west of the earlier', 'hn_NE_major', 'fixed_90', 'later event west of the earlier'),
        ('earlier event in the first 3 d, later after 30 d', 'hn_NE_major', 'fixed_90', 'pairs first 3 d -> after 30 d'),
        ('both events after 30 d', 'hn_NE_major', 'fixed_90', 'both events after 30 d'),
        ('stations far (> 25 km)', 'hn_NE_major', 'fixed_90', 'stations > 25 km only')]
for n_, p_, f_, lab in pick:
    q = S[(S.name == n_) & (S['product'] == p_) & (S.famset == f_)]
    if len(q):
        rows.append((lab, q.iloc[0], INK))
sh = Sh[Sh['product'] == 'hn_NE_major'].L_est.std()
ab.axvspan(-2 * sh, 2 * sh, color=BAND, zorder=0)
ab.axvline(0, color=MUTED, lw=0.6)
y = len(rows) + 3
labels, ys = [], []
vt = mtr.blended_transform_factory(ab.transAxes, ab.transData)     # value labels in a column right of the axes
for lab, r, c in rows:
    s = r.L_noise if np.isfinite(r.L_noise) else r.L_sd
    ab.plot([r.L_est - 2 * s, r.L_est + 2 * s], [y, y], color=c, lw=0.8)
    ab.plot([r.L_est - s, r.L_est + s], [y, y], color=c, lw=3, solid_capstyle='round')
    ab.plot([r.L_est], [y], 'o', color=c, mec='white', ms=7, zorder=5)
    ab.text(1.02, y, f'{r.L_est:+.2f} ± {s:.2f}  ({int(r.n_pairs)} pairs)', va='center', ha='left', fontsize=7, color=MUTED, transform=vt)
    labels.append(lab)
    ys.append(y)
    y -= 1
# region-1 values (all aftershock pairs)
try:
    sl = pd.read_csv(f'{ROOT}/data/sci/ferndale_vpvs_ts/ts_v2_ccpos_f_slope.csv')
    sl = sl[(sl.variant == 'main') & (sl.kind == 'ms') & sl.contrast.str.startswith('slope')].set_index('product')
    rh = pd.read_csv(f'{ROOT}/data/sci/ferndale_vpvs_ts/ts_v2hn_mainpos_results.csv')
    rh = rh[(rh.variant == 'slope:all stations') & (rh['product'] == 'wide+hn') & (rh.kind == 'ms') & rh.contrast.str.startswith('slope')]
    reg = [('region 1, all aftershock pairs: wide', sl.est['wide'], sl.noise['wide']), ('region 1: strict selection (cc08)', sl.est['cc08'], sl.noise['cc08'])]
    if len(rh):
        reg.append(('region 1: wide + strong motion, all stations', rh.est.iloc[0], rh.sd.iloc[0]))
    y -= 0.5
    for lab, e, s in reg:
        ab.plot([e - 2 * s, e + 2 * s], [y, y], color=MUTED, lw=0.8)
        ab.plot([e - s, e + s], [y, y], color=MUTED, lw=3, solid_capstyle='round')
        ab.plot([e], [y], 'o', mfc='white', mec=MUTED, ms=7, zorder=5)
        ab.text(1.02, y, f'{e:+.2f} ± {s:.2f}', va='center', ha='left', fontsize=7, color=MUTED, transform=vt)
        labels.append(lab)
        ys.append(y)
        y -= 1
except FileNotFoundError:
    pass
rl = Rf[(Rf['product'] == 'hn_NE_major') & (Rf.kind == 'ref68lin')]
if len(rl):                                                          # no-quake check: a linear trend in ms per year, not on this axis
    r = rl.iloc[0]
    ab.text(0.0, -0.13, f'No-quake check, 2014-21 (after the 2014 M6.8), same-family pairs beside the fault: linear trend {r.L_est:+.1f} ± {r.L_sd:.1f} ms/yr '
            f'({int(r.n_pairs)} pairs; not resolved). Pseudo-origins: no power (no early pairs without an aftershock sequence).',
            transform=ab.transAxes, fontsize=7.5, color=INK)
ab.set_yticks(ys)
ab.set_yticklabels(labels, fontsize=7.5)
ab.set_xlim(-6, 6)
ab.set_ylim(min(ys) - 1, max(ys) + 1)
ab.set_xlabel('S-P change common to the stations, ms per decade of time since the M6.4\n(negative = S-P larger early = velocity reduction at the M6.4 healing with log time)')
top = ab.secondary_xaxis('top', functions=(lambda v: v / MS_PER_PCT, lambda p: p * MS_PER_PCT))
top.set_xlabel('% Vp/Vs-equivalent per decade, if the change is in the on-fault box (fixed Vp)')
ab.tick_params(axis='y', length=0)
ab.spines['left'].set_visible(False)
ab.set_title(f'(b) Repeater pairs: {m0.L_est:+.2f} ± {m0.L_noise:.2f} ms per decade (1σ = max of event bootstrap and station jackknife);\n'
             f'    grey = ±2 sd of the shuffled-time null ({sh:.2f}); open symbols: region 1 (all aftershock pairs)', loc='left', fontsize=9.5)

# (c) bins
ac = fig.add_subplot(gs[1, 0])
b = B[B['product'] == 'hn_NE_major'].set_index('contrast')
mids = {'A': 0.5, 'B': 9.0, 'D': 55, 'E': 190, 'F': 540, 'H': 960, 'I': 1300}
ac.axhline(0, color=MUTED, lw=0.6)
ac.plot([mids['E']], [0], 's', mfc='white', mec=INK, ms=6, zorder=5)
for k, x in mids.items():
    c = f'{k} - E'
    if c in b.index and bool(b.estimable[c]) and b.n_link_pairs[c] >= 3:
        e, s = b.est_ms[c], b.noise_ms[c]
        ac.plot([x, x], [e - 2 * s, e + 2 * s], color=HUE, lw=0.8)
        ac.plot([x, x], [e - s, e + s], color=HUE, lw=2.8, solid_capstyle='round')
        ac.plot([x], [e], 'o', color=HUE, mec='white', ms=7, zorder=5)
        ac.text(x, e + 2 * s + 0.5, f'{int(b.n_link_pairs[c])}', ha='center', fontsize=7, color=MUTED)
tt = np.logspace(-1.3, np.log10(716), 40)
ac.plot(tt, m0.L_est * (np.log10(tt) - np.log10(mids['E'])), color=INK, lw=1, ls='--')
ac.axvline(716.3, color=INK, lw=0.8, ls=(0, (4, 3)))
ac.text(716.3, 1.01, 'M7.0', transform=ac.get_xaxis_transform(), ha='center', fontsize=8)
ac.set_xscale('log')
ac.set_xticks([0.1, 1, 10, 100, 1000])
ac.set_xticklabels(['0.1', '1', '10', '100', '1000'])
ac.set_xlim(0.05, 2000)
ac.set_ylim(-15, 15)
ac.set_xlabel('days after the M6.4 (log)')
ac.set_ylabel('S-P change common to the stations, ms\n(relative to 90-365 d; repeater pairs)')
sec = ac.secondary_yaxis('right', functions=(lambda v: v / MS_PER_PCT, lambda p: p * MS_PER_PCT))
sec.set_ylabel('%')
ac.set_title('(c) Time bins (± 1σ = max of bootstrap and jackknife; numbers = link pairs; A = 0-3 d);\n    dashed = the fitted slope', loc='left', fontsize=9.5)
fig.suptitle(f'After the 2022 M6.4, repeating earthquakes on the fault show a decrease of the station-common S-P with log time, {-m0.L_est:.1f} ± {m0.L_noise:.1f} ms '
             f'per decade\n({-m0.L_est / m0.L_noise:.1f}σ, {int(m0.n_pairs)} pairs, {P.fam.nunique()} families): the sign of a coseismic velocity reduction that heals '
             f'(~{-m0.L_est * 3.2 / MS_PER_PCT:.2f} % Vp/Vs or ~{-m0.L_est * 3.2 / (0.44 * MS_PER_PCT):.1f} % equal Vp, Vs between day 1 and year 4,\n'
             f'if the change lies along the {MS_PER_PCT / 10:.2f} s of S path near the sources).'
             '', x=0.01, ha='left', fontsize=11, y=1.02)
fig.text(0.01, -0.035, 'Synthetic: a +1 % Vp/Vs excess at 1 d decaying to 0 at 1000 d reads about -5 ms/decade. Repeater pairs are the migration-free subset '
         'of the region-1 rows. Station distance: per-station slope vs distance -0.39 ± 0.22 ms/decade per 10 km; stations > 25 km alone -1.37 ± 0.73 ms/decade.',
         fontsize=8, color=MUTED)
fig.text(0.01, -0.055, 'Unresolved: location along the path (fault zone or a shallow layer shared by the stations); Vp against Vs; carried mainly by the early-to-late '
         'links and the Fortuna-end families; no no-quake calibration at the 1 ms/decade level (2014-21 check under panel b).',
         fontsize=8, color=MUTED)
out = f'{ROOT}/figures/fd_vpvs_rep.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print(out)
