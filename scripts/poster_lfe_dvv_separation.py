#!/usr/bin/env python
"""(2026-12-01, user: 'make a high quality image of the LFE dv/v separation')
Poster version of figures/ducellier_srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200.png: the 27x27 Shelly LFE-family
source/receiver separation of coda dv/v (S+3..S+7 s, aligned on S, 60-day bins, no breaks, lambda 30; NOTES 2026-11-26/27):
  d(family j, station k, t) = C(t) + s_j(t) + r_k(t)
  C   common change (all families and stations), +-2 sigma = max(Monte Carlo, jackknife) as the original figure
  s_j deep (source-side) term per family, r_k shallow (receiver-side) term per station
Data (no recomputation): data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/{common,source_series,
receiver_series,source_terms,receiver_terms}.csv. Trend colours = trend / trend_err (red = slowing, as the other poster maps).
Output poster/lfe_dvv_separation.{pdf,png}.  Usage: python -I scripts/poster_lfe_dvv_separation.py"""
import sys

import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

PF.style()
D = f'{R0}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200'
C = pd.read_csv(f'{D}/common.csv', parse_dates=['date'])
S = pd.read_csv(f'{D}/source_series.csv', parse_dates=['date']).set_index('date')
Rr = pd.read_csv(f'{D}/receiver_series.csv', parse_dates=['date']).set_index('date')
ST = pd.read_csv(f'{D}/source_terms.csv', dtype={'fam': str})
RT = pd.read_csv(f'{D}/receiver_terms.csv')
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
# data masks: a term is drawn only in bins where that family / station has measurements (as the original figure), from the input
# files of this run (swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_<STA>.csv; same filters: finite, |dv/v| < 1.9 %, >= 5 per pair)
import glob, re  # noqa: E402
cnt_f, cnt_s = {}, {}
for f in glob.glob(f'{R0}/data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv'):
    m = re.search(r'shelly(\d+)_.*_tau3-7_([A-Z0-9]+)\.csv$', f)
    if not m:
        continue
    fam, sta = m.groups()
    if fam not in S.columns or sta not in Rr.columns:
        continue
    q = pd.read_csv(f, parse_dates=['date'], usecols=['date', 'dvv_joint_pct', 'err_joint_pct'])
    q = q[np.isfinite(q.dvv_joint_pct) & np.isfinite(q.err_joint_pct) & (q.dvv_joint_pct.abs() < 1.9)]
    if len(q) < 5:
        continue
    for dct, key in ((cnt_f, fam), (cnt_s, sta)):
        dct.setdefault(key, set()).update(q.date)
MS = pd.DataFrame({c: S.index.isin(sorted(cnt_f.get(c, ()))) for c in S.columns}, index=S.index)
MR = pd.DataFrame({c: Rr.index.isin(sorted(cnt_s.get(c, ()))) for c in Rr.columns}, index=Rr.index)
chk_f = (MS.sum() - ST.set_index('fam').nbins.reindex(MS.columns)).abs().max(); chk_s = (MR.sum() - RT.set_index('sta').nbins.reindex(MR.columns)).abs().max()
print(f'mask check (bins with data vs the run tables): families max diff {chk_f}, stations max diff {chk_s}')
QK = [('2021 M6.2', '2021-12-20'), ('2022 M6.4', '2022-12-20'), ('2024 M7.0', '2024-12-05')]
DEEP, SHAL, INK = '#5e3c99', '#b35806', PF.INK

fig = plt.figure(figsize=(21, 13))
gs = fig.add_gridspec(3, 2, width_ratios=[2.35, 1.0], height_ratios=[1.0, 1.0, 1.0], wspace=0.14, hspace=0.16,
                      left=0.06, right=0.985, top=0.90, bottom=0.07)
ax = [fig.add_subplot(gs[i, 0]) for i in range(3)]
for a in ax[1:]:
    a.sharex(ax[0])
am = fig.add_subplot(gs[:2, 1]); az = fig.add_subplot(gs[2, 1])

# (a) common
err = 2 * np.maximum(C.C_err_mc, C.C_err_jk)
ax[0].fill_between(C.date, C.C - err, C.C + err, color='#c9c9c9', lw=0, zorder=1, label='± 2σ')
ax[0].plot(C.date, C.C, '-o', color=INK, lw=2.0, ms=4, zorder=3, label='common change C(t)')
ax[0].set_ylabel('dv/v (%)')
ax[0].set_title('Common to all LFE families and stations', loc='left', fontsize=18, fontweight='bold')
ax[0].legend(loc='lower left', fontsize=13, ncol=2)
# (b) deep, (c) shallow: same y-axis so the spreads compare directly
for a, X, M_, col, ttl in ((ax[1], S, MS, DEEP, f'Deep: one term per LFE family ({S.shape[1]} families, 22–29 km)'),
                       (ax[2], Rr, MR, SHAL, f'Shallow: one term per station ({Rr.shape[1]} stations)')):
    for c in X.columns:
        a.plot(X.index, X[c].where(M_[c]), '-', color=col, lw=1.1, alpha=0.55, zorder=2)
    a.set_ylabel('dv/v (%)')
    rms = np.nanmedian(np.sqrt(np.nanmean(X.where(M_).values ** 2, axis=0)))
    a.set_title(ttl, loc='left', fontsize=18, fontweight='bold', color=col)
    a.text(0.995, 0.04, f'median rms {rms:.3f} %', transform=a.transAxes, ha='right', va='bottom', fontsize=14, color=col,
           fontweight='bold', bbox=dict(fc='white', ec='none', alpha=0.85, pad=2))
    a.set_ylim(-0.25, 0.15)
ax[0].set_ylim(-0.30, 0.20)
for i, a in enumerate(ax):
    a.axhline(0, color=INK, lw=0.8, zorder=1)
    for nm, t in QK:
        a.axvline(pd.Timestamp(t), color=PF.STAR if False else '#c0392b', ls=(0, (4, 2)), lw=1.3, zorder=1)
        if i == 0:
            a.text(pd.Timestamp(t) + pd.Timedelta(days=-40 if nm.startswith('2021') else 40), 0.205, nm, rotation=0,
                   ha='right' if nm.startswith('2021') else 'left', va='bottom', fontsize=13, color='#c0392b')
    a.grid(axis='y', color='#e6e6e6', lw=0.8)
    a.spines[['top', 'right']].set_visible(False)
    a.xaxis.set_major_locator(mdates.YearLocator(2)); a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    if i < 2:
        plt.setp(a.get_xticklabels(), visible=False)
    a.text(-0.06, 1.02, '(' + 'abc'[i] + ')', transform=a.transAxes, fontsize=19, fontweight='bold', va='bottom')
ax[0].set_xlim(pd.Timestamp('2008-01-01'), pd.Timestamp('2026-09-01'))

# (d) station map, (e) LFE-family zoom: trend of each term / its error
cmap = plt.get_cmap('RdBu'); norm = plt.Normalize(-3, 3)
zr = RT.trend / RT.trend_err; zs = ST.trend / ST.trend_err
for a in (am, az):
    for _, g in coast.groupby('seg'):
        a.plot(g.lon, g.lat, '-', color=PF.COAST, lw=1.0, zorder=1)
am.scatter(RT.lon, RT.lat, c=zr, cmap=cmap, norm=norm, marker='^', s=230, edgecolor=INK, lw=1.0, zorder=4)
for r in RT.itertuples():
    am.annotate(r.sta, (r.lon, r.lat), xytext=(7, 4), textcoords='offset points', fontsize=10.5, color='#333333', zorder=5)
Z = (-123.76, -123.50, 40.015, 40.105)
am.add_patch(plt.Rectangle((Z[0], Z[2]), Z[1] - Z[0], Z[3] - Z[2], fill=False, ec=DEEP, lw=2.0, zorder=3))
am.text(Z[0], Z[2] - 0.02, 'LFE families (e)', color=DEEP, fontsize=12, fontweight='bold', va='top')
am.set_xlim(-124.45, -122.85); am.set_ylim(39.42, 40.68); am.set_aspect(1 / np.cos(np.radians(40.05)))
am.xaxis.set_major_formatter(lambda x, p: f'{-x:.1f}°W'); am.yaxis.set_major_formatter(lambda y, p: f'{y:.1f}°N')
am.set_xticks([-124.2, -123.6, -123.0]); am.set_yticks([39.5, 40.0, 40.5]); am.tick_params(labelsize=12)
am.set_title('Trend of each shallow (station) term', loc='left', fontsize=16, fontweight='bold', color=SHAL)
am.text(-0.02, 1.02, '(d)', transform=am.transAxes, fontsize=19, fontweight='bold', va='bottom', ha='right')
az.scatter(ST.lon, ST.lat, c=zs, cmap=cmap, norm=norm, marker='*', s=520, edgecolor=INK, lw=0.9, zorder=6)
az.set_xlim(Z[0], Z[1]); az.set_ylim(Z[2], Z[3]); az.set_aspect(1 / np.cos(np.radians(40.06)))
az.xaxis.set_major_formatter(lambda x, p: f'{-x:.2f}°W'); az.yaxis.set_major_formatter(lambda y, p: f'{y:.2f}°N')
az.set_xticks([-123.7, -123.6]); az.set_yticks([40.03, 40.06, 40.09]); az.tick_params(labelsize=12)
az.set_title('Trend of each deep (family) term, 22–29 km', loc='left', fontsize=16, fontweight='bold', color=DEEP)
az.text(-0.02, 1.02, '(e)', transform=az.transAxes, fontsize=19, fontweight='bold', va='bottom', ha='right')
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=[am, az], orientation='horizontal', fraction=0.035, pad=0.06,
                  aspect=25, extend='both')
cb.set_label('trend / its error   (red = slowing)', fontsize=14); cb.ax.tick_params(labelsize=12)

fig.suptitle('LFE coda dv/v separated into common, deep and shallow parts', fontsize=28, fontweight='bold', y=0.985)
fig.text(0.5, 0.935, '25 LFE families × 26 stations, coda S+3 to S+7 s, 60-day bins, 2008–2026.  '
         'dv/v(family, station, t) = common(t) + deep(family, t) + shallow(station, t).  Dashed = earthquakes.',
         ha='center', va='center', fontsize=14.5, color=PF.MUTED)
PF.save(fig, 'lfe_dvv_separation')
