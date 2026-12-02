#!/usr/bin/env python
"""(2026-12-01, user: 'show me the dv/v curves for this period, there may be better curves')
All dv/v products around the 2014 Fortuna episode (2013-09-01..2015-03-01), same recipe as fig_paper_fortuna2014.py --nomodel:
n-day backward stacks (1-day step) from scripts/dvv_cache.py; LP/IS pair level (production selection, stack cc >= 0.3, mean over comps),
SC station level; fixed sets = entities with >= 70 % of days in the window and >= 50 % of the reference window 2013-09-01..2014-02-27;
each referenced to its reference mean; near = pair midpoint / station <= 30 km from the swarm (40.586 N 124.086 W), far = the rest;
daily median, shown where >= 50 % of the set has a value.  Bottom line per panel: near-minus-far change from the 10 days before the
swarm start (2014-02-20..03-01) to 2014-03-10..03-31 (descriptive only, no null test here).
Output figures/fortuna2014_dvv_all_n{10,30}.png.  Usage: python -I scripts/fig_fortuna2014_dvv_all.py [10|30]"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import dvv_cache as DC  # noqa: E402
import paperfig as P  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
FOR = (40.586, -124.086)
T1, T2 = pd.Timestamp('2013-09-01'), pd.Timestamp('2015-03-01')
REF = (pd.Timestamp('2013-09-01'), pd.Timestamp('2014-02-27'))
SW0, Q68 = pd.Timestamp('2014-03-02'), pd.Timestamp('2014-03-10')
TREM = [(pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-20')), (pd.Timestamp('2014-02-25'), pd.Timestamp('2014-03-02'))]
PRE, POST = (pd.Timestamp('2014-02-20'), pd.Timestamp('2014-03-01')), (pd.Timestamp('2014-03-10'), pd.Timestamp('2014-03-31'))
kx = 111.195 * np.cos(np.radians(40.6))
km = lambda la, lo: np.hypot((np.asarray(lo) - FOR[1]) * kx, (np.asarray(la) - FOR[0]) * 111.195)
VER, GREY = '#D55E00', '#6e6e6e'
PRODS = [('LP', b) for b in DC.LPB] + [('IS', b) for b in DC.ISB] + [('SC', b) for b in DC.SCB]
NAME = {'LP': 'pairs, long-period', 'IS': 'pairs, short-period', 'SC': 'single station'}

w = (DC.idx >= T1) & (DC.idx <= T2); r = (DC.idx >= REF[0]) & (DC.idx <= REF[1]); t = DC.idx[w]
mpre = (t >= PRE[0]) & (t <= PRE[1]); mpost = (t >= POST[0]) & (t <= POST[1])
P.style()
fig, axs = plt.subplots(5, 3, figsize=(P.COL2 * 1.5, 230 * P.MM), sharex=True)
cache = {}
rows = []
for k, (meth, band) in enumerate(PRODS):
    a = axs.flat[[0, 3, 6, 1, 4, 7, 10, 13, 2, 5, 8, 11, 14][k]]        # columns: LP | IS | SC
    if meth not in cache:
        cache[meth] = DC.load(N, meth)
    X, meta = DC.pairs(cache[meth], band, ccmin=0.3 if meth != 'SC' else None)
    ok = (np.isfinite(X[:, w]).mean(1) >= 0.7) & (np.isfinite(X[:, r]).mean(1) >= 0.5)
    X, meta = X[ok], meta[ok].reset_index(drop=True)
    with np.errstate(all='ignore'):
        X = X - np.nanmean(X[:, r], axis=1, keepdims=True)
    near = km(meta.lat.values, meta.lon.values) <= 30
    ser = {}
    for nm, m in (('near', near), ('far', ~near)):
        Y = X[m][:, w]
        with np.errstate(all='ignore'):
            med = np.nanmedian(Y, axis=0) if len(Y) else np.full(w.sum(), np.nan)
        if len(Y):
            med[np.isfinite(Y).mean(0) < 0.5] = np.nan
        ser[nm] = med
    for x0, x1 in TREM:
        a.axvspan(x0, x1, color='#009E73', alpha=0.12, lw=0)
    a.axvline(SW0, color='#5e3c99', lw=0.8, ls=':'); a.axvline(Q68, color=P.RED, lw=0.8, ls='--')
    a.axhline(0, color=P.INK, lw=0.4)
    a.plot(t, ser['far'], color=GREY, lw=0.8, label=f'{(~near).sum()} far')
    a.plot(t, ser['near'], color=VER, lw=1.0, label=f'{near.sum()} ≤ 30 km')
    with np.errstate(all='ignore'):
        dn = np.nanmean(ser['near'][mpost]) - np.nanmean(ser['near'][mpre])
        df = np.nanmean(ser['far'][mpost]) - np.nanmean(ser['far'][mpre])
        nsd = np.nanstd(np.diff(ser['near'][~(t >= PRE[0])][::N]))            # rough scatter of N-day changes before the swarm
    rows.append(dict(method=meth, band=band, n_near=int(near.sum()), n_far=int((~near).sum()), d_near=dn, d_far=df, near_minus_far=dn - df,
                     near_sd_Nday=nsd))
    a.set_title(f'{NAME[meth]} {band.replace("Hz", "")} Hz', loc='left', fontsize=7.5, fontweight='bold')
    a.text(0.99, 0.04, f'near−far change at swarm {dn - df:+.3f} %   (near {N}-d scatter {nsd:.3f})', transform=a.transAxes,
           ha='right', va='bottom', fontsize=6, color=P.INK, bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5))
    a.legend(loc='upper left', ncol=2, fontsize=6)
    yl = np.nanpercentile(np.abs(np.r_[ser['near'], ser['far']]), 99.5) if np.isfinite(ser['near']).any() else 0.1
    a.set_ylim(-1.25 * yl, 1.25 * yl)
    a.set_ylabel('dv/v (%)', labelpad=1)
for a in axs[-1]:
    a.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %Y'))
# unused slots: LP has 3 bands -> rows 3-4 of column 0 empty
for i in (9, 12):
    axs.flat[i].set_visible(False)
axs.flat[6].tick_params(labelbottom=True)
axs.flat[6].xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %Y'))
fig.suptitle(f'2014 Fortuna episode: all dv/v products, {N}-day backward stack (1-day step); orange = ≤ 30 km from the swarm, grey = farther.  '
             'Green = tremor, dotted = swarm start, dashed = M6.8', fontsize=7.5, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=0.6, w_pad=0.8)
out = f'{R}/figures/fortuna2014_dvv_all_n{N}.png'
fig.savefig(out, dpi=200, facecolor='white'); print(out)
pd.set_option('display.width', 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
