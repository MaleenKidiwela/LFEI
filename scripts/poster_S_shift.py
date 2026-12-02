#!/usr/bin/env python
"""(2026-12-01, user: 'final poster figure is the S shift from the correlation function ... use the updated figures in the S-shift artifact
separating borehole and surface', https://claude.ai/artifact/VRpn1rEVETnUH3Hpy6wj5y step 12)
Data = the latest S-timing product (scripts/sci_Stiming_shortperiod.py -> data/sci/ducellier/timelapse_Sall/diffs.csv, windows.csv,
drift.csv): all-channel direct-S lags on the v2 60-day stacks (S-0.5..S+2.5 s window, cross-correlation with the all-time stack, +-0.2 s
search, + = later), per-station timing drift removed (fitted away from +-1 yr of the quakes; KMR, KMPB only significant surface drifts),
differences per family-bin between station groups (catalogue time cancels), mean over families. Plotted: drift-corrected ('lag_dc')
6-month means over the 60-day bins +- 2 SE, as the artifact figure Stiming_shortperiod_diffs.png. Groups: boreholes = 8 PB; short-period
NC surface (KBN, KBS, KCR, KCS, KFP, KIP, KJJ, KKP, KLR, KPR, KSM); KMR + KMPB; other surface (BK, NC broadband, from 2019).
Quake steps: mean of the 60-day bins 0-240 d after minus 365 d before. 2016: window means from windows.csv (wet 2015-12..2016-05 minus
drought 2013-07..2015-09). Panels (a), (b) are sketches.
Output poster/S_shift_borehole_surface.{pdf,png}.  Usage: python -I scripts/poster_S_shift.py"""
import sys
import textwrap

import numpy as np
import pandas as pd

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

PF.style()
TS = f'{R0}/data/sci/ducellier/timelapse_Sall'
D = pd.read_csv(f'{TS}/diffs.csv', parse_dates=['date']); D = D[D.kind == 'lag_dc']
W = pd.read_csv(f'{TS}/windows.csv'); W = W[W.kind == 'lag_dc'].set_index(['pair', 'window'])
DR = pd.read_csv(f'{TS}/drift.csv').set_index('sta')
Q = [('2021 M6.2', pd.Timestamp('2021-12-20 20:10')), ('2022 M6.4', pd.Timestamp('2022-12-20 10:34')), ('2024 M7.0', pd.Timestamp('2024-12-05 18:44'))]
PAIRS = [('BORE-SP', 'boreholes minus short-period NC surface stations (11)'), ('BORE-FIX', 'boreholes minus KMR + KMPB'),
         ('BORE-OTHER', 'boreholes minus other surface stations (BK, NC broadband; from 2019)')]


def half(g):                                   # 6-month means of the 60-day bins (as sci_Stiming_shortperiod.py)
    h = pd.to_datetime(g.date.dt.year.astype(str) + np.where(g.date.dt.month <= 6, '-04-01', '-10-01'))
    return g.assign(h=h).groupby('h')['mean'].agg(['mean', 'sem', 'size'])


def step(g, q):
    pre = g[(g.date < q) & (g.date > q - pd.Timedelta(days=365))]['mean']; post = g[(g.date >= q) & (g.date < q + pd.Timedelta(days=240))]['mean']
    return post.mean() - pre.mean(), np.sqrt(pre.var() / len(pre) + post.var() / len(post))


def wet(pair):
    a = W.loc[(pair, 'wet 2015-12..2016-05')]; b = W.loc[(pair, 'drought 2013-07..2015-09')]
    return a.mean_ms - b.mean_ms, np.hypot(a.se_ms, b.se_ms)


# S shift vs catalogue time per station group (user 2026-12-01: 'it showed that the S shift drop is from the boreholes'; artifact step 03
# view, rebuilt on the timelapse_Sall product with the same per-station drift correction as sci_Stiming_shortperiod.py)
import glob, re  # noqa: E402
SPS = {'KBN', 'KBS', 'KCR', 'KCS', 'KFP', 'KIP', 'KJJ', 'KKP', 'KLR', 'KPR', 'KSM'}
rows = []
for f in glob.glob(f'{TS}/swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv'):
    m = re.search(r'shelly(\d+)_.*tau3-7_([A-Z0-9]+)\.csv$', f)
    if not m:
        continue
    Dx = pd.read_csv(f, parse_dates=['date']); Dx['date'] = Dx.date.dt.normalize(); Dx = Dx.set_index('date')
    cs = [c for c in Dx.columns if c.endswith('_Sshift_ms')]
    if not cs:
        continue
    L = Dx[cs].where(Dx[cs].abs() < 190); L = L - L.median(); v = L.median(axis=1).dropna()
    rows += [(int(m.group(1)), m.group(2), d, x) for d, x in v.items()]
A = pd.DataFrame(rows, columns=['fam', 'key', 'date', 'lag'])
A['sta'] = np.where(A.key.str.match(r'^K[A-Z]{2}\d*[ES]$') & A.key.str[:3].isin(SPS), A.key.str[:3], A.key)
A['grp'] = np.select([A.sta.str.match(r'^B\d{3}$'), A.sta.isin(['KMR', 'KMPB']), A.sta.isin(SPS)], ['BORE', 'FIX', 'SP'], 'OTHER')
A = A.groupby(['fam', 'sta', 'grp', 'date'], as_index=False).lag.median()
yr = lambda d: (d - pd.Timestamp('2008-01-01')).dt.days / 365.25
slope = DR.drift_ms_per_yr.where(DR.nbins >= 20).fillna(0); ymid = A.assign(y=yr(A.date)).groupby('sta').y.median()
A['lag_dc'] = A.lag - A.sta.map(slope).fillna(0) * (yr(A.date) - A.sta.map(ymid))
GRP = {}
A['grp2'] = np.where(A.grp == 'BORE', 'BORE', 'SURF')              # all surface stations pooled (user 2026-12-01)
for g_ in ('BORE', 'SURF'):
    x = A[A.grp2 == g_].groupby(['fam', 'date']).lag_dc.median().reset_index().groupby('date').lag_dc.agg(['mean', 'std', 'size'])
    x['se'] = x['std'] / np.sqrt(x['size']); GRP[g_] = x[x['size'] >= 4].reset_index()
GSTEP = {g_: {n: step(GRP[g_], q) for n, q in Q} for g_ in GRP}
GWET = {g_: GRP[g_].set_index('date').loc['2015-12-01':'2016-05-31', 'mean'].mean() - GRP[g_].set_index('date').loc['2013-07-01':'2015-09-30', 'mean'].mean()
        for g_ in GRP}
for g_ in GRP:
    print(g_, {k: (round(v[0], 2), round(v[1], 2)) for k, v in GSTEP[g_].items()}, 'wet-drought', round(GWET[g_], 2))
STEPS = {p: {n: step(D[D.pair == p], q) for n, q in Q} for p, _ in PAIRS}
# THE USER'S FIGURE (2026-12-01, figures/S_shift_by_station_group.png, artifact step 03): aligned run, 13 families, 60-day bins,
# per channel S lag minus its median; per family-bin median over the stations of a group; mean over families. No drift correction.
FAM13 = [6, 7, 8, 12, 13, 17, 18, 19, 21, 22, 23, 25, 27]
TL = f'{R0}/data/sci/ducellier/timelapse'
rows = []
for F in FAM13:
    for f in glob.glob(f'{TL}/swave_dvv_shelly{F:02d}_min0_G10_bins60_ALL_tau3-7_[A-Z0-9]*.csv'):
        st_ = re.search(r'tau3-7_([A-Z0-9]+)\.csv$', f).group(1); Dx = pd.read_csv(f, parse_dates=['date']).set_index('date')
        for c in [x for x in Dx.columns if x.endswith('_Sshift_ms')]:
            x = Dx[c].dropna(); x = x - x.median(); rows += [(F, st_, d.normalize(), v) for d, v in x.items()]
B = pd.DataFrame(rows, columns=['fam', 'sta', 'date', 'lag']); B['kind'] = np.where(B.sta.str.match(r'^B\d{3}$'), 'bore', 'surf')
g60 = lambda m: B[m].groupby(['fam', 'date']).lag.median().reset_index().groupby('date').lag.agg(['mean', 'std', 'size']).assign(se=lambda d: d['std'] / np.sqrt(d['size'])).reset_index()
G60 = {'all': g60(B.sta.notna()), 'bore': g60(B.kind == 'bore'), 'surf': g60(B.kind == 'surf'), 'fix': g60(B.sta.isin(['KMR', 'KMPB']))}
NST = B.groupby(['date', 'kind']).sta.nunique().unstack()
# the GAP = surface minus borehole per family-bin (catalogue time cancels), mean over families (>= 4 families)
_m = B.groupby(['fam', 'date', 'kind']).lag.median().unstack().dropna()
GAP = (_m['surf'] - _m['bore']).reset_index().groupby('date')[0].agg(['mean', 'std', 'size']).assign(se=lambda d: d['std'] / np.sqrt(d['size']))
GAP = GAP[GAP['size'] >= 4].reset_index()
SGAP = {n: step(GAP, q) for n, q in Q}
print('gap steps', {k: (round(v[0], 2), round(v[1], 2)) for k, v in SGAP.items()})
S60 = {k: {n: step(v, q) for n, q in Q} for k, v in G60.items()}
print('user-figure steps', {k: {n: (round(a_, 2), round(e_, 2)) for n, (a_, e_) in v.items()} for k, v in S60.items()})
for p, _ in PAIRS:
    print(p, {k: (round(v[0], 2), round(v[1], 2)) for k, v in STEPS[p].items()})
print('wet-drought', {p: tuple(np.round(wet(p), 2)) for p in ('BORE-SP', 'BORE-FIX', 'SP-FIX')})

fig = plt.figure(figsize=(23, 17))
gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.95], height_ratios=[1.0, 0.85, 1.0, 0.75], wspace=0.12, hspace=0.34,
                      left=0.04, right=0.985, top=0.895, bottom=0.03)
ag = fig.add_subplot(gs[0:2, 0]); acf = fig.add_subplot(gs[2, 0]); ard = fig.add_subplot(gs[2, 1])   # (d) bottom right (user)
agr = fig.add_subplot(gs[0:2, 1])          # (d) station counts removed (user 2026-12-01)
atx = fig.add_subplot(gs[3, :])
BOR, SUR, INK = '#0072B2', '#D55E00', PF.INK

# (a) geometry sketch (not to scale: the near-surface layer is exaggerated)
ag.add_patch(plt.Rectangle((0, 0), 10, 10, fc='#fafafa', ec='none', zorder=0))
ag.add_patch(plt.Rectangle((0, 0), 10, 1.6, fc='#fde9c9', ec='none', zorder=1))
ag.text(9.8, 0.8, 'top few hundred m\n(soil, weathered rock)', ha='right', va='center', fontsize=12.5, color='#b35806')
src = (7.0, 9.0); xb, zb = 2.0, 1.25; xs_, zs_ = 4.0, 0.0
ag.plot([src[0], xb], [src[1], zb], '-', color=BOR, lw=2.8, zorder=3)
ag.plot([src[0], xs_], [src[1], zs_], '-', color=SUR, lw=2.8, zorder=3)
ag.plot([xb, xb], [0, zb], '-', color='#7a7a7a', lw=3, zorder=2)
ag.scatter([xb], [zb], marker='v', s=300, c=BOR, edgecolor=INK, zorder=5)
ag.scatter([xs_], [zs_ - 0.12], marker='^', s=330, c=SUR, edgecolor=INK, zorder=5, clip_on=False)
ag.scatter(*src, marker='*', s=700, c='#5e3c99', edgecolor='white', zorder=5)
ag.text(src[0] - 0.4, src[1] + 0.05, 'LFE family\n(repeating source, ~27 km deep)', ha='right', va='center', fontsize=13, color='#5e3c99',
        fontweight='bold')
ag.annotate('borehole sensor\n(PB, ~200 m deep)', (xb, zb), xytext=(0.3, 4.2), fontsize=13, color=BOR, fontweight='bold',
            arrowprops=dict(arrowstyle='-', color=BOR, lw=1.2))
ag.annotate('surface station', (xs_, zs_), xytext=(5.2, 3.0), fontsize=13, color=SUR, fontweight='bold',
            arrowprops=dict(arrowstyle='-', color=SUR, lw=1.2))
ag.text(7.6, 5.4, 'only the surface\npath crosses the\ntop layer above\nthe borehole', fontsize=12.5, color=PF.MUTED, va='top')
ag.set_xlim(0, 10); ag.set_ylim(10, -0.6); ag.axis('off')
ag.set_title('(a) Same source, two receivers (sketch, not to scale)', loc='left', fontsize=18, fontweight='bold')

# (b) correlation function sketch (illustration)
t = np.linspace(-0.3, 0.3, 6001)
w = lambda tt: np.exp(-(tt / 0.06) ** 2) * np.cos(2 * np.pi * 5 * tt)      # S-like wavelet (5 Hz)
lag_true = 0.006                                                         # the 60-day stack's S is 6 ms later
lags = np.linspace(-0.1, 0.1, 2001)
cc = np.array([np.sum(w(t) * w(t + L - lag_true)) for L in lags]); cc /= cc.max()   # cc(L) = sum ref(t) * stack(t + L): peak at L = +6 ms
acf.plot(lags * 1000, cc, '-', color=INK, lw=2.6)
pk = lags[np.argmax(cc)] * 1000
acf.axvline(0, color='#9e9e9e', lw=1.2, ls=':'); acf.axvline(pk, color='#c0392b', lw=2.0, ls='--')
acf.annotate(f'peak lag = S shift\n(here {pk:+.0f} ms: S arrives later)', xy=(pk, 1.0), xytext=(pk + 22, 0.62), fontsize=13.5, color='#c0392b',
             fontweight='bold', arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.6))
acf.set_xlabel('lag of the 60-day stack against the all-time stack (ms)', fontsize=13)
acf.set_ylabel('correlation', fontsize=13); acf.tick_params(labelsize=12); acf.set_ylim(-1.05, 1.15)
acf.set_title('(b) S shift = peak of the correlation function (sketch)', loc='left', fontsize=18, fontweight='bold')
acf.spines[['top', 'right']].set_visible(False)

# (c) S timing by station group: the user's figure (13 families, 60-day bins, no drift correction), full height, no station-count panel
GC = {'all': (INK, 'all stations', 3.0, '-'), 'bore': (BOR, 'boreholes only (PB, ~200 m deep)', 2.6, '-'),
      'surf': (SUR, 'surface stations only (BK + NC)', 2.2, '-'), 'fix': ('#7b4fa0', 'fixed surface pair KMR + KMPB', 1.6, '--')}
# drought / wet winters (KMR rain and soil moisture, artifact step 10) and the quakes
agr.axvspan(pd.Timestamp('2013-07-01'), pd.Timestamp('2015-09-30'), color='#E69F00', alpha=0.13, lw=0, zorder=0)
agr.axvspan(pd.Timestamp('2015-12-01'), pd.Timestamp('2016-05-31'), color='#56B4E9', alpha=0.28, lw=0, zorder=0)
agr.axvspan(pd.Timestamp('2016-10-01'), pd.Timestamp('2017-04-30'), color='#56B4E9', alpha=0.15, lw=0, zorder=0)
agr.text(pd.Timestamp('2014-08-15'), -7.8, 'drought\n2013–15', ha='center', va='bottom', fontsize=13, color='#a86b00', fontweight='bold')
agr.text(pd.Timestamp('2016-03-01'), -7.8, 'wet 2016\n& record-wet\n2017', ha='left', va='bottom', fontsize=13, color='#2c6fa3',
         fontweight='bold')
for n, q in Q:
    agr.axvline(q, color='#c0392b', ls=(0, (4, 2)), lw=1.4)
agr.axhline(0, color='#7a7a7a', lw=1.0); agr.grid(axis='y', color='#ececec'); agr.spines[['top', 'right']].set_visible(False)
for k in ('bore', 'surf'):                                            # +- 2 SE over families
    g = G60[k]; g = g[g['size'] >= 5]; agr.fill_between(g.date, g['mean'] - 2 * g.se, g['mean'] + 2 * g.se, color=GC[k][0], alpha=0.12, lw=0, zorder=1)
for k in ('fix', 'surf', 'bore', 'all'):
    col, lab, lw, ls = GC[k]; g = G60[k]
    agr.plot(g.date, g['mean'], ls, color=col, lw=lw, label=lab, zorder=5 if k == 'all' else 4 if k == 'bore' else 3)
agr.set_ylim(-8, 8); agr.set_ylabel('S shift vs catalogue time (ms)\n← earlier          later →', fontsize=15)
agr.set_title('(c) S timing by station group (mean over 13 families, 60-day bins, ± 2 SE)', loc='left', fontsize=16, fontweight='bold')
agr.legend(loc='upper left', fontsize=13, ncol=2, frameon=True, framealpha=0.95)
for n, q in Q:
    left = n.startswith('2021')
    agr.text(q + pd.Timedelta(days=-15 if left else 15), 8.1, n, ha='right' if left else 'left', va='bottom', fontsize=13,
             color='#c0392b', fontweight='bold')
tb = '\n'.join(f'{nm:<11s}' + '  '.join(f'{v:+.1f}±{e:.1f}' for n, (v, e) in S60[k].items())
                for k, nm in (('all', 'all'), ('bore', 'boreholes'), ('surf', 'surface'), ('fix', 'KMR+KMPB')))
agr.text(0.995, 0.03, 'steps (ms)    2021      2022      2024\n' + tb.replace('-', '−'), transform=agr.transAxes, ha='right', va='bottom',
         fontsize=12, family='DejaVu Sans Mono', color=PF.INK, bbox=dict(fc='white', ec='#d0d0d0', alpha=0.92, pad=4), zorder=6)
agr.text(0.005, 0.83, 'before 2019 the surface group is only KMR + KMPB (2 stations; 8 boreholes)', transform=agr.transAxes, fontsize=12.5,
         color=PF.MUTED, va='top')
agr.xaxis.set_major_locator(mdates.YearLocator(2)); agr.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); agr.tick_params(labelsize=13)
agr.set_xlim(pd.Timestamp('2011-01-01'), pd.Timestamp('2026-09-01'))   # from 2011 (user: early bins not well behaved)

# (d) the GAP itself (surface minus borehole; catalogue time cancels) and how to read it (user 2026-12-01: 'where is the plot of the gap')
ard.axis('off')
agp = ard.inset_axes([0.0, 0.0, 0.56, 0.86])
gg = GAP[GAP.date >= '2011-01-01']
agp.axvspan(pd.Timestamp('2013-07-01'), pd.Timestamp('2015-09-30'), color='#E69F00', alpha=0.13, lw=0)
agp.axvspan(pd.Timestamp('2015-12-01'), pd.Timestamp('2016-05-31'), color='#56B4E9', alpha=0.28, lw=0)
agp.axvspan(pd.Timestamp('2016-10-01'), pd.Timestamp('2017-04-30'), color='#56B4E9', alpha=0.15, lw=0)
for n, q in Q:
    agp.axvline(q, color='#c0392b', ls=(0, (4, 2)), lw=1.3)
agp.fill_between(gg.date, gg['mean'] - 2 * gg.se, gg['mean'] + 2 * gg.se, color='#1b7837', alpha=0.15, lw=0)
agp.plot(gg.date, gg['mean'], '-o', color='#1b7837', lw=2.4, ms=3.5)
agp.axhline(0, color='#7a7a7a', lw=1.0)
gv, ge = SGAP['2022 M6.4']
agp.annotate(f'M6.4: gap +{gv:.1f} ± {ge:.1f} ms', xy=(Q[1][1] + pd.Timedelta(days=90), 4.0), xytext=(pd.Timestamp('2017-06-01'), 6.3),
             fontsize=13, color='#1b7837', fontweight='bold', arrowprops=dict(arrowstyle='->', color='#1b7837', lw=1.8))
agp.text(pd.Timestamp('2016-02-01'), -6.6, 'wet 2016', fontsize=12, color='#2c6fa3', fontweight='bold', va='bottom')
agp.set_ylim(-7, 7.5); agp.set_xlim(pd.Timestamp('2011-01-01'), pd.Timestamp('2026-09-01'))
agp.xaxis.set_major_locator(mdates.YearLocator(3)); agp.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); agp.tick_params(labelsize=12)
agp.set_ylabel('gap (ms)\n← surface earlier   later →', fontsize=13)
agp.grid(axis='y', color='#ececec'); agp.spines[['top', 'right']].set_visible(False)
ard.text(0.0, 0.97, '(d) The gap: surface minus borehole S shift, per family', transform=ard.transAxes, fontsize=17, fontweight='bold',
         va='bottom')
ard.text(0.62, 0.86, 'Each S shift = c + d + L', transform=ard.transAxes, fontsize=14, fontweight='bold', va='top')
lines = [r'$c$ : catalogue time error (same for every station)',
         r'$d$ : change along the deeper path to that station',
         r'$L$ : change in the top layer (surface stations only)',
         r'gap = surface − borehole = $L + d_S - d_B$   ($c$ cancels)',
         f'M6.4: gap grew by {gv:.1f} ± {ge:.1f} ms, back within ~1 yr',
         r'if $d_S = d_B$: $L$ > 0, the top few hundred m slowed',
         r'   by ~0.5–1 %;  otherwise the paths to the',
         r'   (coastal) boreholes changed instead']
for k, t_ in enumerate(lines):
    ard.text(0.62, 0.76 - 0.105 * k, t_, transform=ard.transAxes, fontsize=13, va='top',
             color=INK if k < 4 else '#a8321d', fontweight='normal' if k < 4 else 'bold')

# (f) text
atx.axis('off')
cols = [('How the S shift is measured', 'For each LFE family the events in every 60-day window are stacked, and the S wave of that stack '
         'is cross-correlated with the stack of all events (S−0.5 to S+2.5 s). The lag of the correlation peak is the S shift: how much '
         'earlier or later S arrives than the catalogue time predicts (b). Each channel is set to zero at its own median; the station '
         'groups are medians per family, then averaged over 13 families. No drift correction (KMR and KMPB drift slowly later).'),
        ('Where the change sits', f'After the 2022 M6.4 and the 2024 M7.0 the step is in the boreholes: their S arrives '
         f'{-S60["bore"]["2022 M6.4"][0]:.1f} ± {S60["bore"]["2022 M6.4"][1]:.1f} ms and {-S60["bore"]["2024 M7.0"][0]:.1f} ± '
         f'{S60["bore"]["2024 M7.0"][1]:.1f} ms earlier, while the surface stations stay flat (c). The 2016 dip is also strongest in '
         'the boreholes. Before 2019 there are 8 boreholes and only 2 surface stations; the surface network grows to 18 after 2019.'),
        ('Read with care', '"Earlier" is measured against the LFE catalogue times, which carry their own timing. Only the difference '
         'between groups is free of it. A borehole-only step means either the paths to the borehole stations changed (they sit '
         'near the coast, closest to the M6.4), or the catalogue times moved and the surface stations changed by the same amount. '
         'S timing alone cannot tell which.')]
rend = fig.canvas.get_renderer()
for k, (head, body) in enumerate(cols):
    x0 = k / 3 + 0.005
    t_ = atx.text(x0, 1.0, head, transform=atx.transAxes, fontsize=17, fontweight='bold', va='top')
    y = t_.get_window_extent(rend).transformed(atx.transAxes.inverted()).y0 - 0.04
    body = body.replace(' ms', '\u00a0ms').replace(' %', '\u00a0%').replace('± ', '±\u00a0')
    t_ = atx.text(x0, y, textwrap.fill(body, 58), transform=atx.transAxes, fontsize=13.5, va='top', linespacing=1.28)
    print(f'text col {k} ends at', round(t_.get_window_extent(rend).transformed(atx.transAxes.inverted()).y0, 2))

fig.suptitle('S-wave timing of LFEs: boreholes versus surface stations', fontsize=28, fontweight='bold', y=0.985)
fig.text(0.5, 0.94, 'S shift = lag of the S wave from the cross-correlation of 60-day LFE stacks with the all-time stack '
         '(13 families, 60-day bins).', ha='center', fontsize=14.5, color=PF.MUTED)
PF.save(fig, 'S_shift_borehole_surface')
