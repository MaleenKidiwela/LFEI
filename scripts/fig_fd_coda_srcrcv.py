"""Figure for scripts/sci_fd_coda_srcrcv.py (plan plans/ferndale_coda_srcrcv_plan.md + review, 2026-12-02).
One message: is there an extra coda-velocity step at the 2024 M7.0 near the Ferndale (M6.4) fault sources, beyond the station terms
and the reference families? Panels:
 (a) geometry, true scale, fault coordinates: families by group (on the fault / south / north / buffer), filled = pairs across the M7.0;
 (b) Q1 = on-fault source step at the M7.0 for every fit type and variant (+- sd = max of the jackknives; formal sd for the
     two-stage and station-split fits), against the distance- and class-matched random family-label test (band: mean +- 2 sd),
     the expected sign of a pure distance effect, and the descriptive network-mean step (scale);
 (c) label draws (real data, + smooth regional pattern, + exponential recovery) with the on-fault values; (d) random-date steps (descriptive);
 Q2 (source-local healing slope after the M6.4 vs the S-P-implied +0.006..+0.025 %/decade) is given in the subtitle.
Usage: python -I scripts/fig_fd_coda_srcrcv.py [DATADIR] -> figures/fd_coda_srcrcv.{png,pdf} (or DATADIR/fd_coda_srcrcv.* if
DATADIR is a smoke folder)."""
import sys
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DD = sys.argv[1] if len(sys.argv) > 1 else f'{R0}/data/sci/ferndale_coda_srcrcv'
PF.style(); PF.OUT = DD if 'smoke' in DD else f'{R0}/figures'
F = pd.read_csv(f'{DD}/fits.csv'); FT = pd.read_csv(f'{DD}/family_terms.csv'); FA = pd.read_csv(f'{DD}/families.csv')
N = pd.read_csv(f'{DD}/null.csv'); L = pd.read_csv(f'{DD}/null_label.csv'); TS = pd.read_csv(f'{DD}/twostage.csv')
CR = pd.read_csv(f'{DD}/C_R_series.csv', parse_dates=['t'])
COL = dict(on_E='#D55E00', on_W='#E69F00', on='#D55E00', south='#0072B2', north='#009E73', buffer='#999999')
A_SP = (0.006, 0.025)


def val(variant, config, param, sdcol='sd'):
    x = F[(F.variant == variant) & (F.config == config) & (F.param == param)]
    if not len(x): return np.nan, np.nan
    r = x.iloc[0]; sd = r[sdcol] if sdcol in r and np.isfinite(r[sdcol]) else r.sd_formal
    return r.value, sd


fig = plt.figure(figsize=(22, 13))
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], hspace=0.32, wspace=0.45, left=0.06, right=0.98, top=0.88, bottom=0.13)
am, aq, an = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[1, 0])

# (a) geometry (true scale)
for g in ('buffer', 'north', 'south', 'on_W', 'on_E'):
    x = FA[FA.group == g]; t = FT.set_index('fam').reindex(x.fixed_90 if 'fixed_90' in x else x.iloc[:, 0])
    cross = (t['s_M7.0_npairs'].fillna(0).to_numpy() > 0)
    am.scatter(x.x[~cross], x.y[~cross], s=40, facecolor='white', edgecolor=COL[g], lw=1.3, zorder=3)
    am.scatter(x.x[cross], x.y[cross], s=90, color=COL[g], edgecolor='k', lw=0.6, zorder=4,
               label=f'{g.replace("_", " ")}: {len(x)} (catalogue), {int(cross.sum())} across M7.0')
am.add_patch(plt.Rectangle((-15, -10), 60, 18, fill=False, ls='--', color='0.4', lw=1.2))
am.axhspan(-3, 3, xmin=0, xmax=1, color='#E69F00', alpha=0.08, zorder=0); am.axvline(25, color='0.6', ls=':', lw=1)
am.plot(0, 0, '*', ms=22, color=PF.STAR, mec=PF.INK, zorder=5); am.annotate('M6.4', (0, 0), xytext=(6, 6), textcoords='offset points', fontsize=12)
am.set_aspect('equal'); am.set_xlim(-26, 56); am.set_ylim(-20, 18)
am.set_xlabel('x along the M6.4 fault (km, + ENE)'); am.set_ylabel('y across (km, + NNW)')
am.legend(loc='lower right', fontsize=9.5, frameon=True, framealpha=0.9)
am.set_title('(a) Families by group (filled: pairs across the 2024 M7.0)', loc='left', fontweight='bold')

# (b) Q1 forest
rows = [('joint, healing free (main)', 'main', 'pooled'), ('healing fixed 0', 'main', 'pooled_heal0'),
        ('healing fixed +0.005 %/decade', 'main', 'pooled_healLo'), ('healing fixed +0.015 (upper bound)', 'main', 'pooled_healSP'),
        ('distance-corrected (covariate)', 'main', 'pooled_dcov')]
items = [(lab, *val(v, c, 'on:s_M7.0')) for lab, v, c in rows]
ts = TS[TS.param == 'on:s_M7.0']
if len(ts): items.append(('two-stage (reference R_s fixed)', ts.value.iloc[0], ts.sd_formal.iloc[0]))
for lab, p in (('stations < 60 km', 'on:s_M7.0@near'), ('stations >= 60 km', 'on:s_M7.0@far')):
    items.append((lab, *val('main', 'stanf', p, 'sd_formal')))
VL = dict(sep150='sep < 150 m', **{'srw0.25': 'SRW x0.25', 'srw4': 'SRW x4'}, c15='lapse >= 15 s', b12='1-2 Hz (report only)',
          y2='|y| <= 2 km', y4='|y| <= 4 km', x23='Fortuna x >= 23', x27='Fortuna x >= 27', near70='stations < 70 km',
          ref40_90='reference 40-90 km from M7.0', buf12='buffer 12 km')
for v, lab in VL.items():
    if (F.variant == v).any(): items.append((lab, *val(v, 'pooled', 'on:s_M7.0')))
y = np.arange(len(items))[::-1]
lr = F[(F.variant == 'main') & (F.config == 'pooled') & (F.param == 'on:s_M7.0')].iloc[0]
if np.isfinite(lr.get('label_mean', np.nan)):
    aq.axvspan(lr.label_mean - 2 * lr.label_sd, lr.label_mean + 2 * lr.label_sd, color='0.85', zorder=0,
               label=f'matched random families (~{lr.label_r70_med:.0f} km, shared pool): mean ± 2 sd')
aq.axvspan(0.005, 0.015, color='#56B4E9', alpha=0.15, zorder=0, label='expected if the 2024 change weakens with distance (+0.005..+0.015)')
cm = CR[CR.term == 'C_desc']
aq.axvline(0, color='k', lw=0.8)
for k, (lab, v, s) in enumerate(items):
    c = '#D55E00' if k == 0 else ('#7a7a7a' if 'report only' in lab else PF.INK)
    aq.errorbar(v, y[k], xerr=s, fmt='o', color=c, ms=8 if k == 0 else 6, capsize=3, lw=1.6)
aq.set_yticks(y); aq.set_yticklabels([i[0] for i in items], fontsize=12); aq.set_xlim(-0.03, 0.045)  # 1-2 Hz bar clipped (report only)
aq.set_xlabel('extra dv/v step of the on-fault sources at the M7.0 (%)\n(< 0: more slowing than the reference families at the same stations)')
aq.legend(loc='upper center', bbox_to_anchor=(0.4, -0.085), fontsize=11, frameon=False)
aq.set_title('(b) Q1: on-fault source step at the 2024 M7.0', loc='left', fontweight='bold')

# (c) label draws on the real data and under two injected confounds; (d) random-date steps (descriptive)
LS = pd.read_csv(f'{DD}/label_summary.csv'); x0 = lr.value
an.set_visible(False)
sub = gs[1, 0].subgridspec(1, 2, wspace=0.28); ac, ad = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
for inj, col, lab in (('none', '0.55', 'real data'), ('b2_regional', '#56B4E9', '+ smooth regional pattern'), ('e_heal_exp1', '#CC79A7', '+ exp. recovery (1 yr)')):
    y_ = L[(L.config == 'pooled') & (L.inj == inj) & L.lab_ok.astype(bool)]['lab:s_M7.0'].dropna()
    r_ = LS[(LS.config == 'pooled') & (LS.inj == inj)]
    if not len(y_) or not len(r_): continue
    ac.hist(y_, bins=20, color=col, alpha=0.55, label=f'labels, {lab}')
    ac.axvline(r_.on_value.iloc[0], color=col if inj != 'none' else '#D55E00', lw=3 if inj == 'none' else 2, ls='-' if inj == 'none' else '--')
ac.set_xlabel('M7.0 source step (%)'); ac.set_ylabel('count'); ac.legend(fontsize=9.5, loc='upper left')
ac.set_title('(c) Random families (shared ~50 km pool)\nvertical: on-fault value (dashed: with injection)', loc='left', fontweight='bold', fontsize=13)
nv = N[N['on:ok'].astype(bool)].copy(); nv['t'] = pd.to_datetime(nv.t)
ad.plot(nv.t, nv['on:s_null'], 'o-', color='#0072B2'); ad.axhline(0, color='k', lw=0.7)
ad.set_ylabel('extra on-fault step at a random date (%)'); ad.tick_params(axis='x', labelrotation=30, labelsize=10)
ad.set_title('(d) Random dates 2023-24 (descriptive:\none window, shared events)', loc='left', fontweight='bold', fontsize=13)

# Q2 as an inset in (a)'s corner is too crowded: summarised in the suptitle line instead
hv, hs = val('main', 'pooled', 'on:heal')
cs = (cm.value - cm.value_rw).to_numpy(); tt = cm.t.to_numpy(); c70 = cs[tt > np.datetime64('2024-12-05')][0] - cs[tt < np.datetime64('2024-12-05')][-1]
fig.suptitle('Coda dv/v (2-4 Hz, ≥ 8 s after S) of repeating earthquakes near the M6.4 Ferndale fault, separated into station and '
             'source terms (source term = broad near-source volume)', fontsize=19, fontweight='bold', y=0.975)
fig.text(0.5, 0.925, f'Source term relative to the reference families seen by the same stations.  Q2 healing after the M6.4: '
         f'{hv:+.4f} ± {hs:.4f} %/decade (S-P-implied ≤ {A_SP[1]:+.3f}; upper bound).  Network-mean M7.0 step (descriptive): '
         f'{c70:+.3f} %', ha='center', fontsize=13, color=PF.MUTED)
PF.save(fig, 'fd_coda_srcrcv')
