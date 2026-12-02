#!/usr/bin/env python3
"""DRAFT figures for scripts/sci_fd_vpvs_timesplit.py and scripts/sci_fd_vpvs_afterslip.py.

figures/fd_vpvs_timesplit.png: M6.4 before/after slip-patch change (% at fixed Vp) per time bin of the later event,
  main (strong motion incl.) and 56-station products, ± 1 sigma (thick) / 2 sigma (thin); line = the repeater healing
  prediction (-0.109 % per decade) with one free offset; numbers = link pairs / crossing rows / later events.
figures/fd_vpvs_afterslip.png: (a) afterslip (cumulative Nadeau-Johnson slip since the M6.4) of the families with >= 4
  pairs against log time; (b) per-family log-time slope of the S-P common term against the family's afterslip;
  (c) shuffled-family null of chi2(afterslip deficit) - chi2(log time) with the observed value.
Usage: ~/anaconda3/envs/lfe/bin/python -I scripts/fig_fd_vpvs_timesplit_afterslip.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

ROOT = '/home/seismic/LFE'
D = f'{ROOT}/data/sci/ferndale_vpvs_rep'
INK, MUTED, BAND, HUE, HUE2 = '#1f2328', '#6b7280', '#e5e7eb', '#1f5fa8', '#c2410c'
T64 = pd.Timestamp('2022-12-20 10:34')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})

# ---------------- time split
B = pd.read_csv(f'{D}/timesplit_bins.csv')
J = json.load(open(f'{D}/timesplit.json'))
fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.axhline(0, color=MUTED, lw=0.6)
for (prod, lab, c, dx) in (('hn_cc07_major', 'strong motion incl. (main)', HUE, 0.97), ('sta56_cc07', '56 stations', HUE2, 1.03)):
    g = B[(B['product'] == prod) & (B.bin != 'all link pairs')]
    for r in g.itertuples():
        x = r.t_med_d * dx
        ax.plot([x, x], [r.est_pct - 2 * r.noise_pct, r.est_pct + 2 * r.noise_pct], color=c, lw=0.8)
        ax.plot([x, x], [r.est_pct - r.noise_pct, r.est_pct + r.noise_pct], color=c, lw=3, solid_capstyle='round')
        ax.plot([x], [r.est_pct], 'o', color=c, mec='white', ms=8, zorder=5, label=lab if r.Index == g.index[0] else None)
        ax.text(x, r.est_pct + 2 * r.noise_pct + 0.05, f'{int(r.n_link_pairs)} / {int(r.n_link_rows_X)} / {int(r.n_link_ev_late)}\n{r.bin}',
                ha='center', fontsize=7, color=c)
    s = J['summary'].get(prod)
    if s:
        tt = np.logspace(0.5, 3.2, 30)
        ax.plot(tt, s['offset_C'] + J['prediction_pct_per_decade'] * np.log10(tt), color=c, lw=1, ls='--')
ax.set_xscale('log')
ax.set_xlim(3, 2500)
ax.set_ylim(-2.5, 2.5)
ax.set_xlabel('median time of the later event, days after the M6.4 (log)')
ax.set_ylabel('after minus before the M6.4, % Vp/Vs at fixed Vp\nalong the crossing rays in the slip patch')
sm = J['summary'].get('hn_cc07_major', {})
ax.set_title('M6.4 before/after, split by the time of the later event (links only)\n'
             f'main: bin slope {sm.get("slope_bins", np.nan):+.2f} ± {sm.get("slope_bins_sd", np.nan):.2f} %/decade, continuous '
             f'{sm.get("slope_cont", np.nan):+.2f} ± {sm.get("slope_cont_noise", np.nan):.2f}; repeater prediction (dashed) {J["prediction_pct_per_decade"]:+.3f} %/decade',
             loc='left', fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc='upper right')
ax.text(0.99, 0.02, 'numbers: link pairs / crossing rows / later events; ± 1σ thick, 2σ thin (σ = max of bootstrap and station jackknife).\n'
        'The predicted difference between the two bins (0.64 decades) is 0.07 %, against a noise of 0.3 % per bin: no power to test it.',
        transform=ax.transAxes, ha='right', fontsize=7.5, color=MUTED)
fig.savefig(f'{ROOT}/figures/fd_vpvs_timesplit.png', dpi=140, bbox_inches='tight')

# ---------------- afterslip
Cv = pd.read_csv(f'{D}/afterslip_curves.csv', parse_dates=['t'])
F = pd.read_csv(f'{D}/afterslip_family.csv')
Sh = pd.read_csv(f'{D}/afterslip_shuffle.csv')
A = json.load(open(f'{D}/afterslip.json'))
Pf = pd.read_csv(f'{D}/afterslip_fits.csv').set_index('model')
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(wspace=0.35))
ax = axs[0]
cm = plt.get_cmap('tab10')
for i, f in enumerate(F.sort_values('x_km').fam):
    g = Cv[Cv.fam == f]
    d = np.maximum((g.t - T64).dt.total_seconds() / 86400, 0.05)
    ax.step(d, g.S_cm, where='post', color=cm(i % 10), lw=1.4, label=f'{f} (x {F.set_index("fam").x_km[f]:.0f} km)')
ax.set_xscale('log')
ax.set_xlabel('days after the M6.4 (log)')
ax.set_ylabel('afterslip since the M6.4, cm (Nadeau-Johnson)')
ax.legend(fontsize=7, frameon=False)
ax.set_title('(a) Afterslip of the families with >= 4 pairs', loc='left', fontsize=9.5)
ax = axs[1]
ok = F[F.L_sd < 20]
ax.axhline(0, color=MUTED, lw=0.6)
for r in ok.itertuples():
    ax.plot([r.afterslip_cm] * 2, [r.L_est - r.L_sd, r.L_est + r.L_sd], color=INK, lw=2)
    ax.plot([r.afterslip_cm], [r.L_est], 'o', color=HUE, mec='white', ms=8)
    ax.text(r.afterslip_cm + 1, r.L_est, str(r.fam), fontsize=7, color=MUTED, va='center')
ax.set_xlabel('afterslip of the family since the M6.4, cm')
ax.set_ylabel('log-time slope of the S-P common term, ms/decade\n(negative = S-P larger early)')
ax.set_title('(b) Per family (± 1σ bootstrap; families with sd < 20)', loc='left', fontsize=9.5)
ax = axs[2]
ax.hist(Sh.dchi2.dropna(), bins=30, color=BAND, edgecolor=MUTED)
ax.axvline(A['shuffle']['dchi2_obs'], color=HUE, lw=2)
ax.axvline(0, color=INK, lw=0.6, ls=':')
ax.set_xlabel('chi2(afterslip deficit) - chi2(log time), pooled')
ax.set_ylabel('shuffled-family draws')
ax.set_title(f'(c) Log time fits better (Δχ² {A["shuffle"]["dchi2_obs"]:+.0f}); own afterslip curves\n    no better than other families\' (blue = observed)',
             loc='left', fontsize=9.5)
fig.suptitle(f'Healing against afterslip, repeater pairs on the M6.4 fault: pooled log slope {Pf.L_est["L"]:+.2f} ± {Pf.L_sd["L"]:.2f} ms/decade; '
             f'afterslip-deficit coefficient {Pf.DEF_est["DEF"]:+.3f} ± {Pf.DEF_sd["DEF"]:.3f} ms/cm (DRAFT)', x=0.01, ha='left', fontsize=11, y=1.03)
fig.savefig(f'{ROOT}/figures/fd_vpvs_afterslip.png', dpi=140, bbox_inches='tight')
print('written figures/fd_vpvs_timesplit.png, figures/fd_vpvs_afterslip.png')
