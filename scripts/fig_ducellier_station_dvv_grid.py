#!/usr/bin/env python
"""Grid of per-station S-wave dv/v curves (outputs of sci_ducellier_swave_dvv.py, one station each) for one family.
Usage: python -I scripts/fig_ducellier_station_dvv_grid.py <prefix>   e.g. data/sci/ducellier/timelapse/swave_dvv_family001_..._tau0.5-5.5"""
import sys, glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pre = sys.argv[1]; J = []
for f in glob.glob(pre + '_*_summary.json'):
    j = json.load(open(f)); j['csv'] = f.replace('_summary.json', '.csv'); J.append(j)
J = sorted(J, key=lambda j: -j['median_cc']); n = len(J); nc = 3; nr = int(np.ceil(n / nc))
fig, axs = plt.subplots(nr, nc, figsize=(15, 2.1 * nr + 1), sharex=True, sharey=True); axs = axs.ravel()
w = np.array([1 / j['trend_err_pct_yr'] ** 2 for j in J]); tr = np.array([j['trend_pct_yr'] for j in J])
wm = (w * tr).sum() / w.sum(); we = 1 / np.sqrt(w.sum()); chi2 = (w * (tr - wm) ** 2).sum() / (n - 1)
for a, j in zip(axs, J):
    D = pd.read_csv(j['csv'], parse_dates=['date'])
    a.fill_between(D.date, D.dvv_joint_pct - 2 * D.err_joint_pct, D.dvv_joint_pct + 2 * D.err_joint_pct, color='0.85', lw=0)
    a.plot(D.date, D.dvv_joint_pct, 'k-', lw=0.6); a.axhline(0, color='tab:red', lw=0.5)
    y = (D.date - D.date.iloc[0]).dt.days / 365.25; ok = np.isfinite(D.dvv_joint_pct)
    p = np.polyfit(y[ok], D.dvv_joint_pct[ok], 1); a.plot(D.date[ok], np.polyval(p, y[ok]), 'tab:blue', lw=1)
    ch = ','.join(c.split('_')[1] for c in j['chans'])
    a.set_title(f"{j['station']} ({ch})  cc {j['median_cc']:.2f}  trend {j['trend_pct_yr']:+.3f}±{j['trend_err_pct_yr']:.3f} %/yr", fontsize=8)
    a.set_ylim(-2.5, 2.5); a.grid(alpha=0.3); a.tick_params(labelsize=7)
for a in axs[n:]: a.axis('off')
for a in axs[::nc]: a.set_ylabel('dv/v (%)', fontsize=8)
fig.suptitle(f'{os.path.basename(pre)}: per-station dv/v, channels combined by cc-weighted mean; grey = ±2σ (Weaver), blue = linear trend\n'
             f'inverse-variance mean trend over {n} stations: {wm:+.4f} ± {we:.4f} %/yr (reduced χ² of station trends {chi2:.2f}); sorted by median cc', fontsize=9.5)
fig.tight_layout(); out = 'figures/' + os.path.basename(pre) + '_stations.png'; fig.savefig(out, dpi=110); print(out)
pd.DataFrame(J).drop(columns='csv').to_csv(pre + '_stations_summary.csv', index=False)
print(f'mean trend {wm:+.4f} ± {we:.4f} %/yr, reduced chi2 {chi2:.2f}')
