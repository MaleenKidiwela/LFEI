#!/usr/bin/env python
"""M7.0 along-strike profile with both linking rules (user 2026-11-29: 'no new plots for looser rule?'). Draft for review.
(a) FFM slip; (b) share of pre-M7 earthquakes (M >= 2.9, within 10 km of the trace) that were repeaters, strict (0.95, filled) vs loose
(0.90, open), each catalogue on its own rule; (c) every family event by longitude and time under the loose rule (clusters.csv fixed_90 /
west_90 labels, clusters with >= 2 members), the strict-rule families outlined."""
import importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
T7 = float(sh.dyr(['2024-12-05T18:44:21.11'])[0]); HYP = -125.0217
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp'); top = ff[ff.z == ff.z.min()].sort_values('lon'); K = 111.2 * np.cos(np.radians(40.37))
dtr = lambda la, lo: np.sqrt((((np.asarray(lo)[:, None] - top.lon.values[None]) * K) ** 2 + ((np.asarray(la)[:, None] - top.lat.values[None]) * 111.2) ** 2)).min(1)
P95 = pd.read_csv(f'{R}/data/sci/m7_locked/profile_M2.9.csv'); P90 = pd.read_csv(f'{R}/data/sci/m7_locked_90/profile_M2.9.csv')
ev = []
for d, c95, c90, run in (('repeaters_2008_2026', 'fixed_95', 'fixed_90', 'east'), ('repeaters_west', 'west_95', 'west_90', 'west')):
    c = pd.read_csv(f'{R}/data/sci/{d}/clusters.csv'); c['yr'] = sh.dyr(c.Time); c['run'] = run
    c = c[c.Latitude.between(40.25, 40.5) & c.Longitude.between(-125.55, -124.3)]; c = c[dtr(c.Latitude, c.Longitude) <= 10]
    for col in (c95, c90):
        n = c[c[col] >= 0].groupby(col).size(); c[col + '_ok'] = c[col].isin(n[n >= 2].index)
    c['strict'] = c[c95 + '_ok']; c['loose'] = c[c90 + '_ok']; ev.append(c[['run', 'Longitude', 'yr', 'strict', 'loose']])
ev = pd.concat(ev)
fig, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4, 2.2]), constrained_layout=True)
g = ff.groupby(ff.lon.round(2)).slip_m.mean(); ax[0].fill_between(g.index, 0, g.values, color='#c8321e', alpha=.75, step='mid')
ax[0].set_ylabel('M7.0 slip, m\n(depth-mean, USGS)'); ax[0].set_title('2024 M7.0: repeaters before it under the strict (0.95) and the looser (0.90) linking rule', loc='left', fontsize=12)
for P, rule, mk in ((P95, 'strict 0.95', 'o'), (P90, 'looser 0.90', 's')):
    for run, col, off in (('old', '#0f6c8a', 0.0), ('west', '#e6a100', 0.0)):
        q = P[(P.run == run) & (P.n_events >= 5) & ~((P.run == 'old') & (P.seg == 'W1'))]      # old box covers only 125.2-125.1 of W1: dropped
        dx = (-0.012 if rule.startswith('strict') else 0.012) + (0.004 if run == 'old' else -0.004)
        for _, r in q.iterrows():
            xm = (r.lon_a + r.lon_b) / 2 + dx
            ax[1].plot([xm, xm], [max(r.lo95, 0), r.hi95], color=col, lw=1, alpha=.7)
            ax[1].scatter([xm], [r.frac], marker=mk, s=60, facecolor=col if rule.startswith('strict') else 'white', edgecolor=col, lw=1.6, zorder=3)
            ax[1].text(xm, min(r.hi95, 0.5) + 0.012, f'{int(r.n_rep)}/{int(r.n_events)}', ha='center', fontsize=7.5, color=col)
for s_, a, b in [('W1', -125.30, -125.10), ('R_hyp', -125.10, -124.95), ('R_peak', -124.95, -124.75), ('R_fade', -124.75, -124.65), ('E_creep', -124.65, -124.45), ('E2', -124.45, -124.30)]:
    ax[1].axvline(a, color='#e2e8ea', lw=.8, zorder=0)
ax[1].axvspan(-124.65, -124.45, color='#0f6c8a', alpha=.07); ax[1].text(-124.55, 0.5, 'creeping zone', ha='center', fontsize=9, color='#0f6c8a')
ax[1].axvspan(-125.30, -125.10, color='#e6a100', alpha=.06); ax[1].text(-125.2, 0.5, 'west flank', ha='center', fontsize=9, color='#a87400')
ax[1].axvline(-125.2, color='#8a979d', ls=':', lw=1)
for lab, mk, fc in (('strict 0.95', 'o', '#5b6a71'), ('looser 0.90', 's', 'white')):
    ax[1].scatter([], [], marker=mk, s=50, facecolor=fc, edgecolor='#5b6a71', label=lab)
ax[1].plot([], [], color='#0f6c8a', lw=3, label='east catalogue'); ax[1].plot([], [], color='#e6a100', lw=3, label='west catalogue')
ax[1].legend(loc='upper left', fontsize=8, ncol=2, frameon=False); ax[1].set_ylim(0, 0.56)
ax[1].set_ylabel('share of earthquakes (M >= 2.9)\nthat were repeaters before the M7')
pre = ev[ev.yr < T7]; post = ev[ev.yr >= T7]
L = pre[pre.loose & ~pre.strict]; Sx = pre[pre.strict]
ax[2].scatter(Sx.Longitude, Sx.yr, s=11, color='#0f6c8a', label='before the M7, family under both rules')
ax[2].scatter(L.Longitude, L.yr, s=16, facecolor='white', edgecolor='#0f6c8a', lw=1, label='before the M7, family only under the looser rule')
pl = post[post.loose]; ax[2].scatter(pl.Longitude, pl.yr, s=9, color='#c8321e', alpha=.8, label='after the M7 (looser rule)')
ax[2].axhline(T7, color='#18242a', lw=1); ax[2].axvline(-125.2, color='#8a979d', ls=':', lw=1)
ax[2].set_ylabel('year'); ax[2].set_xlabel('longitude (events within 10 km of the M7 fault trace; both catalogues, events counted once per catalogue)')
ax[2].legend(loc='upper left', fontsize=8)
for a in ax: a.axvline(HYP, color='#18242a', lw=1, ls='--'); a.set_xlim(-125.55, -124.3)
ax[0].text(HYP + 0.005, ax[0].get_ylim()[1] * 0.85, 'hypocentre', fontsize=8)
ax[2].plot([-124.4, -124.4 + 5 / K], [2008.4] * 2, color='#18242a', lw=3); ax[2].text(-124.4, 2008.7, '5 km = location scatter', fontsize=8)
out = f'{R}/figures/m7_profile_rules_draft.png'; plt.savefig(out, dpi=130, bbox_inches='tight'); print(out)
