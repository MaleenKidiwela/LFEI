#!/usr/bin/env python
"""Along-strike profile of the 2024 M7.0 (draft for the user): slip, repeater share of earthquakes before the M7 (each repeater run on its
own rule), and every repeat through time. Data: data/sci/m7_locked/profile_M2.9.csv, E7_detectability.csv; events.csv; USGS FFM."""
import importlib.util, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
T7 = float(sh.dyr(['2024-12-05T18:44:21.11'])[0]); HYP = -125.0217
ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp')
P = pd.read_csv(f'{R}/data/sci/m7_locked/profile_M2.9.csv'); X = pd.read_csv(f'{R}/data/sci/m7_locked/E7_detectability.csv')
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[(E.version == 'allM') & E.Latitude.between(40.25, 40.5) & E.Longitude.between(-125.55, -124.3)]
top = ff[ff.z == ff.z.min()].sort_values('lon'); K = 111.2 * np.cos(np.radians(40.37))
dtr = lambda la, lo: np.sqrt((((np.asarray(lo)[:, None] - top.lon.values[None]) * K) ** 2 + ((np.asarray(la)[:, None] - top.lat.values[None]) * 111.2) ** 2)).min(1)
E = E[dtr(E.Latitude, E.Longitude) <= 10]; tf = E.groupby('fam').yr.min()
fig, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.3, 2.2]), constrained_layout=True)
# (a) slip
g = ff.groupby(ff.lon.round(2)).slip_m.mean()
ax[0].fill_between(g.index, 0, g.values, color='#c8321e', alpha=.75, step='mid'); ax[0].set_ylabel('M7.0 slip, m\n(depth-mean, USGS)')
ax[0].set_title('2024-12-05 M7.0 along the Mendocino fault: slip, repeaters before, repeats through time', loc='left', fontsize=12)
# (b) repeater share with intervals and the expectation if like the creeping strip
for run, col, off in (('old', '#0f6c8a', 0.006), ('west', '#e6a100', -0.006)):
    q = P[(P.run == run) & (P.n_events >= 5)]        # segments with < 5 events are not drawn
    for _, r in q.iterrows():
        xm = (r.lon_a + r.lon_b) / 2 + off
        ax[1].plot([r.lon_a, r.lon_b], [r.frac] * 2, color=col, lw=3)
        ax[1].plot([xm, xm], [max(r.lo95, 0), r.hi95], color=col, lw=1.2)
        ax[1].text(xm + (0.012 if run == 'old' else -0.012), min(r.hi95, 0.42) + 0.012, f'{int(r.n_rep)}/{int(r.n_events)}', ha='left' if run == 'old' else 'right', fontsize=8, color=col)
ax[1].plot([], [], color='#0f6c8a', lw=3, label='east catalogue (old-box rule)'); ax[1].plot([], [], color='#e6a100', lw=3, label='west catalogue (stricter rule)')
ax[1].axvspan(-124.65, -124.45, color='#0f6c8a', alpha=.07); ax[1].text(-124.55, 0.36, 'creeping zone\n(case 1 patch)', ha='center', fontsize=9, color='#0f6c8a')
ax[1].axvline(-125.2, color='#8a979d', ls=':', lw=1); ax[1].text(-125.198, 0.40, 'catalogue seam 125.2 W', fontsize=8, color='#5b6a71')
ax[1].set_ylim(0, 0.45); ax[1].set_ylabel('share of earthquakes (M >= 2.9)\nthat were repeaters before the M7')
ax[1].legend(loc='upper left', fontsize=8, frameon=False)
xe = X[(X.run == 'old') & X.seg.isin(['R_hyp', 'R_peak', 'R_fade'])]
ax[1].text(-124.86, 0.27, f'slipped stretch: 0 of {int(xe.n_events.sum())} at M >= 2.9 (east catalogue);\nif it were like the creeping zone: about {xe.expected_if_like_creeping_strip.sum():.0f} expected\n(same magnitudes and station coverage). At M 2.5-2.9: 7 % vs 32 %', fontsize=9, ha='center')
# (c) every repeater event through time, by longitude
pre = E[E.yr < T7]; post = E[E.yr >= T7]
ax[2].scatter(pre.Longitude, pre.yr, s=10, color='#0f6c8a', label='repeat before the M7')
ax[2].scatter(post.Longitude, post.yr, s=10, color='#c8321e', label='repeat after the M7')
b24 = pre[(pre.yr >= 2024.28) & (pre.yr < 2024.42) & (pre.Longitude < -125.0)]
ax[2].scatter(b24.Longitude, b24.yr, s=70, facecolor='none', edgecolor='#18242a', lw=1.3, label='Apr-Jun 2024 west-side burst')
f6 = E[E.fam == 6107].sort_values('yr').iloc[0]; ax[2].scatter([f6.Longitude], [f6.yr], marker='D', s=80, facecolor='white', edgecolor='#18242a', lw=1.6, zorder=5)
ax[2].annotate('F6107, 12 h before', (f6.Longitude, f6.yr), (f6.Longitude - 0.22, f6.yr - 1.6), fontsize=9, arrowprops=dict(arrowstyle='-', lw=.7))
ax[2].axhline(T7, color='#18242a', lw=1); ax[2].text(-125.53, T7 + 0.15, 'M7.0', fontsize=9)
ax[2].axvline(-125.2, color='#8a979d', ls=':', lw=1)
ax[2].set_ylabel('year'); ax[2].set_xlabel('longitude (events within 10 km of the M7 fault trace)'); ax[2].legend(loc='upper left', fontsize=8, frameon=True)
for a in ax:
    a.axvline(HYP, color='#18242a', lw=1, ls='--'); a.set_xlim(-125.55, -124.3)
ax[0].text(HYP + 0.005, ax[0].get_ylim()[1] * 0.85, 'hypocentre', fontsize=8)
ax[2].plot([-124.4, -124.4 + 5 / K], [2008.4] * 2, color='#18242a', lw=3); ax[2].text(-124.4, 2008.7, '5 km = location scatter', fontsize=8)
out = f'{R}/figures/m7_profile_draft.png'; plt.savefig(out, dpi=130, bbox_inches='tight'); print(out)
