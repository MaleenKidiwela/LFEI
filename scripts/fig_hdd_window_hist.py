"""Histograms of the hypoDD-relocated events in one time window (user 2026-12-01: Jan 2014 (was Sep 2015) - 20 Dec 2021, within +-7 km of the fault).
(a) events per month vs time, (b) depth histogram. -> figures/hdd_hist_2014_2021_y7.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())
PF.style()
T0, T1, YMAX = pd.Timestamp('2014-01-01'), pd.Timestamp('2021-12-20 20:10'), 7.0
D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); D['x'], D['y'] = xy(D.lat, D.lon)
D['t'] = pd.to_datetime(D.time.str[:19])
S = D[(D.t >= T0) & (D.t < T1) & (D.y.abs() <= YMAX)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 6), gridspec_kw=dict(width_ratios=[2.6, 1], wspace=0.15))
bins = pd.date_range('2014-01-01', '2022-01-01', freq='MS')
n_, _, _ = a1.hist(S.t, bins=bins, color='#0072B2', edgecolor='white', lw=.6); a1.set_ylim(0, n_.max() + 2.5)
a1.set_ylabel('count (events per month)'); a1.set_xlim(T0, pd.Timestamp('2022-01-01'))
for d, lab in ((pd.Timestamp('2014-06-15'), '2014 Fortuna\nswarm'), (pd.Timestamp('2016-02-20'), '2015–16 swarm\nmain burst'), (pd.Timestamp('2017-11-13'), 'Nov 2017\nburst')):
    a1.text(d, a1.get_ylim()[1] - 0.2, lab, ha='center', va='top', fontsize=12, color=PF.MUTED)
a1.set_title(f'(a) Events per month, Jan 2014 – 20 Dec 2021 ({len(S)} events within ±{YMAX:g} km of the fault)', loc='left', fontweight='bold')
a1.grid(axis='y', color='#ececec')
a2.hist(S.depth, bins=np.arange(12, 30.5, 0.5), orientation='horizontal', color='#0072B2', edgecolor='white', lw=.6)
a2.set_ylim(30, 12); a2.set_ylabel('depth (km)'); a2.set_xlabel('count (events per 0.5 km)')
a2.set_title('(b) Depth', loc='left', fontweight='bold'); a2.grid(axis='x', color='#ececec')
for q in (a1, a2):
    q.spines[['top', 'right']].set_visible(False)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'hdd_hist_2014_2021_y7')
m = S.set_index('t').resample('YS').size(); print('per year', m.to_dict())
print('depth: <=21 km', (S.depth <= 21).sum(), ' >21 km', (S.depth > 21).sum(), ' busiest months', S.t.dt.to_period('M').value_counts().head(5).to_dict())
