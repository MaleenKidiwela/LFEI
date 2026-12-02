"""Event selection for the Ferndale-fault hypoDD relocation (user 2026-12-01): every catalogue earthquake on/around the 2022 M6.4
fault (trace fitted to its aftershocks, az ~72 deg), the 2014 Fortuna swarm (on the ENE end) and the 2015-16 swarm patch (~6 km south).
Box in fault coordinates: x -15..50 km along strike, y -12..+8 km across, depth 0-40 km (generous; hypoDD needs neighbours), 2014-2026 (user).
Output data/sci/ferndale_hypodd/selected.csv + figures/hdd_selection.png."""
import os, sys, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
# reuse the fitted trace / zones exactly (code up to the zone() definition)
exec(src[:src.index('Ev = pd.read_csv')], globals())
C = _C.copy(); C = C[C.t >= '2014-01-01']
C['x'], C['y'] = xy(C.latitude, C.longitude)
sel = C[C.x.between(-15, 50) & C.y.between(-12, 8) & C.depth.between(0, 40)].copy()
sel['grp'] = 'other'
inb = sel.depth.between(10, 30)
fort = inb & sel.t.between('2014-03-01', '2014-12-31') & (sel.x > 22) & (sel.y.abs() <= 4)
p1516 = inb & in_patch(sel.latitude, sel.longitude, sel.depth) & sel.t.between('2015-09-01', '2016-12-31')
patch = inb & in_patch(sel.latitude, sel.longitude, sel.depth) & ~p1516
m64 = sel.t >= '2022-12-20 10:34'
sel.loc[patch, 'grp'] = 'patch (other years)'; sel.loc[m64, 'grp'] = 'M6.4 + aftershocks'
sel.loc[fort, 'grp'] = 'Fortuna 2014'; sel.loc[p1516, 'grp'] = '2015-16 swarm'
pk = pd.read_csv(f'{R0}/data/catalogs/ncedc_picks_studybox.csv', usecols=['event_id', 'phase'])
npk = pk.groupby('event_id').phase.value_counts().unstack(fill_value=0)
sel['eid'] = sel.id.astype(str).str.replace('^nc', '', regex=True)
npk.index = npk.index.astype(str)
sel['nP'] = sel.eid.map(npk.get('P')).fillna(0).astype(int); sel['nS'] = sel.eid.map(npk.get('S')).fillna(0).astype(int)
os.makedirs(f'{R0}/data/sci/ferndale_hypodd', exist_ok=True)
sel.drop(columns=['t']).assign(time=pd.to_datetime(sel.time)).to_csv(f'{R0}/data/sci/ferndale_hypodd/selected.csv', index=False)
print('selected', len(sel), 'M range', sel.mag.min(), sel.mag.max())
print(sel.groupby('grp').agg(n=('id', 'size'), M15=('mag', lambda m: (m >= 1.5).sum()), withpicks=('nP', lambda p: (p > 0).sum())))
print('by year', sel.groupby(sel.t.dt.year).size().to_dict())
col = {'other': '#9a9a9a', 'patch (other years)': '#56B4E9', '2015-16 swarm': '#0072B2', 'Fortuna 2014': '#009E73', 'M6.4 + aftershocks': '#D55E00'}
fig = plt.figure(figsize=(15, 10)); gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
am = fig.add_subplot(gs[0, 0]); ax = fig.add_subplot(gs[0, 1]); at = fig.add_subplot(gs[1, :])
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
for g in col:
    s = sel[sel.grp == g]; sz = 2 + 3 * np.clip(s.mag, 0, 4) ** 2
    am.scatter(s.longitude, s.latitude, s=sz, c=col[g], alpha=.6, lw=0, label=f'{g} ({len(s)})')
    ax.scatter(s.x, s.depth, s=sz, c=col[g], alpha=.6, lw=0)
    at.scatter(s.t, s.x, s=sz, c=col[g], alpha=.6, lw=0)
am.plot(coast.iloc[:, 0], coast.iloc[:, 1], 'k', lw=.8)
xs = np.array([-15, 50]); L = lambda x, y: (EPI[1] + (O[0] + x * U[0] + y * V[0]) / KX, EPI[0] + (O[1] + x * U[1] + y * V[1]) / KY)
am.plot(*L(xs, 0 * xs), color='#E69F00', lw=2)
bx = np.array([[-15, -12], [50, -12], [50, 8], [-15, 8], [-15, -12]]); am.plot(*L(bx[:, 0], bx[:, 1]), 'k--', lw=1)
am.set_xlim(sel.longitude.min() - .05, sel.longitude.max() + .05); am.set_ylim(sel.latitude.min() - .05, sel.latitude.max() + .05)
am.set_aspect(1 / np.cos(np.radians(40.5))); am.legend(fontsize=9, loc='lower left'); am.set_title('(a) selected events (box dashed; fault trace orange)', loc='left')
ax.invert_yaxis(); ax.set_xlabel('along fault x (km, ENE +)'); ax.set_ylabel('depth (km)'); ax.set_title('(b) along-strike section', loc='left')
at.set_ylabel('along fault x (km)'); at.set_title('(c) time vs along-strike position', loc='left')
fig.tight_layout(); fig.savefig(f'{R0}/figures/hdd_selection.png', dpi=110)
