"""Draft figure: Ferndale-fault hypoDD relocation, catalogue (left) vs relocated (right).
Rows: map; along-strike section (x vs depth); cross-fault sections (y vs depth) for x bins. Usage: fig_hdd_before_after.py [tag]"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R0 = '/home/seismic/LFE'; tag = sys.argv[1] if len(sys.argv) > 1 else 'main'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
exec(src[:src.index('Ev = pd.read_csv')], globals())          # fitted trace, xy()
D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_{tag}/reloc.csv')
D['x0'], D['y0'] = xy(D.latitude, D.longitude); D['x1'], D['y1'] = xy(D.lat, D.lon)
col = {'other': '#9a9a9a', 'patch (other years)': '#56B4E9', '2015-16 swarm': '#0072B2', 'Fortuna 2014': '#009E73', 'M6.4 + aftershocks': '#D55E00'}
order = list(col)
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
XB = [(-15, 3), (3, 13), (13, 22), (22, 35), (35, 50)]
fig = plt.figure(figsize=(16, 12.5))
gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.75, 0.9], hspace=0.18, wspace=0.12)
for k, (lab, la, lo, z, xx, yy) in enumerate([('catalogue (NCSN)', 'latitude', 'longitude', 'depth_cat', 'x0', 'y0'),
                                             (f'hypoDD relocated ({len(D)} events)', 'lat', 'lon', 'depth', 'x1', 'y1')]):
    am = fig.add_subplot(gs[0, k]); ax = fig.add_subplot(gs[1, k])
    sg = gs[2, k].subgridspec(1, len(XB), wspace=0.08); ac = [fig.add_subplot(sg[0, j]) for j in range(len(XB))]
    for g in order:
        s = D[D.grp == g]; sz = 2 + 2.5 * np.clip(s.mag, 0, 4) ** 2
        am.scatter(s[lo], s[la], s=sz, c=col[g], alpha=.65, lw=0, label=f'{g} ({len(s)})' if k == 0 else None)
        ax.scatter(s[xx], s[z], s=sz, c=col[g], alpha=.65, lw=0)
        for j, (a, b) in enumerate(XB):
            q = s[s[xx].between(a, b)]
            ac[j].scatter(q[yy], q[z], s=2 + 2.5 * np.clip(q.mag, 0, 4) ** 2, c=col[g], alpha=.65, lw=0)
    am.plot(coast.iloc[:, 0], coast.iloc[:, 1], 'k', lw=.8)
    xs = np.array([-15, 50]); L = lambda x, y: (EPI[1] + (O[0] + x * U[0] + y * V[0]) / KX, EPI[0] + (O[1] + x * U[1] + y * V[1]) / KY)
    am.plot(*L(xs, 0 * xs), color='#E69F00', lw=1.5, ls='--')
    am.plot(EPI[1], EPI[0], '*', ms=18, mfc='gold', mec='k')
    am.set_xlim(-124.65, -123.80); am.set_ylim(40.36, 40.73); am.set_aspect(1 / np.cos(np.radians(40.55)))
    am.set_title(f'({"ab"[k]}) {lab}', loc='left', fontsize=13)
    if k == 0: am.legend(fontsize=9, loc='lower right', markerscale=1.5)
    ax.set_xlim(-15, 50); ax.set_ylim(32, 5); ax.set_xlabel('along fault x (km, ENE +)'); ax.set_ylabel('depth (km)')
    ax.set_aspect('equal'); ax.set_title(f'({"cd"[k]}) along-strike section (all y)', loc='left', fontsize=13)
    for j, (a, b) in enumerate(XB):
        ac[j].set_xlim(-12, 8); ac[j].set_ylim(32, 5); ac[j].set_aspect('equal'); ac[j].axvline(0, color='#E69F00', lw=1, ls='--')
        ac[j].set_title(f'x {a}..{b} km', fontsize=10); ac[j].set_xlabel('y (km, NNW +)', fontsize=9)
        if j: ac[j].set_yticklabels([])
        else: ac[j].set_ylabel('depth (km)')
    ac[0].text(0, 1.13, f'({"ef"[k]}) cross-fault sections (looking ENE; fault trace at y = 0)', transform=ac[0].transAxes, fontsize=13)
fig.suptitle('Ferndale fault 2014-2026: catalogue vs hypoDD (catalogue P+S differential times, 1-D Furlong 2024)', fontsize=14, y=0.995)
fig.savefig(f'{R0}/figures/hdd_before_after_{tag}.png', dpi=100, bbox_inches='tight')
print('saved')
