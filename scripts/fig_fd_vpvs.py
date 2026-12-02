"""Draft figure (Fable plot design, plans/ferndale_vpvs_refine_advice.md): how much Vp/Vs changed in the 2022 M6.4 slip patch through
time, next to what the data could have seen. Catalogue picks only for now (open symbols); cross-correlation results to be added.
(a) map in fault coordinates: blocks, sources by period, stations coloured by median S time in the slip patch (rays crossing it);
(b) along-fault section: S-ray time per cell (|y| <= 2 km) sampled both before (2014-2021) and after the M6.4 (minimum of the two);
(c) Vp/Vs change in the slip patch per epoch (crossing rays, vs 2014-2021), floor = 2014-18 vs 2019-21;
(d) S-P change in the source blocks (ms, position-controlled).
Data: data/sci/ferndale_4d/{rays_cells.parquet, spcheck_pairs.parquet, spcheck_results.csv}; Shelly et al. (2024) slip.
-> figures/fd_vpvs_draft.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
R0 = '/home/seismic/LFE'; B = f'{R0}/data/sci/ferndale_4d'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
PF.style()
EPM = {'E1a': ('2014-01-01', '2019-01-01'), 'E1b': ('2019-01-01', '2021-12-20'), 'E2': ('2021-12-20', '2022-12-20'), 'E3a': ('2022-12-20', '2023-01-19'),
       'E3b': ('2023-01-19', '2024-12-05'), 'E5': ('2024-12-05', '2026-11-30')}
COL = {'E1a': '#1b7837', 'E1b': '#5aae61', 'E2': '#7a0177', 'E3a': '#a63603', 'E3b': '#e6550d', 'E5': '#9a7400'}
EVL = [('2021-12-20', 'Petrolia\ndoublet'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]
PATCH = dict(x=(0, 16), y=(-2, 2), z=(14, 22))
BLK = {'interseismic_box': dict(x=(5, 10), y=(-7, -4), z=(17, 20)), 'deep_west': dict(x=(-15, 3), y=(-12, -3), z=(22, 28)),
       'deep_east': dict(x=(3, 20), y=(-12, -3), z=(22, 28))}
J = pd.read_parquet(f'{B}/spcheck_pairs.parquet'); T = pd.read_csv(f'{B}/spcheck_results.csv')
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19]); R['x'], R['y'] = xy(R.lat.values, R.lon.values)
R['ep'] = None
for k, (a, b) in EPM.items():
    R.loc[(R.t >= a) & (R.t < b), 'ep'] = k
pk = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run/pick_table.csv', usecols=['code', 'slat', 'slon']).drop_duplicates('code')
pk['x'], pk['y'] = xy(pk.slat.values, pk.slon.values)
st = J[J.tS_patch > 0].groupby('code').tS_patch.median().rename('tp'); pk = pk.join(st, on='code')

fig = plt.figure(figsize=(22, 16)); gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1], width_ratios=[1, 1.25], hspace=0.38, wspace=0.18)
# (a) map
am = fig.add_subplot(gs[0, 0])
for k in EPM:
    s = R[R.ep == k]; am.scatter(s.x, s.y, s=6, c=COL[k], lw=0, alpha=.7, label=k)
q = pk[pk.x.between(-60, 110) & pk.y.between(-70, 50)]
sc = am.scatter(q.x, q.y, c=q.tp.fillna(0), cmap='viridis', vmin=0, vmax=1.0, marker='^', s=70, edgecolor='k', lw=.6, zorder=4)
for nm, c, col in [('slip patch', PATCH, 'k')] + [(n, c, '#444444') for n, c in BLK.items()]:
    am.add_patch(Rectangle((c['x'][0], c['y'][0]), c['x'][1] - c['x'][0], c['y'][1] - c['y'][0], fill=False, ec=col, lw=1.8 if nm == 'slip patch' else 1.0,
                           ls='-' if nm == 'slip patch' else '--', zorder=5))
am.axhline(0, color='#E69F00', lw=2, alpha=.5); am.set_xlim(-60, 110); am.set_ylim(-70, 50); am.set_aspect('equal')
am.set_xlabel('along fault (km)'); am.set_ylabel('across fault (km, NNW +)')
am.set_title('(a) Sources, stations (▲) and blocks', loc='left', fontsize=15, fontweight='bold')
cb = fig.colorbar(sc, ax=am, fraction=0.03, pad=0.01); cb.set_label('S time in patch (s)')
am.legend(fontsize=10, markerscale=2.5, loc='lower left', ncol=3)
# (b) section: S-ray time per cell sampled before and after
ab = fig.add_subplot(gs[0, 1])
C = pd.read_parquet(f'{B}/rays_cells.parquet', filters=[('phase', '==', 'S')]); C = C[C.iy.between(-2, 1)]
ep = R.set_index('id').ep; C['ep'] = C.eid.map(ep)
pre = C[C.ep.isin(['E1a', 'E1b'])].groupby(['ix', 'iz']).t_s.sum(); post = C[C.ep.isin(['E3a', 'E3b'])].groupby(['ix', 'iz']).t_s.sum()
both = pd.concat([pre.rename('pre'), post.rename('post')], axis=1).fillna(0).min(axis=1).reset_index()
gx, gz = np.arange(-20, 55), np.arange(0, 40); M = np.full((len(gz), len(gx)), np.nan)
for r in both.itertuples():
    if -20 <= r.ix < 55 and 0 <= r.iz < 40 and r[3] > 0:
        M[r.iz, r.ix + 20] = r[3]
pm = ab.pcolormesh(gx + 0.5, gz + 0.5, np.log10(M), cmap='magma_r', vmin=-1, vmax=1.5, shading='nearest')
ab.add_patch(Rectangle((PATCH['x'][0], PATCH['z'][0]), 16, 8, fill=False, ec='k', lw=1.8))
ab.set_xlim(-20, 55); ab.set_ylim(35, 0); ab.set_aspect('equal'); ab.set_xlabel('along fault (km)'); ab.set_ylabel('depth (km)')
ab.set_title('(b) S-ray sampling both before and after the M6.4', loc='left', fontsize=15, fontweight='bold')
cb = fig.colorbar(pm, ax=ab, fraction=0.025, pad=0.01); cb.set_label('log10 S time (s)')
# (c) slip-patch Vp/Vs change through time
ac = fig.add_subplot(gs[1, :])
sp = T[(T.variant == 'main') & (T.block == 'slip_patch_crossing')]
null = sp[(sp.ref == 'E1a') & (sp.cmp == 'E1b')].iloc[0]
mid = lambda k: pd.Timestamp(EPM[k][0]) + (pd.Timestamp(EPM[k][1]) - pd.Timestamp(EPM[k][0])) / 2
ac.axhspan(-2 * null.sd_pct, 2 * null.sd_pct, color='#dddddd', zorder=0, label='±2σ of the 2014–18 vs 2019–21 comparison (no big quake)')
ac.plot([pd.Timestamp('2014-01-01'), pd.Timestamp('2021-12-20')], [0, 0], color=COL['E1a'], lw=5, label='reference 2014–2021')
for r in sp[sp.ref == 'E1'].itertuples():
    t0, t1 = pd.Timestamp(EPM[r.cmp][0]), pd.Timestamp(EPM[r.cmp][1])
    ac.errorbar(mid(r.cmp), r.dlnVpVs_if_in_block_pct, yerr=2 * r.sd_pct, fmt='o', mfc='white', mec=COL[r.cmp], ecolor=COL[r.cmp], ms=11, mew=2, capsize=5, zorder=3)
    ac.plot([t0, t1], [r.dlnVpVs_if_in_block_pct] * 2, color=COL[r.cmp], lw=2, zorder=2)
for d, lab in EVL:
    ac.axvline(pd.Timestamp(d), color='#c0392b', ls='--', lw=1.2); ac.text(pd.Timestamp(d), ac.get_ylim()[1] if False else 9.5, lab, ha='center', va='top', fontsize=12, color='#c0392b')
ac.set_ylim(-12, 10); ac.set_xlim(pd.Timestamp('2014-01-01'), pd.Timestamp('2026-12-01')); ac.axhline(0, color='k', lw=.8)
ac.set_ylabel('Vp/Vs change in the slip patch (%)\n(at fixed Vp; ±2σ)')
ax2 = ac.twinx(); ax2.set_ylim(np.array(ac.get_ylim()) * 10); ax2.set_ylabel('S−P change per 1 s of S in the patch (ms)')
ac.set_title('(c) Slip patch, rays crossing it from sources outside (catalogue picks; open symbols). 2σ detection limit ~4–6 %', loc='left', fontsize=15, fontweight='bold')
ac.legend(loc='lower left', fontsize=12)
# (d) source blocks, ms
ad = fig.add_subplot(gs[2, :]); off = {'interseismic_box': -40, 'deep_west': 0, 'deep_east': 40}; mk = {'interseismic_box': 'o', 'deep_west': 's', 'deep_east': 'D'}
bb = T[(T.variant == 'main') & T.block.isin(list(BLK)) & T.pos_control]
for blk in BLK:
    q = bb[(bb.block == blk) & (bb.ref == 'E1')]; nl = bb[(bb.block == blk) & (bb.ref == 'E1a') & (bb.cmp == 'E1b')]
    for r in q.itertuples():
        ad.errorbar(mid(r.cmp) + pd.Timedelta(days=off[blk]), r.dSP_ms, yerr=2 * r.sd_ms, fmt=mk[blk], mfc='white', mec=COL[r.cmp], ecolor=COL[r.cmp], ms=9, mew=2, capsize=4)
    if len(nl):
        n_ = nl.iloc[0]; ad.errorbar(pd.Timestamp('2016-07-01') + pd.Timedelta(days=off[blk] * 3), n_.dSP_ms, yerr=2 * n_.sd_ms, fmt=mk[blk], color='#888888', ms=9, capsize=4)
    ad.plot([], [], mk[blk], mfc='white', mec='k', label=blk.replace('_', ' '))
ad.plot([], [], 'o', color='#888888', label='2019–21 minus 2014–18 (null), per block')
for d, lab in EVL:
    ad.axvline(pd.Timestamp(d), color='#c0392b', ls='--', lw=1.2)
ad.axhline(0, color='k', lw=.8); ad.set_xlim(pd.Timestamp('2014-01-01'), pd.Timestamp('2026-12-01'))
ad.set_ylabel('S−P change vs 2014–21 (ms, ±2σ)')
ad.set_title('(d) Source blocks (sources inside each block; position-controlled), catalogue picks', loc='left', fontsize=15, fontweight='bold')
ad.legend(fontsize=11.5, ncol=4, loc='lower left')
fig.suptitle('Ferndale fault: Vp/Vs change through time — catalogue-pick estimates (draft; cross-correlation times to come)', fontsize=21, fontweight='bold', y=0.96)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_vpvs_draft')
