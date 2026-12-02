#!/usr/bin/env python3
"""Combined fault figure (draft for the user): Vp/Vs on and around the Ferndale fault, 2014-2026.

One message: no change of Vp/Vs is resolved on the 2022 M6.4 fault, before/after the M6.4 or through 2022-26; the
panels show the size of change the data could have seen.
  (a) map and section (fault coordinates, true scale): 2022 slip box, the S rays from the pre-M6.4 sources of the
      M6.4 link pairs to the crossing stations (BK.JCC, NC.KHMB, NP.1586, NP.15821, CE.89255), the aftershocks and the
      interseismic clusters.
  (b) M6.4 before/after, path average in the slip box: main number (cc0.7, strong motion included, era_major,
      links only) with its variants; grey band = 2-sigma detection limit of the main number.
  (c) aftershock zone 2022-26: S-P change common to the stations (ms; right axis % Vp/Vs-equivalent over the S time
      in the box), relative to 90-365 d; M7.0 line; candidate log-time slope (wide product and strictest selection).
  (d) fault-crossing series 2015-26: change along the S path through the fault zone for the interseismic-cluster
      sources (% at fixed Vp), wide and cc07; estimable points only.
Inputs: data/sci/ferndale_vpvs_cc/timelapse_{v2hn07_major,v2hn07_strict,v2hn08_major,v2cc07_mainpos,v2cc08_ccpos}_*,
        data/sci/ferndale_vpvs_ts/ts_{v2_ccpos_f,v2hn_mainpos}_*, rays data/sci/ferndale_4d_all56_cc, ferndale_4d_hn,
        products data/sci/ferndale_ccdt_hn_v2_s07, positions run_cc_main.
Output: figures/fd_vpvs_fault_final.png
Usage: ~/anaconda3/envs/lfe/bin/python -I scripts/fig_fd_vpvs_fault_final.py
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_insitu_cc as IS                                        # noqa: E402

TS = pd.Timestamp
T64, T70, TDB, T68 = TS('2022-12-20 10:34'), TS('2024-12-05 18:44'), TS('2021-12-20 20:10'), TS('2014-03-10 05:18')
CC, TSD = f'{ROOT}/data/sci/ferndale_vpvs_cc', f'{ROOT}/data/sci/ferndale_vpvs_ts'
INK, MUTED, BAND, HUE, HUE2 = '#1f2328', '#6b7280', '#e5e7eb', '#1f5fa8', '#c2410c'
STA_COL = {'BK.JCC': '#1f5fa8', 'NC.KHMB': '#7c3aed', 'NP.1586': '#c2410c', 'NP.15821': '#b45309', 'CE.89255': '#0f766e'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False})
xy = IS.fault_xy()
R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_cc_main/reloc.csv')
R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)
R['t'] = pd.to_datetime(R.time.str[:19])

# ------------------------------------------------------------------ station positions
sl = []
for fn in ('sta_ncedc', 'sta_iris', 'sta_ncedc_wide', 'sta_iris_wide'):
    try:
        sl.append(pd.read_csv(f'{ROOT}/data/stations/{fn}.txt', sep='|', comment='#', header=None, usecols=[0, 1, 2, 3], names=['net', 'sta', 'lat', 'lon']))
    except FileNotFoundError:
        pass
hn = pd.read_csv(f'{ROOT}/data/sci/ferndale_hn/cha_hn.txt', sep='|', comment='#', header=None, usecols=[0, 1, 4, 5], names=['net', 'sta', 'lat', 'lon'])
sl.append(hn)
st = pd.concat(sl)
st['code'] = st.net.astype(str).str.strip() + '.' + st.sta.astype(str).str.strip()
st = st.groupby('code')[['lat', 'lon']].median()
st.loc['NP.15821'] = (40.69765, -124.19183)                          # site of NP.1582 2018-10 .. 2024-12 (scripts/sci_fd_hn.py)
st['fx'], st['fy'] = xy(st.lat.values, st.lon.values)

# ------------------------------------------------------------------ crossing rays of the M6.4 link pairs
Q = pd.read_parquet(f'{ROOT}/data/sci/ferndale_ccdt_hn_v2_s07/sp_pairs.parquet')
Q = Q[Q.sel_main & Q.same_era_major]
Q = Q[(Q.t_i < T64) & (Q.t_j >= T64)]
n = Q.groupby(['ki', 'kj']).sta.transform('size')
Q = Q[n >= 5]
early = {s: set(Q.evid_i[Q.sta == s]) for s in STA_COL}
cells = []
for d, codes in ((f'{ROOT}/data/sci/ferndale_4d_all56_cc', ['JCC', 'KHMB']), (f'{ROOT}/data/sci/ferndale_4d_hn', ['1586', '15821', '89255'])):
    C = pd.read_parquet(f'{d}/rays_cells.parquet', filters=[('phase', '==', 'S'), ('code', 'in', codes)])
    C['code'] = C.code.astype(str)
    for c in codes:
        s = [k for k in STA_COL if k.endswith('.' + c)][0]
        e = early[s]
        g = C[(C.code == c) & C.eid.isin(e)]
        if len(g):
            cells.append(g.assign(sta=s, n_ev=len(e)))
cells = pd.concat(cells) if cells else pd.DataFrame()

# ------------------------------------------------------------------ M6.4 numbers
def m64(tag, label):
    S = pd.read_csv(f'{CC}/timelapse_{tag}_summary.csv')
    r = S[S.result == 'M6.4 after-before, links only'].iloc[0]
    jk = r.jk_sigma_pct if np.isfinite(r.jk_sigma_pct) else np.nan
    return dict(label=label, est=r.est_pct, boot=r.sd_boot_pct, jk=jk, noise=np.nanmax([r.sd_boot_pct, jk]), rows=int(r.n_link_rows_X),
                late=int(r.n_link_ev_late), pairs=int(r.n_link_pairs))


M = [m64('v2hn07_major', 'main: cc0.7, strong motion incl., era_major'), m64('v2hn07_strict', 'strict response eras'),
     m64('v2hn08_major', 'cc0.8'), m64('v2cc07_mainpos', 'strong motion left out (56 stations)'),
     m64('v2cc08_ccpos', '56 stations, cc0.8, cc positions')]
J = pd.read_csv(f'{CC}/timelapse_v2hn07_major_jackknife.csv')
J = J[(J.variant == 'main') & (J.model == 'two_bins') & (J.static == 'links') & (J.block == 'patch') & (J.contrast == 'post-pre')]
J1 = J[J.dropped.isin(list(STA_COL) + ['NC.KRP'])]
L = pd.read_csv(f'{CC}/timelapse_v2hn07_major_links.csv')
L = L[~L.variant.isin(['sta_bin_terms', 'sep>0.5', 'cc>=0.9', 'ctrl_south+north'])]

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1], hspace=0.55, wspace=0.42)
ga = gs[0, 0].subgridspec(2, 1, height_ratios=[1.25, 1], hspace=0.35)
am, asx = fig.add_subplot(ga[0]), fig.add_subplot(ga[1])
pre, post = R[R.t < T64], R[R.t >= T64]
for ax, ycol, yl in ((am, 'fy', 'across fault, km'), (asx, 'depth', 'depth, km')):
    ax.scatter(post.fx, post[ycol], s=3, color='#cbd5e1', lw=0, zorder=1, label='events after the M6.4')
    ax.scatter(pre.fx, pre[ycol], s=3, color=MUTED, lw=0, zorder=1, label='events before the M6.4')
    if len(cells):
        for s, c in STA_COL.items():
            g = cells[cells.sta == s]
            if not len(g):
                continue
            k = g.groupby(['ix', 'iy' if ycol == 'fy' else 'iz']).t_s.sum().reset_index()
            k = k[k.t_s > 0.05 * g.n_ev.iloc[0]]
            ax.scatter(k.ix + 0.5, k.iloc[:, 1] + 0.5, s=6, marker='s', color=c, alpha=0.35, lw=0, zorder=2)
    if ycol == 'fy':
        ax.plot([0, 16, 16, 0, 0], [-2, -2, 2, 2, -2], color=INK, lw=1.2, zorder=4)
        ax.axhline(0, color=INK, lw=0.5, ls=':')
    else:
        ax.plot([0, 16, 16, 0, 0], [14, 14, 22, 22, 14], color=INK, lw=1.2, zorder=4)
    ax.set_ylabel(yl)
    ax.set_aspect('equal')
am.set_xlim(-12, 42)
am.set_ylim(-14, 14)
asx.set_xlim(-12, 42)
asx.set_ylim(30, 0)
asx.set_xlabel('along the M6.4 fault, km')
for s, c in STA_COL.items():
    if s in st.index:
        x_, y_ = st.loc[s, ['fx', 'fy']]
        x_, y_ = float(np.clip(x_, -11.5, 41.5)), float(np.clip(y_, -13.5, 13.5))
        am.scatter([x_], [y_], marker='v', s=55, color=c, edgecolor='white', lw=0.6, zorder=5)
        off = {'BK.JCC': -2.2, 'NC.KHMB': 0.6}.get(s, 0.6)
        out_ = abs(float(st.loc[s, 'fy'])) >= 13.5 or float(st.loc[s, 'fx']) > 41.5
        am.text(x_ - (9 if out_ else -0.8), y_ + off, s.split('.')[1] + (' (off map)' if out_ else ''), fontsize=7.5, color=c, zorder=5)
am.text(0.2, 2.6, '2022 slip box', fontsize=7.5, color=INK)
am.legend(loc='lower right', fontsize=7, frameon=False, markerscale=3)
am.set_title('(a) S rays of the M6.4 link pairs, from the pre-M6.4 sources\n    (coloured cells) to the crossing stations; true scale', loc='left',
             fontsize=9.5, color=INK)

# (b) M6.4
ab = fig.add_subplot(gs[0, 1])
main = M[0]
ab.axvspan(-2 * main['noise'], 2 * main['noise'], color=BAND, zorder=0)
ab.axvline(0, color=MUTED, lw=0.6)
ys = np.arange(len(M))[::-1]
for y, m in zip(ys, M):
    c = HUE if y == ys[0] else INK
    ab.plot([m['est'] - 2 * m['noise'], m['est'] + 2 * m['noise']], [y, y], color=c, lw=0.8)
    ab.plot([m['est'] - m['noise'], m['est'] + m['noise']], [y, y], color=c, lw=3, solid_capstyle='round')
    ab.plot([m['est']], [y], 'o', color=c, mec='white', ms=8, zorder=5)
    ab.text(1.0, y + 0.3, f"{m['est']:+.2f} ± {m['noise']:.2f} %; {m['rows']} rows, {m['late']} later ev.", va='center', ha='right', fontsize=7, color=MUTED)
yj = -1.2
ab.plot([J1.est_pct.min(), J1.est_pct.max()], [yj, yj], color=MUTED, lw=5, alpha=0.6, solid_capstyle='butt')
ab.text(1.0, yj + 0.3, f'one crossing station left out: {J1.est_pct.min():+.2f} .. {J1.est_pct.max():+.2f} %', va='center', ha='right', fontsize=7, color=MUTED)
yl_ = -2.0
ab.plot([L.est_pct.min(), L.est_pct.max()], [yl_, yl_], color=MUTED, lw=5, alpha=0.6, solid_capstyle='butt')
ab.text(1.0, yl_ + 0.3, f'{len(L)} other link selections: {L.est_pct.min():+.2f} .. {L.est_pct.max():+.2f} %', va='center', ha='right', fontsize=7, color=MUTED)
ab.set_yticks(list(ys) + [yj, yl_])
ab.set_yticklabels([m['label'] for m in M] + ['station jackknife', 'link options'], fontsize=7.5)
ab.set_xlim(-1.6, 1.6)
ab.set_ylim(-2.6, len(M) - 0.4)
ab.set_xlabel('Vp/Vs change across the M6.4, % (path average in the slip box, fixed Vp)')
ab.text(0.0, -0.2, f"grey: 2σ detection limit of the main number, ±{2 * main['noise']:.1f} %   (point ± 1σ thick, 2σ thin; σ = max of event "
        "bootstrap and station jackknife)", transform=ab.transAxes, fontsize=7, color=MUTED)
ab.set_title(f"(b) Slip patch, after minus before the M6.4: {main['est']:+.2f} ± {main['noise']:.2f} %, no change resolved\n"
             f"    {main['pairs']} link pairs", loc='left', fontsize=9.5, color=INK)
ab.spines['left'].set_visible(False)
ab.tick_params(axis='y', length=0)

# (c) aftershock zone
ac = fig.add_subplot(gs[1, 0])
S = pd.read_csv(f'{TSD}/ts_v2_ccpos_f_summary.csv')
B = pd.read_csv(f'{TSD}/ts_v2_ccpos_f_bins.csv')
q = S[(S.region == 'aftershock') & S.main_product & (S.kind_ == 'series')].set_index('contrast')
b = B[(B.region == 'aftershock') & (B['product'] == 'wide')]
dd = lambda t: max((TS(t) - T64) / pd.Timedelta('1D'), 0.05)          # noqa: E731
fl = S[(S.region == 'aftershock') & S.main_product & (S.kind_ == 'floor')]
Xmed = float(S[(S.region == 'aftershock') & S.main_product].X_med_s.median())
ac.axhline(0, color=MUTED, lw=0.6)
for r in b.itertuples():
    x0, x1, xm = dd(r.start), dd(min(TS(r.end), TS('2026-11-30'))), dd(r.mid) if isinstance(r.mid, str) and r.mid else dd(r.start)
    if r.is_ref:
        ac.plot([x0, x1], [0, 0], color=INK, lw=1)
        ac.plot([xm], [0], 's', mfc='white', mec=INK, ms=6, zorder=5)
        continue
    k = f'{r.bin} - E'
    if k not in q.index or not bool(q.estimable_pt.get(k, True)):
        continue
    y, s = q.est[k], q.noise[k]
    ac.plot([x0, x1], [y, y], color=HUE, lw=1, alpha=0.45)
    ac.plot([xm, xm], [y - 2 * s, y + 2 * s], color=HUE, lw=0.8)
    ac.plot([xm, xm], [y - s, y + s], color=HUE, lw=2.8, solid_capstyle='round')
    ac.plot([xm], [y], 'o', color=HUE, mec='white', ms=7, zorder=5)
Sl = pd.read_csv(f'{TSD}/ts_v2_ccpos_f_slope.csv')
Sl = Sl[(Sl.variant == 'main') & (Sl.kind == 'ms') & Sl.contrast.str.startswith('slope')].set_index('product')
Rh = pd.read_csv(f'{TSD}/ts_v2hn_mainpos_results.csv')
hn_all = Rh[(Rh.variant == 'slope:all stations') & (Rh['product'] == 'wide+hn') & (Rh.kind == 'ms') & Rh.contrast.str.startswith('slope')]
tE = np.log10(dd(b[b.is_ref].mid.iloc[0]))
tt = np.logspace(np.log10(0.05), np.log10(716), 50)
for prod, ls in (('wide', '--'), ('cc08', ':')):
    if prod in Sl.index:
        ac.plot(tt, Sl.est[prod] * (np.log10(tt) - tE), color=INK, lw=1, ls=ls, zorder=3)
ac.axvline(716.3, color=INK, lw=0.8, ls=(0, (4, 3)))
ac.text(716.3, 1.01, 'M7.0', transform=ac.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
ac.set_xscale('log')
ac.set_xticks([0.1, 1, 10, 100, 1000])
ac.set_xticklabels(['0.1', '1', '10', '100', '1000'])
ac.set_xlim(0.05, 1500)
ac.set_ylim(-25, 25)
ac.set_xlabel('days after the M6.4 (log)')
ac.set_ylabel('S-P change common to the stations, ms\n(relative to 90-365 d)')
sec = ac.secondary_yaxis('right', functions=(lambda y: y / 10 / Xmed, lambda p: p * 10 * Xmed))
sec.set_ylabel(f'% Vp/Vs-equiv. over {Xmed:.1f} s in box')
w, c8 = Sl.loc['wide'], Sl.loc['cc08']
hs = f'; wide + strong motion, all stations {hn_all.est.iloc[0]:+.2f} ± {hn_all.sd.iloc[0]:.2f}' if len(hn_all) else ''
ac.text(0.0, -0.24, f"lines: candidate log-time slope, ms per decade — wide (dashed) {w.est:+.1f} ± {w.noise:.1f}; strictest selection (dotted) "
        f"{c8.est:+.1f} ± {c8.noise:.1f}{hs}.\nCandidate trend, consistent in sign with recovery, not separable from aftershock migration or a shallow change.",
        transform=ac.transAxes, fontsize=7, color=MUTED)
ac.set_title('(c) Aftershock zone on the M6.4 plane, 2022-26: no change between time bins,\n    no step at the M7.0 (wide product; point ± 1σ thick, 2σ thin)',
             loc='left', fontsize=9.5, color=INK)

# (d) fault-crossing series
ad = fig.add_subplot(gs[1, 1])
qf = S[(S.region == 'faultcross') & (S.kind_ == 'series')]
bf = B[(B.region == 'faultcross') & (B['product'] == 'wide')].set_index('bin')
ad.axhline(0, color=MUTED, lw=0.6)
for prod, c, dx in (('wide', HUE, -25), ('cc07', HUE2, 25)):
    qq = qf[qf['product'] == prod].set_index('contrast')
    ref = bf.index[bf.is_ref][0]
    for bn, r in bf.iterrows():
        xm = TS(r.mid) + pd.Timedelta(f'{dx}D') if isinstance(r.mid, str) and r.mid else None
        if xm is None:
            continue
        if bn == ref:
            if prod == 'wide':
                ad.plot([TS(r.start), TS(r.end)], [0, 0], color=INK, lw=1)
                ad.plot([TS(r.mid)], [0], 's', mfc='white', mec=INK, ms=6, zorder=5)
            continue
        k = f'{bn} - {ref}'
        if k not in qq.index or not bool(qq.estimable_pt.get(k, True)) or qq.n_link_pairs.get(k, 0) < 5:
            continue
        y, s = qq.est[k], qq.noise[k]
        ad.plot([xm, xm], [y - 2 * s, y + 2 * s], color=c, lw=0.8)
        ad.plot([xm, xm], [y - s, y + s], color=c, lw=2.8, solid_capstyle='round')
        ad.plot([xm], [y], 'o', color=c, mec='white', ms=7, zorder=5, label=prod if bn == 'P4' else None)
        if prod == 'wide':
            ad.plot([TS(r.start), min(TS(r.end), TS('2026-11-30'))], [y, y], color=c, lw=1, alpha=0.4)
for t, name in ((TDB, 'doublet'), (T64, 'M6.4'), (T70, 'M7.0')):
    ad.axvline(t, color=INK, lw=0.8, ls=(0, (4, 3)))
    ad.text(t, 1.01, name, transform=ad.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
ad.set_ylim(-2, 2)
ad.set_xlim(TS('2014-09-01'), TS('2026-12-31'))
ad.set_ylabel('% Vp/Vs-equivalent, S path in the\nfault zone (relative to 2018-21)')
ad.legend(loc='upper right', fontsize=7.5, frameon=False)
qa = S[(S.region == 'faultcross') & S.contrast.str.startswith('across the M6.4')]
pw, pc = qa[qa['product'] == 'wide'], qa[qa['product'] == 'cc07']
ad.text(0.0, -0.24, (f"across the M6.4 (P4 − P3b): wide {pw.est.iloc[0]:+.2f} ± {pw.noise.iloc[0]:.2f} %, cc07 {pc.est.iloc[0]:+.2f} ± {pc.noise.iloc[0]:.2f} %"
                     if len(pw) and len(pc) else '') + '\npath term = crossing stations (BK.JCC, NC.KHMB) minus the rest, after a source-side term;'
        '\na change near those stations or on their paths reads the same. Points with < 5 link pairs (2015-16) and after the M7.0: not estimable.',
        transform=ad.transAxes, fontsize=7, color=MUTED)
ad.set_title('(d) Fault-crossing paths, sources 4-8 km south of the fault, 2015-26:\n    no change resolved', loc='left', fontsize=9.5, color=INK)

fig.suptitle('Vp/Vs on the 2022 M6.4 Ferndale fault: no change resolved, before/after the M6.4 or through 2022-26 (DRAFT)', x=0.01, ha='left',
             fontsize=12, color=INK)
out = f'{ROOT}/figures/fd_vpvs_fault_final.png'
fig.savefig(out, dpi=140, bbox_inches='tight')
print(out)
