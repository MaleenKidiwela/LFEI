"""Figure: reviewed cross-correlation Vp/Vs result across the 2022 M6.4 (plans/ferndale_vpvs_cc_code_review.md, Re-review GO).
(a) map in fault coordinates: 2022 slip box, the crossing stations (BK.JCC main path, NC.KHMB edge path), sources of the link pairs region.
(b) before/after-M6.4 change (% Vp/Vs-equivalent at fixed Vp over the S time in the box) for the main fit and the valid variants,
    cc >= 0.8 and cc >= 0.7 S products; thick = event-bootstrap 1 sigma, thin = noise incl. station dependence; later-event counts.
(c) other contrasts: without BK.JCC (edge path KHMB), south block (source side) across the M6.4, M7.0 step.
Data: data/sci/ferndale_vpvs_cc/timelapse_{cc08,cc07}_{links,summary}.csv (scripts/sci_fd_pair_timelapse.py). -> figures/fd_vpvs_cc.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
R0 = '/home/seismic/LFE'; C = f'{R0}/data/sci/ferndale_vpvs_cc'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
PF.style()
VALID = [('main', 'main fit (≥ 5 stations, N & E agree)'), ('min4_prior0.3', '≥ 4 stations, 0.3 km position prior'),
         ('all_eras+era_terms', 'all response eras + era terms'), ('sel_N', 'S on N only'), ('sel_E', 'S on E only'), ('sel_NE', 'S on N+E'),
         ('sel_NEZ', 'N+E or Z'), ('sel_NE+min4_prior0.3', 'N+E, ≥ 4 stations'), ('most_links', 'most links (all eras, N+E or Z, ≥ 4 st.)'),
         ('sep<=0.5', 'pairs ≤ 0.5 km apart'), ('cc>=0.9', 'cc ≥ 0.9'), ('min_sta6', '≥ 6 stations'), ('dz_fixed', 'depth shift fixed'),
         ('common_term', 'extra common term per bin'), ('path_sta_term', 'free BK.JCC term'), ('ctrl_north', 'box + north block on the JCC path')]
L = {t: pd.read_csv(f'{C}/timelapse_{t}_links.csv').set_index('variant') for t in ('cc08', 'cc07')}
S = {t: pd.read_csv(f'{C}/timelapse_{t}_summary.csv').set_index('result') for t in ('cc08', 'cc07')}
fig = plt.figure(figsize=(23, 14)); gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1.6, 1], hspace=0.28, wspace=0.62)
# (a) map
am = fig.add_subplot(gs[0, 0])
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_main/reloc.csv'); R['t'] = pd.to_datetime(R.time.str[:19]); R['x'], R['y'] = xy(R.lat.values, R.lon.values)
pre = R[R.t < '2022-12-20 10:34']; post = R[(R.t >= '2022-12-20 10:34') & (R.t < '2024-12-05 18:44')]
am.scatter(pre.x, pre.y, s=6, c='#1b7837', lw=0, alpha=.6, label='events before the M6.4')
am.scatter(post.x, post.y, s=6, c='#d95f02', lw=0, alpha=.6, label='events M6.4 → M7.0')
am.add_patch(Rectangle((0, -2), 16, 4, fill=False, ec='k', lw=2.2, zorder=5)); am.text(8, 2.6, '2022 slip box\n(14–22 km deep)', ha='center', fontsize=12, fontweight='bold')
st = {'JCC': (40.81745, -124.02955), 'KHMB': (40.87475, -123.73259), 'KRP': (41.15765, -124.0233)}
for k, (la, lo) in st.items():
    sx, sy = xy(np.array([la]), np.array([lo])); sx, sy = float(sx[0]), float(sy[0])
    am.plot(sx, sy, '^', ms=15, mfc='#E69F00' if k == 'JCC' else '#56B4E9', mec='k', zorder=6)
    am.annotate(f'{"BK" if k == "JCC" else "NC"}.{k}', (sx, sy), xytext=(6, 6), textcoords='offset points', fontsize=12, fontweight='bold')
    sc = pre[(pre.y < -3) & pre.x.between(0, 16)][['x', 'y']].median()
    am.plot([sc.x, sx], [sc.y, sy], color='#E69F00' if k == 'JCC' else '#56B4E9', lw=2.5 if k == 'JCC' else 1.5, ls='-' if k != 'KRP' else ':', zorder=4)
am.axhline(0, color='#E69F00', lw=1, alpha=.4); am.set_xlim(-20, 85); am.set_ylim(-15, 60); am.set_aspect('equal')
am.set_xlabel('along fault (km)'); am.set_ylabel('across fault (km, NNW +)'); am.legend(loc='lower right', fontsize=11, markerscale=3)
am.set_title('(a) Paths that cross the 2022 slip box', loc='left', fontsize=16, fontweight='bold')
# (b) forest plot
af = fig.add_subplot(gs[:, 1]); yy = 0; ticks, labs = [], []
af.axvspan(-1, 1, color='#eeeeee', zorder=0)
for v, lab in VALID:
    for t, off, c in (('cc08', 0.18, 'k'), ('cc07', -0.18, '#0072B2')):
        if v not in L[t].index:
            continue
        r = L[t].loc[v]
        af.plot([r.est_pct - r.noise_pct, r.est_pct + r.noise_pct], [yy + off] * 2, color=c, lw=1, alpha=.6)
        af.plot([r.est_pct - r.sd_pct, r.est_pct + r.sd_pct], [yy + off] * 2, color=c, lw=4)
        af.plot(r.est_pct, yy + off, 'o', color=c, ms=8)
        if t == 'cc08':
            af.text(3.05, yy, f'{int(r.n_link_rows_X)}/{int(L["cc07"].loc[v].n_link_rows_X) if v in L["cc07"].index else "-"} rows, '
                               f'{int(r.n_link_ev_late)} later ev.', va='center', fontsize=10.5, color=PF.MUTED)
    ticks.append(yy); labs.append(lab); yy -= 1
af.axvline(0, color='k', lw=1)
af.set_yticks(ticks); af.set_yticklabels(labs, fontsize=12); af.set_xlim(-3, 4.6); af.set_ylim(yy + 0.3, 0.8)
af.set_xlabel('Vp/Vs change across the M6.4 (%; as if all in the slip box, Vp fixed)')
af.plot([], [], 'o-', color='k', lw=4, label='S cc ≥ 0.8'); af.plot([], [], 'o-', color='#0072B2', lw=4, label='S cc ≥ 0.7')
af.plot([], [], color='grey', lw=1, label='thin: incl. dependence on single stations'); af.legend(loc='lower right', fontsize=11.5)
af.set_title('(b) Path through the slip box to BK.JCC: after minus before the M6.4\n     (thick = 1σ event bootstrap; grey band = ±1 %)', loc='left', fontsize=16, fontweight='bold')
# (c) other contrasts
ao = fig.add_subplot(gs[1, 0]); rows = []
rows.append(('without BK.JCC\n(edge path NC.KHMB)', -0.55, 1.4, '#56B4E9'))
for t, c in (('cc08', 'k'), ('cc07', '#0072B2')):
    s = S[t]
    m7 = s.loc['M7.0 step E5-E3b (source side), links only']
    rows.append((f'M7.0 step, source side ({t[2:]})', m7.est_pct, m7.sd_boot_pct, c))
rows.insert(1, ('south block across the M6.4\n(source side, 141 rows, 19 stations)', -0.19, 0.40, 'k'))
for i, (lab, e, s_, c) in enumerate(rows):
    ao.errorbar(e, -i, xerr=s_, fmt='o', color=c, ms=8, capsize=5, lw=2.5)
ao.axvline(0, color='k', lw=1); ao.axvspan(-1, 1, color='#eeeeee', zorder=0)
ao.set_yticks(-np.arange(len(rows))); ao.set_yticklabels([r[0] for r in rows], fontsize=11.5); ao.set_xlim(-3, 3); ao.set_ylim(-len(rows) + 0.5, 0.5)
ao.set_xlabel('Vp/Vs-equivalent change (%, 1σ)')
ao.set_title('(c) Other contrasts', loc='left', fontsize=16, fontweight='bold')
fig.suptitle('Ferndale: Vp/Vs across the 2022 M6.4 from cross-correlation S−P times (reviewed) — no change resolved; all fits slightly positive',
             fontsize=19, fontweight='bold', y=0.97)
fig.text(0.5, 0.935, 'Measured along the whole path; the change cannot be located inside the box (a block just beyond it on the same path is not separable). '
         '2σ limit ≈ 1 % from sampling, 2–3 % with station dependence. A −1 % synthetic step is recovered as −0.96 to −1.03 %.',
         ha='center', fontsize=12.5, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_vpvs_cc')
