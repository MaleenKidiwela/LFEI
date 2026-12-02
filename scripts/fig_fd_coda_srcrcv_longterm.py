"""Figure for scripts/sci_fd_coda_srcrcv_longterm.py (long-term source terms, user 2026-12-02).
One message: the long-term coda source term of the on-fault families (relative to reference families at the same stations) after the
M7.0 vs before, compared with distance-matched random reference families; other groups are measurable only in a few epochs.
 (a) source-term epochs (piecewise constant, gauge = first measurable epoch = 0), on-fault pooled (main, distance covariate,
     monthly station nodes), on_W, 2-yr bins, buffer;
 (b) on: (M7.0..end) - (M6.4..M7.0) against the matched random-family label draws.
Usage: python -I scripts/fig_fd_coda_srcrcv_longterm.py [DATADIR] -> figures/fd_coda_srcrcv_longterm.{png,pdf}"""
import sys
import numpy as np
import pandas as pd
R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DD = sys.argv[1] if len(sys.argv) > 1 else f'{R0}/data/sci/ferndale_coda_srcrcv'
PF.style(); PF.OUT = DD if 'smoke' in DD else f'{R0}/figures'
F = pd.read_csv(f'{DD}/longterm_fits.csv'); L = pd.read_csv(f'{DD}/longterm_label.csv')
D = lambda s: np.datetime64(s)  # noqa: E731
EP = [D('2008-01-01'), D('2014-01-01'), D('2018-01-01'), D('2021-12-20'), D('2022-12-20'), D('2024-12-05'), D('2026-12-01')]
B2 = [D(f'{y}-01-01') for y in range(2008, 2027, 2)] + [D('2026-12-01')]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(21, 8.5), gridspec_kw=dict(width_ratios=[2.0, 1.0], wspace=0.18))
SER = [('ep_pooled', 'on', EP, '#D55E00', 0, 'on the fault (pooled), main'),
       ('ep_pooled_dcov', 'on', EP, '#CC79A7', -25, 'on, distance covariate'),
       ('ep_pooled_monthly', 'on', EP, '#8c564b', 25, 'on, monthly station nodes'),
       ('ep_split', 'on_W', EP, '#E69F00', 50, 'on, x < 25 km only'),
       ('bin2_pooled', 'on', B2, '#D55E00', -50, 'on, 2-yr bins (check)'),
       ('ep_pooled_heal', 'on', EP, '#009E73', 40, 'on, with post-M6.4 log healing'),
       ('ep_pooled', 'buffer', EP, '#bdbdbd', 0, 'buffer (< 8 km outside the box): limits only, 5-pair links')]
for cfg, g, edges, col, dx, lab in SER:
    x = F[(F.config == cfg) & (F.group == g) & (F.epoch >= 0) & F.measured.astype(bool)].sort_values('epoch')
    if not len(x): continue
    ls = '--' if 'bin' in cfg else '-'; first = True
    for _, r in x.iterrows():
        t0, t1 = edges[int(r.epoch)], edges[int(r.epoch) + 1]; tm = t0 + (t1 - t0) / 2 + np.timedelta64(dx, 'D')
        a1.plot([t0, t1], [r.value, r.value], ls, color=col, lw=2.5 if cfg == 'ep_pooled' else 1.6, label=lab if first else None)
        if not r.ref: a1.errorbar(tm, r.value, yerr=r.sd, fmt='o', color=col, ms=6, capsize=3, mfc='white' if g == 'buffer' else col)
        else: a1.plot(tm, 0, 's', color=col, ms=7, mfc='white')
        first = False
for d, lab in ((EP[3], 'doublet'), (EP[4], 'M6.4'), (EP[5], 'M7.0')):
    a1.axvline(d, color='#c0392b' if lab != 'doublet' else '0.6', ls=':', lw=1.2)
    a1.text(d, 0.995, f'{lab} ' if lab == 'doublet' else f' {lab}', transform=a1.get_xaxis_transform(), va='top', ha='right' if lab == 'doublet' else 'left',
            fontsize=12, color='#c0392b' if lab != 'doublet' else '0.4')
a1.axhline(0, color='k', lw=0.7)
a1.set_ylabel('source term (%), relative to its gauge epoch (open square = 0)\n(> 0: faster than the reference families at the same stations)')
a1.legend(fontsize=11, loc='lower left', ncol=2, frameon=True, framealpha=0.9)
a1.set_title('(a) Long-term source terms by epoch, ± max(jackknife, formal) (south, north, Fortuna alone: not measurable)', loc='left', fontweight='bold', fontsize=14)
r = F[(F.config == 'ep_pooled') & (F.param == 'on:E5-E4')].iloc[0]; L_ron = 63
lv = L['lab:E5-E4'].dropna()
a2.hist(lv, bins=25, color='0.65', label=f'random reference families, {int(r.label_n_distinct)} distinct\n(shared pool at ~{r.label_r70_med:.0f} km; trend-adjusted to\n{L_ron} km: {r.label_mean_at_on_r70:+.4f})')
a2.axvline(r.value, color='#D55E00', lw=3, label=f'on-fault {r.value:+.4f} ± {r.sd:.4f} %')
a2.axvspan(r.value - r.sd, r.value + r.sd, color='#D55E00', alpha=0.15)
a2.set_xlabel('(M7.0 → end) − (M6.4 → M7.0) source term (%)'); a2.set_ylabel('count')
a2.legend(fontsize=11, loc='upper left')
a2.set_title('(b) On-fault M7.0 contrast and random families', loc='left', fontweight='bold')
fig.suptitle('Long-term coda dv/v source terms (2-4 Hz, ≥ 8 s after S) of repeating earthquakes near the M6.4 Ferndale fault',
             fontsize=18, fontweight='bold', y=1.0)
fig.text(0.5, -0.06, 'On-fault contrast (M7.0→end) − (M6.4→M7.0) equals the main fit with healing fixed 0: it includes any recovery after the M6.4 between the '
         'M6.4–M7.0 events (1–635 d after) and the post-M7.0 events (2.4–3.9 yr after).\nThe 2-yr bins rise steadily (2024–25, 2026) rather than stepping at the M7.0; '
         'the errors do not separate a smaller 2024 slowing far from the M7.0 from continued post-M6.4 recovery. Source terms describe a broad near-source volume.',
         ha='center', fontsize=12, color=PF.MUTED)
PF.save(fig, 'fd_coda_srcrcv_longterm')
