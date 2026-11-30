"""Figure for sci_continuous_curves.py -> figures/continuous_curves.png
(a) station-group curves (coast / inland N / inland S / all): jackknife band (relative to the 2013-2018 gauge) and the
    family-polarity null; quake jumps allowed at the 8 quakes; grey shading = ramp-recovery < 0.7 (smoothing-limited);
(b) per-station heat map (blank where < 3 events within 6 months); (c) per-source curves of the 14 long-lived families;
(d) deep-minus-shallow difference 2010-2021 with the 329-relabelling band; (e) monthly-node sensitivity for 'all'."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; O = f'{R}/data/sci/continuous_creep'
Z = np.load(f'{O}/curves.npz'); N = Z['nodes']; Z0 = np.load(f'{O}/sens_qnodes0/curves.npz'); N0 = Z0['nodes']
IX = pd.read_csv(f'{O}/curves_index.csv')
QT = [2010.03, 2014.19, 2015.08, 2019.48, 2020.19, 2021.97, 2022.97, 2024.93]
RAMPS = [(2015.2, 2019.4), (2022.05, 2022.9), (2023.1, 2024.9)]
def ql(a):
    for t in QT: a.axvline(t, color='#b8432f', lw=0.7, ls=':')
fig = plt.figure(figsize=(18, 16))
cols = {'grp_coast': '#2a5d9a', 'grp_inN': '#2f7a4b', 'grp_inS': '#b8432f', 'grp_all': 'k'}
labs = {'grp_coast': 'coast / Cape stations', 'grp_inN': 'inland north', 'grp_inS': 'inland south', 'grp_all': 'all stations'}
for k, g in enumerate(['grp_coast', 'grp_inN', 'grp_inS', 'grp_all']):
    a = fig.add_axes([0.05 + (k % 2) * 0.47, 0.79 - (k // 2) * 0.17, 0.43, 0.14])
    v, j, lo, hi = Z[f'{g}__v'], Z[f'{g}__jsd'], Z[f'{g}__null_lo'], Z[f'{g}__null_hi']; ok = Z[f'{g}__ev6'] >= 3
    a.fill_between(N, lo, hi, color='0.9', label='family-polarity null 95 %')
    a.fill_between(N, v - 2 * j, v + 2 * j, where=ok, color=cols[g], alpha=0.25, label='+-2 jackknife sd (vs 2013-18 gauge)')
    a.plot(N, np.where(ok, v, np.nan), color=cols[g], lw=1.6, label=labs[g])
    rr = IX[IX.name == g].iloc[0]
    for (r0, r1), c in zip(RAMPS, ['ramp_rec_2015.2_2019.4', 'ramp_rec_2022.0_2022.9', 'ramp_rec_2023.1_2024.9']):
        if rr[c] < 0.7: a.axvspan(r0, r1, color='0.6', alpha=0.25, lw=0)
    ql(a); a.axhline(0, color='k', lw=0.5); a.set_xlim(2008, 2027); a.set_ylim(-0.07, 0.04); a.legend(fontsize=7, loc='lower left', ncol=3)
    a.set_title(f'(a{k + 1}) {labs[g]}: {int(rr.nfam)} families, {int(rr.nrow)} rows; SRW {rr.srw:.3f} (CV); ramp recovery '
                f'{rr["ramp_rec_2015.2_2019.4"]:.2f} / {rr["ramp_rec_2022.0_2022.9"]:.2f} / {rr["ramp_rec_2023.1_2024.9"]:.2f}', fontsize=8)
    a.set_ylabel('dv/v (%)')
# (b) heat map per station, south to north
b = fig.add_axes([0.05, 0.30, 0.43, 0.30])
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [c.strip().lstrip('#').strip() for c in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
lat = inv.groupby('sta').Latitude.apply(lambda v: v.astype(float).median())
stas = sorted([n[4:] for n in IX.name if n.startswith('sta_')], key=lambda s: lat.get(s, 0))
M = np.array([np.where(Z[f'sta_{s}__ev6'] >= 3, Z[f'sta_{s}__v'], np.nan) for s in stas])
im = b.pcolormesh(N, np.arange(len(stas)) + 0.5, M, cmap='RdBu', vmin=-0.05, vmax=0.05, shading='nearest')
b.set_yticks(np.arange(len(stas)) + 0.5); b.set_yticklabels([f'{s.split(".")[1]} {lat.get(s, 0):.2f}' for s in stas], fontsize=5.5); ql(b)
plt.colorbar(im, ax=b, shrink=0.6, label='dv/v (%), red = slower'); b.set_title('(b) per station (south to north); blank = < 3 events within 6 months', fontsize=8)
# (c) per source
c = fig.add_axes([0.55, 0.30, 0.42, 0.30]); fams = [n for n in IX.name if n.startswith('fam_')]
dep = {259: 20, 369: 19, 148: 20, 695: 11, 904: 11, 623: 20, 1001: 16, 320: 11, 208: 14, 229: 20, 404: 19, 40: 20, 86: 12, 1043: 10}
for k, f in enumerate(fams):
    fid = int(f[4:]); v = Z[f'{f}__v']; ok = Z[f'{f}__ev6'] >= 2; off = -0.06 * k
    c.plot(N, np.where(ok, v, np.nan) + off, color='#b8432f' if dep[fid] <= 14 else '#2a5d9a', lw=1.2)
    c.text(2008.1, off + 0.01, f'{fid} ({dep[fid]} km)', fontsize=7)
    c.axhline(off, color='0.8', lw=0.4)
ql(c); c.set_yticks([]); c.set_xlim(2008, 2027)
c.set_title('(c) per source: 14 long-lived families, each pooled over its stations (red <= 14 km, blue deeper); offset 0.06 % per curve', fontsize=8)
# (d) deep minus shallow
d = fig.add_axes([0.05, 0.05, 0.43, 0.18]); m = Z['delta_mask']
d.fill_between(N, Z['delta_lo'], Z['delta_hi'], color='0.88', label='95 % of 329 depth relabellings')
d.plot(N, np.where(m, Z['delta'], np.nan), 'k', lw=1.5, label='deep (19-20 km) minus shallow (10-14 km) families')
ql(d); d.axhline(0, color='k', lw=0.5); d.set_xlim(2009.5, 2022.5); d.legend(fontsize=7, loc='lower left'); d.set_ylabel('dv/v (%)')
d.set_title('(d) source-depth difference 2010-2021 (masked where either group lacks events within 1 yr): RMS 0.014, 97 % of relabellings as large -> no depth signal', fontsize=8)
# (e) monthly-node sensitivity
e = fig.add_axes([0.55, 0.05, 0.42, 0.18])
e.plot(N, Z['grp_all__v'], 'k', lw=1.5, label='jump allowed at quakes (main)'); e.plot(N0, Z0['grp_all__v'], color='#b8432f', lw=1.0, label='monthly nodes only (old)')
ql(e); e.axhline(0, color='k', lw=0.5); e.set_xlim(2023.5, 2027); e.legend(fontsize=7); e.set_ylabel('dv/v (%)')
e.set_title('(e) all stations, zoom on the M7.0: the old monthly-node model leaks the drop into the months before the quake', fontsize=8)
fig.suptitle('Continuous coda dv/v 2008-2026 from all within-family repeater pairs (< 100 m, 2-4 Hz, windows >= 8 s after S). No quake steps forced; '
             'a jump is allowed at each of the 8 quakes. Red dotted = quakes.', fontsize=11)
fig.savefig(f'{R}/figures/continuous_curves.png', dpi=85)
