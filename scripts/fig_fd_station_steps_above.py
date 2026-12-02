"""Shallow (station-side) coda dv/v steps at stations above and around the 2022 M6.4 Ferndale fault (user 2026-12-02: 'continue above
fault'). Descriptive read-out of the reviewed per-station step fits of scripts/sci_steps_allquakes.py (set all, SRW x1, sep < 100 m;
data/sci/repeater_coda_all/steps8_all_srw1_sep100.parquet; Fable code review 2026-11-28). Station gate here: >= 4 exclusive pairs.
sd = max(event jackknife, family jackknife). Positions in the fault coordinates of scripts/poster_ferndale_fault_slip.py.
Panels: map of the 2022 M6.4 step, the doublet+M6.4 sum, and the 2024 M7.0 step; plus step vs distance from the fault plane.
NOTE: stations share the same few pre/post-quake events (M6.4: ~10 families), so station values are NOT independent.
-> figures/fd_station_steps_above.{png,pdf}"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy = _g['xy']
PF.style()
T = pd.concat([pd.read_csv(f'{R0}/data/stations/{f}', sep='|', comment='#', header=None) for f in ('sta_ncedc_wide.txt', 'sta_iris_wide.txt')])
T['sta'] = T[0].astype(str) + '.' + T[1].astype(str); T = T.drop_duplicates('sta').set_index('sta')
X = pd.read_parquet(f'{R0}/data/sci/repeater_coda_all/steps8_all_srw1_sep100.parquet')
coast = pd.read_csv(f'{R0}/data/maps/coast.csv') if __import__('os').path.exists(f'{R0}/data/maps/coast.csv') else None
Q = [('2022-12 M6.4+5.4', '2022 M6.4 (pairs spanning only it)'), ('2021-12 M6.2+5.7 + 2022-12 M6.4+5.4', 'Petrolia doublet + M6.4 (sum)'),
     ('2024 M7.0', '2024 M7.0 (for comparison)')]
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv'); R['x'], R['y'] = xy(R.lat.values, R.lon.values)
A = R[R.grp == 'M6.4 + aftershocks']
fig, AX = plt.subplots(2, 3, figsize=(21, 13), gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.3, wspace=0.25))
V = 0.06
# reviewed network (common) steps, NOTES.md 2026-11-28 ALL-QUAKE STEPS (set all, SRW x1, sep<100; family-jackknife sd)
NET = {'2022-12 M6.4+5.4': (-0.016, 0.007), '2021-12 M6.2+5.7 + 2022-12 M6.4+5.4': (-0.018, 0.009), '2024 M7.0': (-0.042, 0.014)}
for k, (q, lab) in enumerate(Q):
    d = X[(X.quake == q) & X.step.notna() & (X.n_excl >= 4)].set_index('sta').join(T[[2, 3]].astype(float), how='inner')
    d['x'], d['y'] = xy(d[2].values, d[3].values); d['sd'] = np.maximum(d.sd_ev, d.sd_fam)
    ax = AX[0, k]
    ax.scatter(A.x, A.y, s=3, c='0.75', lw=0)
    ax.plot([-15, 45], [0, 0], color='#D55E00', lw=3, alpha=0.6)
    sc = ax.scatter(d.x, d.y, s=260, c=d.step, cmap='RdBu', vmin=-V, vmax=V, edgecolor='k', marker='^', zorder=5)
    for s, r in d.iterrows():
        ax.annotate(f'{s.split(".")[1]}\n{r.step * 100:+.1f}±{r.sd * 100:.1f}', (r.x, r.y), xytext=(5, 5), textcoords='offset points', fontsize=8.5)
    ax.set_xlim(-30, 110); ax.set_ylim(-125, 65); ax.set_aspect('equal'); ax.set_xlabel('along fault (km)'); ax.set_ylabel('across fault (km, NNW +)')
    ax.set_title(f'({"abc"[k]}) {lab}\n[labels: step ×100, i.e. 0.01 %]', loc='left', fontsize=13, fontweight='bold')
    if k == 2:
        cb = fig.colorbar(sc, ax=ax, shrink=0.7); cb.set_label('coda dv/v step (%), blue = faster, red = slower')
    b = AX[1, k]; dist = np.hypot(np.clip(d.x - 45, 0, None) + np.clip(-15 - d.x, 0, None), d.y)
    b.errorbar(dist, d.step * 100, yerr=d.sd * 100, fmt='o', color='k', capsize=3)
    for s, r in d.iterrows():
        b.annotate(s.split('.')[1], (np.hypot(max(r.x - 45, 0) + max(-15 - r.x, 0), r.y), r.step * 100), xytext=(4, 3), textcoords='offset points', fontsize=8)
    cm, cs = NET[q]; b.axhspan((cm - cs) * 100, (cm + cs) * 100, color='#E69F00', alpha=0.25, lw=0)
    b.axhline(cm * 100, color='#E69F00', lw=2, label=f'common (network) step {cm * 100:+.1f} ± {cs * 100:.1f}')
    b.legend(loc='lower left', fontsize=10)
    b.axhline(0, color='0.5', lw=0.8); b.set_xlabel('station distance from the fault trace (km, surface)'); b.set_ylabel('step (×0.01 %)')
    b.set_title(f'({"def"[k]}) {lab}: step vs distance', loc='left', fontsize=13, fontweight='bold')
    print(q); print(d.assign(dist=dist)[['x', 'y', 'dist', 'step', 'sd', 'n_excl', 'nfam_excl']].sort_values('dist').round(3).to_string())
fig.suptitle('Shallow (station-side) repeater-coda dv/v steps above and around the 2022 M6.4 Ferndale fault (2–4 Hz, ≥ 8 s after S)', fontsize=18, fontweight='bold', y=0.97)
fig.text(0.5, 0.925, 'Orange line: M6.4 fault trace (x −15..45 km); grey: aftershocks. Steps from the reviewed per-station fits (2026-11-28); stations share the same few '
         'repeat events (M6.4: ~10 families), so they are not independent. Orange band (d-f): common network step (M6.4 one not robust: family mean +0.021 ± 0.018).', ha='center', fontsize=12, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_station_steps_above')
