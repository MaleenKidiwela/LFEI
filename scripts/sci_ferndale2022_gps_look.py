"""(2026-11-30, user: 'do you actually see any GPS signals on this') Direct look at GPS around the 2021 doublet and 2022 M6.4 without
the full trajectory model (which fits log/velocity terms at the quakes and absorbs slow pre-event motion). Per near station: raw NGL
tenv3 minus the far-station common mode (cme.csv.gz); fit offset + velocity + annual/semiannual + NGL equipment steps (type 1 only;
earthquake steps NOT modelled) on 2015-01-01..2021-11-30, extrapolate; departures = data - prediction. Network medians for stations
<= 40 km of the M6.4 fault midpoint (40.58 N 124.17 W) and 40-110 km; also the closest stations individually. 10-d medians.
-> figures/ferndale2022_gps_look.png, data/sci/ferndale2022/gps_departures.csv.gz"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/seismic/LFE/scripts'); import sci_gnss as G
R = '/home/seismic/LFE'; MID = (40.58, -124.17); kx = 111.195 * np.cos(np.radians(40.58))
F0, F1 = G.dt2mjd('2015-01-01'), G.dt2mjd('2021-11-30'); P1 = G.dt2mjd('2023-12-31')
M = pd.read_csv(f'{G.OUT}/station_meta.csv'); M = M[M.set == 'near'].copy()
M['r'] = np.hypot((M.lon - MID[1]) * kx, (M.lat - MID[0]) * 111.195)
C = pd.read_csv(f'{G.OUT}/cme.csv.gz').set_index('mjd')
rows = []
for s in M.sta:
    try:
        df = G.load_tenv3(s)
    except Exception:
        continue
    df = df[(df.mjd >= F0) & (df.mjd <= P1)]
    if (df.mjd <= F1).sum() < 700 or (df.mjd > F1).sum() < 200: continue
    sig = df[['se', 'sn', 'su']].values; df = df[(sig < 4 * np.nanmedian(sig, axis=0)).all(axis=1)]
    st = G.steps_for(s); eq = st[st.typ == 1].mjd.values.astype(float)            # equipment only
    mjd = df.mjd.values.astype(float); fit = mjd <= F1
    sm = [m for m in G.usable_steps(mjd[fit], eq) if m <= F1]
    later = [m for m in eq if F1 < m <= P1]
    Gm, _ = G.design(mjd, sm, seasonal=True)
    c = C.reindex(df.mjd.values)[['cme_e', 'cme_n', 'cme_u']].values
    out = {'sta': s, 'mjd': df.mjd.values}
    for k, comp in enumerate('enu'):
        y = df[comp].values * 1e3 - c[:, k]
        ok = fit & np.isfinite(y)
        x, r, okf = G.robust_fit(Gm[ok], y[ok])
        out[comp] = y - Gm @ x
    d = pd.DataFrame(out); d['later_equip_step'] = len(later) > 0
    rows.append(d)
D = pd.concat(rows); D['t'] = G.mjd2dt(D.mjd.values)
D.to_csv(f'{R}/data/sci/ferndale2022/gps_departures.csv.gz', index=False)
D = D.merge(M[['sta', 'r', 'lat', 'lon']], on='sta')
print('stations used', D.sta.nunique(), '| with an equipment step after 2021-11:', D[D.later_equip_step].sta.unique().tolist())
D = D[~D.later_equip_step]
near = sorted(D[D.r <= 40].sta.unique(), key=lambda s: M.set_index('sta').r[s])
print('near (<= 40 km of the fault midpoint):', [(s, round(M.set_index('sta').r[s], 1)) for s in near])
t0, t1 = pd.Timestamp('2020-06-01'), pd.Timestamp('2023-12-31')
fig, ax = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
for k, comp in enumerate('enu'):
    a = ax[k, 0]
    for nm, sel, col in (('<= 40 km', D.r <= 40, '#D55E00'), ('40-110 km', D.r > 40, '#666')):
        q = D[sel].groupby('t')[comp].median().resample('10D').median()
        q = q[(q.index >= t0) & (q.index <= t1)]
        a.plot(q.index, q.values, '-o', ms=2.5, color=col, label=f'stations {nm} ({D[sel].sta.nunique()})')
    a.set_ylabel(f'{"east north up".split()[k]} (mm)\ndeparture from 2015-2021 trend'); a.legend(fontsize=8, loc='upper left')
    b = ax[k, 1]
    for s, col in zip(near[:6], ['#D55E00', '#0072B2', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']):
        q = D[D.sta == s].set_index('t')[comp].resample('10D').median(); q = q[(q.index >= t0) & (q.index <= t1)]
        b.plot(q.index, q.values, '-', lw=1, color=col, label=f'{s} ({M.set_index("sta").r[s]:.0f} km)')
    b.legend(fontsize=7, loc='upper left', ncol=3)
for a in ax.ravel():
    for t, c in ((pd.Timestamp('2021-12-20'), 'k'), (pd.Timestamp('2022-12-20'), 'r'), (pd.Timestamp('2024-12-05'), 'b')):
        a.axvline(t, color=c, ls='--', lw=0.8)
    a.axvspan(pd.Timestamp('2021-12-01'), pd.Timestamp('2021-12-01'), color='w'); a.grid(alpha=0.3); a.axhline(0, color='k', lw=0.4)
    a.set_xlim(t0, t1)
ax[0, 0].set_title('Network median (common mode removed); black = 2021 doublet, red = 2022 M6.4', loc='left', fontsize=10)
ax[0, 1].set_title('Closest stations to the M6.4 fault', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/ferndale2022_gps_look.png', dpi=130)
# numbers: departure change between windows
def win(sel, comp, a, b):
    q = D[sel & (D.t >= a) & (D.t < b)].groupby('sta')[comp].median(); return q
for comp in 'enu':
    for lab, (a0, a1, b0, b1) in {'doublet step (30 d after - 30 d before)': ('2021-11-15', '2021-12-19', '2021-12-21', '2022-01-20'),
                                    'doublet+30 d -> M6.4-1 d (post-doublet drift)': ('2021-12-21', '2022-01-20', '2022-11-20', '2022-12-19'),
                                    'last 60 d vs 60 d before (pre-M6.4)': ('2022-08-22', '2022-10-21', '2022-10-21', '2022-12-19'),
                                    'M6.4 step': ('2022-11-20', '2022-12-19', '2022-12-21', '2023-01-20')}.items():
        x = (win(D.r <= 40, comp, b0, b1) - win(D.r <= 40, comp, a0, a1)).dropna()
        print(f'{comp} {lab}: near-station median {x.median():+.2f} mm (n {len(x)}), range {x.min():+.2f}..{x.max():+.2f}')
