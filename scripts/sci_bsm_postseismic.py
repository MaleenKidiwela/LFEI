#!/usr/bin/env python
"""(2026-12-01, user: borehole strainmeter areal strain alongside GNSS) FIRST LOOK, not reviewed.
The whole-record approach (scripts/sci_bsm_areal_strain.py) fails: raw-gauge drift and resets dominate 2008-2026.
Instead, windowed (as scripts/sci_strain_stack.py): around each big quake t0, per gauge (hourly means):
 fit t0-120 d .. t0-1 d with  a + b t + 5 tides (M2 S2 N2 K1 O1) + barometric pressure, predict to t0+70 d;
 residual; gauge resets removed outside t0 +- 1 d (coseismic step kept); gauges -> areal strain (unit coupling).
 Coseismic step = median residual (t0+1..t0+3 d) - median (t0-3..t0-1 d);
 2-month postseismic = median (t0+64..t0+70 d) - median (t0+1..t0+3 d)  (the Shelly et al. 2024 window).
Noise: same measurement on random dates (no M>=5.5 within 100 km and no M>=6.5 within 300 km in the window).
Outputs data/sci/strain/bsm_postseismic.csv, figures/bsm_postseismic.png."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_strain_stack as SS  # noqa: E402

QK = [('2010-01-10 00:27', 'M6.5 2010'), ('2014-03-10 05:18', 'M6.8 2014'), ('2016-12-08 14:49', 'M6.6 2016'),
      ('2021-12-20 20:10', 'M6.2 2021'), ('2022-12-20 10:34', 'M6.4 2022'), ('2024-12-05 18:44', 'M7.0 2024')]
PRE, POST = 120, 70
H = 6                                                     # 10-min samples per hour
th0 = SS.GRID0 + np.arange(SS.NGRID // H) * SS.DT * H     # hourly grid (s)
th = pd.to_datetime(th0, unit='s')


def hourly(a):
    a = a[:len(a) // H * H].reshape(-1, H)
    with np.errstate(all='ignore'):
        return np.where(np.isfinite(a).sum(1) >= 4, np.nanmean(a, 1), np.nan)


def measure(G, t0, want=False):
    i0 = int(np.searchsorted(th0, pd.Timestamp(t0).timestamp()))
    sl = slice(i0 - PRE * 24, i0 + POST * 24)
    if sl.start < 0 or sl.stop > len(th):
        return None
    td = (th0[sl] - th0[i0]) / 86400.0
    pre = td < -1
    core = np.abs(td) <= 1
    p = G['RDO'][sl]
    if np.isfinite(p).sum() < 0.6 * len(p):
        p = np.zeros_like(td)
    p = pd.Series(p).interpolate(limit_direction='both').values - 1013
    X = np.column_stack([np.ones_like(td), td / 100] + [f(2 * np.pi * fr * td) for fr in SS.TIDES.values() for f in (np.cos, np.sin)] + [p])
    R = []
    for c in ['RS1', 'RS2', 'RS3', 'RS4']:
        x = G[c][sl].copy(); ok = np.isfinite(x)                               # noqa: E702
        if ok[pre].sum() < 0.6 * pre.sum() or ok[~pre].sum() < 0.6 * (~pre).sum():
            R.append(np.full(len(td), np.nan)); continue                       # noqa: E702
        xi = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
        xi, _, _ = SS.destep(xi, core, thr_abs=3.0, k=12.0)
        xi[~ok] = np.nan
        m = pre & np.isfinite(xi)
        b, *_ = np.linalg.lstsq(X[m], xi[m], rcond=None)
        R.append(xi - X @ b)
    R = np.array(R)
    ar = SS.to_tensor_rows(R) if hasattr(SS, 'to_tensor_rows') else None
    A = SS.gauge_matrix(G['sta'])
    okg = np.isfinite(R).mean(1) > 0.6
    if okg.sum() < 3:
        return None
    ar = (np.linalg.pinv(A[okg]) @ np.nan_to_num(R[okg]))[0]
    ar[~np.isfinite(R[okg]).all(0)] = np.nan
    s = pd.Series(ar, index=td)
    med = lambda a, b: s[(s.index >= a) & (s.index <= b)].median()            # noqa: E731
    out = dict(step=med(1, 3) - med(-3, -1), post=med(64, 70) - med(1, 3), pre_rms=float(np.nanstd(s[s.index < -1])))
    if want:
        out['series'] = s
    return out


cat = pd.read_csv(f'{R0}/data/sci/strain/raw/ncedc_events_M3_200km.csv')
tcol = [c for c in cat.columns if 'time' in c.lower()][0]
mcol = [c for c in cat.columns if 'mag' in c.lower()][0]
cat['t'] = pd.to_datetime(cat[tcol]).dt.tz_localize(None)
big = cat[cat[mcol] >= 5.5].t.values
rng = np.random.default_rng(1)
rows, ser = [], {}
for sta in SS.STATIONS:
    G = SS.load_station(sta)
    G = {c: hourly(G[c]) for c in G}
    G['sta'] = sta
    for t0, lab in QK:
        r = measure(G, pd.Timestamp(t0), want=True)
        if r is None:
            continue
        ser[(sta, lab)] = r.pop('series')
        rows.append(dict(sta=sta, event=lab, kind='quake', **r))
    n = 0
    for t0 in pd.to_datetime(rng.uniform(pd.Timestamp('2008-06-01').value, pd.Timestamp('2026-08-01').value, 3000)):
        if (np.abs(big - np.datetime64(t0)) < np.timedelta64(PRE + POST, 'D')).any():
            continue
        r = measure(G, t0)
        if r is None or not np.isfinite(r['post']):
            continue
        rows.append(dict(sta=sta, event=str(t0.date()), kind='null', **r))
        n += 1
        if n == 150:
            break
    print(sta, 'null windows', n, flush=True)
D = pd.DataFrame(rows)
D.to_csv(f'{R0}/data/sci/strain/bsm_postseismic.csv', index=False)
N = D[D.kind == 'null']
rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))                    # noqa: E731
print('\nnanostrain (unit coupling); null = robust sd of the same measurement on random dates')
for sta in SS.STATIONS:
    n = N[N.sta == sta]; sp, ss = rs(n.post.dropna()), rs(n.step.dropna())     # noqa: E702
    print(f'{sta} ({SS.STA_LL[sta][0]:.2f}N {-SS.STA_LL[sta][1]:.2f}W): null sd step {ss:.1f}, 2-month {sp:.1f}')
    for _, q in D[(D.sta == sta) & (D.kind == 'quake')].iterrows():
        print(f'   {q.event:10s} step {q.step:+8.1f} (z {q.step / ss:+5.1f})   2-month post {q.post:+8.1f} (z {q.post / sp:+5.1f})')

fig, axs = plt.subplots(len(SS.STATIONS), len(QK), figsize=(18, 2.3 * len(SS.STATIONS)), sharex=True, squeeze=False)
for i, sta in enumerate(SS.STATIONS):
    sp = rs(N[N.sta == sta].post.dropna())
    for j, (_, lab) in enumerate(QK):
        ax = axs[i, j]
        if (sta, lab) in ser:
            s = ser[(sta, lab)]
            y = s.rolling(24, min_periods=12, center=True).median()
            y = y - y[(y.index > -3) & (y.index < -1)].median()
            ax.plot(y.index, y.values, color='k', lw=0.7)
            q = D[(D.sta == sta) & (D.event == lab)].iloc[0]
            ax.text(0.03, 0.06, f'2-mo {q.post:+.0f} ± {sp:.0f}', transform=ax.transAxes, fontsize=8,
                    color='#c0392b' if abs(q.post) > 2 * sp else '0.3')
            ax.axvspan(64, 70, color='#fdd', zorder=0); ax.axvspan(1, 3, color='#ddf', zorder=0)   # noqa: E702
        else:
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', color='0.5')
        ax.axvline(0, color='#c0392b', ls='--', lw=0.8)
        if i == 0:
            ax.set_title(lab, fontsize=10)
        if j == 0:
            ax.set_ylabel(f'{sta}\nnanostrain', fontsize=9)
        ax.tick_params(labelsize=8)
for ax in axs[-1]:
    ax.set_xlabel('days from the quake', fontsize=9)
fig.suptitle('Borehole strainmeter areal strain around each big quake (pre-quake trend, tides and pressure removed; first look, uncalibrated)\n'
             'blue = 1-3 d after, pink = 64-70 d after (Shelly window); number = 2-month change ± 1 sd on random dates',
             fontsize=11, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f'{R0}/figures/bsm_postseismic.png', dpi=160)
