"""Do the families that appear only after the 2024 M7.0 keep repeating (afterslip-driven repeaters) or stop (ordinary aftershocks)?
Families fixed_90 with 0 events before 2024-12-05 18:44 and >= 2 after ("new"), and with 1 event before ("re-activated").
(a) raster of event times after the M7.0 per family (log time), west (lon < 124.75W, M7.0 zone) first
(b) recurrence interval vs time since the M7.0 (log-log), with Tr = t reference line
(c) rate (events/day) after the M7.0: new-family events vs all catalog events in the M7.0 zone (scaled), log-log
(d) magnitude of consecutive events in the same family (true repeaters have similar size)
Output figures/m7_new_families.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
q = pd.Timestamp('2024-12-05 18:44'); tend = (C.t.max() - q) / pd.Timedelta(days=1)
C['d'] = (C.t - q) / pd.Timedelta(days=1)
X = C[C.fixed_90 >= 0]
g = X.groupby('fixed_90').agg(pre=('d', lambda v: (v < 0).sum()), post=('d', lambda v: (v >= 0).sum()), lon=('Longitude', 'median'),
                              lat=('Latitude', 'median'))
g['zone'] = np.where(g.lon < -124.75, 'M7.0 zone (W of 124.75W)', 'elsewhere')
new = g[(g.pre == 0) & (g.post >= 2)]; rea = g[(g.pre == 1) & (g.post >= 1)]
fig, ax = plt.subplots(2, 2, figsize=(16, 12))
# (a) raster
a = ax[0, 0]; row = 0; ticks = []
for lab, G, col in (('new, M7.0 zone', new[new.zone.str.startswith('M7')], '#d6604d'), ('new, elsewhere', new[new.zone == 'elsewhere'], '#f4a582'),
                    ('re-activated (1 before)', rea, '#777777')):
    order = X[X.fixed_90.isin(G.index) & (X.d >= 0)].groupby('fixed_90').d.min().sort_values().index
    r0 = row
    for f in order:
        dd = X[(X.fixed_90 == f) & (X.d >= 0)].d.values
        a.plot(np.maximum(dd, 0.01), np.full(len(dd), row), '|', color=col, ms=4, mew=1.2); a.plot([dd.min(), dd.max()], [row, row], color=col, lw=0.4)
        row += 1
    ticks.append(((r0 + row) / 2, f'{lab}\n{len(order)} fams')); a.axhline(row - 0.5, color='k', lw=0.5)
a.set_xscale('log'); a.set_xlim(0.01, 1000); a.axvline(tend, color='b', ls=':', label='catalog end')
a.set_yticks([t for t, _ in ticks]); a.set_yticklabels([l for _, l in ticks], fontsize=8); a.invert_yaxis()
a.set_xlabel('days after the M7.0'); a.set_title('(a) each row = one family, ticks = its events after the M7.0', fontsize=10); a.legend(fontsize=8)
# (b) recurrence interval vs time
a = ax[0, 1]
for lab, G, col in (('new, M7.0 zone', new[new.zone.str.startswith('M7')], '#d6604d'), ('new, elsewhere', new[new.zone == 'elsewhere'], '#f4a582'),
                    ('re-activated', rea, '#777777')):
    tr, tm = [], []
    for f in G.index:
        dd = np.sort(X[(X.fixed_90 == f) & (X.d >= 0)].d.values)
        if len(dd) >= 2: tr += list(np.diff(dd)); tm += list(dd[1:])
    tr, tm = np.maximum(np.array(tr), 1e-3), np.maximum(np.array(tm), 1e-3)
    a.scatter(tm, tr, s=12, color=col, alpha=0.7, edgecolor='k', lw=0.2, label=f'{lab} ({len(tr)} intervals)')
xx = np.logspace(-2, 3); a.plot(xx, xx, 'k--', lw=0.8, label='interval = time since M7.0')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(0.01, 1000); a.set_ylim(1e-3, 1000)
a.set_xlabel('time of the later event (days after M7.0)'); a.set_ylabel('time since the previous event in the family (days)')
a.set_title('(b) recurrence interval vs time since the M7.0', fontsize=10); a.legend(fontsize=8)
# (c) rates
a = ax[1, 0]; bins = np.logspace(-2, np.log10(tend), 16); xb = np.sqrt(bins[1:] * bins[:-1]); w = np.diff(bins)
zoneall = C[(C.Longitude < -124.75) & C.Latitude.between(40.15, 40.6) & (C.d >= 0)].d.values
newev = X[X.fixed_90.isin(new[new.zone.str.startswith('M7')].index) & (X.d >= 0)].d.values
ra, rn = np.histogram(zoneall, bins)[0] / w, np.histogram(newev, bins)[0] / w
sc = len(newev) / len(zoneall)
a.loglog(xb, ra * sc, 'ko-', label=f'all catalog events in M7.0 zone ({len(zoneall)}), x {sc:.2f}')
a.loglog(xb[rn > 0], rn[rn > 0], 's-', color='#d6604d', label=f'events in new families, M7.0 zone ({len(newev)})')
a.loglog(xb, (ra * sc)[2] * (xb / xb[2]) ** -1, 'k:', lw=0.8, label='rate ~ 1/t (Omori p = 1)')
a.set_xlabel('days after the M7.0'); a.set_ylabel('events per day'); a.legend(fontsize=8)
a.set_title('(c) do new-family events decay like the whole aftershock sequence?', fontsize=10)
# (d) magnitudes of consecutive events
a = ax[1, 1]; m1, m2, cc = [], [], []
for G, col in ((new, '#d6604d'), (rea, '#777777')):
    for f in G.index:
        mm = X[X.fixed_90 == f].sort_values('t').Magnitude.values
        m1 += list(mm[:-1]); m2 += list(mm[1:]); cc += [col] * (len(mm) - 1)
m1, m2 = np.array(m1), np.array(m2)
a.scatter(m1 + np.random.default_rng(0).uniform(-.03, .03, len(m1)), m2, s=12, c=cc, alpha=0.6, edgecolor='k', lw=0.2)
a.plot([1.4, 4.5], [1.4, 4.5], 'k--', lw=0.8); a.set_xlabel('magnitude, event n'); a.set_ylabel('magnitude, event n+1 (same family)')
a.set_title(f'(d) consecutive-event magnitudes: median |dM| = {np.median(np.abs(m2 - m1)):.2f}', fontsize=10)
fig.suptitle(f'Families that appear only after the 2024 M7.0: {len(new)} new (0 events before), {len(rea)} re-activated (1 before); catalog to {C.t.max():%Y-%m-%d} ({tend:.0f} d)', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/figures/m7_new_families.png', dpi=95)
for z in new.zone.unique():
    n = new[new.zone == z]; ev = X[X.fixed_90.isin(n.index) & (X.d >= 0)].groupby('fixed_90').d
    last = ev.max(); first = ev.min()
    print(f'{z}: {len(n)} fams; first event median {first.median():.1f} d; last event median {last.median():.1f} d; '
          f'still active after 180 d: {(last > 180).sum()}, after 365 d: {(last > 365).sum()}; all events within 30 d: {(last < 30).sum()}')
