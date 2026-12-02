"""hypoDD inputs for the Ferndale-fault relocation (plans/ferndale_hypodd_plan.md).
Reads data/sci/ferndale_hypodd/selected.csv (scripts/hdd_select.py) + data/catalogs/ncedc_picks_studybox.csv + station files;
writes into data/sci/ferndale_hypodd/run/: phase.pha (hypoDD phase format), station.dat, model.txt (layers for hypoDD.inp),
pick_table.csv (exactly the picks written to phase.pha) and event_status_inputs.csv. Weights from the NCSN pick class:
0.03/0.06/0.15/0.3 s -> 1/0.75/0.5/0.25 (plan review), 0.5 dropped; S on Z dropped; automatic picks x0.5; picks > 150 km and
picks with NCSN |residual| > 1 s dropped (code review). Coordinates per net.sta.loc.cha epoch from the channel files (fallback:
station level); a station whose picks map to positions > 0.1 km apart gets one code per position (e.g. NP.1582 loc 01/10 from 2018-10)."""
import os, numpy as np, pandas as pd

R0 = '/home/seismic/LFE'; OUT = f'{R0}/data/sci/ferndale_hypodd/run'; os.makedirs(OUT, exist_ok=True)
MAXDIST = 150.0
W = {0.03: 1.0, 0.06: 0.75, 0.15: 0.5, 0.3: 0.25}      # Fable review: P residual scatter per class 1 : 1.6 : 2.5 : 3.4

S = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/selected.csv')
S['eid'] = S.eid.astype(str)
P = pd.read_csv(f'{R0}/data/catalogs/ncedc_picks_studybox.csv', dtype={'event_id': str, 'loc': str})
P = P[P.event_id.isin(S.eid)].copy()
P['dist_km'] = P.distance_deg * 111.195
P = P[(P.dist_km <= MAXDIST) & P.phase.isin(['P', 'S'])]
P['w'] = P.uncertainty_s.round(3).map(W)
P = P[P.w.notna()]
P = P[~((P.phase == 'S') & P.cha.str[-1].eq('Z'))]              # S picks on vertical channels dropped (review)
nbig = int((P.time_residual_s.abs() > 1).sum()); P = P[~(P.time_residual_s.abs() > 1)]   # gross outliers (code review)
P.loc[P.eval_mode != 'manual', 'w'] *= 0.5
# one pick per event/station/phase: keep the highest weight (vertical before horizontal for P)
P['zpref'] = P.cha.str[-1].eq('Z').astype(int)
P = P.sort_values(['w', 'zpref'], ascending=False).drop_duplicates(['event_id', 'net', 'sta', 'phase'])

# stations
st = []
for f in ('sta_ncedc', 'sta_iris', 'sta_fed', 'sta_ncedc_wide', 'sta_iris_wide'):   # *_wide: FDSN station text, 38-43 N, 121-127 W (2026-12-01)
    d = pd.read_csv(f'{R0}/data/stations/{f}.txt', sep='|', comment='#', header=None,
                    names=['net', 'sta', 'lat', 'lon', 'elev', 'site', 't0', 't1'], skipinitialspace=True)
    st.append(d)
st = pd.concat(st).dropna(subset=['lat'])
st['net'] = st.net.str.strip(); st['sta'] = st.sta.str.strip()
st['t0'] = pd.to_datetime(st.t0.str[:19], errors='coerce'); st['t1'] = pd.to_datetime(st.t1.str[:19].replace('3000-01-01T00:00:00', '2100-01-01T00:00:00'), errors='coerce').fillna(pd.Timestamp('2100-01-01'))
st = st.drop_duplicates(['net', 'sta', 't0', 'lat', 'lon'])
P['tp'] = pd.to_datetime(P.pick_time)
P['loc'] = P['loc'].fillna('').astype(str).str.strip()
# channel-level coordinates (code review: NP.1582 loc 01/10 sit 0.78 km from the station-level position)
ch = []
for f in ('cha_ncedc_2008_2026', 'cha_ncedc', 'cha_iris', 'cha_iris_PB_2008_2026', 'cha_fed'):
    d = pd.read_csv(f'{R0}/data/stations/{f}.txt', sep='|', comment='#', header=None, usecols=[0, 1, 2, 3, 4, 5, 6, 15, 16],
                    names=['net', 'sta', 'loc', 'cha', 'lat', 'lon', 'elev', 't0', 't1'], dtype=str, skipinitialspace=True)
    ch.append(d)
ch = pd.concat(ch).dropna(subset=['lat'])
for c in ('net', 'sta', 'loc', 'cha'):
    ch[c] = ch[c].fillna('').str.strip()
ch[['lat', 'lon', 'elev']] = ch[['lat', 'lon', 'elev']].astype(float)
ch['t0'] = pd.to_datetime(ch.t0.str.strip().str[:19], errors='coerce')
ch['t1'] = pd.to_datetime(ch.t1.fillna('').str.strip().str[:19].replace({'': '2100-01-01T00:00:00', '3000-01-01T00:00:00': '2100-01-01T00:00:00',
                                                                       '2599-12-31T23:59:59': '2100-01-01T00:00:00'}), errors='coerce').fillna(pd.Timestamp('2100-01-01'))
ch = ch.drop_duplicates(['net', 'sta', 'loc', 'cha', 't0', 'lat', 'lon'])
P['_i'] = P.index
m = P[['_i', 'net', 'sta', 'loc', 'cha', 'tp']].merge(ch, on=['net', 'sta', 'loc', 'cha'])
m = m[(m.t0 <= m.tp) & (m.t1 > m.tp)].drop_duplicates('_i').set_index('_i')
rows = [(i, r.lat, r.lon, r.elev) for i, r in m.iterrows()]
nchan = len(rows)
for (n, s), g in P[~P.index.isin(m.index)].groupby(['net', 'sta']):       # fallback: station level
    e = st[(st.net == n) & (st.sta == s)]
    if e.empty:
        continue
    for i, r in g.iterrows():
        ee = e[(e.t0 <= r.tp) & (e.t1 > r.tp)]
        ee = ee if len(ee) else e
        rows.append((i, ee.lat.iloc[0], ee.lon.iloc[0], ee.elev.iloc[0]))
L = pd.DataFrame(rows, columns=['i', 'slat', 'slon', 'selev']).set_index('i')
nmiss = len(P) - len(L); P = P.join(L, how='inner')
# station codes: split epochs that moved > 0.2 km
P['code'] = P.sta
for s, g in P.groupby('sta'):
    pos = g[['slat', 'slon']].round(4).drop_duplicates()
    nets = g.net.unique()
    if len(nets) > 1:                                  # same code in two networks
        P.loc[g.index, 'code'] = g.net.str[:1] + g.sta
    if len(pos) > 1:
        ref = pos.iloc[0]; dk = np.hypot((pos.slat - ref.slat) * 111.2, (pos.slon - ref.slon) * 111.2 * np.cos(np.radians(40.5)))
        if dk.max() > 0.1:                                  # PB.B047 moved 139 m between epochs
            k = {tuple(p): j for j, p in enumerate(pos.values)}
            P.loc[g.index, 'code'] = [f'{c[:5]}{k[(a, b)]}' for c, a, b in zip(P.loc[g.index, 'code'], g.slat.round(4), g.slon.round(4))]
assert P.code.str.len().max() <= 7
stc = P.groupby('code')[['slat', 'slon', 'selev']].median()
with open(f'{OUT}/station.dat', 'w') as f:
    for c, r in stc.iterrows():
        f.write(f'{c:<7s} {r.slat:9.5f} {r.slon:11.5f} {max(r.selev, 0.0):7.1f}\n')   # elevation m (hypoDD 2.1b uses it)

# phase file
S = S[S.eid.isin(P.event_id)].copy()
S['ot'] = pd.to_datetime(S.time).dt.tz_localize(None)
used = []
with open(f'{OUT}/phase.pha', 'w') as f:
    for _, e in S.sort_values('ot').iterrows():
        o = e.ot
        f.write(f'# {o.year:4d} {o.month:2d} {o.day:2d} {o.hour:2d} {o.minute:2d} {o.second + o.microsecond / 1e6:6.3f} '
                f'{e.latitude:9.5f} {e.longitude:11.5f} {e.depth:7.3f} {e.mag:5.2f} 0.0 0.0 0.0 {int(e.eid):10d}\n')
        for i, p in P[P.event_id == e.eid].iterrows():
            tt = (p.tp - o).total_seconds()
            if 0 < tt < 60:
                f.write(f'{p.code:<7s} {tt:8.3f} {p.w:6.3f} {p.phase}\n'); used.append(i)

# 1-D model: Furlong 2024 starting model (step), Vp/Vs 1.78; merge to <= 30 layers (hypoDD MAXLAY 50 incl. top)
lay = np.loadtxt(f'{R0}/data/velocity/furlong2024/vel_p.1d')
tops = lay[::2, 0]; vp = lay[::2, 1]
keep = [0] + [i for i in range(1, len(vp)) if abs(vp[i] - vp[[j for j in range(i)][-1]]) > 1e-6]
tops, vp = tops[keep], vp[keep]
tops = np.where(tops < 0, 0.0, tops); tops[0] = 0.0
u, ui = np.unique(tops, return_index=True); tops, vp = tops[ui], vp[ui]
sel = tops <= 45                                        # review: cut below ~45 km
open(f'{OUT}/model.txt', 'w').write(' '.join(f'{t:.2f}' for t in tops[sel]) + '\n' + ' '.join(f'{v:.2f}' for v in vp[sel]) + '\n')
P = P.loc[used]; P.drop(columns=['tp', '_i']).to_csv(f'{OUT}/pick_table.csv', index=False)
print(f'events {S.shape[0]}, picks {len(P)} (P {int((P.phase=="P").sum())}, S {int((P.phase=="S").sum())}), '
      f'stations {len(stc)}, picks without station coords {nmiss}, channel-level coords {nchan}, |res|>1 s dropped {nbig}, layers {sel.sum()}')
print(P.groupby('phase').w.value_counts().unstack().round(0))
