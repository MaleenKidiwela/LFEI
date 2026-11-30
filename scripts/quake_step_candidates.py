#!/usr/bin/env python3
"""Candidate earthquake steps for the repeater time-lapse model: ComCat M>=4.5 within 150 km of (40.3 N, 124.1 W), 2008-now
(data/sci/quake_steps/comcat_M4.5_150km.csv). For each event, the USGS ShakeMap grid (grid.xml, PGV cm/s) is sampled at the
56 study stations (data/sci/repeater_stations/final_stations.csv) and the LFE-family centroid. Events without a ShakeMap get
NaN. Output data/sci/quake_steps/pgv_at_stations.csv (event x station) and quake_candidates.csv (summary)."""
import io, json, os, time, gzip, urllib.request
import numpy as np, pandas as pd
R = '/home/seismic/LFE'; O = f'{R}/data/sci/quake_steps'
q = pd.read_csv(f'{O}/comcat_M4.5_150km.csv')
st = pd.read_csv(f'{R}/data/sci/repeater_stations/final_stations.csv')
fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv')
pts = list(zip(st.station, st.lat, st.lon)) + [('LFE_centroid', fam.lat.mean(), fam.lon.mean())]

def get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python-urllib research script'}), timeout=60) as r:
                b = r.read()
            return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b
        except Exception as e:                       # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))

rows = []
for e in q.itertuples():
    rec = dict(id=e.id, time=e.time, mag=e.mag, lat=e.latitude, lon=e.longitude, depth=e.depth, place=e.place)
    try:
        det = json.loads(get(f'https://earthquake.usgs.gov/fdsnws/event/1/query?eventid={e.id}&format=geojson'))
        sm = det['properties']['products'].get('shakemap')
        if not sm:
            rec['shakemap'] = 'none'; rows.append(rec); print(e.time[:10], e.mag, 'no shakemap', flush=True); continue
        sm = sorted(sm, key=lambda p: p.get('preferredWeight', 0))[-1]
        url = sm['contents']['download/grid.xml']['url']
        x = get(url).decode()
        hdr = x[x.index('<grid_field'):x.index('<grid_data>')]
        fields = [f.split('name="')[1].split('"')[0] for f in hdr.split('<grid_field')[1:]]
        data = np.loadtxt(io.StringIO(x[x.index('<grid_data>') + 11:x.index('</grid_data>')]))
        lo, la, pgv = data[:, fields.index('LON')], data[:, fields.index('LAT')], data[:, fields.index('PGV')]
        for name, sla, slo in pts:
            d = (lo - slo) ** 2 + ((la - sla) / np.cos(np.radians(sla))) ** 2
            k = int(np.argmin(d))
            rec[name] = float(pgv[k]) if np.sqrt(d[k]) < 0.05 else np.nan   # outside the ShakeMap grid -> NaN
        rec['shakemap'] = 'ok'
        print(e.time[:10], e.mag, 'max PGV at stations %.2f cm/s' % np.nanmax([rec[n] for n, _, _ in pts]), flush=True)
    except Exception as ex:                          # noqa: BLE001
        rec['shakemap'] = f'error {ex}'[:80]; print(e.time[:10], e.mag, rec['shakemap'], flush=True)
    rows.append(rec)
P = pd.DataFrame(rows)
P.to_csv(f'{O}/pgv_at_stations.csv', index=False)
sn = list(st.station)
S = P[['id', 'time', 'mag', 'lat', 'lon', 'depth', 'place', 'shakemap']].copy()
S['pgv_max'] = P[sn].max(axis=1); S['n_sta_pgv_ge_1'] = (P[sn] >= 1).sum(axis=1); S['n_sta_pgv_ge_0.5'] = (P[sn] >= 0.5).sum(axis=1)
S['pgv_lfe'] = P['LFE_centroid']
S.to_csv(f'{O}/quake_candidates.csv', index=False)
pd.set_option('display.width', 200)
print(S.sort_values('pgv_max', ascending=False).drop(columns=['id', 'place']).head(40).to_string(index=False, float_format='%.2f'))
