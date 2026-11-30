#!/usr/bin/env python3
"""Stations that could record the repeating earthquakes (data/sci/dvv_deep_shallow/rep/clusters.csv, cl95 >= 0).
Inventory: FDSN station (channel level) from NCEDC + IRIS/EarthScope, box 38.9-41.7 N, 126.4-122.0 W, open since 2008,
channels HH?,BH?,EH?,SH?,DP? (velocity) and HN? (accelerometer) -> data/sci/repeater_stations/cha_{ncedc,iris}.txt.
For each station: epicentral distance to every repeater event; count of repeater events that occurred while the
station had an open channel, within 50 and 100 km. Output data/sci/repeater_stations/stations.csv."""
import numpy as np, pandas as pd
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeater_stations'
d = []
for f in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{O}/{f}', sep='|', dtype=str); x.columns = [c.strip().lstrip('#').strip() for c in x.columns]; d.append(x)
d = pd.concat(d).drop_duplicates(['Network', 'Station', 'Location', 'Channel', 'StartTime'])
d['Latitude'] = d.Latitude.astype(float); d['Longitude'] = d.Longitude.astype(float)
d['t0'] = pd.to_datetime(d.StartTime.str[:19], format='ISO8601')
e = d.EndTime.fillna('').str.strip().str[:19]
e = e.where((e != '') & ~e.str.startswith(('2599', '3000', '2500')), '2200-01-01T00:00:00')
d['t1'] = pd.to_datetime(e, format='ISO8601')
d['band'] = d.Channel.str[:2]; d['vel'] = d.band.isin(['HH', 'BH', 'EH', 'SH', 'DP'])
c = pd.read_csv(f'{R}/data/sci/dvv_deep_shallow/rep/clusters.csv'); c = c[c.cl95 >= 0]; c['t'] = pd.to_datetime(c.Time)

def dist(la1, lo1, la2, lo2):
    return 111.195 * np.sqrt((la1 - la2) ** 2 + ((lo1 - lo2) * np.cos(np.radians((la1 + la2) / 2))) ** 2)

rows = []
for (n, s), g in d.groupby(['Network', 'Station']):
    la, lo = g.Latitude.median(), g.Longitude.median()
    r = dist(c.Latitude.values, c.Longitude.values, la, lo)
    gv = g[g.vel] if g.vel.any() else g
    on = np.zeros(len(c), bool)
    for t0, t1 in zip(gv.t0, gv.t1):
        on |= (c.t.values >= np.datetime64(t0)) & (c.t.values <= np.datetime64(t1))
    rows.append(dict(net=n, sta=s, lat=la, lon=lo, elev_m=float(g.Elevation.astype(float).median()),
                     sensor='velocity' if g.vel.any() else 'accel only', bands=','.join(sorted(g.band.unique())),
                     start=gv.t0.min().date(), end=('open' if gv.t1.max().year >= 2200 else gv.t1.max().date()),
                     min_dist_km=r.min(), med_dist_km=np.median(r),
                     n_ev_50km=int((on & (r <= 50)).sum()), n_ev_100km=int((on & (r <= 100)).sum()),
                     n_cl_100km=int(c[on & (r <= 100)].cl95.nunique()), site=''))
S = pd.DataFrame(rows)
S = S[(S.min_dist_km <= 100) & (S.n_ev_100km > 0)].sort_values(['sensor', 'n_ev_50km', 'n_ev_100km'], ascending=[False, False, False])
S.to_csv(f'{O}/stations.csv', index=False)
pd.set_option('display.width', 250)
print(S.groupby('sensor').size().to_string())
print(S[S.sensor == 'velocity'].drop(columns=['site', 'elev_m']).to_string(index=False, float_format='%.1f'))
