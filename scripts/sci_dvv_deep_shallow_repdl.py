#!/usr/bin/env python3
"""Deep/shallow dv/v, item 2: download event waveforms (NCEDC FDSN, anonymous) for ordinary earthquakes near
the MTJ that have a catalog neighbour (<=2 km, |dM|<=0.5, >60 d apart) -> candidate repeaters.
Catalog: data/sci/dvv_deep_shallow/rep/ncedc_events.txt (NCEDC fdsnws/event, M>=1.5, 2015-2026,
39.8-40.8 N, 125.2-123.2 W).  Window origin -10 .. +60 s; stations = long-running LFE dv/v stations.
Output data/sci/dvv_deep_shallow/rep/wf/{evid}.mseed (+ candidates.csv).  Stops if /home free < 40 GB.
Env: REP_POST (window end after origin, s; default 60), REP_ALL=1 (download all catalog events, candidates first), REP_OUT (output dir), REP_WF (waveform subdir, default wf), REP_STATIONS (csv of NET.STA -> HH?/EH?/SH? all locations).
"""
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from scipy.spatial import cKDTree

ROOT = '/home/seismic/LFE'
OUT = os.environ.get('REP_OUT', f'{ROOT}/data/sci/dvv_deep_shallow/rep')
CH = [('NC', 'KMR', '*', 'HH?'), ('NC', 'KMPB', '*', 'HH?'), ('PB', 'B045', '*', 'EH?'), ('PB', 'B047', '*', 'EH?'),
      ('PB', 'B932', '*', 'EH?'), ('PB', 'B049', '*', 'EH?'), ('PB', 'B046', '*', 'EH?'), ('BK', 'BRIC', '*', 'HH?'),
      ('BK', 'HAYF', '*', 'HH?')]
WF = os.environ.get('REP_WF', 'wf')
POST = float(os.environ.get("REP_POST", "60"))   # seconds after origin (west extension: 150)
if os.environ.get('REP_STATIONS'):        # csv with column 'station' (NET.STA): request HH?, EH?, SH? at every location
    CH = [(ns.split('.')[0], ns.split('.')[1], '*', b) for ns in pd.read_csv(os.environ['REP_STATIONS']).station
          for b in ('HH?', 'EH?', 'SH?')]


def candidates():
    d = pd.read_csv(f'{OUT}/ncedc_events.txt', sep='|')
    d.columns = [c.strip().lstrip('#') for c in d.columns]
    d['t'] = pd.to_datetime(d.Time)
    x = (d.Longitude + 124) * 85.0
    y = (d.Latitude - 40.3) * 111.2
    z = d['Depth/km'].values
    m = d.Magnitude.values
    pr = cKDTree(np.c_[x, y, z / 1.5]).query_pairs(2.0, output_type='ndarray')
    i, j = pr[:, 0], pr[:, 1]
    ok = (np.abs(m[i] - m[j]) <= 0.5) & (np.abs((d.t.values[i] - d.t.values[j]) / np.timedelta64(1, 'D')) > 60)
    ev = np.unique(np.r_[i[ok], j[ok]])
    c = d.iloc[ev].copy()
    c.to_csv(f'{OUT}/candidates.csv', index=False)
    return c


_EP = None


def epochs():
    """channel epochs (FDSN inventory) for REP_STATIONS: only channels open at the event time are requested."""
    global _EP
    if _EP is None:
        d = []
        for f in ('cha_ncedc.txt', 'cha_iris.txt'):
            x = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/{f}', sep='|', dtype=str)
            x.columns = [c.strip().lstrip('#').strip() for c in x.columns]
            d.append(x)
        d = pd.concat(d)
        d['ns'] = d.Network + '.' + d.Station
        want = set(pd.read_csv(os.environ['REP_STATIONS']).station)
        d = d[d.ns.isin(want) & d.Channel.str[:2].isin(['HH', 'EH', 'SH'])].copy()
        d['Location'] = d.Location.fillna('').str.strip()
        d['t0'] = d.StartTime.str[:19]
        e = d.EndTime.fillna('').str.strip().str[:19]
        d['t1'] = e.where(e != '', '2999-01-01T00:00:00')
        _EP = d.drop_duplicates(['Network', 'Station', 'Location', 'Channel', 't0'])
    return _EP


def bulk_lines(t0):
    if not os.environ.get('REP_STATIONS'):
        return [(n, s, l, c, t0 - 10, t0 + POST) for n, s, l, c in CH]
    d = epochs()
    ts = str(t0)[:19]
    q = d[(d.t0 <= ts) & (d.t1 >= ts)]
    q = q.drop_duplicates(['Network', 'Station', 'Location', 'Channel'])
    return [(r.Network, r.Station, r.Location or '--', r.Channel, t0 - 10, t0 + POST) for r in q.itertuples()]


def fetch(row, client):
    """client: NCEDC Client, or dict {'NCEDC': Client, 'IRIS': Client} -> PB lines from EarthScope, rest from NCEDC."""
    f = f'{OUT}/{WF}/{row.EventID}.mseed'
    if os.path.exists(f) or os.path.exists(f + '.none'):
        return 'skip'
    t0 = UTCDateTime(str(row.Time))
    bulk = bulk_lines(t0)
    jobs = [(client, bulk)] if not isinstance(client, dict) else \
        [(client['NCEDC'], [b for b in bulk if b[0] != 'PB']), (client['IRIS'], [b for b in bulk if b[0] == 'PB'])]
    st = None
    for cl, bl in jobs:
        if not bl:
            continue
        for k in range(3):
            try:
                x = cl.get_waveforms_bulk(bl)
                st = x if st is None else st + x
                break
            except Exception as e:                      # noqa: BLE001
                if 'No data' in str(e) or '204' in str(e):
                    break
                if k == 2:
                    return 'fail'
                time.sleep(5 * (k + 1))
    if st is None:
        open(f + '.none', 'w').close()
        return 'none'
    st.write(f + '.part', format='MSEED')           # atomic: a killed run never leaves a truncated .mseed
    os.replace(f + '.part', f)
    return 'ok'


def main():
    os.makedirs(f'{OUT}/{WF}', exist_ok=True)
    print(len(CH), 'bulk lines per event;', len({c[1] for c in CH}), 'stations; output', f'{OUT}/{WF}', flush=True)
    c = candidates()
    print(len(c), 'candidate events', flush=True)
    if os.environ.get('REP_ALL'):                  # download every catalog event (prefilter can miss repeaters with poor locations)
        d = pd.read_csv(f'{OUT}/ncedc_events.txt', sep='|')
        d.columns = [x.strip().lstrip('#') for x in d.columns]
        c = pd.concat([c, d[~d.EventID.isin(c.EventID)]], ignore_index=True)
        print(len(c), 'events incl. non-candidates (REP_ALL)', flush=True)
    client = Client('NCEDC', timeout=120)
    if os.environ.get('REP_STATIONS'):
        client = {'NCEDC': client, 'IRIS': Client('IRIS', timeout=120)}
    rows = list(c.itertuples())
    t0 = time.time()
    n = 0
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for k in range(0, len(rows), 40):
            if shutil.disk_usage('/home').free / 1e9 < 40:
                print('STOP: /home free < 40 GB', flush=True)
                break
            res = list(ex.map(lambda r: fetch(r, client), rows[k:k + 40]))
            for r, x in zip(rows[k:k + 40], res):
                if x == 'fail':
                    print('FAIL', r.EventID, r.Time, flush=True)
            n += len(res)
            print(f'{n}/{len(rows)} {pd.Series(res).value_counts().to_dict()} {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
