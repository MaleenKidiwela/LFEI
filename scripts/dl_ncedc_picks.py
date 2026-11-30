#!/usr/bin/env python3
"""NCEDC phase picks (P/S arrivals) for the study-box catalog, 2008-01 .. now, M>=1.5 (same query as
data/sci/repeaters_2008_2026/ncedc_events.txt), via fdsnws/event includearrivals=true (QuakeML), one request per month.
Raw QuakeML kept gzipped in data/catalogs/ncedc_picks_raw/YYYY-MM.xml.gz; parsed table data/catalogs/ncedc_picks_studybox.csv:
event_id, origin_time, lat, lon, depth_km, mag, net, sta, loc, cha, phase, pick_time, uncertainty_s, onset, polarity,
eval_mode, time_residual_s, time_weight, distance_deg, azimuth.
Usage: python -I scripts/dl_ncedc_picks.py [nthreads]"""
import gzip
import os
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

R = '/home/seismic/LFE'
RAW = f'{R}/data/catalogs/ncedc_picks_raw'
URL = ('https://service.ncedc.org/fdsnws/event/1/query?starttime={a}T00:00:00&endtime={b}T00:00:00&minlatitude=39.8'
       '&maxlatitude=40.8&minlongitude=-125.2&maxlongitude=-123.2&minmagnitude=1.5&includearrivals=true&format=xml')
NS = '{http://quakeml.org/xmlns/bed/1.2}'


def fetch(ab):
    a, b = ab
    f = f'{RAW}/{a[:7]}.xml.gz'
    if os.path.exists(f):
        return a, 'skip'
    for k in range(4):
        try:
            req = urllib.request.Request(URL.format(a=a, b=b), headers={'User-Agent': 'python-urllib research script'})
            with urllib.request.urlopen(req, timeout=300) as r:
                code, data = r.status, r.read()
            if code == 204 or not data:
                data = b''
            with gzip.open(f + '.tmp', 'wb') as g:
                g.write(data)
            os.replace(f + '.tmp', f)
            return a, f'{len(data) / 1e6:.1f} MB'
        except Exception as e:                       # noqa: BLE001
            if 'HTTP Error 204' in str(e):
                with gzip.open(f, 'wb') as g:
                    g.write(b'')
                return a, 'empty'
            time.sleep(10 * (k + 1))
    return a, 'FAIL'


def txt(el, path):
    x = el.find(path)
    return x.text if x is not None else None


def parse(f):
    raw = gzip.open(f).read()
    if not raw:
        return []
    # untrusted XML from a web service: QuakeML never needs a DTD or entities, so refuse any document that declares them
    # (blocks entity-expansion / external-entity attacks with the stdlib parser; defusedxml is not installed here)
    head = raw[:4096].upper()
    if b'<!DOCTYPE' in head or b'<!ENTITY' in raw.upper():
        raise ValueError(f'{f}: DOCTYPE/ENTITY declaration in QuakeML - refusing to parse')
    root = ET.fromstring(raw)
    rows = []
    for ev in root.iter(NS + 'event'):
        eid = ev.get('publicID').split('/')[-1]
        picks = {p.get('publicID'): p for p in ev.findall(NS + 'pick')}
        pref = txt(ev, NS + 'preferredOriginID')
        origins = ev.findall(NS + 'origin')
        org = next((o for o in origins if o.get('publicID') == pref), origins[0] if origins else None)
        if org is None:
            continue
        mag = txt(ev, f'{NS}magnitude/{NS}mag/{NS}value')
        base = dict(event_id=eid, origin_time=txt(org, f'{NS}time/{NS}value'), lat=txt(org, f'{NS}latitude/{NS}value'),
                    lon=txt(org, f'{NS}longitude/{NS}value'), depth_km=float(txt(org, f'{NS}depth/{NS}value') or 'nan') / 1000,
                    mag=mag)
        for ar in org.findall(NS + 'arrival'):
            p = picks.get(txt(ar, NS + 'pickID'))
            if p is None:
                continue
            w = p.find(NS + 'waveformID')
            rows.append(dict(base, net=w.get('networkCode'), sta=w.get('stationCode'), loc=w.get('locationCode'),
                             cha=w.get('channelCode'), phase=txt(ar, NS + 'phase'),
                             pick_time=txt(p, f'{NS}time/{NS}value'), uncertainty_s=txt(p, f'{NS}time/{NS}uncertainty'),
                             onset=txt(p, NS + 'onset'), polarity=txt(p, NS + 'polarity'),
                             eval_mode=txt(p, NS + 'evaluationMode'), time_residual_s=txt(ar, NS + 'timeResidual'),
                             time_weight=txt(ar, NS + 'timeWeight'), distance_deg=txt(ar, NS + 'distance'),
                             azimuth=txt(ar, NS + 'azimuth')))
    return rows


def main():
    os.makedirs(RAW, exist_ok=True)
    months = pd.date_range('2008-01-01', pd.Timestamp.today().normalize() + pd.offsets.MonthBegin(1), freq='MS')
    jobs = [(str(a.date()), str(b.date())) for a, b in zip(months[:-1], months[1:])]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
        for a, msg in ex.map(fetch, jobs):
            print(a[:7], msg, flush=True)
    rows = []
    for a, _ in jobs:
        rows += parse(f'{RAW}/{a[:7]}.xml.gz')
    D = pd.DataFrame(rows)
    D.to_csv(f'{R}/data/catalogs/ncedc_picks_studybox.csv', index=False)
    print(len(D), 'picks;', D.event_id.nunique(), 'events;', D.phase.value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    main()
