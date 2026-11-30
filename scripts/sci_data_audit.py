#!/usr/bin/env python3
"""Data-completeness audit: our per-station-day coverage vs what the data centres hold.

Datasets (ours):
  LP  long-period inter-station: day files /data/wsd02/maleen_data/MTJ_LH/raw/NET.STA/YYYY/*.mseed (2008-2026; LH,
      KHMB/KRP 1-sps from HH before 2015-10-28)
  IS  short-period inter-station 0.1-2 Hz: /data/wsd02/maleen_data/MTJ_IS/qc/YYYY/*.csv status == 'ok' (2019-2026)
  SC  single-station noise: data/sci/noise_dvv_sc_full/NET.STA/days/YYYY-MM-DD.npz (station start..end of the run)
  LFE LFE windows: data/waveforms/fam*_availability.parquet (station has data on a day with LFE windows if any window
      on that day has it)
Data centre: NCEDC fdsnws/availability (Z channels, all location codes), seconds per UTC day per channel family
  ('hf' = HH/BH/EH/SH, 'lh' = LH). Day 'held' if >= 12 h. EarthScope has no availability service (retired): for days
  missing in ours AND not held by NCEDC, PB stations are probed at EarthScope dataselect (10 min at 12:00 UTC on the
  15th of each such month, EHZ).
Gap = day held by NCEDC (relevant family) but missing in our dataset (within the dataset's time span).
Outputs data/sci/data_audit/: ncedc_days.csv.gz, gaps_<DS>.csv (station, month, n_gap_days), summary.txt,
earthscope_probe.csv
"""
import glob
import io
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
OUT = os.path.join(ROOT, 'data/sci/data_audit')
LH_RAW = '/data/wsd02/maleen_data/MTJ_LH/raw'
IS_QC = '/data/wsd02/maleen_data/MTJ_IS/qc'
SC_DIR = os.path.join(ROOT, 'data/sci/noise_dvv_sc_full')
AV = 'https://service.ncedc.org/fdsnws/availability/1/query'
ES_DS = 'https://service.earthscope.org/fdsnws/dataselect/1/query'
D0, D1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-23')
MINSEC = 12 * 3600
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def fetch(url, tries=4, timeout=180):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.getcode(), r.read()
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return e.code, b''
            time.sleep(10 * (k + 1))
        except Exception:
            time.sleep(10 * (k + 1))
    return -1, b''


def ncedc_days(ns):
    """-> DataFrame day, fam, sec for one station (all Z channels, per channel-location, max over them per fam)."""
    n, s = ns
    cache = os.path.join(OUT, 'ncedc', f'{n}.{s}.csv')
    if os.path.exists(cache):
        R = pd.read_csv(cache, parse_dates=['day'])
        return n, s, 200, R
    url = (f'{AV}?net={n}&sta={s}&loc=*&cha=HHZ,BHZ,EHZ,SHZ,LHZ&start={D0:%Y-%m-%d}&end={D1 + pd.Timedelta(days=1):%Y-%m-%d}'
           f'&format=text&mergegaps=1.0&merge=quality')
    code, b = fetch(url)
    if code != 200 or not b:
        return n, s, code, pd.DataFrame(columns=['day', 'fam', 'sec'])
    rows = []
    for line in b.decode().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        p = line.split()
        if len(p) < 7:            # merge=quality -> 7 columns (no Quality)
            continue
        ch, loc = p[3], p[2]
        fam = 'lh' if ch.startswith('LH') else 'hf'
        ts = [x.rstrip('Z').replace(':60.', ':59.999') for x in (p[-2], p[-1])]   # leap seconds
        t0, t1 = pd.Timestamp(ts[0]), pd.Timestamp(ts[1])
        t0, t1 = max(t0, D0), min(t1, D1 + pd.Timedelta(days=1))
        d = t0.normalize()
        while d < t1:
            e = d + pd.Timedelta(days=1)
            sec = (min(t1, e) - max(t0, d)).total_seconds()
            if sec > 0:
                rows.append((d, fam, f'{ch}.{loc}', sec))
            d = e
    if not rows:
        return n, s, code, pd.DataFrame(columns=['day', 'fam', 'sec'])
    R = pd.DataFrame(rows, columns=['day', 'fam', 'cl', 'sec'])
    R = R.groupby(['day', 'fam', 'cl']).sec.sum().clip(upper=86400).reset_index()
    R = R.groupby(['day', 'fam']).sec.max().reset_index()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    R.to_csv(cache, index=False)
    return n, s, code, R


def ours_LP():
    out = {}
    for d in sorted(glob.glob(os.path.join(LH_RAW, '*.*'))):
        ns = os.path.basename(d)
        days = set()
        for f in glob.glob(os.path.join(d, '*', '*.mseed')):
            days.add(pd.Timestamp(os.path.basename(f).split('.')[-2]))
        out[ns] = days
    return out, (D0, D1)


def ours_IS():
    out = {}
    for f in sorted(glob.glob(os.path.join(IS_QC, '*', '*.csv'))):
        q = pd.read_csv(f, usecols=['net', 'sta', 'status', 'day'])
        day = pd.Timestamp(os.path.basename(f)[:10])
        for _, r in q.iterrows():
            ns = f'{r.net}.{r.sta}'
            out.setdefault(ns, set())
            if r.status in ('ok', 'ok_z_only'):     # vertical-only short-period stations are used for ZZ
                out[ns].add(day)
    return out, (pd.Timestamp('2019-01-01'), D1)


def ours_SC():
    from sci_noise_dvv_sc_full import STATIONS
    out, span = {}, {}
    for n, s, a, b in STATIONS:
        ns = f'{n}.{s}'
        dd = os.path.join(SC_DIR, ns, 'days')
        days = set()
        if os.path.isdir(dd):
            for f in os.listdir(dd):
                if f.endswith('.npz'):
                    days.add(pd.Timestamp(f[:10]))
        out[ns] = days
        span[ns] = (pd.Timestamp(a), pd.Timestamp(b) if b else D1)
    return out, span


def ours_LFE():
    L = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, 'data/waveforms/fam*_availability.parquet')))]
    A = pd.concat(L)
    A['day'] = pd.to_datetime(A.time_utc.str[:10])
    G = A.drop(columns='time_utc').groupby('day').any()
    out = {c: set(G.index[G[c]]) for c in G.columns}
    lfe_days = set(G.index)
    return out, lfe_days


def main():
    os.makedirs(OUT, exist_ok=True)
    print(time.strftime('%H:%M:%S'), 'our coverage', flush=True)
    LP, lp_span = ours_LP()
    IS, is_span = ours_IS()
    SC, sc_span = ours_SC()
    LFE, lfe_days = ours_LFE()
    stations = sorted(set(LP) | set(IS) | set(SC) | set(LFE))
    print(len(stations), 'stations', flush=True)
    fn = os.path.join(OUT, 'ncedc_days.csv.gz')
    if os.path.exists(fn):
        N = pd.read_csv(fn, parse_dates=['day'])
    else:
        res = []
        with ThreadPoolExecutor(4) as ex:
            for n, s, code, R in ex.map(ncedc_days, [tuple(x.split('.')) for x in stations]):
                print(time.strftime('%H:%M:%S'), n, s, code, len(R), flush=True)
                res.append(R.assign(ns=f'{n}.{s}', code=code))
        N = pd.concat(res)
        N.to_csv(fn, index=False)
    held = {}
    for (ns, fam), g in N[N.sec >= MINSEC].groupby(['ns', 'fam']):
        held[(ns, fam)] = set(pd.to_datetime(g.day))
    from sci_noise_lp_download_hh import HH_START, STATIONS as HHST

    def lp_need(ns):
        need = set(held.get((ns, 'lh'), set()))
        k = tuple(ns.split('.'))
        if k in HHST:
            hh = {d for d in held.get((ns, 'hf'), set())
                  if pd.Timestamp(HH_START[k]) <= d < pd.Timestamp(HHST[k])}
            need |= hh
        return need

    lines = []
    allgaps = []
    for ds, ours, spanf, fam in [('LP', LP, lambda ns: lp_span, 'lh'), ('IS', IS, lambda ns: is_span, 'hf'),
                                 ('SC', SC, lambda ns: sc_span.get(ns), 'hf'), ('LFE', LFE, None, 'hf')]:
        tot_gap, tot_need = 0, 0
        for ns in sorted(ours):
            have = ours[ns]
            if ds == 'LFE':
                need = held.get((ns, 'hf'), set()) & lfe_days
            else:
                sp = spanf(ns)
                if sp is None:
                    continue
                need = lp_need(ns) if ds == 'LP' else held.get((ns, fam), set())
                need = {d for d in need if sp[0] <= d <= sp[1]}
            gap = sorted(need - have)
            tot_gap += len(gap)
            tot_need += len(need)
            for d in gap:
                allgaps.append((ds, ns, d))
            # days missing in ours AND not held at NCEDC (inside the span), for the EarthScope probe
            if ds != 'LFE' and ns.startswith('PB.'):
                sp = spanf(ns)
                alld = pd.date_range(sp[0], sp[1], freq='D')
                hf_or_lh = held.get((ns, 'hf'), set()) | held.get((ns, 'lh'), set())
                for d in alld:
                    if d not in have and d not in hf_or_lh:
                        allgaps.append((ds + '_notNCEDC', ns, d))
        lines.append(f'{ds}: gap days (held at NCEDC, missing in ours) {tot_gap} of {tot_need} held station-days '
                     f'({100 * tot_gap / max(tot_need, 1):.2f} %)')
    G = pd.DataFrame(allgaps, columns=['ds', 'ns', 'day'])
    G['month'] = G.day.dt.to_period('M').astype(str)
    S = G.groupby(['ds', 'ns', 'month']).size().rename('n_days').reset_index()
    S.to_csv(os.path.join(OUT, 'gaps_by_month.csv'), index=False)
    T = G.groupby(['ds', 'ns']).agg(n_days=('day', 'size'), first=('day', 'min'), last=('day', 'max')).reset_index()
    T.to_csv(os.path.join(OUT, 'gaps_by_station.csv'), index=False)

    # EarthScope probe for PB months not at NCEDC
    P = S[S.ds.str.endswith('_notNCEDC')][['ns', 'month']].drop_duplicates()
    P = P.groupby(['ns', 'month']).size().reset_index()[['ns', 'month']]
    def probe(r):
        n, s = r.ns.split('.')
        m = pd.Period(r.month)
        t = m.start_time + pd.Timedelta(days=14, hours=12)
        u = f'{ES_DS}?net={n}&sta={s}&loc=*&cha=EHZ&start={t:%Y-%m-%dT%H:%M:%S}&end={t + pd.Timedelta(minutes=10):%Y-%m-%dT%H:%M:%S}'
        code, b = fetch(u, tries=2, timeout=120)
        return dict(ns=r.ns, month=r.month, probe_day=f'{t:%Y-%m-%d}', es_code=code, es_bytes=len(b))
    with ThreadPoolExecutor(4) as ex:
        E = pd.DataFrame(list(ex.map(probe, [r for _, r in P.iterrows()])))
    E.to_csv(os.path.join(OUT, 'earthscope_probe.csv'), index=False)
    if len(E):
        lines.append(f'EarthScope probe (PB months missing in ours and not at NCEDC): {len(E)} station-months, '
                     f'{int((E.es_bytes > 0).sum())} have data at EarthScope')
    txt = '\n'.join(lines) + '\n\nGap days per dataset/station (top):\n' + \
        T.sort_values('n_days', ascending=False).head(60).to_string(index=False)
    open(os.path.join(OUT, 'summary.txt'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
