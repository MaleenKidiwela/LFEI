#!/usr/bin/env python3
"""(2026-12-01, user: 'can't get a timeseries for 2014?' / 'do it for 8 stations')
Measured PGV time series at the study stations <= 30 km from the 2014 Fortuna swarm (40.586 N, 124.086 W), 2013-09-01..2015-03-01.
Plan: scratchpad plan_pgv_2014.md; Fable plan review = conditional GO, all 10 changes applied (marked [R1]..[R10]);
Fable code review = conditional GO, fixes [C1]..[C10] applied.

Stations existing in 2013-15 (5 of the 8; BJES/KNEE/RBOW not installed): BK.JCC 00, NC.KCT, NC.KMPB (HH + HN),
PB.B045 (EH, borehole geophone ~218 m), NC.KCR 02 EHZ (vertical only).
Events (ComCat; files in data/sci/pgv_2014/): M>=2 <=300 km; M>=4.5 300-1000 km [R7]; teleseisms M>=6.5 >1000 km [R9].
Local/regional events kept if BA08 PGV (Vs30 760, hypocentral distance) >= FLOOR at the nearest station (selector only).
Measurement per event and station:
  - HH primary, HN only if HH clipped/missing [R1]; teleseisms HH only (EH/HN 'not measurable') [R9]; band recorded.
  - pre_filt by sensor/magnitude [R2,R3]: teleseism (0.008,0.01,1,1.25); HH/HN M>=5 (0.05,0.1,20,25), M<5 (0.3,0.5,20,25);
    EH M>=5 (0.2,0.3,20,25), M<5 (0.5,1,20,25).
  - clip: |counts| >= 0.8 x full scale (KCR 2048, BK 2^25, others 2^23) or >= 5 consecutive samples at the max/min [R4];
    clipped kept as lower bound.
  - traces with gaps/overlaps in the window rejected [R5] (no zero fill).
  - PGV = peak |v| in [tP-2 s, tS+coda] (coda 60 s for M<5, 180 s for M>=5; Vp 6.2, Vs 3.6 km/s; teleseisms
    [Delta/8 km/s, Delta/2.8 km/s + 600 s]); noise = peak |v| in [origin-60 s, tP-5 s] (teleseisms origin-600..origin-60).
    Flags: snr<3 -> upper bound; other catalogue event with BA08 >= 0.3x this one inside [tP-60 s, window end] -> 'overlap' [R8].
  - stored: max horizontal (ShakeMap convention), geometric mean of horizontals, vertical [R6]; B045/KCR kept separate.
Waveforms cached as miniSEED in /data/wsd02/maleen_data/pgv_2014/ (not in the repo); inventory fetched once [R10];
resumable; retries with backoff; stops if > 1000 events [R10].
Outputs: data/sci/pgv_{EP}/{events_selected.csv, pgv_measured.csv}. Usage: python scripts/sci_pgv_2014.py [--ep 2014|2016|2022] [--dry]
(2026-12-01: --ep 2016/2022 added, user: same for the 2016 and 2022 figure windows.)"""
import os
import sys
import time

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read, read_inventory
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.geodetics import gps2dist_azimuth

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
from sci_dvv_depth_pgv import ba08_pgv  # noqa: E402

EP = sys.argv[sys.argv.index('--ep') + 1] if '--ep' in sys.argv else '2014'
# episodes = the windows of fig_paper_fortuna2014.py --ep; stations = study stations <= 30 km from the centre that existed then
# (channels checked at NCEDC 2026-12-01). 2016: RBOW/PETL/WLKR not yet installed; 2022: WLKR only from 2023-07-25.
EPS = {
    '2014': dict(T=('2013-09-01', '2015-03-01'), SW=(40.586, -124.086),
                 CH={'BK.JCC': ('00', ['HH', 'HN']), 'NC.KCT': ('', ['HH', 'HN']), 'NC.KMPB': ('', ['HH', 'HN']),
                     'PB.B045': ('', ['EH']), 'NC.KCR': ('02', ['EH'])}),
    '2016': dict(T=('2015-05-22', '2016-11-22'), SW=(40.50, -124.30),
                 CH={'NC.KCT': ('', ['HH', 'HN']), 'NC.KMPB': ('', ['HH', 'HN']), 'PB.B046': ('', ['EH']),
                     'PB.B932': ('', ['EH']), 'PB.B045': ('', ['EH']), 'NC.KCO': ('', ['EH']), 'PB.B047': ('', ['EH'])}),
    '2022': dict(T=('2022-03-20', '2023-09-20'), SW=(40.525, -124.423),
                 CH={'NC.KCT': ('', ['HH', 'HN']), 'PB.B046': ('', ['EH']), 'BK.PETL': ('00', ['HH', 'HN']),
                     'NC.KMPB': ('', ['HH', 'HN']), 'BK.WLKR': ('00', ['HH', 'HN'])}),
}
OUT = f'{R0}/data/sci/pgv_{EP}'
WF = f'/data/wsd02/maleen_data/pgv_{EP}'
T1, T2 = EPS[EP]['T']
SW = EPS[EP]['SW']
FLOOR = 0.005                                   # cm/s, BA08 selection floor (drawn on the figure)
CH = EPS[EP]['CH']
VONLY = {'KCR', 'KCO'}                          # vertical-only short-period stations


def load_events():
    a = pd.read_csv(f'{OUT}/comcat_M2_300km.csv').assign(kind='local')
    b = pd.read_csv(f'{OUT}/comcat_M4.5_300-1000km.csv').assign(kind='regional')
    c = pd.read_csv(f'{OUT}/comcat_global_M6.5.csv').assign(kind='tele')
    for x in (a, b, c):
        assert {'id', 'time', 'mag'} <= set(x.columns), 'bad ComCat file'
    e = pd.concat([a, b, c], ignore_index=True).drop_duplicates('id').reset_index(drop=True)
    e = e[(e.time >= T1) & (e.time < T2)].reset_index(drop=True)
    return e[['id', 'time', 'latitude', 'longitude', 'depth', 'mag', 'magType', 'place', 'kind']]


def get_inventory(cl):
    f = f'{OUT}/inventory.xml'
    if os.path.exists(f):
        return read_inventory(f)
    inv = None
    for sid, (loc, bands) in CH.items():
        n, s = sid.split('.')
        i = cl.get_stations(network=n, station=s, location=loc or '--', channel=','.join(b + '?' for b in bands),
                            starttime=UTCDateTime(T1) - 86400, endtime=UTCDateTime(T2) + 86400, level='response')
        inv = i if inv is None else inv + i
        time.sleep(1)
    inv.write(f, format='STATIONXML')
    return inv


def coords(inv):
    c = {}
    for net in inv:
        for sta in net:
            c[f'{net.code}.{sta.code}'] = (sta.latitude, sta.longitude)
    return c


def windows(ev, la, lo):
    t0 = UTCDateTime(ev.time)
    dkm = gps2dist_azimuth(ev.latitude, ev.longitude, la, lo)[0] / 1e3
    if ev.kind == 'tele':
        return t0, dkm, t0 + dkm / 14.0, t0 + dkm / 2.8 + 600, t0 - 600, t0 - 60    # [C9] P before dkm/14
    R = np.hypot(dkm, ev.depth)
    tp, ts = t0 + (R / 6.2 if R <= 150 else R / 8.2), t0 + R / 3.6               # [C1] Pn beyond ~150 km
    return t0, R, tp - 2, ts + (180 if ev.mag >= 5 else 60), t0 - 60, tp - 5


def prefilt(kind, band, M):
    if kind == 'tele':
        return (0.008, 0.01, 1.0, 1.25)
    if band == 'EH':
        return (0.2, 0.3, 20, 25) if M >= 5 else (0.5, 1.0, 20, 25)
    return (0.05, 0.1, 20, 25) if M >= 5 else (0.3, 0.5, 20, 25)


FS = {('NC.KCR', 'EH'): 2048, ('NC.KCO', 'EH'): 2048, ('BK.JCC', 'HH'): 2 ** 25}   # [C7] counts full scale: KCR 12-bit analog; JCC HH Q330HR; others 2^23


def is_clipped(d, sid, band):
    """[R4] clipped if |counts| >= 0.8 x full scale (sensor saturates before the digitizer: KCR hit 1954/2048 in the M6.8)
    or a flat top: >= 5 consecutive samples exactly at the max or min (a broad long-period peak is not flagged)."""
    d = np.asarray(d, dtype=np.int64)
    fs = FS.get((sid, band), 2 ** 23)
    if np.abs(d).max() >= 0.8 * fs:
        return True
    if np.abs(d).max() < 0.1 * fs:                                    # [C2] run test only for large counts
        return False
    for v in (d.max(), d.min()):
        m = np.concatenate(([0], (d == v).astype(np.int8), [0]))
        e = np.flatnonzero(np.diff(m))
        if len(e) and (e[1::2] - e[::2]).max() >= 5:
            return True
    return False


def fetch(cl, ev, C):
    f = f'{WF}/{ev.id}.mseed'
    if os.path.exists(f):
        return read(f)
    if os.path.exists(f + '.nodata'):
        return None
    t0 = UTCDateTime(ev.time)
    if ev.kind == 'tele':
        dmax = max(gps2dist_azimuth(ev.latitude, ev.longitude, *C[s])[0] / 1e3 for s in C)
        a, b = t0 - 660, t0 + dmax / 2.8 + 660
    else:
        a, b = t0 - 70, t0 + (600 if ev.kind == 'regional' or ev.mag >= 5 else 240)
    bulk = []
    for sid, (loc, bands) in CH.items():
        n, s = sid.split('.')
        for bd in bands:
            if ev.kind == 'tele' and bd != 'HH':
                continue
            bulk.append((n, s, loc or '--', bd + ('Z' if s in VONLY else '?'), a, b))
    for k, wait in enumerate((0, 10, 30, 90)):
        time.sleep(wait)
        try:
            st = cl.get_waveforms_bulk(bulk)
            st.write(f + '.tmp', format='MSEED')
            os.replace(f + '.tmp', f)                    # [C4] atomic
            return st
        except FDSNNoDataException:
            open(f + '.nodata', 'w').close()
            return None
        except Exception as e:  # noqa: BLE001
            print('  retry', ev.id, k, str(e)[:120], flush=True)
    return 'fail'


def measure(st, inv, ev, C, sel):
    rows = []
    for sid, (loc, bands) in CH.items():
        n, s = sid.split('.')
        la, lo = C[sid]
        t0, dist, wa, wb, na, nb = windows(ev, la, lo)
        r = dict(id=ev.id, time=ev.time, mag=ev.mag, kind=ev.kind, sta=sid, dist_km=dist,
                 pgv_ba08=np.nan if ev.kind == 'tele' else ba08_pgv(ev.mag, dist),
                 status='fetch failed' if isinstance(st, str) else 'no data')
        if isinstance(st, str):
            rows.append(r)
            continue
        use = [b for b in bands if not (ev.kind == 'tele' and b != 'HH')]
        if not use:
            r['status'] = 'not measurable'
            rows.append(r)
            continue
        for bd in use:
            tr3 = st.select(network=n, station=s, channel=bd + '?') if st is not None else []
            if len(tr3) == 0:
                continue
            res, clip, bad, zbad = {}, False, False, False
            for comp in sorted({t.stats.channel[-1] for t in tr3}):
                tt = tr3.select(channel=bd + comp).copy()
                tt.merge(-1)                                     # [C5] join adjacent segments, no fill
                tt.trim(na - 30, wb + 30)
                if len(tt) != 1 or tt[0].stats.starttime > na - 1 or tt[0].stats.endtime < wb - 1:
                    bad = True                                   # gap / overlap / short trace [R5]
                    continue
                t = tt[0]
                cl = is_clipped(t.data, sid, bd)
                if comp != 'Z' or s in VONLY:
                    clip |= cl                                   # [Z1] only the PGV channels set the clip flag
                elif cl:
                    zbad = True                                  # [Z1] railed/dead Z (PETL HHZ stuck at -8.34e6 counts in 2022)
                try:
                    t.detrend('demean'); t.detrend('linear'); t.taper(0.05, max_length=5)          # noqa: E702  [C3]
                    t.remove_response(inventory=inv, output='VEL', pre_filt=prefilt(ev.kind, bd, ev.mag), water_level=None,
                                      taper=False)
                except Exception as e:  # noqa: BLE001
                    print('  resp fail', t.id, str(e)[:80])
                    bad = True
                    continue
                sig = t.slice(wa, wb).data; noi = t.slice(na, nb).data                    # noqa: E702
                if len(sig) == 0 or len(noi) == 0:
                    bad = True
                    continue
                res[comp] = (np.abs(sig).max() * 100.0, np.abs(noi).max() * 100.0)   # cm/s
            hor = [res[c] for c in res if c != 'Z']
            if bd != 'EH' and len(hor) < 2:
                continue
            if bd == 'EH' and n == 'PB' and len(hor) < 2:
                continue
            if s in VONLY:
                if 'Z' not in res:
                    continue
                pg, nz = res['Z']; gm = np.nan                     # vertical only [R6]
            else:
                pg = max(h[0] for h in hor); gm = float(np.sqrt(hor[0][0] * hor[1][0])); nz = max(h[1] for h in hor)  # noqa: E702
            if r.get('clipped') and clip and r.get('pgv', 0) >= pg:
                break                                              # [C10] HH and HN both clipped: keep the larger bound
            r.update(band=bd, pgv=pg, pgv_gm=gm, pgv_z=np.nan if zbad else res.get('Z', (np.nan,))[0], noise=nz, snr=pg / nz if nz > 0 else np.inf,
                     clipped=clip, gaps=bad)
            if clip and bd == 'HH' and 'HN' in use:
                continue                                           # try HN [R1]
            break
        if 'pgv' in r:
            r['status'] = 'lower bound (clipped)' if r['clipped'] else ('upper bound (snr<3)' if r['snr'] < 3 else 'ok')
            if ev.kind != 'tele':                                  # [R8] overlapping events
                o = sel[(sel.t > UTCDateTime(ev.time) - 1800) & (sel.t < wb) & (sel.id != ev.id) & (sel.kind != 'tele')]
                for _, x in o.iterrows():                          # [C6] other event's BA08 at THIS station; its coda
                    xR = np.hypot(gps2dist_azimuth(x.latitude, x.longitude, la, lo)[0] / 1e3, x.depth)
                    end = x.t + xR / 3.6 + (600 if x.mag >= 6 else 180 if x.mag >= 5 else 60)
                    if end > wa and ba08_pgv(x.mag, xR) >= 0.3 * r['pgv_ba08']:
                        r['overlap'] = True
                        break
        rows.append(r)
    return rows


def main():
    dry = '--dry' in sys.argv
    os.makedirs(WF, exist_ok=True)
    cl = Client('NCEDC', timeout=180)
    inv = get_inventory(cl)
    C = coords(inv)
    e = load_events()
    pr = np.array([[ba08_pgv(m, np.hypot(gps2dist_azimuth(la, lo, *C[s])[0] / 1e3, d)) for s in C]
                   for m, la, lo, d in zip(e.mag, e.latitude, e.longitude, e.depth)])
    e['pgv_ba08'] = np.where(e.kind == 'tele', np.nan, pr.max(axis=1))     # at the nearest (highest-PGV) station
    sel = e[(e.kind == 'tele') | (e.pgv_ba08 >= FLOOR)].reset_index(drop=True)
    sel['t'] = [UTCDateTime(t) for t in sel.time]
    print(f'selected {len(sel)} events: ' + ', '.join(f'{k} {v}' for k, v in sel.kind.value_counts().items()), flush=True)
    assert len(sel) <= 1000, 'more than 1000 events: stop and check [R10]'
    sel.drop(columns='t').to_csv(f'{OUT}/events_selected.csv', index=False)
    if dry:
        return
    rows = []
    for i, ev in sel.iterrows():
        st = fetch(cl, ev, C)
        rows += measure(st, inv, ev, C, sel)
        if i % 25 == 0:
            print(f'{i}/{len(sel)} {ev.time[:10]} M{ev.mag}', flush=True)
            pd.DataFrame(rows).to_csv(f'{OUT}/pgv_measured.csv', index=False)
        time.sleep(1)
    P = pd.DataFrame(rows)
    P.to_csv(f'{OUT}/pgv_measured.csv', index=False)
    # check vs ShakeMap at the surface stations (not B045/KCR) [R6]
    SM = pd.read_csv(f'{R0}/data/sci/quake_steps/pgv_at_stations.csv')
    CHK = {'2014': ('2014-03-10T05:18', '2015-01-28T21:08'), '2016': ('2016-07-21T23:09',),
           '2022': ('2022-12-20T10:34', '2023-01-01T18:35')}[EP]
    for t in CHK:
        sm = SM[SM.time.str.startswith(t)]
        for sid in [k for k, v in CH.items() if v[1][0] == 'HH']:
            m = P[P.time.str.startswith(t) & (P.sta == sid)]
            print(f'check {t} {sid}: measured {m.pgv.values} ({m.band.values}, {m.status.values})  ShakeMap {sm[sid].values if sid in sm else "n/a"}')


if __name__ == '__main__':
    main()
