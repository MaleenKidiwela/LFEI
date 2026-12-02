#!/usr/bin/env python3
"""Strong-motion (HN) stations for the Ferndale cross-correlation differential times (scripts/sci_fd_ccdt.py --extra).

Stations: NP.1586, NP.1582, NP.1023, NP.1725, CE.89255, CE.89781, CE.89462 (catalogue S paths through the 2022 slip
box before and after the M6.4). NP.1582 changed site: array station NP.15821 = location codes 10/01 between
2018-10-19 18:00 and 2024-12-10 20:00 (40.69765, -124.19183); NP.15820 = all other times (40.69901, -124.20100).
Array station names use the hypoDD station codes (run_main/station.dat), so dt.cc can carry them.

Data (all under data/sci/ferndale_hn/, never committed)
  cha_hn.txt      NCEDC fdsnws/station channel-level text for HN? of the 7 stations (scale, sample rate, epochs)
  raw/{evid}.mseed  NCEDC fdsnws/dataselect, one GET per event (all 7 stations, all location codes, HN?), window =
                  origin of data/sci/repeaters_2008_2026/ncedc_events.txt -10 .. +60 s (the time axis of the 56-station
                  arrays). Events = those of data/sci/ferndale_hypodd/run_main/reloc.csv that are in that catalogue
                  (1160 of 1162, as in sci_fd_ccdt.py). {evid}.none = no data.
Stages
  download  parallel GETs (threads = procs)
  arrays    arrays/{NET.CODE}.npy (8000, 3, 7000) float16 in the layout of data/sci/repeaters_2008_2026/arrays
            (comp 0 = Z, 1 = N/1, 2 = E/2; 100 Hz grid anchored at origin - 10 s; sr > 100: zero-phase 40 Hz low-pass,
            then Lanczos; demeaned; scaled by the trace peak) and arrays/meta.npz: evid, sta, zonly (empty), band ('HN'),
            loc, scale, srate (native), clip, era, era_major.
            One channel set per station and event: location 10 (100 Hz) if present, else the location with most
            components (lowest code).
            clip  = any component with |raw counts| >= 0.9 x 2^23 (24-bit full scale; ~3.6 g at 214,000 counts/(m/s2)).
            era   = number of channel-epoch start times (same net, station, location; HNZ) <= event time (definition of
                    sci_repeater_delays.era_ids); era_major counts only epochs (any of the three components) with a
                    scale change > 1 %, a change of ScaleFreq, sample rate or Instrument text, azimuth > 5 deg, dip,
                    coordinates > 20 m, or a gap > 1 day. sci_fd_ccdt carries both (same_era, same_era_major).
            The two streams of one sensor are not interchangeable: at CE.89255 location '' (200 Hz) arrives 2.9 ms
            later than location 10 (100 Hz) on all components (4 events with both); hence one location per event and
            pairs only within a location code. Triggered location '' records also have clock errors of 0.1-0.6 s.
  eras      recompute era / era_major in arrays/meta.npz from cha_hn.txt (no waveform work)
  tt        tt.npz: tp, ts (8000 x stations; s after origin) from data/sci/ferndale_4d_hn/rays_summary.parquet
            (scripts/sci_fd4d_rays.py --stations ...; hypoDD locations), and sbox = S time (s) in the 2022 slip box
            (fault x 0..16 km, |y| <= 2 km, depth 14-22 km) from rays_cells.parquet. Same for the 56 stations if
            data/sci/ferndale_4d_all56/ exists -> sbox56.npz (sta, evid, sbox).
  snr       snr.npz as scripts/sci_repeaters_2008_2026.py stage snr (1-12 Hz, S-1..S+4 s over pre-P noise), with tt.npz
  report    HN-station statistics of a sci_fd_ccdt.py run (--ccdt DIR, optional --ccdt07 DIR with sp at S cc >= 0.7)
  report    (also --ccdt56 / --ccdt5607: 56-station products of the same code version)
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_hn.py {download,arrays,eras,tt,snr,report} [--procs 16]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_repeaters_2008_2026 as R                                  # noqa: E402

OUT = f'{ROOT}/data/sci/ferndale_hn'
RAYS = f'{ROOT}/data/sci/ferndale_4d_hn'
RAYS56 = f'{ROOT}/data/sci/ferndale_4d_all56'
RELOC = f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv'
URL = 'https://service.ncedc.org/fdsnws/dataselect/1/query'
NETSTA = [('NP', '1586'), ('NP', '1582'), ('NP', '1023'), ('NP', '1725'), ('CE', '89255'), ('CE', '89781'), ('CE', '89462')]
STAS = ['NP.1586', 'NP.15821', 'NP.15820', 'NP.1023', 'NP.1725', 'CE.89255', 'CE.89781', 'CE.89462']
T1582 = (pd.Timestamp('2018-10-19 18:00'), pd.Timestamp('2024-12-10 20:00'))
SR, NS, PRE = R.SR, R.NS, R.PRE
BOX = dict(x=(0, 16), y=(-2, 2), z=(14, 22))
T64 = pd.Timestamp('2022-12-20 10:34:24')


def events():
    c = R.catalog()
    rl = pd.read_csv(RELOC)
    k = np.where(np.isin(c.EventID.values, rl.id.values))[0]
    t = pd.to_datetime(c.t.values)
    if t.tz is not None:
        t = t.tz_localize(None)
    return c, k, t


def array_name(net, sta, loc, t):
    if (net, sta) == ('NP', '1582'):
        return 'NP.15821' if (loc in ('10', '01') and T1582[0] <= t < T1582[1]) else 'NP.15820'
    return f'{net}.{sta}'


# ------------------------------------------------------------------------------------------------------- download
def fetch(job):
    import urllib.error
    import urllib.request
    evid, t = job
    f = f'{OUT}/raw/{evid}.mseed'
    if os.path.exists(f) or os.path.exists(f[:-6] + '.none'):
        return 'skip'
    t0, t1 = t - pd.Timedelta(seconds=PRE), t + pd.Timedelta(seconds=NS / SR - PRE)
    q = (f"{URL}?net={','.join(sorted({n for n, _ in NETSTA}))}&sta={','.join(s for _, s in NETSTA)}&loc=*&cha=HN?"
         f"&start={t0.strftime('%Y-%m-%dT%H:%M:%S.%f')}&end={t1.strftime('%Y-%m-%dT%H:%M:%S.%f')}&nodata=404")
    for k in range(4):
        try:
            req = urllib.request.Request(q, headers={'User-Agent': 'python-urllib'})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) < 512:
                raise IOError('short')
            with open(f + '.part', 'wb') as o:
                o.write(data)
            os.replace(f + '.part', f)
            return 'ok'
        except urllib.error.HTTPError as e:
            if e.code in (404, 204):
                open(f[:-6] + '.none', 'w').close()
                return 'none'
            time.sleep(3 * (k + 1))
        except Exception:                                # noqa: BLE001
            time.sleep(3 * (k + 1))
    return 'fail'


def stage_download(a):
    os.makedirs(f'{OUT}/raw', exist_ok=True)
    c, k, t = events()
    jobs = [(int(c.EventID.values[i]), t[i]) for i in k]
    t0 = time.time()
    res = []
    with ThreadPoolExecutor(a.procs) as ex:
        for n, r in enumerate(ex.map(fetch, jobs)):
            res.append(r)
            if (n + 1) % 200 == 0:
                print(n + 1, pd.Series(res).value_counts().to_dict(), f'{time.time() - t0:.0f} s', flush=True)
    print(len(res), 'events', pd.Series(res).value_counts().to_dict(), f'{time.time() - t0:.0f} s', flush=True)
    for (e, _), r in zip(jobs, res):
        if r == 'fail':
            print('FAIL', e, flush=True)


# --------------------------------------------------------------------------------------------------------- arrays
def load_one(job):
    """one event -> {array station: (loc, A (3, NS) float32 demeaned, native sr, clip)}; as R.load_one for HN channels."""
    k, evid, t = job
    from obspy import read, UTCDateTime
    f = f'{OUT}/raw/{evid}.mseed'
    out = {}
    if not os.path.exists(f):
        return k, out
    try:
        st = read(f)
    except Exception:                                    # noqa: BLE001
        return k, out
    t0 = UTCDateTime(str(t)) - PRE
    by = {}
    for tr in st:
        if tr.stats.channel[:2] == 'HN':
            name = array_name(tr.stats.network, tr.stats.station, tr.stats.location, t)
            by.setdefault((name, tr.stats.location), []).append(tr)
    for name in {n for n, _ in by}:
        cand = [(0 if loc == '10' else 1, -len({x.stats.channel[-1] for x in trs}), loc, trs)
                for (n, loc), trs in by.items() if n == name]
        _, _, loc, trs = sorted(cand, key=lambda x: x[:3])[0]
        A = np.full((3, NS), np.nan, np.float32)
        clip, sr0 = False, 0.0
        for tr in trs:
            ci = {'Z': 0, 'N': 1, '1': 1, 'E': 2, '2': 2}.get(tr.stats.channel[-1])
            if ci is None:
                continue
            tr = tr.copy()
            tr.data = tr.data.astype(np.float64)
            if tr.stats.npts < 10 or np.std(tr.data) == 0:
                continue
            clip |= bool(np.abs(tr.data).max() >= 0.9 * 2 ** 23)
            sr0 = max(sr0, float(tr.stats.sampling_rate))
            if tr.stats.sampling_rate > SR:
                tr.detrend('demean')
                tr.filter('lowpass', freq=0.4 * SR, corners=6, zerophase=True)
            g0 = max(0, int(np.ceil((tr.stats.starttime - t0) * SR - 1e-6)))
            g1 = min(NS - 1, int(np.floor((tr.stats.endtime - t0) * SR + 1e-6)))
            if g1 - g0 < 50:
                continue
            tr.interpolate(SR, method='lanczos', a=20, starttime=t0 + g0 / SR, npts=g1 - g0 + 1)
            A[ci, g0:g0 + tr.stats.npts] = tr.data[:NS - g0]
        ok = np.isfinite(A).any(axis=1)
        if not ok.any():
            continue
        A[ok] -= np.nanmean(A[ok], axis=1, keepdims=True)
        out[name] = (loc, A, sr0, clip)
    return k, out


def epochs():
    d = pd.read_csv(f'{OUT}/cha_hn.txt', sep='|', dtype=str)
    d.columns = [c.strip().lstrip('#').strip() for c in d.columns]
    d = d[d.Channel.isin(['HNZ', 'HNN', 'HNE'])].copy()
    d['Location'] = d.Location.fillna('').str.strip()
    d['t0'] = pd.to_datetime(d.StartTime.str[:19])
    e = d.EndTime.str[:19]
    d['t1'] = pd.to_datetime(e.where(~e.str.startswith(('2599', '3000')), '2200-01-01T00:00:00'))
    for c_ in ('Scale', 'ScaleFreq', 'SampleRate', 'Latitude', 'Longitude', 'Azimuth', 'Dip'):
        d[c_] = d[c_].astype(float)
    return d.sort_values('t0')


def era_tables(band, loc, t):
    """era (every HNZ epoch start, as sci_repeater_delays.era_ids) and era_major per event x station.
    era_major starts a new era at an epoch of ANY of the three components where, against the previous epoch of that
    channel: scale changes by > 1 %, ScaleFreq or sample rate change, the Instrument text changes, azimuth changes by
    > 5 deg or dip changes, the coordinates move by > 20 m, or there is a gap > 1 day (review H1). Epochs that only
    revise metadata (e.g. NP.1586 2022-06-30: scale 0.1-0.2 %, azimuth 1 deg) do not count."""
    ep = epochs()
    ne, ns = band.shape
    era, eram = np.full((ne, ns), -1, np.int32), np.full((ne, ns), -1, np.int32)
    notes = []
    for j, s in enumerate(STAS):
        net, code = s.split('.')
        sta = '1582' if code in ('15820', '15821') else code
        for lc in np.unique(loc[band[:, j] != '', j]):
            g = ep[(ep.Network == net) & (ep.Station == sta) & (ep.Location == lc)]
            if not len(g):
                continue
            st = np.unique(g[g.Channel == 'HNZ'].t0.values)
            major = [g.t0.min().to_datetime64()]
            for ch, gc in g.groupby('Channel'):
                gc = gc.sort_values('t0')
                for n in range(1, len(gc)):
                    p_, q_ = gc.iloc[n - 1], gc.iloc[n]
                    daz = abs((q_.Azimuth - p_.Azimuth + 180) % 360 - 180)
                    dxy = np.hypot((q_.Latitude - p_.Latitude) * 111195, (q_.Longitude - p_.Longitude) * 111195 * np.cos(np.radians(q_.Latitude)))
                    why = [w for w, c_ in (('scale', abs(q_.Scale / p_.Scale - 1) > 0.01), ('scalefreq', q_.ScaleFreq != p_.ScaleFreq),
                                           ('rate', q_.SampleRate != p_.SampleRate), ('instrument', q_.Instrument != p_.Instrument),
                                           ('azimuth', daz > 5), ('dip', q_.Dip != p_.Dip), ('moved', dxy > 20),
                                           ('gap', (q_.t0 - p_.t1) > pd.Timedelta(days=1))) if c_]
                    if why:
                        major.append(q_.t0.to_datetime64())
                        notes.append((s, lc, ch, str(q_.t0)[:16], '+'.join(why)))
            m = (band[:, j] != '') & (loc[:, j] == lc)
            era[m, j] = np.searchsorted(st, t.values[m], side='right')
            eram[m, j] = np.searchsorted(np.unique(np.array(major, 'datetime64[ns]')), t.values[m], side='right')
    return era, eram, notes


def stage_eras(a):
    """recompute era / era_major in arrays/meta.npz (no waveform work)."""
    c, kk, t = events()
    M = dict(np.load(f'{OUT}/arrays/meta.npz'))
    M['era'], M['era_major'], notes = era_tables(M['band'], M['loc'], t)
    np.savez(f'{OUT}/arrays/meta.npz', **M)
    N = pd.DataFrame(notes, columns=['sta', 'loc', 'cha', 'start', 'why'])
    N = N[pd.to_datetime(N.start) >= pd.Timestamp('2014-01-01')]
    print('era_major boundaries since 2014 (station, loc, start: reasons by component):')
    for (s_, l_, st_), g in N.groupby(['sta', 'loc', 'start']):
        print(f"  {s_:9s} loc '{l_}' {st_}: " + ', '.join(f'{r.cha} {r.why}' for r in g.itertuples()))
    for j, s_ in enumerate(STAS):
        m = M['band'][:, j] != ''
        print(f'{s_:9s} era {pd.Series(M["era"][m, j]).value_counts().sort_index().to_dict()}  era_major '
              f'{pd.Series(M["era_major"][m, j]).value_counts().sort_index().to_dict()}')


def stage_arrays(a):
    os.makedirs(f'{OUT}/arrays', exist_ok=True)
    c, kk, t = events()
    ne, ns = len(c), len(STAS)
    X = {s: np.lib.format.open_memmap(f'{OUT}/arrays/{s}.npy', 'w+', np.float16, (ne, 3, NS)) for s in STAS}
    for s in STAS:
        X[s][:] = np.nan
    band, loc = np.full((ne, ns), '', '<U2'), np.full((ne, ns), '', '<U2')
    scale, srate = np.full((ne, ns), np.nan, np.float32), np.zeros((ne, ns), np.float32)
    clip = np.zeros((ne, ns), bool)
    jobs = [(int(i), int(c.EventID.values[i]), t[i]) for i in kk]
    with Pool(a.procs) as p:
        for k, out in p.imap_unordered(load_one, jobs, chunksize=8):
            for s, (lc, A, sr0, cl) in out.items():
                j = STAS.index(s)
                pk = float(np.nanmax(np.abs(A)))
                if not pk > 0:
                    continue
                X[s][k] = (A / pk).astype(np.float16)
                band[k, j], loc[k, j], scale[k, j], srate[k, j], clip[k, j] = 'HN', lc, pk, sr0, cl
    for s in STAS:
        X[s].flush()
    era, eram, _ = era_tables(band, loc, t)
    np.savez(f'{OUT}/arrays/meta.npz', sta=np.array(STAS), zonly=np.array([], '<U7'), evid=c.EventID.values, scale=scale,
             band=band, loc=loc, srate=srate, clip=clip, era=era, era_major=eram)
    pre = t.values < T64.to_datetime64()
    print('station   events  before/after M6.4  loc codes            native sr      eras (events)                clip')
    for j, s in enumerate(STAS):
        m = band[:, j] != ''
        print(f'{s:9s} {int(m.sum()):6d}  {int((m & pre).sum()):5d} / {int((m & ~pre).sum()):5d}     '
              f'{str(pd.Series(loc[m, j]).value_counts().to_dict()):20s} {str(pd.Series(srate[m, j]).value_counts().to_dict()):14s} '
              f'{str(pd.Series(era[m, j]).value_counts().sort_index().to_dict()):28s} {int(clip[m, j].sum())}', flush=True)
        if m.any():
            print(f'          first {str(t[m].min())[:10]}  last {str(t[m].max())[:10]}; era_major '
                  f'{pd.Series(eram[m, j]).value_counts().sort_index().to_dict()}')


# ------------------------------------------------------------------------------------------------------- tt, snr
def box_time(C):
    q = C[(C.phase == 'S') & (C.ix >= BOX['x'][0]) & (C.ix < BOX['x'][1]) & (C.iy >= BOX['y'][0]) & (C.iy < BOX['y'][1])
          & (C.iz >= BOX['z'][0]) & (C.iz < BOX['z'][1])]
    return q.groupby(['eid', 'code']).t_s.sum()


def stage_tt(a):
    c, kk, t = events()
    pos = {int(e): k for k, e in enumerate(c.EventID.values)}
    S = pd.read_parquet(f'{RAYS}/rays_summary.parquet')
    ne, ns = len(c), len(STAS)
    tp, ts, sb = (np.full((ne, ns), np.nan, np.float32) for _ in range(3))
    S = S[S.eid.isin(pos)]
    ke = S.eid.map(pos).values
    js = S.code.astype(str).map({s.split('.')[1]: j for j, s in enumerate(STAS)}).values
    ok = np.isfinite(js)
    for ph, arr in (('P', tp), ('S', ts)):
        m = ok & (S.phase == ph).values
        arr[ke[m], js[m].astype(int)] = S.T_eik.values[m]
    B = box_time(pd.read_parquet(f'{RAYS}/rays_cells.parquet'))
    sb[:] = np.where(np.isfinite(ts), 0.0, np.nan)
    e_, c_ = B.index.get_level_values(0), B.index.get_level_values(1).astype(str)
    j_ = pd.Series(c_).map({s.split('.')[1]: j for j, s in enumerate(STAS)}).values
    m = np.isin(e_, list(pos)) & np.isfinite(j_)
    sb[[pos[int(x)] for x in e_[m]], j_[m].astype(int)] = B.values[m]
    np.savez(f'{OUT}/tt.npz', sta=np.array(STAS), evid=c.EventID.values, tp=tp, ts=ts, sbox=sb)
    print('tt.npz:', int(np.isfinite(tp).all(axis=1).sum()), 'events; tp median per station',
          dict(zip(STAS, np.round(np.nanmedian(tp, axis=0), 2))), flush=True)
    print('events with > 0.3 s of S in the slip box, before / after the M6.4 (all hypoDD events, model rays):')
    pre = t.values < T64.to_datetime64()
    for j, s in enumerate(STAS):
        print(f'  {s:9s} {int(((sb[:, j] > 0.3) & pre).sum()):4d} / {int(((sb[:, j] > 0.3) & ~pre).sum()):4d}')
    if os.path.exists(f'{RAYS56}/rays_cells.parquet'):
        B = box_time(pd.read_parquet(f'{RAYS56}/rays_cells.parquet')).reset_index()
        B.to_parquet(f'{OUT}/sbox56.parquet', index=False)
        print('sbox56.parquet:', len(B), 'event x station rows of the 56 stations with S time in the box', flush=True)


def stage_snr(a):
    from scipy.ndimage import binary_dilation
    M = np.load(f'{OUT}/arrays/meta.npz')
    T = np.load(f'{OUT}/tt.npz')
    SNR = np.full(M['band'].shape, np.nan, np.float32)
    for j, s in enumerate(M['sta']):
        ks = np.where(M['band'][:, j] != '')[0]
        if not len(ks):
            continue
        X = np.asarray(np.load(f'{OUT}/arrays/{s}.npy', mmap_mode='r')[ks], np.float32)
        nan = ~np.isfinite(X)
        Y = R.filt(np.where(nan, 0.0, X)).astype(np.float32)
        st = np.zeros((1, 1, 401), bool); st[0, 0, :] = True
        Y[binary_dilation(nan, structure=st)] = np.nan
        P, S = PRE + T['tp'][ks, j], PRE + T['ts'][ks, j]
        for n, k in enumerate(ks):
            if not (np.isfinite(P[n]) and np.isfinite(S[n])):
                continue
            s0, s1 = int((S[n] - 1) * SR), int((S[n] + 4) * SR)
            n0, n1 = int(0.5 * SR), int((P[n] - 1.5) * SR)
            if s1 > NS or n1 - n0 < 200:
                continue
            x = Y[n]
            okc = np.isfinite(x[:, s0:s1]).all(axis=1)
            if not okc.any():
                continue
            nz = x[okc, n0:n1]
            subs = [np.sqrt(np.nanmean(nz[:, m:m + 100] ** 2)) for m in range(0, nz.shape[1] - 99, 50)
                    if np.isfinite(nz[:, m:m + 100]).all()]
            if len(subs) < 3:
                continue
            SNR[k, j] = np.sqrt(np.mean(x[okc, s0:s1] ** 2)) / max(np.median(subs), 1e-20)
        v = SNR[ks, j]
        print(f'snr {s:9s} median {np.nanmedian(v):.1f}; >= 5: {int((v >= 5).sum())} of {len(ks)}', flush=True)
    np.savez(f'{OUT}/snr.npz', snr=SNR, sta=M['sta'])


# --------------------------------------------------------------------------------------------------------- report
def stage_report(a):
    import sci_fd_ccdt as F
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.float_format', lambda v: f'{v:.3g}')
    ns_ = argparse.Namespace(out=a.ccdt, cc_min_p=0.8, cc_min_s=0.8, ratio_max=0.8, snr_min=3.0, min_sta_cut=4, pred='hypodd')
    D = F.load_meas(ns_)
    D['gate'], D['ok'] = F.selection(D, ns_)
    D['hn'] = D.sta.isin(STAS)
    Ev = pd.read_parquet(f'{a.ccdt}/events.parquet').set_index('k')
    tt = pd.to_datetime(Ev.time, utc=True).dt.tz_localize(None)
    H = D[D.hn]
    print(f'== HN stations in {a.ccdt}: {len(H)} measurement rows of {len(D)}; clip-flagged rows {int(H["clip"].sum())}')
    print('\n-- HN rows by location code (10 = continuous 100 Hz; blank = triggered 200 Hz, never paired with 10, not in dt.cc)')
    print(H.groupby(['sta', 'loc']).agg(rows=('ok', 'size'), gate=('gate', 'sum'), ok=('ok', 'sum')).unstack('loc').fillna(0).astype(int).to_string())
    if a.ccdt56:                                           # H4: selections depend on the station set
        D56 = F.load_meas(argparse.Namespace(out=a.ccdt56))
        _, ok56 = F.selection(D56, ns_)
        key = ['ki', 'kj', 'sta', 'phase', 'band', 'comp']
        m = D.loc[~D.hn, key + ['ok']].merge(D56[key].assign(ok56=ok56), on=key)
        print(f'\n-- station-set dependence of the selection (same measurements, {len(m)} rows of the 56 stations): ok in the '
              f'56-station run {int(m.ok56.sum())}, in the 64-station run {int(m.ok.sum())}; gained with HN '
              f'{int((m.ok & ~m.ok56).sum())}, lost {int((~m.ok & m.ok56).sum())}, ok in both {int((m.ok & m.ok56).sum())}')
    g = H.groupby(['sta', 'phase', 'band', 'comp'])
    print('\n-- ok rate per station (all pairs with data)')
    t_ = pd.DataFrame(dict(n=g.size(), ok=g.ok.mean()))
    print(t_.unstack(['phase', 'band', 'comp']).to_string())
    sel28 = (D.band == '2-8') & (((D.phase == 'P') & (D.comp == 'Z')) | ((D.phase == 'S') & (D.comp == 'NE')))
    B = D[sel28].copy()
    B['sepbin'] = pd.cut(B.sep_km, [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5])
    B['year'] = tt.reindex(B.kj).dt.year.values
    R56 = B[~B.hn & (B.year >= 2018)]
    B = B[B.hn]
    for col in ('sepbin', 'year'):
        x = pd.concat({'HN': B.groupby([col, 'phase'], observed=True).ok.mean().unstack(),
                       'HN n': B.groupby([col, 'phase'], observed=True).size().unstack(),
                       '56 sta (3-comp, 2018+)': R56.groupby([col, 'phase'], observed=True).ok.mean().unstack()}, axis=1)
        print(f'\n-- ok rate vs {col} (2-8 Hz; P Z, S NE), HN stations together')
        print(x.to_string())
    print('\n-- triplet closure of the ok rows at the HN stations (sigma1 ms; failure share)')
    C, allc = F.closure_table(H, H.ok.values, a.procs)
    for k, v in sorted(allc.items()):
        v = np.concatenate(v)
        print(f'  {k[0]} {k[1]:5s} {k[2]:2s}: {len(v):7d} triplets, sigma1 {F.rs(v) / np.sqrt(3):5.2f} ms, |closure| > 20 ms '
              f'{(np.abs(v) > 20).mean() * 100:4.1f} %')
    print(F.fail_share(C).to_string())
    print('\n-- N - E of S (both ok): robust sigma (ms) by band and separation; HN and the 56 stations')
    key = ['ki', 'kj', 'sta']
    for b in ('2-8', '1-4'):
        for lab, Q in (('HN', H), ('56', D[~D.hn])):
            P = Q[Q.ok & (Q.phase == 'S') & (Q.band == b)]
            m = P[P.comp == 'N'].merge(P[P.comp == 'E'], on=key, suffixes=('_a', '_b'))
            d = (m.delay_s_a - m.delay_s_b) * 1e3
            line = f'  {b} Hz {lab:3s} all: n {len(d):6d} sigma {F.rs(d):5.1f}'
            for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0), (1.0, 1.5)):
                x = d[(m.sep_km_a > lo) & (m.sep_km_a <= hi)]
                line += f' | {lo}-{hi}: {F.rs(x):4.1f} (n {len(x)})'
            print(line)
    # timing residual (review findings B, E): delay - hypoDD-location prediction - pair median over the 56 stations
    G = D[D.gate & (D.band == '2-8') & D.comp.isin(['Z', 'NE'])].copy()
    G['r'] = G.delay_s - F.pred(G, ns_)
    med = G[~G.hn].groupby(['ki', 'kj', 'phase']).r.agg(['median', 'size'])
    X = G.join(med, on=['ki', 'kj', 'phase'])
    X = X[X['size'] >= 4].copy()
    X['d'] = X.r - X['median']
    T56 = np.load(f'{R.OUT}/tt3d.npz', allow_pickle=True)     # our own file; trusted
    Th = np.load(f'{OUT}/tt.npz')
    tpm = dict(zip([str(x) for x in T56['sta']], np.nanmedian(T56['tp'][Ev.index.values], axis=0)))
    tpm.update(dict(zip([str(x) for x in Th['sta']], np.nanmedian(Th['tp'][Ev.index.values], axis=0))))
    X['tpm'] = X.sta.map(tpm)
    print('\n-- timing scatter against the 56-station pair median (gate rows, 2-8 Hz, hypoDD-location prediction), robust sigma ms.'
          '\n   No HN station is in repeater_delays/direct.parquet, so this replaces the repeater reproduction (review H7).')
    for lab, mm in (('HN stations', X.hn), ('56-set stations with median P time < 6 s', ~X.hn & (X.tpm < 6)), ('all 56', ~X.hn)):
        print(f'  {lab:42s} P {F.rs(X.d[mm & (X.phase == "P")]) * 1e3:5.1f} (median {X.d[mm & (X.phase == "P")].median() * 1e3:+.1f}, '
              f'n {int((mm & (X.phase == "P")).sum())})   S {F.rs(X.d[mm & (X.phase == "S")]) * 1e3:5.1f} '
              f'(median {X.d[mm & (X.phase == "S")].median() * 1e3:+.1f}, n {int((mm & (X.phase == "S")).sum())})')
    x = X[X.hn | (X.tpm < 6)].groupby(['sta', 'phase']).d.agg(n='size', med_ms=lambda v: v.median() * 1e3, rs_ms=lambda v: F.rs(v) * 1e3).unstack()
    x['tp_med_s'] = pd.Series(tpm)
    print(x.sort_values('tp_med_s').to_string())
    print('  HN rows by location code:')
    print(X[X.hn].groupby(['loc', 'phase']).d.agg(n='size', med_ms=lambda v: v.median() * 1e3, rs_ms=lambda v: F.rs(v) * 1e3).to_string())
    # boundary test (review finding B / fix H2)
    X['ti'], X['tj'] = tt.reindex(X.ki).values, tt.reindex(X.kj).values
    M70 = pd.Timestamp('2024-12-05 18:44')

    def st(a_, b_, q_):
        return (a_ < q_) & (b_ >= q_)
    print('\n-- era boundary test: residual as above (ms; median +- 1.25 robust sigma / sqrt n); + = later after the boundary')
    for sta, bd, lo, hi in (('NP.1586', '2022-06-30 18:00', '2018-10-16 18:00', '2024-12-10 18:30'),
                            ('CE.89462', '2023-05-09', '2017-09-21', '2100-01-01'),
                            ('NP.1023', '2025-12-04 21:00', '2017-08-04 18:00', '2100-01-01')):
        bd, lo, hi = map(pd.Timestamp, (bd, lo, hi))
        q = X[(X.sta == sta) & (X['loc'] == '10') & (X.ti >= lo) & (X.tj < hi)].copy()
        q['cross'], q['big'] = st(q.ti, q.tj, bd), st(q.ti, q.tj, T64) | st(q.ti, q.tj, M70)
        w = q.pivot_table(index=['ki', 'kj', 'cross', 'big'], columns='phase', values='d').dropna().reset_index()
        w['SP'] = w.S - w.P if {'P', 'S'} <= set(w.columns) else np.nan
        print(f'  {sta} boundary {bd}:')
        for lab, mq, mw in (('within one side', ~q.cross, ~w.cross), ('across the boundary, not across M6.4 / M7.0', q.cross & ~q.big, w.cross & ~w.big),
                            ('across the boundary and M6.4 / M7.0', q.cross & q.big, w.cross & w.big)):
            out = []
            for nm, v in (('P', q.d[mq & (q.phase == 'P')]), ('S', q.d[mq & (q.phase == 'S')]), ('S-P', w.SP[mw])):
                v = v * 1e3
                out.append(f'{nm} {v.median():+6.1f} +- {1.25 * F.rs(v) / np.sqrt(max(len(v), 1)):4.1f} (n {len(v)})' if len(v) else f'{nm} none')
            print(f'    {lab:44s} ' + '   '.join(out))

    # links through the slip box across the M6.4
    T = np.load(f'{OUT}/tt.npz')
    pos = {int(e): k for k, e in enumerate(T['evid'])}
    sbh = {(k, s): v for j, s in enumerate(T['sta']) for k, v in zip(np.where(T['sbox'][:, j] > 0)[0], T['sbox'][T['sbox'][:, j] > 0, j])}
    if os.path.exists(f'{OUT}/sbox56.parquet'):
        b = pd.read_parquet(f'{OUT}/sbox56.parquet')
        name = {s.split('.')[1]: s for s in D.sta.unique()}
        sbh.update({(pos[int(e)], name.get(str(c_), str(c_))): v for e, c_, v in zip(b.eid, b.code, b.t_s) if int(e) in pos})

    def load_sp(d_):
        Q = pd.read_parquet(f'{d_}/sp_pairs.parquet')
        Q = Q[(Q.t_i < T64) & (Q.t_j >= T64)].copy()
        Q['sb'] = [min(sbh.get((i, s), 0.0), sbh.get((j, s), 0.0)) for i, j, s in zip(Q.ki, Q.kj, Q.sta)]
        return Q

    def count(q, nmin=5):
        n = q.groupby(['ki', 'kj']).size()
        good = set(n.index[n >= nmin])
        qb = q[q.sb > 0.3]
        inp = np.fromiter((p in good for p in zip(qb.ki, qb.kj)), bool, len(qb))
        return dict(rows=len(q), pairs=len(n), **{f'pairs>={nmin}sta': len(good)}, box_rows=len(qb),
                    box_rows_HN=int(qb.hn.sum()), box_pairs=qb.groupby(['ki', 'kj']).ngroups,
                    **{f'box_rows_pairs>={nmin}sta': int(inp.sum()), f'box_rows_HN_pairs>={nmin}sta': int((inp & qb.hn.values).sum())})

    def links(sp_dir, sp56_dir, label):
        Q = load_sp(sp_dir)
        print(f'\n-- pairs straddling the M6.4, {label}; "box" = both events have > 0.3 s of S in the slip box at that station.'
              '\n   Station counts (>= 5 / >= 3) are taken within each variant.')
        for sel in ('sel_main', 'sel_NE'):
            v = {'64 stations, all eras': Q[sel], '64, strict same era': Q[sel] & Q.same_era,
                 '64, same era_major': Q[sel] & Q.same_era_major, 'HN left out, all eras': Q[sel] & ~Q.hn,
                 'HN left out, same era': Q[sel] & ~Q.hn & Q.same_era}
            cols = {k: {**count(Q[m]), **{kk_: vv for kk_, vv in count(Q[m], 3).items() if '3' in kk_}} for k, m in v.items()}
            if sp56_dir:
                Q5 = load_sp(sp56_dir)
                cols['56-station product, all eras'] = {**count(Q5[Q5[sel]]), **{kk_: vv for kk_, vv in count(Q5[Q5[sel]], 3).items() if '3' in kk_}}
                cols['56-station product, same era'] = {**count(Q5[Q5[sel] & Q5.same_era]),
                                                        **{kk_: vv for kk_, vv in count(Q5[Q5[sel] & Q5.same_era], 3).items() if '3' in kk_}}
                k3 = ['ki', 'kj', 'sta']
                both = Q[Q[sel] & ~Q.hn].merge(Q5.loc[Q5[sel], k3], on=k3)
                cols['56 stations, rows selected in both'] = {**count(both), **{kk_: vv for kk_, vv in count(both, 3).items() if '3' in kk_}}
            print(f'   {sel}:')
            print(pd.DataFrame(cols).to_string())
        rows = []
        nall = Q[Q.sel_main].groupby(['ki', 'kj']).size()
        p5 = set(nall.index[nall >= 5])
        for s in STAS:
            q = Q[(Q.sta == s) & Q.sel_main]
            qb = q[q.sb > 0.3]
            rows.append(dict(sta=s, rows=len(q), same_era=int(q.same_era.sum()), same_era_major=int(q.same_era_major.sum()),
                             loc_blank=int(q.hn_loc_blank.sum()), box_rows=len(qb), box_same_era=int(qb.same_era.sum()),
                             box_same_era_major=int(qb.same_era_major.sum()),
                             box_rows_pairs_ge5=int(sum(p in p5 for p in zip(qb.ki, qb.kj))),
                             box_events_before=qb.ki.nunique(), box_events_after=qb.kj.nunique(),
                             box_S_median_s=qb.sb.median() if len(qb) else np.nan))
        print('   per HN station, sel_main:')
        print(pd.DataFrame(rows).to_string(index=False))

    links(a.ccdt, a.ccdt56, 'S cc >= 0.8')
    if a.ccdt07:
        links(a.ccdt07, a.ccdt5607, 'S cc >= 0.7')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['download', 'arrays', 'eras', 'tt', 'snr', 'report'])
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--ccdt', default=f'{ROOT}/data/sci/ferndale_ccdt_hn')
    ap.add_argument('--ccdt07')
    ap.add_argument('--ccdt56', help='56-station product of the same code version (station-set dependence)')
    ap.add_argument('--ccdt5607')
    a = ap.parse_args()
    globals()[f'stage_{a.stage}'](a)


if __name__ == '__main__':
    main()
