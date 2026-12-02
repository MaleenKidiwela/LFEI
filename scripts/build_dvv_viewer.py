#!/usr/bin/env python
"""(2026-11-30, user: interactive viewer - click a station-pair path on a map to see its dv/v time series, click a station for SC)
Builds the data files for web/dvv_viewer/ from the dv/v cache (scripts/dvv_cache.py):
  data/{LP,IS,SC}_{band}_n{10,30}.b64.txt  base64 of Int16 little-endian, rows = entities (order as in index.json), columns = every 3rd day from
                                        2008-01-01 (NaN -> -32768); value = dv/v in units of 0.001 % (i.e. % x 1000)
  data/index.json                      stations (code, lat, lon, kind), products (entity list with a, b, dist_km, n_comp, coverage),
                                        events, coastline, fault line, time axis
Entities: pair level (mean over components: LP ZZ RR TT ZR RZ, IS ZZ TT), production selection only (ok), LP/IS values with
stack cc < 0.3 masked (as in the near/far v2 analysis); SC all stations, bands 0.1-0.3 .. 3-5 Hz.
Usage: python -I scripts/build_dvv_viewer.py"""
import base64
import json
import os
import sys

import numpy as np
import pandas as pd

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import dvv_cache as DC  # noqa: E402

OUT = f'{R}/web/dvv_viewer'
STEP = 3
os.makedirs(f'{OUT}/data', exist_ok=True)
t = DC.idx[::STEP]
BANDS = {'LP': DC.LPB, 'IS': DC.ISB, 'SC': DC.SCB}


def enc(X):
    Y = np.round(np.asarray(X, np.float64) * 1000)
    bad = ~np.isfinite(Y)
    Y = np.clip(np.where(bad, 0, Y), -32767, 32767)     # clip real values first ...
    Y[bad] = -32768                                     # ... then mark missing (bug fix 2026-11-30: the marker was clipped to -32767)
    return Y.astype('<i2')


def main():
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site')
    S = pd.concat([CL[['lat', 'lon', 'kind']], SI[['lat', 'lon', 'kind']]])
    S = S[~S.index.duplicated()]
    S.loc['PETY', 'kind'] = 'broadband'
    prods, used = [], set()
    for n in (10, 30):
        for meth in ('LP', 'IS', 'SC'):
            P = DC.load(n, meth)
            for band in BANDS[meth]:
                X, meta = DC.pairs(P, band, ccmin=0.3 if meth != 'SC' else None)
                if not len(meta):
                    continue
                Xs = X[:, ::STEP]
                cov = np.isfinite(Xs).mean(1)
                keep = cov > 0.02
                Xs, meta, cov = Xs[keep], meta[keep].reset_index(drop=True), cov[keep]
                fn = f'{meth}_{band.replace("Hz", "")}_n{n}.b64.txt'           # base64 text: artifacts do not serve raw binary
                open(f'{OUT}/data/{fn}', 'w').write(base64.b64encode(enc(Xs).tobytes()).decode())
                used |= set(meta.a) | set(meta.b)
                prods.append(dict(method=meth, band=band.replace('Hz', ''), n=n, file=f'data/{fn}', nt=int(Xs.shape[1]),
                                  ents=[dict(id=r.pair, a=r.a, b=r.b, d=round(float(r.dist_km), 1), nc=int(r.n_comp), cov=round(float(c), 3))
                                        for r, c in zip(meta.itertuples(), cov)]))
                print(fn, Xs.shape, f'{os.path.getsize(f"{OUT}/data/{fn}") / 1e6:.1f} MB', flush=True)
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    coast = [[[round(x, 4), round(y, 4)] for x, y in zip(g.lon, g.lat)] for _, g in co.groupby('seg')]
    epi = (40.525, -124.423); a74 = np.radians(74.0); kx = 111.195 * np.cos(np.radians(40.55))
    fault = [[epi[1], epi[0]], [round(epi[1] + 44 * np.sin(a74) / kx, 4), round(epi[0] + 44 * np.cos(a74) / 111.195, 4)]]
    ev = [dict(name='2010 M6.5', t='2010-01-10', lat=40.652, lon=-124.692), dict(name='2014 M6.8', t='2014-03-10', lat=40.829, lon=-125.134),
          dict(name='2014 Fortuna swarm', t='2014-03-02', lat=40.586, lon=-124.086), dict(name='2016 M6.6', t='2016-12-08', lat=None, lon=None),
          dict(name='2021 M6.2 doublet', t='2021-12-20', lat=40.390, lon=-124.298), dict(name='2022 M6.4 Ferndale', t='2022-12-20', lat=40.525, lon=-124.423),
          dict(name='2024 M7.0', t='2024-12-05', lat=40.374, lon=-125.022)]
    st = [dict(code=s, lat=round(float(S.lat[s]), 4), lon=round(float(S.lon[s]), 4), kind=str(S.kind[s])) for s in sorted(used) if s in S.index]
    idx = dict(t0=str(DC.DAY0.date()), step=STEP, nt=len(t), stations=st, products=prods, events=ev, coast=coast, fault=fault,
               built=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'))
    json.dump(idx, open(f'{OUT}/data/index.json', 'w'), separators=(',', ':'))
    tot = sum(os.path.getsize(f'{OUT}/data/{f}') for f in os.listdir(f'{OUT}/data'))
    print('stations', len(st), '| files', len(os.listdir(f'{OUT}/data')), f'| total {tot / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
