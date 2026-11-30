#!/usr/bin/env python3
"""Audit add-on: broadband HH/BH epochs (velocity sensors with long-period response) at the long-period-run stations
(and candidate stations) vs LP day files on disk; plus EarthScope probe summary and the IS recount with ok_z_only.
-> data/sci/data_audit/bb_epochs.csv, lp_bb_missing.csv, earthscope_probe_summary.csv, summary_bb.txt
"""
import glob
import os
import sys
import urllib.request

import pandas as pd

ROOT = '/home/seismic/LFE'
OUT = os.path.join(ROOT, 'data/sci/data_audit')
RAW = '/data/wsd02/maleen_data/MTJ_LH/raw'
STQ = 'https://service.ncedc.org/fdsnws/station/1/query'
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
D0, D1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-23')
SHORT_PERIOD = ('40T-1', 'L-4', 'L4', 'L-22', 'L22', 'HS-1', 'GS-11', 'GS-13', 'S-13', 'EPISENSOR', 'GEOPHONE', 'HYPERION',
                'OYO', 'SM-6')


def epochs(n, s):
    with urllib.request.urlopen(f'{STQ}?net={n}&sta={s}&cha=HHZ,BHZ,LHZ&level=channel&format=text', timeout=120) as r:
        t = r.read().decode()
    rows = []
    for line in t.splitlines()[1:]:
        p = line.split('|')
        if len(p) < 17:
            continue
        rows.append(dict(net=n, sta=s, loc=p[2], cha=p[3], sr=float(p[14]), sensor=p[10],
                         t0=pd.Timestamp(p[15][:19]), t1=pd.Timestamp(p[16][:19].replace('3000-01-01T00:00:00',
                                                                                         '2100-01-01T00:00:00'))))
    return rows


def main():
    from sci_noise_lp_download import STATIONS
    from sci_noise_lp_download_hh import HH_START, STATIONS as HHST
    rows = []
    for n, s in STATIONS:
        try:
            rows += epochs(n, s)
        except Exception as e:
            print('epoch fail', n, s, e)
    E = pd.DataFrame(rows)
    E['broadband'] = ~E.sensor.str.upper().str.contains('|'.join(SHORT_PERIOD))
    E.to_csv(os.path.join(OUT, 'bb_epochs.csv'), index=False)
    out = []
    for (n, s), g in E.groupby(['net', 'sta']):
        bb = g[g.broadband & g.cha.isin(['HHZ', 'BHZ'])]
        days = set()
        for _, r in bb.iterrows():
            a, b = max(r.t0, D0), min(r.t1, D1)
            if b > a:
                days |= set(pd.date_range(a.normalize(), b.normalize(), freq='D'))
        lh = g[g.cha == 'LHZ']
        for _, r in lh.iterrows():
            a, b = max(r.t0, D0), min(r.t1, D1)
            if b > a:
                days -= set(pd.date_range(a.normalize(), b.normalize(), freq='D'))
        have = set()
        for f in glob.glob(os.path.join(RAW, f'{n}.{s}', '*', '*.mseed')):
            have.add(pd.Timestamp(os.path.basename(f).split('.')[-2]))
        miss = sorted(days - have)
        if (n, s) in HHST:
            note = f'HH add-on running from {HH_START[(n, s)]}'
        else:
            note = ''
        if miss:
            sens = '; '.join(sorted(set(bb.sensor.str[:30])))
            out.append(dict(net=n, sta=s, bb_days_without_LH_epoch_missing_on_disk=len(miss), first=miss[0].date(),
                            last=miss[-1].date(), sensors=sens, note=note))
    M = pd.DataFrame(out).sort_values('bb_days_without_LH_epoch_missing_on_disk', ascending=False)
    M.to_csv(os.path.join(OUT, 'lp_bb_missing.csv'), index=False)

    P = pd.read_csv(os.path.join(OUT, 'earthscope_probe.csv'))
    P['year'] = P.month.str[:4]
    P['es'] = P.es_bytes > 0
    PS = P.pivot_table(index='ns', columns='year', values='es', aggfunc=lambda x: f'{int(x.sum())}/{len(x)}')
    PS.to_csv(os.path.join(OUT, 'earthscope_probe_summary.csv'))

    txt = ('LP stations: broadband HH/BH days with no LH epoch and no LP day file on disk\n' + M.to_string(index=False) +
           '\n\nEarthScope probe, PB months missing in ours AND not held at NCEDC: months with data at EarthScope / probed\n'
           + PS.fillna('').to_string())
    open(os.path.join(OUT, 'summary_bb.txt'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
