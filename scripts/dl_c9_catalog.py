"""C9 inputs from USGS ComCat (NCSN 'nc' contributor), box 39.5-41.0N, 125.6-123.0W, 2008-01-01..2026-11-29:
 (1) full catalog, all magnitudes, with horizontalError/depthError/nst/gap/rms -> data/faults/cat/comcat_nc_YYYY.csv (one file per year)
 (2) focal-mechanism products (nodal planes, quality, #first motions) -> data/faults/cat/focal_mechanisms.csv
Usage: dl_c9_catalog.py [cat|fm|all]"""
import sys, os, json, time, urllib.request, numpy as np, pandas as pd
O = '/home/seismic/LFE/data/faults/cat'; B = 'minlatitude=39.5&maxlatitude=41.0&minlongitude=-125.6&maxlongitude=-123.0'
Q = 'https://earthquake.usgs.gov/fdsnws/event/1/query?'
def get(url, js=True):
    for k in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return json.load(r) if js else r.read().decode()
        except Exception as e: print('retry', k, e, flush=True); time.sleep(5 * (k + 1))
    return None
what = sys.argv[1] if len(sys.argv) > 1 else 'all'
if what in ('cat', 'all'):
    for y in range(2008, 2027):
        fn = f'{O}/comcat_nc_{y}.csv'
        if os.path.exists(fn): continue
        parts = []
        for h in (1, 7):
            a, b = f'{y}-{h:02d}-01', (f'{y}-{h + 6:02d}-01' if h == 1 else f'{y + 1}-01-01')
            t = get(f'{Q}format=csv&orderby=time-asc&starttime={a}&endtime={b}&{B}&eventtype=earthquake', js=False)
            if t is None: print('FAIL', y, h, flush=True); continue
            parts.append(t if not parts else t.split('\n', 1)[1])
        open(fn, 'w').write(''.join(parts)); print('cat', y, sum(p.count('\n') for p in parts), flush=True); time.sleep(1)
if what in ('fm', 'all'):
    rows = []; ids = []
    for y in range(2008, 2027):
        d = get(f'{Q}format=geojson&starttime={y}-01-01&endtime={y + 1}-01-01&{B}&producttype=focal-mechanism')
        if d is None: print('FAIL fm list', y, flush=True); continue
        ids += [f['properties']['detail'] for f in d['features']]
    print('fm events', len(ids), flush=True)
    for i, u in enumerate(ids):
        det = get(u)
        if det is None: continue
        pr = det['properties']; lo, la, z = det['geometry']['coordinates']
        for fm in pr['products'].get('focal-mechanism', [])[:1]:
            p = fm['properties']; g = lambda k: float(p[k]) if p.get(k) not in (None, '') else np.nan
            rows.append(dict(id=det['id'], time=pd.to_datetime(pr['time'], unit='ms'), lat=la, lon=lo, depth=z, mag=pr['mag'], source=fm.get('source'),
                             strike1=g('nodal-plane-1-strike'), dip1=g('nodal-plane-1-dip'), rake1=g('nodal-plane-1-rake'),
                             strike2=g('nodal-plane-2-strike'), dip2=g('nodal-plane-2-dip'), rake2=g('nodal-plane-2-rake'),
                             p_az=g('p-axis-azimuth'), p_pl=g('p-axis-plunge'), t_az=g('t-axis-azimuth'), t_pl=g('t-axis-plunge'),
                             nsta=g('num-stations-used'), nfm=g('num-first-motions'), misfit=g('fault-plane-solution-misfit'), stdr=g('station-distribution-ratio'),
                             quality=p.get('quality'), errstrike=g('fault-plane-solution-error-strike'), errdip=g('fault-plane-solution-error-dip'),
                             errrake=g('fault-plane-solution-error-rake')))
        if i % 200 == 0: print('fm', i, len(rows), flush=True); pd.DataFrame(rows).to_csv(f'{O}/focal_mechanisms.csv', index=False)
        time.sleep(0.15)
    pd.DataFrame(rows).to_csv(f'{O}/focal_mechanisms.csv', index=False); print('fm done', len(rows), flush=True)
