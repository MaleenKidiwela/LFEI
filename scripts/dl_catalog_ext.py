"""USGS ComCat (all contributors, eventtype earthquake), all magnitudes, box 39.5-41.5 N, 127.5-123.0 W, 2000-01-01..2026-11-30,
for the slip-history product (plan scratchpad plan_slip_history.md). One CSV per half-year in data/faults/cat_ext/ (skips existing files;
writes via .part + rename). Usage: python -I scripts/dl_catalog_ext.py"""
import os, time, urllib.request
O = '/home/seismic/LFE/data/faults/cat_ext'; os.makedirs(O, exist_ok=True)
B = 'minlatitude=39.5&maxlatitude=41.5&minlongitude=-127.5&maxlongitude=-123.0'
Q = 'https://earthquake.usgs.gov/fdsnws/event/1/query?'
def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(url, timeout=180) as r: return r.read().decode()
        except Exception as e: print('retry', k, e, flush=True); time.sleep(5 * (k + 1))
    return None
for y in range(2000, 2027):
    for h in (1, 7):
        fn = f'{O}/comcat_{y}_{h:02d}.csv'
        if os.path.exists(fn): continue
        a, b = f'{y}-{h:02d}-01', (f'{y}-07-01' if h == 1 else f'{y + 1}-01-01')
        if y == 2026 and h == 7: b = '2026-11-30'
        t = get(f'{Q}format=csv&orderby=time-asc&starttime={a}&endtime={b}&{B}&eventtype=earthquake')
        if t is None: print('FAIL', y, h, flush=True); continue
        open(fn + '.part', 'w').write(t); os.replace(fn + '.part', fn)
        print('cat', y, h, t.count('\n') - 1, flush=True); time.sleep(1)
