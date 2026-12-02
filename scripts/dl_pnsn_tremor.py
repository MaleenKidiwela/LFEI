"""(2026-11-30) PNSN tremor catalogue (public API tremorapi.pnsn.org v3.0), monthly requests 2009-08..2026-11, box 38.5-42.5 N,
125-121 W -> data/sci/fortuna2014/tremor/YYYY-MM.csv (skips existing). Generic user agent, no personal data."""
import os, time, urllib.request
import pandas as pd
D = '/home/seismic/LFE/data/sci/fortuna2014/tremor'
B = 'https://tremorapi.pnsn.org/api/v3.0/events?format=csv&lat_min=38.5&lat_max=42.5&lon_min=-125&lon_max=-121'
for m in pd.period_range('2009-08', '2026-11', freq='M'):
    fo = f'{D}/{m}.csv'
    if os.path.exists(fo):
        continue
    url = f'{B}&starttime={m.start_time:%Y-%m-%dT%H:%M:%S}&endtime={(m + 1).start_time:%Y-%m-%dT%H:%M:%S}'
    for k in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'generic-research-client'})
            txt = urllib.request.urlopen(req, timeout=120).read().decode()
            if not txt.startswith('lat'):
                raise ValueError(txt[:80])
            open(fo + '.tmp', 'w').write(txt); os.replace(fo + '.tmp', fo)
            print(m, txt.count('\n') - 1, flush=True); break
        except Exception as e:
            print(m, 'retry', k, str(e)[:80], flush=True); time.sleep(10 * (k + 1))
    time.sleep(1)
print('FINISHED')
