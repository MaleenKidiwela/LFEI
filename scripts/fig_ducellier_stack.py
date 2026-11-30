#!/usr/bin/env python
"""Stack catalogue detections of one Ducellier family above a strength cut (cc x nchannel), per template channel,
at the catalogue time (same alignment the matched filter assumes), and compare with the published template.
Duplicates within one template window (40 s) are reduced to the strongest. Data from NCEDC/IRIS FDSN (cached).
Usage: python -I scripts/fig_ducellier_stack.py <template> <min_strength> [workers]"""
import sys, os, pickle
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
from obspy import UTCDateTime, Stream
from obspy.clients.fdsn import Client
import sci_ducellier_mf as MF
tpl, mins = sys.argv[1], float(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
NMAX = int(sys.argv[4]) if len(sys.argv) > 4 else 0   # keep only the NMAX strongest (0 = all)
CACHE = f'/data/wsd02/maleen_data/ducellier/event_stack/{tpl}'; os.makedirs(CACHE, exist_ok=True)
fam = MF.families(); row = fam[fam.template == tpl].iloc[0]; stas = row.stations.split(','); dur = float(row.duration)
T = MF.load_templates(tpl, stas)
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
ST = pd.read_csv(f"{REPO}/data/Ducellier/stations_permanent.txt", sep=r"\s+", header=None,
                 names=["station", "network", "channels", "location", "server", "lat", "lon", "on", "off", "dt"]).drop_duplicates("station").set_index("station")
raw = pd.read_parquet('/data/wsd02/maleen_data/ducellier/catalog_csv/ducellier_2004_2011_all_raw.parquet')
d = raw[raw.template == tpl].copy(); d['t'] = pd.to_datetime(d.time); d['s'] = d.cc * d.nchannel
d = d[d.s >= mins].sort_values('s', ascending=False)
keep = []
for r in d.itertuples():   # strongest first; drop any detection within one window of a kept one
    if all(abs((r.t - k).total_seconds()) > dur for k in keep): keep.append(r.t)
keep = keep[:NMAX] if NMAX else keep   # keep is strongest-first
ev = sorted(keep); print(len(d), 'detections >=', mins, '->', len(ev), 'after removing duplicates within', dur, 's', flush=True)
clients = {'NCEDC': Client('NCEDC', timeout=60), 'IRIS': Client('IRIS', timeout=60)}
def fetch(args):
    t, s = args
    f = f'{CACHE}/{pd.Timestamp(t).strftime("%Y%m%dT%H%M%S%f")}_{s}.pkl'
    if os.path.exists(f):
        return pickle.load(open(f, 'rb'))
    net, srv, chans = ST.loc[s, 'network'], ST.loc[s, 'server'], ST.loc[s, 'channels']
    tt = UTCDateTime(pd.Timestamp(t).to_pydatetime()); out = {}
    for name in ([srv] if srv in clients else []) + [k for k in clients if k != srv]:
        try:
            st = clients[name].get_waveforms(net, s, '*', chans, tt - 30, tt + dur + 30)
            st.merge(fill_value=0); st.detrend('demean'); st.taper(0.05)
            st.filter('bandpass', freqmin=1.5, freqmax=9.0, corners=4, zerophase=True); st.resample(20.0)
            for tr in st:
                tr.trim(tt, tt + dur - 0.05, pad=True, fill_value=0)
                out[f'{s}_{tr.stats.channel}'] = tr.data[:int(dur * 20)].astype(np.float32)
            break
        except Exception:
            continue
    pickle.dump(out, open(f, 'wb')); return out
jobs = [(t, s) for t in ev for s in stas]
res = []
with ThreadPoolExecutor(W) as ex:
    for k, r in enumerate(ex.map(fetch, jobs)):
        res.append(r)
        if k % 300 == 0: print(k, 'of', len(jobs), flush=True)
keys = sorted(T, key=lambda k: (k.split('_')[0], k.split('_')[1][-1]))
n = int(dur * 20); S = {k: np.zeros(n) for k in keys}; N = {k: 0 for k in keys}
for r in res:
    for ch, x in r.items():
        # match template channel by station + component letter (SHZ template vs EHZ data etc.)
        k = next((kk for kk in keys if kk.split('_')[0] == ch.split('_')[0] and kk.split('_')[1][-1] == ch.split('_')[1][-1]), None)
        if k is None or len(x) < n or not np.any(x): continue
        x = x[:n].astype(float); x = x / (np.std(x) + 1e-20); S[k] += x; N[k] += 1
fig, ax = plt.subplots(figsize=(12, 0.36 * len(keys) + 1.6)); rows = []
for i, k in enumerate(keys):
    y = T[k][0].data.astype(float)[:n]; y = y / (np.abs(y).max() + 1e-20)
    s_ = S[k] / max(N[k], 1); s_ = s_ / (np.abs(s_).max() + 1e-20) if N[k] else s_
    t = np.arange(n) / 20.0
    ax.plot(t, -i + 0.42 * y, 'r-', lw=0.7, alpha=0.7); ax.plot(t, -i + 0.42 * s_, 'k-', lw=0.7)
    cc = float(np.corrcoef(y, s_)[0, 1]) if N[k] else np.nan
    ax.text(-0.5, -i, f"{k.replace('_', ' ')}  n={N[k]}  cc={cc:.2f}", ha='right', va='center', fontsize=7, family='monospace')
    rows.append(dict(channel=k, n=N[k], cc_stack_vs_template=cc))
ax.set_yticks([]); ax.set_xlim(-12, dur); ax.set_xlabel('time after catalogue time (s)')
ax.set_title(f'Template {tpl}: stack of {len(ev)} catalogue detections with cc·nch ≥ {mins:g} (black) vs published template (red), 1.5–9 Hz', fontsize=9)
fig.tight_layout(); out = f'figures/ducellier_stack_{tpl}_min{mins:g}.png'; fig.savefig(out, dpi=130)
R = pd.DataFrame(rows); R.to_csv(f'{CACHE}/stack_vs_template_min{mins:g}.csv', index=False); print(out); print(R.round(2).to_string(index=False))
