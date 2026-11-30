#!/usr/bin/env python
"""Plot one catalogue LFE detection of a Ducellier family: raw waveforms (1.5-9 Hz) at the template stations
around the catalogue time, with the template overlaid at the catalogue time (same window as the matched filter).
Usage: python -I scripts/fig_ducellier_event.py <template> <catalogue time UTC>"""
import sys
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from obspy import UTCDateTime, Stream
from obspy.clients.fdsn import Client
import sci_ducellier_mf as MF
tpl, tstr = sys.argv[1], sys.argv[2]
t = UTCDateTime(tstr)
fam = MF.families(); row = fam[fam.template == tpl].iloc[0]; stas = row.stations.split(',')
T = MF.load_templates(tpl, stas)
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
ST = pd.read_csv(f"{REPO}/data/Ducellier/stations_permanent.txt", sep=r"\s+", header=None,
                 names=["station", "network", "channels", "location", "server", "lat", "lon", "on", "off", "dt"]).drop_duplicates("station").set_index("station")
clients = {'NCEDC': Client('NCEDC'), 'IRIS': Client('IRIS')}
pre, post = 10, 50
st = Stream()
for s in stas:
    net = ST.loc[s, 'network']; srv = ST.loc[s, 'server']; chans = ST.loc[s, 'channels']
    for srvname in ([srv] if srv in clients else []) + [k for k in clients if k != srv]:
        try:
            st += clients[srvname].get_waveforms(net, s, '*', chans, t - pre - 20, t + post + 20, attach_response=True)
            break
        except Exception:
            continue
st.merge(fill_value=0)
for tr in st:
    try: tr.remove_response(output='VEL', pre_filt=(0.5, 1.0, 9.5, 9.9))
    except Exception: tr.detrend('demean')
st.filter('bandpass', freqmin=1.5, freqmax=9.0, corners=4, zerophase=True).resample(20.0)
keys = sorted(T, key=lambda k: (k.split('_')[0], k.split('_')[1][-1]))
fig, ax = plt.subplots(figsize=(12, 0.34 * len(keys) + 1.6))
n_plot = 0
for n, k in enumerate(keys):
    s, ch = k.split('_')
    cand = [tr for tr in st if tr.stats.station == s and tr.stats.channel[-1] == ch[-1]]
    ax.text(-pre - 0.5, -n, k.replace('_', ' '), ha='right', va='center', fontsize=7, family='monospace')
    if cand:
        tr = cand[0].copy().trim(t - pre, t + post)
        x = tr.data.astype(float); tt = (tr.stats.starttime - t) + np.arange(len(x)) / tr.stats.sampling_rate
        ax.plot(tt, -n + 0.42 * x / (np.abs(x).max() + 1e-20), 'k-', lw=0.6); n_plot += 1
    ttr = T[k][0]; y = ttr.data.astype(float); ty = np.arange(len(y)) / ttr.stats.sampling_rate
    ax.plot(ty, -n + 0.42 * y / (np.abs(y).max() + 1e-20), 'r-', lw=0.6, alpha=0.6)
ax.axvspan(0, row.duration, color='0.9', zorder=0)
ax.set_yticks([]); ax.set_xlim(-pre - 6, post); ax.set_xlabel('time after catalogue time (s)')
ax.set_title(f'Ducellier family template {tpl}: catalogue detection {tstr} (black = data 1.5–9 Hz, red = template at catalogue time; '
             f'grey = matched-filter window); {n_plot}/{len(keys)} channels with data', fontsize=8.5)
fig.tight_layout(); out = f'figures/ducellier_event_{tpl}_{tstr.replace(" ", "T").replace(":", "")}.png'; fig.savefig(out, dpi=130); print(out, n_plot, 'channels with data')
