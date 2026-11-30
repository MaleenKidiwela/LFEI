#!/usr/bin/env python
"""Detections of one Ducellier family in their published catalogue (2004-2011): counts per week, detection strength
(cc x nchannel) vs the family threshold, and inter-event times.  Usage: python scripts/fig_ducellier_family_hist.py <template>"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tpl = sys.argv[1]
MINS = float(sys.argv[2]) if len(sys.argv) > 2 else None   # optional stricter strength cut
raw = pd.read_parquet('/data/wsd02/maleen_data/ducellier/catalog_csv/ducellier_2004_2011_all_raw.parquet')
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
th = pd.read_csv(f"{REPO}/data/Ducellier/threshold_cc.txt", sep=r"\s+", header=None, names=["template", "thr_fame", "thr_perm"], dtype={"template": str})
fs = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str}).set_index('template')
thr = float(th[th.template == tpl].thr_perm.iloc[0]); thr_b = float(fs.loc[tpl, 'thr_b']); fam = fs.loc[tpl, 'fam']
d = raw[raw.template == tpl].copy(); d['t'] = pd.to_datetime(d.time); d['s'] = d.cc * d.nchannel
d = d.sort_values('t'); keep = d.s >= (MINS if MINS else thr_b)
fig, ax = plt.subplots(3, 1, figsize=(12, 10))
bins = pd.date_range('2004-01-01', '2012-01-08', freq='7D')
ax[0].hist(d.t, bins=bins, color='0.75', label=f'all catalogue rows ({len(d)})')
ax[0].hist(d.t[keep], bins=bins, color='C0', label=f'cc·nch ≥ {MINS if MINS else thr_b:g} ({keep.sum()})')
ax[0].set_ylabel('detections per week'); ax[0].legend(fontsize=8); ax[0].set_title(f'Ducellier family {fam} (template {tpl}): published catalogue detections 2004–2011', fontsize=10)
ax[1].hist(d.s, bins=60, color='0.5'); ax[1].axvline(thr_b, color='C0', lw=2, label=f'family threshold {thr_b:g}')
if MINS: ax[1].axvline(MINS, color='C2', lw=2, label=f'stricter cut {MINS:g}')
ax[1].axvline(thr, color='C3', ls='--', label=f'detection threshold (thr_perm) {thr:g}')
ax[1].set_xlabel('detection strength cc × number of channels'); ax[1].set_ylabel('count'); ax[1].legend(fontsize=8)
dt = np.diff(d.t[keep].values).astype('timedelta64[s]').astype(float)
dt = dt[dt > 0]
ax[2].hist(np.log10(dt), bins=60, color='C0'); ax[2].set_xlabel('time to next detection (log10 s)'); ax[2].set_ylabel('count')
for v, l in ((60, '1 min'), (3600, '1 h'), (86400, '1 d'), (86400 * 30, '30 d')):
    ax[2].axvline(np.log10(v), color='0.6', ls=':'); ax[2].text(np.log10(v), ax[2].get_ylim()[1] * 0.9, l, fontsize=7)
fig.tight_layout(); out = f'figures/ducellier_family{fam}_{tpl}_hist' + (f'_min{MINS:g}' if MINS else '') + '.png'; fig.savefig(out, dpi=130)
print(out, 'rows', len(d), 'kept', int(keep.sum()), 'thr_b', thr_b, 'thr_perm', thr, 'time span', d.t.min(), d.t.max())
w = d[keep].set_index('t').resample('7D').size(); print('weeks with >0:', (w > 0).sum(), 'of', len(w), '; top weeks:'); print(w.sort_values(ascending=False).head(8).to_string())
