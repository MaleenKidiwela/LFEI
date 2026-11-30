#!/usr/bin/env python
"""Time-bin stacks for one Shelly (MTJ) LFE family, all usable channels, in the npz format read by sci_ducellier_swave_dvv.py.
- events: data/waveforms/fam<F>.h5 (50 Hz, -15..45 s around the catalogue time), ISOLATED events only (no other v2 LFE within +-5 s,
  as dvv_cwire.py); band 2-8 Hz (dvv_cwire default); each trace std-normalised before stacking.
- channels: template SNR >= 15 and a finite S_final pick (data/locations/fam<F>_3d_picks.csv), as dvv_cwire.py.
- bins: BINS-day bins from 2004-01-01 with extra edges at the three mainshocks (no bin straddles a quake); bins with >= GMIN
  isolated events kept. Date = middle of the bin's time span.
- saves S picks (trace time = S_final + 15 s) as 'S_<STA>' so the dv/v code does not re-pick.
Usage: python -I scripts/sci_shelly_bin_stacks.py <F> [BINS=90] [GMIN=10]
Output: data/sci/ducellier/timelapse/stacks_shelly<F>_min0_G<GMIN>_bins<BINS>_ALL.npz"""
import sys
import h5py, numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt
F = int(sys.argv[1]); BLIST = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else '90').split(',')]; GMIN = int(sys.argv[3]) if len(sys.argv) > 3 else 10
QUAKES = ['2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44']
h5f = f'data/waveforms/fam{F}.h5'
with h5py.File(h5f, 'r') as h:
    sr, pre = float(h.attrs['sr']), float(h.attrs['pre'])
    t_ev = pd.to_datetime(h['events/time_utc'][:].astype(str))
cat = pd.read_csv('data/merged/LFEcat_MTJ_merged_v1v2.csv', usecols=['time_utc', 'source']); cat = cat[cat.source != 'v1_only']
allt = np.sort(pd.to_datetime(cat.time_utc).values.astype('datetime64[ms]').astype(np.int64) / 1e3)
te = t_ev.values.astype('datetime64[ms]').astype(np.int64) / 1e3
iso = (np.searchsorted(allt, te + 5.0, side='right') - np.searchsorted(allt, te - 5.0)) == 1
def binning(BINS):
    t0 = pd.Timestamp('2004-01-01'); tend = pd.Timestamp('2027-01-01')
    edges = sorted(set(list(pd.date_range(t0, tend, freq=f'{BINS}D')) + [pd.Timestamp(q) for q in QUAKES]))
    E = np.array([e.value / 1e9 for e in edges]); bev = np.searchsorted(E, te, side='right') - 1
    ub = [b for b in np.unique(bev[iso]) if (bev[iso] == b).sum() >= GMIN]
    return dict(BINS=BINS, bev=bev, ub=ub, bpos={b: i for i, b in enumerate(ub)}, nb=len(ub),
                dates=[pd.Timestamp((E[b] + E[b + 1]) / 2, unit='s') for b in ub])
BS = [binning(B) for B in BLIST]
import os
TV = os.environ.get('TEMPLATES_V2', '1') == '1'   # use fixed templates (data/templates/fam<F>_templates_v2.h5) when present
tf = f'data/templates/fam{F}_templates_v2.h5'; T = h5py.File(tf if (TV and os.path.exists(tf)) else f'data/templates/fam{F}_templates.h5', 'r')
VP = pd.read_csv('data/locations/vertical_picks_shortperiod.csv'); VP = VP[(VP.fam == F) & VP.S_ok & ~VP.excluded].set_index('chan')   # vertical S picks (3-C convention)
SPSTA = set(pd.read_csv('data/locations/vertical_picks_shortperiod.csv').sta)
picks = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv').set_index('sta')
sos = butter(4, [2.0, 8.0], btype='band', fs=sr, output='sos')
OUT = [{'dates': np.array([str(d) for d in bs['dates']]), 'fs': sr} for bs in BS]
allb = set(np.where(np.any([np.isin(bs['bev'], bs['ub']) for bs in BS], axis=0))[0])   # events in any kept bin
with h5py.File(h5f, 'r') as h:
    for cid in sorted(T):
        net, sta, loc, cha = cid.split('.')
        if T[cid].attrs['snr'] < 15: continue
        if f'{net}.{sta}' in picks.index and np.isfinite(picks.loc[f'{net}.{sta}', 'S_final']): S_cat = float(picks.loc[f'{net}.{sta}', 'S_final'])
        elif cid in VP.index: S_cat = float(VP.loc[cid, 'S'])      # vertical-only short-period station: new pick
        else: continue
        if f'chan/{cid}' not in h:
            continue
        ev = h[f'chan/{cid}/ev'][:]
        sel = np.where(iso[ev] & np.isin(ev, sorted(allb)))[0]
        if len(sel) < 3 * GMIN:
            continue
        X = h[f'chan/{cid}/data'][np.sort(sel)].astype(np.float64); evs = ev[np.sort(sel)]
        X = sosfiltfilt(sos, X, axis=1); sd = X.std(1); good = sd > 0
        X = X[good] / sd[good, None]; evs = evs[good]
        ksta = f'{sta}{loc}{cha[0]}' if sta in SPSTA else sta     # short-period stations: one 'station' per recording era (own reference)
        key = f'{ksta}_{cha}'
        for bs, out in zip(BS, OUT):
            m_ = np.isin(bs['bev'][evs], bs['ub']); S_ = np.zeros((bs['nb'], X.shape[1])); N_ = np.zeros(bs['nb'], int)
            bi = np.array([bs['bpos'][b] for b in bs['bev'][evs[m_]]], int)
            np.add.at(S_, bi, X[m_]); np.add.at(N_, bi, 1)
            if key in out: print('WARNING duplicate channel key', key, cid, '- skipped'); continue
            out[key] = S_.astype(np.float32); out[key + '_n'] = N_
            out[f'S_{ksta}'] = S_cat - pre
        print(cid, 'events', len(evs), flush=True)
for bs, out in zip(BS, OUT):
    fn = f'data/sci/ducellier/timelapse/stacks_shelly{F:02d}_min0_G{GMIN}_bins{bs["BINS"]}_ALL' + ('v2' if TV else '') + '.npz'
    np.savez(fn, **out); print(fn, f'{iso.sum()} isolated of {len(te)} events, {bs["nb"]} bins with >= {GMIN}')
