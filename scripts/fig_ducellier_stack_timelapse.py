#!/usr/bin/env python
"""Time-lapse stacks for one Ducellier family: catalogue detections with cc*nch >= min (duplicates within one template
window reduced to the strongest), sorted in time, stacked in non-overlapping groups of G consecutive events (each event
std-normalised per channel). Each stack is dated by the LAST event of its group. Plotted like a CCF-vs-time image per channel,
plus cc of each stack with the all-event stack. Waveforms from the same cache as fig_ducellier_stack.py.
Usage: python -I scripts/fig_ducellier_stack_timelapse.py <template> <min_strength> [G] [workers]"""
import sys, os, pickle
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from concurrent.futures import ThreadPoolExecutor
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
import sci_ducellier_mf as MF
tpl, mins = sys.argv[1], float(sys.argv[2]); G = int(sys.argv[3]) if len(sys.argv) > 3 else 5
W = int(sys.argv[4]) if len(sys.argv) > 4 else 8
STA = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != '-' else None   # optional: one-station figure (all its components)
LW = sys.argv[6] if len(sys.argv) > 6 else ''   # optional lag window 'b' (0..b s) or 'a-b' (a..b s), for display and cc
SVDK = int(sys.argv[8][3:]) if len(sys.argv) > 8 and sys.argv[8].startswith('svd') else 0   # optional: keep first K singular components of the stack matrix
ALIGN = len(sys.argv) > 7 and sys.argv[7] == 'align'   # optional: align each stack to the all-event stack inside the lag window
XMIN, XMAX = (map(float, LW.split('-')) if '-' in LW else (0.0, float(LW))) if LW else (0.0, None)
CACHE = f'/data/wsd02/maleen_data/ducellier/event_stack/{tpl}'; os.makedirs(CACHE, exist_ok=True)
fam = MF.families(); row = fam[fam.template == tpl].iloc[0]; stas = row.stations.split(','); dur = float(row.duration)
T = MF.load_templates(tpl, stas)
fs = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str}).set_index('template'); famid = fs.loc[tpl, 'fam']
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
ST = pd.read_csv(f"{REPO}/data/Ducellier/stations_permanent.txt", sep=r"\s+", header=None,
                 names=["station", "network", "channels", "location", "server", "lat", "lon", "on", "off", "dt"]).drop_duplicates("station").set_index("station")
raw = pd.read_parquet('/data/wsd02/maleen_data/ducellier/catalog_csv/ducellier_2004_2011_all_raw.parquet')
d = raw[raw.template == tpl].copy(); d['t'] = pd.to_datetime(d.time); d['s'] = d.cc * d.nchannel
d = d[d.s >= mins].sort_values('s', ascending=False)
keep = []
for r in d.itertuples():
    if all(abs((r.t - k).total_seconds()) > dur for k in keep): keep.append(r.t)
ev = sorted(keep); MOVE = 'move' in sys.argv[7:]   # moving stack: G consecutive events, step 1 event, dated by mid-point
BINS = next((int(a[4:]) for a in sys.argv[7:] if a.startswith('bins')), 0)   # 'binsD': stack all events in D-day bins (from 2004-01-01), keep bins with >= G events
if BINS:
    b_of = np.array([int((e - pd.Timestamp('2004-01-01')).days // BINS) for e in ev]); ub = [b for b in np.unique(b_of) if (b_of == b).sum() >= G]
    GROUPS = [np.where(b_of == b)[0] for b in ub]; MOVE = False
ng = len(GROUPS) if BINS else (len(ev) - G + 1 if MOVE else len(ev) // G)
print(len(d), 'detections >=', mins, '->', len(ev), 'events after de-duplication ->', ng, (f'{BINS}-day bins with >= {G} events' if BINS else f'stacks of {G}'), flush=True)
clients = {'NCEDC': Client('NCEDC', timeout=60), 'IRIS': Client('IRIS', timeout=60)}
def fetch(args):   # identical to fig_ducellier_stack.py (same cache files)
    t, s = args
    f = f'{CACHE}/{pd.Timestamp(t).strftime("%Y%m%dT%H%M%S%f")}_{s}.pkl'
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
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
jobs = [(t, s) for t in (ev if (MOVE or BINS) else ev[:ng * G]) for s in stas]
with ThreadPoolExecutor(W) as ex:
    res = []
    for k, r in enumerate(ex.map(fetch, jobs)):
        res.append(r)
        if k % 1000 == 0: print(k, 'of', len(jobs), flush=True)
keys = sorted(T, key=lambda k: (k.split('_')[0], k.split('_')[1][-1])); n = int(dur * 20)
nev = len(jobs) // len(stas)
E = {k: np.zeros((nev, n)) for k in keys}; NE = {k: np.zeros(nev, int) for k in keys}   # per-event, std-normalised
for j, r in enumerate(res):
    e = j // len(stas)
    for ch, x in r.items():
        k = next((kk for kk in keys if kk.split('_')[0] == ch.split('_')[0] and kk.split('_')[1][-1] == ch.split('_')[1][-1]), None)
        if k is None or len(x) < n or not np.any(x): continue
        x = x[:n].astype(float); E[k][e] = x / (np.std(x) + 1e-20); NE[k][e] = 1
if not BINS:
    starts = list(range(ng)) if MOVE else [g * G for g in range(ng)]
    GROUPS = [np.arange(s0, s0 + G) for s0 in starts]
starts = [g[0] for g in GROUPS]
S = {k: np.array([E[k][g].sum(0) for g in GROUPS]) for k in keys}
N = {k: np.array([NE[k][g].sum() for g in GROUPS]) for k in keys}
if BINS: dates = [pd.Timestamp('2004-01-01') + pd.Timedelta(days=BINS * (int((ev[g[0]] - pd.Timestamp('2004-01-01')).days // BINS) + 0.5)) for g in GROUPS]
elif MOVE: dates = [ev[g[0]] + (ev[g[-1]] - ev[g[0]]) / 2 for g in GROUPS]
else: dates = [ev[g[-1]] for g in GROUPS]
t = np.arange(n) / 20.0
XMAX = XMAX or dur; m0, m = int(XMIN * 20), int(XMAX * 20)
rows = []
for k in keys:
    ref = S[k].sum(0); ok = N[k] > 0
    cc = np.array([np.corrcoef(S[k][g][m0:m], ref[m0:m])[0, 1] if ok[g] else np.nan for g in range(ng)])
    y = T[k][0].data.astype(float)[:n]
    rows.append(dict(channel=k, n_stacks=int(ok.sum()), cc_ref_vs_template=float(np.corrcoef(ref[m0:m], y[m0:m])[0, 1]) if ok.any() else np.nan,
                     median_cc_stack_vs_ref=float(np.nanmedian(cc)) if ok.any() else np.nan))
    S[k + '_cc'] = cc
if STA:   # save the raw (un-aligned, un-denoised) stacks of this station for pairwise dv/v
    os.makedirs('data/sci/ducellier/timelapse', exist_ok=True)
    np.savez(f'data/sci/ducellier/timelapse/stacks_family{famid}_{tpl}_min{mins:g}_G{G}' + ('_moving' if MOVE else '') + (f'_bins{BINS}' if BINS else '') + f'_{STA}.npz',
             dates=np.array([str(x) for x in dates]), fs=20.0, **{k: S[k] for k in keys if STA == 'ALL' or k.split('_')[0] == STA},
             **{k + '_n': N[k] for k in keys if STA == 'ALL' or k.split('_')[0] == STA})
    if STA == 'ALL': print('saved stacks for all channels'); sys.exit()
SV = {}
if SVDK:   # SVD denoise: stack matrix (stacks x samples, each row std-normalised) -> rank-K reconstruction
    for k in keys:
        ok = N[k] > 0; X = S[k][ok]; X = X / (X.std(1, keepdims=True) + 1e-20)
        U, sv, Vt = np.linalg.svd(X, full_matrices=False); SV[k] = sv
        S[k][ok] = (U[:, :SVDK] * sv[:SVDK]) @ Vt[:SVDK]
LAG = {}
if ALIGN:   # lag of each stack vs the all-event stack, in the lag window, +-1 s search, parabolic sub-sample; 2 iterations
    MAXL = 4; tt = np.arange(n)   # +-0.2 s search
    for k in keys:
        X = S[k].copy(); lag = np.full(ng, np.nan); ok = N[k] > 0
        for it in range(2):
            ref = X[ok].sum(0)[m0:m]; ref = (ref - ref.mean()) / (ref.std() + 1e-20)
            for g in np.where(ok)[0]:
                c = []
                for L in range(-MAXL, MAXL + 1):
                    x = S[k][g][m0 + L:m + L]; c.append(np.dot((x - x.mean()) / (x.std() + 1e-20), ref) / len(ref))
                c = np.array(c); i = int(np.argmax(c)); d = 0.0
                if 0 < i < 2 * MAXL: d = 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1])
                lag[g] = (i - MAXL + d) / 20.0
                X[g] = np.interp(tt + lag[g] * 20, tt, S[k][g])   # shift stack so its S lines up with the reference
        S[k] = X; LAG[k] = lag
        refA = X[ok].sum(0)
        S[k + '_cc'] = np.array([np.corrcoef(X[g][m0:m], refA[m0:m])[0, 1] if ok[g] else np.nan for g in range(ng)])
R = pd.DataFrame(rows).sort_values('median_cc_stack_vs_ref', ascending=False)
os.makedirs('data/sci/ducellier/timelapse', exist_ok=True)
R.to_csv(f'data/sci/ducellier/timelapse/family{famid}_{tpl}_min{mins:g}_G{G}_summary.csv', index=False)
pd.DataFrame({'stack': range(ng), 'last_event': dates, 'first_event': [ev[s0] for s0 in starts]}).to_csv(
    f'data/sci/ducellier/timelapse/family{famid}_{tpl}_min{mins:g}_G{G}_stacks.csv', index=False)
def panel(fig, gs, k):
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharey=a0)
    A = S[k][:, m0:m] / (np.abs(S[k][:, m0:m]).max(1, keepdims=True) + 1e-20); A[N[k] == 0] = np.nan
    a0.imshow(A, aspect='auto', cmap='seismic', vmin=-1, vmax=1, extent=[m0 / 20.0, m / 20.0, ng - 0.5, -0.5], interpolation='nearest')
    ref = S[k].sum(0)[m0:m]; ref = ref / (np.abs(ref).max() + 1e-20)
    sc = max(ng / 46, 1); a0.plot(t[m0:m], -3 * sc + 2.5 * sc * ref, 'k-', lw=0.5, clip_on=False)
    tk = np.linspace(0, ng - 1, 8).astype(int); a0.set_yticks(tk); a0.set_yticklabels([str(dates[i].date()) for i in tk], fontsize=7)
    a0.set_xlabel('time after detection (s)', fontsize=8); a0.set_title(f'{k.replace("_", " ")}', fontsize=9)
    if ALIGN:
        a1.plot(LAG[k] * 1000, np.arange(ng), 'k.-', ms=3, lw=0.5); a1.axvline(0, color='0.6', lw=0.5)
        a1.set_xlabel('S shift (ms)\n+ = later', fontsize=7); a0.set_title(f'{k.replace("_", " ")} (aligned' + (f', SVD rank {SVDK} of {len(SV[k])}' if SVDK else '') + ')', fontsize=9)
    else:
        a1.plot(S[k + '_cc'], np.arange(ng), 'k.-', ms=3, lw=0.5); a1.set_xlim(-0.2, 1); a1.set_xlabel('cc with\nall-event stack', fontsize=7)
    a1.tick_params(labelleft=False, labelsize=7); a1.grid(alpha=0.3)
base = f'figures/ducellier_timelapse_family{famid}_{tpl}_min{mins:g}_G{G}' + (f'_lag{XMIN:g}-{XMAX:g}' if (XMIN > 0 or XMAX < dur) else '') + ('_moving' if MOVE else '') + ('_aligned' if ALIGN else '') + (f'_svd{SVDK}' if SVDK else '')
with PdfPages(base + '.pdf') as pdf:
    for k in R.channel:
        fig = plt.figure(figsize=(8, 7)); gs = fig.add_gridspec(1, 2, width_ratios=[4, 1], wspace=0.05); panel(fig, gs, k)
        fig.suptitle(f'Family {famid} ({tpl}): {ng} stacks of {G} consecutive events (strength ≥ {mins:g}), dated by ' + ('mid-point (moving)' if MOVE else 'last event'), fontsize=9)
        pdf.savefig(fig, dpi=110); plt.close(fig)
if STA:
    ks = [k for k in keys if k.split('_')[0] == STA]; fig = plt.figure(figsize=(5.5 * len(ks), 8))
    outer = fig.add_gridspec(1, len(ks), wspace=0.3)
    for i, k in enumerate(ks): panel(fig, outer[i].subgridspec(1, 2, width_ratios=[4, 1], wspace=0.05), k)
    fig.suptitle(f'Family {famid} ({tpl}) at {STA}: {ng} stacks of {G} consecutive catalogue events (strength ≥ {mins:g}, de-duplicated), '
                 f'dated by ' + ('mid-point (moving, step 1 event)' if MOVE else 'last event') + '; black trace = all-event stack', fontsize=10)
    fig.savefig(f'{base}_{STA}.png', dpi=120); print(f'{base}_{STA}.png')
    if ALIGN:
        L = pd.DataFrame({'last_event': dates, **{k + '_lag_s': LAG[k] for k in ks}, **{k + '_cc_aligned': S[k + '_cc'] for k in ks}})
        L.to_csv(f'data/sci/ducellier/timelapse/{os.path.basename(base)}_{STA}_lags.csv', index=False)
        for k in ks: x = LAG[k][np.isfinite(LAG[k])] * 1000; print(k, f'lag ms: median {np.median(x):.1f}  std {x.std():.1f}  MAD {1.4826*np.median(np.abs(x-np.median(x))):.1f}  range {x.min():.0f}..{x.max():.0f}')
    sys.exit()
top = list(R.channel[:8]); fig = plt.figure(figsize=(18, 13))
outer = fig.add_gridspec(2, 4, hspace=0.3, wspace=0.3)
for i, k in enumerate(top): panel(fig, outer[i].subgridspec(1, 2, width_ratios=[4, 1], wspace=0.05), k)
fig.suptitle(f'Family {famid} ({tpl}): {ng} stacks of {G} consecutive catalogue events (strength ≥ {mins:g}, de-duplicated), dated by ' + ('mid-point (moving)' if MOVE else 'last event') + '; '
             f'8 most stable channels; black trace = all-event stack', fontsize=11)
fig.savefig(base + '.png', dpi=110); print(base + '.png', base + '.pdf'); print(R.round(2).to_string(index=False))
