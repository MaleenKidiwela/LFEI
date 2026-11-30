#!/usr/bin/env python3
"""Rebuild templates broken by gap-filled traces (signal-window RMS ~0 -> RMS normalisation blows the trace up -> one giant spike, SNR 0).
Same algorithm as scripts/templates.py (imported, NOT modified) but ROBUST (2026-11-27, user): whole-trace RMS normalisation and median stacking (a few events with a transient outside the signal window created a false early "P" at KKP..EHZ), plus trace QC before normalising: drop traces with > 5 % exact zeros
in the signal or noise window, or signal-window RMS < 1e-3 x the channel median. Channels to rebuild: data/templates/broken_template_check.csv
rows with glitch ratio > 100 (the user-dropped KKP..EHZ is skipped). Writes data/templates/fam<F>_templates_v2.h5 = original groups +
rebuilt groups (attrs fixed=1, n_dropped). Originals untouched.  Usage: python -I scripts/templates_fix_broken.py"""
import sys, h5py, numpy as np, pandas as pd
sys.path.insert(0, '/home/seismic/LFE/scripts')
import templates as TP
from scipy.signal import butter, sosfiltfilt
B = pd.read_csv('data/templates/broken_template_check.csv'); B = B[B.glitch > 100]   # KKP..EHZ included again (user, 2026-11-27: judge it on a fixed template)
print(len(B), 'family-channels to rebuild:', B.chan.str.split('.', n=1).str[1].value_counts().to_dict())
for F, g in B.groupby('fam'):
    src = h5py.File(f'data/templates/fam{F}_templates.h5', 'r'); out = h5py.File(f'data/templates/fam{F}_templates_v2.h5', 'w')
    for k, v in src.attrs.items(): out.attrs[k] = v
    for grp in src: src.copy(grp, out)
    h = h5py.File(f'data/waveforms/fam{F}.h5', 'r'); sr, pre = h.attrs['sr'], h.attrs['pre']; ccsum = h['events/ccsum_v2'][:]
    sos = butter(4, [src.attrs['fmin'], src.attrs['fmax']], btype='band', fs=sr, output='sos')
    i_sig = slice(int((TP.SIG[0] - pre) * sr), int((TP.SIG[1] - pre) * sr)); i_noi = slice(int((TP.NOISE[0] - pre) * sr), int((TP.NOISE[1] - pre) * sr)); maxlag = int(TP.MAXLAG * sr)
    for cid in g.chan:
        ev = h[f'chan/{cid}/ev'][:]; raw = h[f'chan/{cid}/data'][:].astype('float64')
        zf = np.maximum((raw[:, i_sig] == 0).mean(1), (raw[:, i_noi] == 0).mean(1))
        D = sosfiltfilt(sos, raw, axis=1); rms = np.sqrt(np.mean(D[:, i_sig] ** 2, axis=1))
        keep = (zf <= 0.05) & (rms >= 1e-3 * np.median(rms[rms > 0]))
        ev, D = ev[keep], D[keep]; D /= np.sqrt(np.mean(D ** 2, axis=1))[:, None]   # robust: whole-trace RMS (a transient outside the signal window can't blow up)
        seed = np.argsort(ccsum[ev])[::-1][:max(50, int(TP.SEED_FRAC * len(ev)))]; stack = np.median(D[seed], axis=0)   # robust: median stack
        for _ in range(TP.N_ITER):
            lags, cc = TP.xcorr_lag(stack[i_sig], D[:, i_sig], maxlag)
            ok = np.where(cc >= TP.CC_KEEP)[0]; ok = ok[np.argsort(cc[ok])[::-1][:max(50, int(TP.KEEP_FRAC * len(ev)))]]
            if len(ok) < 10: break
            stack = np.median(TP.shift_rows(D[ok], lags[ok]), axis=0)
        snr = np.max(np.abs(stack[i_sig])) / (np.sqrt(np.mean(stack[i_noi] ** 2)) + 1e-20)
        del out[cid]; G = out.create_group(cid)
        G['stack'] = stack.astype('float32'); G['ev'] = ev; G['lag_s'] = (lags / sr).astype('float32'); G['cc'] = cc.astype('float32')
        G.attrs.update(n=len(ev), n_used=len(ok), snr=snr, fixed=2, n_dropped=int((~keep).sum()))   # fixed=2: whole-trace RMS + median stack
        print(f'fam {F:2d} {cid:18s} dropped {int((~keep).sum()):5d} of {len(keep):5d} traces -> SNR {snr:6.1f} (was {src[cid].attrs["snr"]:.1f})', flush=True)
    out.close()
