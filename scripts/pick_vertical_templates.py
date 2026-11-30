#!/usr/bin/env python
"""P and S picks on the VERTICAL templates of the NC short-period stations (no picks in data/locations/fam*_3d_picks.csv because those
were made on horizontals). Travel-time curves from the existing 3-component picks: S_final(D) and P(D) vs hypocentral distance (linear fit,
all 27 families). Pick = peak of the smoothed (0.25 s) template envelope within +-2 s (S) / +-1.5 s (P) of the prediction; P must be
>= 2 s before S. QC: S-P residual from the existing S-P-vs-distance line, pick SNR (peak / pre-event noise), template SNR.
Outputs data/locations/vertical_picks_shortperiod.csv, figures/vertical_picks_check.png, figures/vertical_picks_fam23.png
Usage: python -I scripts/pick_vertical_templates.py"""
import os, h5py, numpy as np, pandas as pd
from scipy.signal import hilbert
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SP = ['KBN', 'KBS', 'KCR', 'KCS', 'KFP', 'KIP', 'KKP', 'KSM', 'KJJ', 'KBU', 'KPR', 'KLR']
sh = pd.read_csv('data/families/shelly_family_locations.csv').set_index('idnum'); stc = pd.read_csv('data/stations/candidate_channels_65km_2008_2026.csv').drop_duplicates('sta').set_index('sta')
def dist(F, s):
    la, lo, z = sh.loc[F, 'lat'], sh.loc[F, 'lon'], sh.loc[F, 'depth_km']
    return np.sqrt(((stc.loc[s, 'lat'] - la) * 111.2) ** 2 + ((stc.loc[s, 'lon'] - lo) * 111.2 * np.cos(np.radians(la))) ** 2 + z ** 2)
ex = []
for F in range(1, 28):
    pk = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv')
    for r in pk.itertuples():
        s = r.sta.split('.')[1]
        if s in stc.index and np.isfinite(r.S_final) and np.isfinite(r.P): ex.append((F, s, dist(F, s), r.S_final, r.P))
E_ = pd.DataFrame(ex, columns=['fam', 'sta', 'D', 'S', 'P'])
fS = np.polyfit(E_.D, E_.S, 1); fP = np.polyfit(E_.D, E_.P, 1); fSP = np.polyfit(E_.D, E_.S - E_.P, 1)
rS = np.median(np.abs(E_.S - np.polyval(fS, E_.D))); rP = np.median(np.abs(E_.P - np.polyval(fP, E_.D)))
print(f'travel-time curves from {len(E_)} 3-C picks: S = {fS[1]:+.2f} + {fS[0]:.4f} D (median |res| {rS:.2f} s); P = {fP[1]:+.2f} + {fP[0]:.4f} D ({rP:.2f} s)')
def onset(t, e, a, b):
    """envelope peak in [a, b] -> onset = first sample before the peak (contiguous) where the envelope reaches half the peak"""
    m = np.where((t > a) & (t < b))[0]
    if len(m) < 3: return np.nan, -1
    i = m[np.argmax(e[m])]; j = i
    while j > m[0] and e[j - 1] >= 0.5 * e[i]: j -= 1
    return t[j], i
CAL = os.environ.get('CAL') == '1'
S_CORR, P_CORR = 0.88, 0.24   # median (vertical half-peak onset - 3-C pick) on stations with both      # calibration: run the vertical picker on 3-C stations that already have picks
rows = []
for F in range(1, 28):
    tf = f'data/templates/fam{F}_templates_v2.h5'; T = h5py.File(tf if os.path.exists(tf) else f'data/templates/fam{F}_templates.h5', 'r'); sr = float(T.attrs['sr']); pre = float(T.attrs['pre'])
    pk3 = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv').set_index('sta')
    for cid in T:
        net, sta, loc, cha = cid.split('.')
        if not cha.endswith('Z') or sta not in stc.index: continue
        if CAL != (f'{net}.{sta}' in pk3.index and np.isfinite(pk3.loc[f'{net}.{sta}', 'S_final'])): continue
        if not CAL and sta not in SP: continue
        y = T[cid]['stack'][:].astype(float); t = np.arange(len(y)) / sr + pre
        e = np.convolve(np.abs(hilbert(y)), np.ones(int(0.25 * sr)) / (0.25 * sr), mode='same'); noise = np.median(e[(t > -14) & (t < -6)])
        D = dist(F, sta); Sp, Pp = np.polyval(fS, D), np.polyval(fP, D)
        S, iSp = onset(t, e, Sp - 2, Sp + 4)
        P, iPp = onset(t, e, Pp - 1.5, min(Pp + 2.5, (S if np.isfinite(S) else Sp) - 2))
        if not CAL:   # put vertical onsets on the 3-C pick convention (calibration on 601 3-C verticals, 2026-11-27)
            S, P = S - S_CORR, P - P_CORR
        snrS = e[iSp] / noise if iSp >= 0 else np.nan; snrP = e[iPp] / noise if iPp >= 0 else np.nan
        rows.append(dict(fam=F, sta=sta, chan=cid, D=D, S_pred=Sp, P_pred=Pp, S=S, P=P, snrS=snrS, snrP=snrP, tmpl_snr=T[cid].attrs['snr'],
                         SmP_resid=(S - P) - np.polyval(fSP, D) if np.isfinite(P) else np.nan, S_offset=S - Sp,
                         S_3C=pk3.loc[f'{net}.{sta}', 'S_final'] if CAL else np.nan, P_3C=pk3.loc[f'{net}.{sta}', 'P'] if CAL else np.nan))
R = pd.DataFrame(rows)
R['S_ok'] = (R.tmpl_snr >= 15) & (R.snrS >= 4) & (R.S_offset > -2) & (R.S_offset < 3.5)
R['P_ok'] = R.S_ok & (R.snrP >= 3) & (R.SmP_resid.abs() <= 0.5)
if CAL:
    ok = R[(R.tmpl_snr >= 15) & np.isfinite(R.S_3C)]
    print(f'CALIBRATION on {len(ok)} vertical channels of 3-C stations: vertical S onset minus 3-C S_final: median {np.median(ok.S - ok.S_3C):+.2f} s, '
          f'MAD {1.4826*np.median(np.abs(ok.S - ok.S_3C - np.median(ok.S - ok.S_3C))):.2f} s; within 0.5 s: {100*np.mean(np.abs(ok.S - ok.S_3C) <= 0.5):.0f} %')
    okp = ok[np.isfinite(ok.P) & np.isfinite(ok.P_3C)]
    print(f'   vertical P onset minus 3-C P: median {np.median(okp.P - okp.P_3C):+.2f} s, within 0.5 s: {100*np.mean(np.abs(okp.P - okp.P_3C) <= 0.5):.0f} %')
    raise SystemExit
UD = pd.read_csv('data/locations/vertical_picks_user_decisions.csv').set_index('channel')
R['chan_short'] = R.chan.str.split('.', n=1).str[1]; R['user_decision'] = R.chan_short.map(UD.decision).fillna(''); R['user_note'] = R.chan_short.map(UD.note).fillna('')
R['excluded'] = R.user_decision.eq('drop'); R.loc[R.excluded, ['S_ok', 'P_ok']] = False
R.to_csv('data/locations/vertical_picks_shortperiod.csv', index=False)
print(R.groupby('sta').agg(n=('fam', 'size'), S_ok=('S_ok', 'sum'), P_ok=('P_ok', 'sum'), snrS=('snrS', 'median'), S_off=('S_offset', 'median'), SmP_res=('SmP_resid', 'median')).round(2).to_string())
print('S ok:', int(R.S_ok.sum()), 'of', len(R), '| P ok:', int(R.P_ok.sum()))
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(E_.D, E_.S - E_.P, s=8, c='0.7', label='existing 3-C picks'); ok = R[R.P_ok]; bad = R[R.S_ok & ~R.P_ok]
ax[0].scatter(ok.D, ok.S - ok.P, s=14, c='tab:blue', label='new vertical picks, P ok'); ax[0].scatter(bad.D, bad.S - bad.P, s=14, c='tab:red', marker='x', label='new, P rejected')
dd = np.linspace(E_.D.min(), E_.D.max(), 10); ax[0].plot(dd, np.polyval(fSP, dd), 'k-'); ax[0].set_xlabel('hypocentral distance (km)'); ax[0].set_ylabel('S - P (s)'); ax[0].legend(fontsize=8)
ax[1].scatter(R.D, R.S, s=12, c=np.where(R.S_ok, 'tab:blue', 'tab:red')); ax[1].scatter(E_.D, E_.S, s=6, c='0.7'); ax[1].plot(dd, np.polyval(fS, dd), 'k-')
ax[1].set_xlabel('hypocentral distance (km)'); ax[1].set_ylabel('S pick after catalogue time (s)'); ax[1].set_title('S picks: blue ok, red rejected; grey = existing 3-C picks', fontsize=9)
ax[0].set_title('S-P vs distance', fontsize=9); fig.tight_layout(); fig.savefig('figures/vertical_picks_check.png', dpi=110)
# family 23 templates with picks
T = h5py.File('data/templates/fam23_templates_v2.h5', 'r'); sr = float(T.attrs['sr']); pre = float(T.attrs['pre']); G = R[R.fam == 23].sort_values('D')
fig, axs = plt.subplots(len(G), 1, figsize=(12, 1.3 * len(G) + 1), sharex=True); axs = np.atleast_1d(axs)
for a, r in zip(axs, G.itertuples()):
    y = T[r.chan]['stack'][:].astype(float); t = np.arange(len(y)) / sr + pre; a.plot(t, y / np.abs(y).max(), 'k', lw=0.6)
    a.axvline(r.S_pred, color='tab:blue', ls=':', lw=0.8); a.axvline(r.P_pred, color='tab:green', ls=':', lw=0.8)
    a.axvline(r.S, color='tab:blue', lw=1.5 if r.S_ok else 0.6); 
    if np.isfinite(r.P): a.axvline(r.P, color='tab:green', lw=1.5 if r.P_ok else 0.6)
    a.set_yticks([]); a.text(-14.5, 0.55, f'{r.chan}  D {r.D:.0f} km  SNR {r.tmpl_snr:.0f}  S {"ok" if r.S_ok else "rejected"}, P {"ok" if r.P_ok else "rejected"}', fontsize=7.5)
axs[-1].set_xlabel('time after catalogue time (s)'); axs[0].set_xlim(-15, 30)
fig.suptitle('Family 23 vertical templates (FIXED templates) at the NC short-period stations: solid = new picks (thick = passed QC), dotted = predicted from distance; blue S, green P', fontsize=9)
fig.tight_layout(); fig.savefig('figures/vertical_picks_fam23.png', dpi=110); print('figures/vertical_picks_check.png figures/vertical_picks_fam23.png')
