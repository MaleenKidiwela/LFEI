"""Tests 1-3 of the 2016-19 lull (user 2026-11-30): (1) LFE M2 tidal sensitivity per period (data/sci/tides/tidal_by_year.csv);
(2) GNSS patch slip-rate change vs the change predicted by the LFE rate drop (data/sci/gnss/q3_rolling_patch_rate.csv; empirical error from
all other 4-yr-vs-preceding-5-yr differences); (3) network LFE episodes (data/cascades/episodes.csv): rate, size, duration, speed,
propagation, leader position, per period."""
import sys, numpy as np, pandas as pd
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC
PER=[(2011,2015,'2011-15'),(2016,2019,'2016-19'),(2020,2021,'2020-21')]
# (1)
T=pd.read_csv(f'{R}/data/sci/tides/tidal_by_year.csv'); q=T[(T.subset=='ccthr1.5')&(T.const=='M2')&(T.family=='pooled')&(T.window.astype(str).str.len()==4)].copy(); q['y']=q.year.astype(int); q=q.set_index('y')
print('(1) LFE M2 tidal modulation (strong LFEs, pooled over families):')
for a,b,nm in PER:
    s=q.loc[a:b]; w=1/s.a_se**2; m=(s.a*w).sum()/w.sum(); print(f'    {nm}: a = {m:.3f} +- {1/np.sqrt(w.sum()):.3f}  (years {", ".join(f"{v:.2f}" for v in s.a)})')
# (2)
G=pd.read_csv(f'{R}/data/sci/gnss/q3_rolling_patch_rate.csv',parse_dates=['mid']); G['y']=G.mid.dt.year+G.mid.dt.dayofyear/365.25
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]; Ls=L[L['cc/thr']>=1.5]
r=Ls[Ls.year.between(2016,2019)].shape[0]/4/(Ls[Ls.year.between(2011,2015)].shape[0]/5)
def gd(a0,a1,b0,b1): return G[(G.y>=b0)&(G.y<b1+1)].slip_rate_anom_mm_yr.mean()-G[(G.y>=a0)&(G.y<a1+1)].slip_rate_anom_mm_yr.mean()
obs=gd(2011,2015,2016,2019); alt=[gd(a,a+4,a+5,a+8) for a in (2011.0+k/2 for k in range(-4,12)) if abs(a-2011)>1.5 and a+8<=2026]
sd=np.std(alt)
print(f'(2) strong-LFE rate 2016-19 / 2011-15 = {r:.2f} -> predicted slip-rate change = -{1-r:.2f} x long-term patch rate V')
print(f'    GNSS observed change {obs:+.1f} mm/yr; empirical sd of other 4-vs-5-yr differences {sd:.1f} mm/yr (n {len(alt)})')
for V in (10,20,30,40): print(f'      V = {V} mm/yr -> predicted {-(1-r)*V:+.1f} mm/yr; observed - predicted = {(obs+(1-r)*V)/sd:+.1f} sd; zero change = {obs/sd:+.1f} sd')
# (3)
E=pd.read_csv(f'{R}/data/cascades/episodes.csv',parse_dates=['t0']); E['y']=E.t0.dt.year+E.t0.dt.dayofyear/365.25
F=LC.families(); kx=111.2*np.cos(np.radians(40.06)); st=np.radians(293); F['along']=(F.lon-F.lon.mean())*kx*np.sin(st)+(F.lat-F.lat.mean())*111.2*np.cos(st)
E['lead_along']=E.first_fam.map(F.along); E['sig']=E.p_perm<0.05
print('(3) network LFE episodes (>= 6 families, onsets within 6 h):')
rows=[]
for a,b,nm in PER:
    s=E[(E.y>=a)&(E.y<b+1)]; n=b-a+1
    rows.append(dict(period=nm,episodes_per_yr=len(s)/n,median_families=s.n_fam.median(),median_dur_h=s.dur_h.median(),median_events=s.n_events.median(),
        frac_propagating=s.sig.mean(),median_speed_km_d=s[s.sig].speed_km_per_day.median(),lead_from_west_end=(s.lead_along<-4).mean(),lead_from_east_end=(s.lead_along>4).mean()))
print(pd.DataFrame(rows).round(2).to_string(index=False))
from scipy.stats import mannwhitneyu
a_=E[(E.y>=2011)&(E.y<2016)]; b_=E[(E.y>=2016)&(E.y<2020)]
for c in ('n_fam','dur_h','n_events'): print(f'    {c}: Mann-Whitney P {mannwhitneyu(a_[c],b_[c]).pvalue:.3f}')
print('    speed (propagating): P %.3f'%mannwhitneyu(a_[a_.sig].speed_km_per_day,b_[b_.sig].speed_km_per_day).pvalue)
