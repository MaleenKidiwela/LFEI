"""2016-19 lull in the 27x27 LFE source/receiver dv/v separation (data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks:
common.csv C(t), source_series.csv S_F(t), receiver_series.csv R_S(t); 60-d bins, S+3..S+7 s, aligned on S). D = mean(2016-19) - mean(2011-15)
(full years, seasonal cancels); null: same statistic for every other 4-yr window vs the preceding 5 yr, start years 2009-2012 and 2017-2018
(windows not overlapping the lull or the quakes are few, so all shifted windows are shown)."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import paperfig as P
Dd=f'{R}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks'
C=pd.read_csv(f'{Dd}/common.csv',parse_dates=['date']); S=pd.read_csv(f'{Dd}/source_series.csv',parse_dates=['date']); Rr=pd.read_csv(f'{Dd}/receiver_series.csv',parse_dates=['date'])
for X in (C,S,Rr): X['t']=X.date.dt.year+X.date.dt.dayofyear/365.25
def D(series,t,a0,a1,b0,b1): return np.nanmean(series[(t>=b0)&(t<b1+1)])-np.nanmean(series[(t>=a0)&(t<a1+1)])
lull=lambda s,t: D(s,t,2011,2015,2016,2019)
shifts=[(a,a+4,a+5,a+8) for a in range(2008,2014)]          # comparisons ending by 2021 (before the doublet)
cv=C.C.values; ct=C.t.values; obs=lull(cv,ct); nul=[D(cv,ct,*w) for w in shifts]
print('COMMON: 2016-19 minus 2011-15 %+.4f %%; shifted windows %s'%(obs,np.round(nul,4).tolist()))
fams=[c for c in S.columns if c not in ('date','t')]; near=['03','08','19','26']
F=pd.DataFrame({f:dict(D=lull(S[f].values,S.t.values),null_sd=np.std([D(S[f].values,S.t.values,*w) for w in shifts]),null=[D(S[f].values,S.t.values,*w) for w in shifts]) for f in fams}).T
F['z']=F.D.astype(float)/F.null_sd.astype(float)
print('SOURCE terms: median D %+.4f %%; %d of %d negative; |z|>2: %d; nearest-band families %s'%(F.D.astype(float).median(),(F.D.astype(float)<0).sum(),len(F),(F.z.abs()>2).sum(),{f:(round(float(F.loc[f,'D']),4),round(float(F.loc[f,'z']),1)) for f in near}))
sts=[c for c in Rr.columns if c not in ('date','t')]
G=pd.Series({s:lull(Rr[s].values,Rr.t.values) for s in sts}).dropna(); print('RECEIVER terms (stations with data in both periods):',G.round(4).to_dict())
P.style(); fig,axs=plt.subplots(3,1,figsize=(7.5,7.2),gridspec_kw=dict(height_ratios=[1,1.2,0.9],hspace=0.4))
ax=axs[0]; ax.fill_between(ct,cv-C.C_err_mc,cv+C.C_err_mc,color='0.8'); ax.plot(ct,cv,'k-',lw=1.2)
ax.set_title(f'a  Common term (all families × stations): 2016–19 minus 2011–15 = {obs:+.3f} %; other windows {min(nul):+.3f} to {max(nul):+.3f} %',loc='left',fontsize=7.5)
ax=axs[1]
for f in fams: ax.plot(S.t,S[f],color='0.75',lw=0.5)
for f,c in zip(near,('#C0392B','#7B241C','#E74C3C','#F1948A')): ax.plot(S.t,S[f],color=c,lw=1.3,label=f'family {f} (near the band)')
ax.plot(S.t,S[fams].median(1),'k-',lw=1.5,label='median of 25 families'); ax.legend(fontsize=6,ncol=3,loc='lower left',frameon=False); ax.set_ylim(-0.2,0.2)
ax.set_title(f'b  Source (deep) term per LFE family: lull change median {F.D.astype(float).median():+.3f} %, {int((F.z.abs()>2).sum())} of 25 families |z| > 2',loc='left',fontsize=7.5)
for a in axs[:2]:
    a.axvspan(2015.75,2020,color='#E69F00',alpha=0.12); a.axhline(0,color='0.5',lw=0.5,ls=':'); a.set_xlim(2008,2026.5); a.set_ylabel('dv/v (%)')
    for q in (2021.97,2022.97,2024.93): a.axvline(q,color='r',lw=0.5,ls=':')
ax=axs[2]; o=F.sort_values('D'); xs=np.arange(len(o))
for i,(f,r) in enumerate(o.iterrows()): ax.scatter([i]*len(r.null),r.null,s=6,c='0.7',zorder=1)
ax.scatter(xs,o.D.astype(float),s=22,c=['#C0392B' if f in near else 'k' for f in o.index],zorder=3)
ax.set_xticks(xs); ax.set_xticklabels(o.index,fontsize=6); ax.axhline(0,color='0.5',lw=0.5,ls=':'); ax.set_xlabel('LFE family'); ax.set_ylabel('change (%)')
ax.set_title('c  Each family: lull change (dots; red = near the band) vs the same change for shifted windows (grey)',loc='left',fontsize=7.5)
fig.savefig(f'{R}/figures/lull_srcrcv.png',dpi=220,bbox_inches='tight')
