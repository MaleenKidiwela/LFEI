"""Deep (source-side) term per LFE family vs time as an image (families on y, west to east; time on x), from the 27x27 separation
(srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks), bins without measurements of that family blanked (measurement files
swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv), with the 2016-19 lull and the LFE/earthquake turn-down marked."""
import glob, re, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import paperfig as P
D=f'{R}/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks'
S=pd.read_csv(f'{D}/source_series.csv',parse_dates=['date']).set_index('date'); T=pd.read_csv(f'{D}/source_terms.csv',dtype={'fam':str}).set_index('fam')
cnt={}
for f in glob.glob(f'{R}/data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALLv2_tau3-7_*.csv'):
    m=re.search(r'shelly(\d+)_',f); fam=m.group(1); q=pd.read_csv(f,parse_dates=['date'],usecols=['date','dvv_joint_pct'])
    q=q[np.isfinite(q.dvv_joint_pct)]; cnt.setdefault(fam,pd.Series(0,index=S.index)); cnt[fam]=cnt[fam].add(q.set_index('date').dvv_joint_pct.notna().astype(int).reindex(S.index).fillna(0),fill_value=0)
fams=[f for f in T.sort_values('lon').index if f in S.columns]
V=np.array([np.where(cnt.get(f,pd.Series(0,index=S.index)).reindex(S.index).fillna(0).values>=1,S[f].values,np.nan) for f in fams])
t=S.index.year+S.index.dayofyear/365.25
P.style(); fig,ax=plt.subplots(figsize=(7.5,5.0))
im=ax.pcolormesh(np.r_[t,t[-1]+60/365.25],np.arange(len(fams)+1),V,cmap='RdBu_r',vmin=-0.1,vmax=0.1,shading='flat')
ax.set_yticks(np.arange(len(fams))+0.5); ax.set_yticklabels([f'{f} ({T.loc[f,"lon"]:.3f}, {T.loc[f,"depth"]:.0f} km)' for f in fams],fontsize=5.5)
for f in ('03','08','19','26'):
    if f in fams: ax.get_yticklabels()[fams.index(f)].set_color('#C0392B')
ax.axvspan(2015.75,2020.0,ymin=0,ymax=1,facecolor='none',edgecolor='k',lw=1.0,ls='--')
for q in (2021.97,2022.97,2024.93): ax.axvline(q,color='k',lw=0.6,ls=':')
ax.text(2017.9,len(fams)+0.3,'2016–19 lull',ha='center',fontsize=7); ax.set_ylim(0,len(fams)+1.2); ax.set_xlim(2008,2026.6)
ax.set_xlabel('Year'); ax.set_ylabel('LFE family (longitude, depth), west at bottom; red labels = nearest your earthquake band')
cb=fig.colorbar(im,ax=ax,pad=0.01); cb.set_label('deep (source-side) dv/v term (%)\nblue = slower, red = faster',fontsize=7)
ax.set_title('Deep term of each LFE family through time (27 × 27 separation, S+3–7 s, 60-d bins; white = no measurements)',loc='left',fontsize=7.5)
fig.savefig(f'{R}/figures/srcrcv_heatmap_lull.png',dpi=220,bbox_inches='tight')
print({f:int((cnt.get(f,pd.Series(0)).loc['2011':'2015']>=1).sum()) for f in ('03','08','19','26')})
