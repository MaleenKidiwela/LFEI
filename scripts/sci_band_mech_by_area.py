"""Do the focal mechanisms of the earthquakes beside the LFE patch change with position? P, B, T axes from strike/dip/rake (nodal plane 1),
Frohlich-type classes from axis plunges (normal: P plunge >= 60; strike-slip: B plunge >= 60; reverse: T plunge >= 50; else oblique);
areas along the band; T-axis azimuth (horizontal extension direction) per area. Figure figures/band_mech_by_area.png."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC, paperfig as P
M=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/band_mechanisms.csv',parse_dates=['time']).drop(columns=['P_az','T_az'])
Mf=pd.read_csv(f'{R}/data/sci/eq_above/focal_mechanisms.csv'); M=M.merge(Mf[['id','lat','lon','strike1','dip1','rake1']],on='id')
def axes(s,d,r):
    s,d,r=np.radians([s,d,r])
    n=np.array([-np.sin(d)*np.sin(s),np.sin(d)*np.cos(s),-np.cos(d)])                       # N,E,Down (Aki & Richards)
    u=np.array([np.cos(r)*np.cos(s)+np.sin(r)*np.cos(d)*np.sin(s),np.cos(r)*np.sin(s)-np.sin(r)*np.cos(d)*np.cos(s),-np.sin(r)*np.sin(d)])
    T=(n+u)/np.sqrt(2); Pp=(n-u)/np.sqrt(2); B=np.cross(n,u)
    def ap(v):
        if v[2]<0: v=-v
        return (np.degrees(np.arctan2(v[1],v[0]))%360, np.degrees(np.arcsin(np.clip(v[2],-1,1))))
    return ap(Pp),ap(T),ap(B)
rows=[]
for r in M.itertuples():
    (pa,pp),(ta,tp),(ba,bp)=axes(r.strike1,r.dip1,r.rake1)
    cls='normal' if pp>=60 else 'strike-slip' if bp>=60 else 'reverse' if tp>=50 else 'oblique'
    rows.append(dict(P_az=pa,P_pl=pp,T_az=ta,T_pl=tp,B_pl=bp,cls=cls))
M=pd.concat([M,pd.DataFrame(rows)],axis=1)
F=LC.families(); lat0,lon0=F.lat.mean(),F.lon.mean(); kx=111.2*np.cos(np.radians(lat0)); s=np.radians(293)
M['along']=(M.lon-lon0)*kx*np.sin(s)+(M.lat-lat0)*111.2*np.cos(s)
M['area']=np.select([M.depth<20.5,M.along<12,M.along<17],['cluster ~19 km (40.04 N 123.78 W)','band, near LFEs (along < 12 km)','band, middle (12-17 km)'],'band, NW end (> 17 km)')
def circmean_axial(a): a=np.radians(2*np.asarray(a)); return (np.degrees(np.arctan2(np.sin(a).mean(),np.cos(a).mean()))/2)%180, np.hypot(np.sin(a).mean(),np.cos(a).mean())
out=[]
for ar,q in M.groupby('area'):
    tt,Rt=circmean_axial(q[q.T_pl<45].T_az); pp,Rp=circmean_axial(q[q.P_pl<45].P_az)
    c=q.cls.value_counts(normalize=True)
    out.append(dict(area=ar,n=len(q),normal=c.get('normal',0),strike_slip=c.get('strike-slip',0),oblique=c.get('oblique',0),reverse=c.get('reverse',0),
                    T_az_mean=tt,T_R=Rt,median_P_plunge=q.P_pl.median(),depth=q.depth.median(),along=q.along.median()))
O=pd.DataFrame(out).sort_values('along'); print(O.round(2).to_string(index=False))
from scipy.stats import chi2_contingency
ct=pd.crosstab(M.area,M.cls); print(ct); print('chi2 test of class vs area: P %.3f'%chi2_contingency(ct)[1])
# permutation test: normal fraction cluster vs band
rng=np.random.default_rng(0); isc=(M.depth<20.5).values; nm=(M.cls=='normal').values; obs=nm[isc].mean()-nm[~isc].mean()
nul=[(lambda p: nm[p].mean()-nm[~p].mean())(rng.permutation(isc)) for _ in range(5000)]; print('normal fraction cluster - band %+.2f, permutation P %.3f'%(obs,np.mean(np.abs(nul)>=abs(obs))))
M.to_csv(f'{R}/data/sci/user_clusters_lfe/band_mechanisms_axes.csv',index=False)
P.style(); fig,axs=plt.subplots(1,2,figsize=(7.5,3.4),gridspec_kw=dict(width_ratios=[1.3,1],wspace=0.3))
col={'normal':'#0072B2','strike-slip':'#D55E00','oblique':'#999999','reverse':'#009E73'}
ax=axs[0]; ax.scatter(F.lon,F.lat,s=14,facecolor='white',edgecolor='k',lw=0.6,label='LFE families',zorder=1)
for c,cc in col.items():
    q=M[M.cls==c]; ax.scatter(q.lon,q.lat,s=14,c=cc,edgecolor='k',lw=0.2,label=f'{c} ({len(q)})',zorder=2)
    if c=='normal':
        for r in q.itertuples(): ax.plot([r.lon-0.006*np.sin(np.radians(r.T_az)),r.lon+0.006*np.sin(np.radians(r.T_az))],[r.lat-0.0046*np.cos(np.radians(r.T_az)),r.lat+0.0046*np.cos(np.radians(r.T_az))],color=cc,lw=0.5,zorder=1)
ax.set_aspect(1/np.cos(np.radians(40.1))); ax.set_xlim(-123.95,-123.5); ax.set_ylim(40.0,40.18); ax.legend(fontsize=5.5,loc='lower left',frameon=True)
ax.set_title('a  Mechanism type (bars on normal events = T-axis, extension direction)',loc='left',fontsize=7.5)
ax=axs[1]; O2=O.set_index('area'); x=np.arange(len(O2)); b=np.zeros(len(O2))
for c in ('normal','strike_slip','oblique','reverse'):
    ax.bar(x,O2[c].values,bottom=b,color=col[c.replace('_','-')],label=c.replace('_','-')); b+=O2[c].values
ax.set_xticks(x); ax.set_xticklabels([f'{a.split(" (")[0]}\nn={n}' for a,n in zip(O2.index,O2.n)],fontsize=5.5); ax.set_ylabel('fraction of mechanisms')
ax.set_title('b  Mechanism types by area (west/NW to the right)',loc='left',fontsize=7.5); ax.legend(fontsize=5.5,frameon=False,loc='upper right',bbox_to_anchor=(1,1.0))
fig.savefig(f'{R}/figures/band_mech_by_area.png',dpi=220,bbox_inches='tight')
print('T-axis (extension) azimuth, events with T plunge < 45:')
for ar,q in M.groupby('area'):
    q=q[q.T_pl<45]; a,Rr=circmean_axial(q.T_az); print(f'   {ar}: n {len(q)}, mean T azimuth {a:.0f} deg (R {Rr:.2f}), T plunge median {q.T_pl.median():.0f}')
q=M[M.T_pl<45]; a,Rr=circmean_axial(q.T_az); print(f'   all: n {len(q)}, mean {a:.0f} (R {Rr:.2f})')
