"""User's clusters next to the deep LFE patch (atlas selection 2026-11-30, data/sci/user_clusters_lfe/events.csv): how do they relate to
the Shelly LFE families? (1) geometry: groups, distance to the nearest LFE family, depth relative to the Bloch et al. (2023) slab surfaces
t (top of the low-velocity layer) and m (slab Moho); (2) timing: LFE activity (Shelly v2 catalogue 2008-2026) in the days before/after each
earthquake relative to its own +-60 d background, against random days (random-date null test). Exploratory."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC, paperfig as P
O=f'{R}/data/sci/user_clusters_lfe'
E=pd.read_csv(f'{O}/events.csv',parse_dates=['date']); F=LC.families()
kx=111.2*np.cos(np.radians(40.08)); ky=111.2
def xyz(lat,lon,z): return np.c_[(np.asarray(lon)+123.7)*kx,(np.asarray(lat)-40.08)*ky,np.asarray(z)]
I=LC.bloch_grid()
for k in 'tm': E[f'z_{k}']=[float(I[k]((a,b))) for a,b in zip(E.lat,E.lon)]
from scipy.cluster.hierarchy import fcluster, linkage
Z=linkage(xyz(E.lat,E.lon,E.dep),'single'); E['grp']=fcluster(Z,4.0,'distance')
D=np.linalg.norm(xyz(E.lat,E.lon,E.dep)[:,None,:]-xyz(F.lat,F.lon,F.depth_km)[None],axis=2); E['nearest_lfe']=F.index[D.argmin(1)]; E['d3_km']=D.min(1)
Dh=np.linalg.norm(xyz(E.lat,E.lon,0*E.dep)[:,None,:2]-xyz(F.lat,F.lon,0*F.depth_km)[None,:,:2],axis=2); E['dh_km']=Dh.min(1)
G=E.groupby('grp').agg(n=('id','size'),fams=('fam',lambda v:','.join(sorted(set(v.dropna())))),lat=('lat','median'),lon=('lon','median'),dep=('dep','median'),
    z_t=('z_t','median'),z_m=('z_m','median'),d3=('d3_km','median'),dh=('dh_km','median'),lfe=('nearest_lfe',lambda v:v.mode()[0]),t0=('date','min'),t1=('date','max'))
G['below_t_km']=G.dep-G.z_t; G['above_m_km']=G.z_m-G.dep
print(G.round(2).to_string())
print('LFE families: depth %.1f-%.1f km; t %.1f-%.1f; m %.1f-%.1f'%(F.depth_km.min(),F.depth_km.max(),F.z_t.min(),F.z_t.max(),F.z_m.min(),F.z_m.max()))
# timing
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
L['day']=pd.to_datetime(dict(year=L.year,month=L.month,day=L.day)); cnt=L.groupby('day').size()
days=pd.date_range('2008-01-01',L.day.max())   # catalogue ends 2026-06-30: background only inside it; cnt=cnt.reindex(days,fill_value=0).astype(float)
def ratio(d,w=3):
    i=days.get_loc(d); bg=np.r_[cnt.values[max(0,i-60):i-5],cnt.values[i+6:i+61]]; m=np.median(bg) if len(bg) else np.nan
    if not m>0: return np.nan,np.nan
    return cnt.values[max(0,i-w):i].mean()/m, cnt.values[i:i+w].mean()/m
E[['lfe_before','lfe_after']]=[ratio(d) if d<=L.day.max()-pd.Timedelta(days=20) else (np.nan,np.nan) for d in E.date]
rng=np.random.default_rng(0); Ev=E[E.date<=L.day.max()-pd.Timedelta(days=20)]
obs_b,obs_a=np.nanmedian(Ev.lfe_before),np.nanmedian(Ev.lfe_after); nb,na=[],[]
for _ in range(2000):   # same number of days, each drawn at random within +-1 yr of a real event
    dd=[d+pd.Timedelta(days=int(rng.integers(-365,366))) for d in Ev.date]; dd=[min(max(x,days[70]),days[-70]) for x in dd]
    r=np.array([ratio(pd.Timestamp(x.date())) for x in dd]); nb.append(np.nanmedian(r[:,0])); na.append(np.nanmedian(r[:,1]))
nb,na=np.array(nb),np.array(na)
print(f'LFE rate (all families) in the 3 d BEFORE the earthquakes / own background: median {obs_b:.2f}; random-date null 95 % [{np.percentile(nb,2.5):.2f}, {np.percentile(nb,97.5):.2f}], P(>=obs) {np.mean(nb>=obs_b):.3f}')
print(f'LFE rate in the 3 d AFTER: median {obs_a:.2f}; null [{np.percentile(na,2.5):.2f}, {np.percentile(na,97.5):.2f}], P(>=obs) {np.mean(na>=obs_a):.3f}')
print(E[['id','fam','date','mag','dep','grp','nearest_lfe','d3_km','lfe_before','lfe_after']].round(2).sort_values('date').to_string(index=False))
E.to_csv(f'{O}/events_annotated.csv',index=False); G.to_csv(f'{O}/groups.csv')
# figure
P.style(); col=plt.cm.tab10
fig=plt.figure(figsize=(7.5,7.8)); gs=fig.add_gridspec(3,2,height_ratios=[1.25,1,0.8],hspace=0.4,wspace=0.25)
lc=L.groupby('idnum').size()
def lfes(ax,xc,yc):
    ax.scatter(F[xc],F[yc],s=8+np.sqrt(lc.reindex(F.index).fillna(0).values)/3,marker='o',facecolor='0.85',edgecolor='0.35',lw=0.5,zorder=1,label='LFE families (size ~ number of LFEs)')
gl=sorted(E.grp.unique())
ax=fig.add_subplot(gs[0,:]); lfes(ax,'lon','lat')
for k,gg in enumerate(gl):
    q=E[E.grp==gg]; ax.scatter(q.lon,q.lat,s=16,color=col(k%10),edgecolor='k',lw=0.3,zorder=3,label=f'group {gg}: {len(q)} events, {q.dep.median():.0f} km')
ax.set_aspect(1/np.cos(np.radians(40.1))); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); ax.legend(fontsize=5.5,loc='upper right',ncol=2,frameon=True)
ax.set_title('a  Your selection (coloured groups) and the 27 LFE families (grey)',loc='left',fontsize=8)
ax.set_xlim(-124.0,-123.45); ax.set_ylim(39.98,40.2)
for j,(xc,lab) in enumerate((('lon','Longitude'),('lat','Latitude'))):
    ax=fig.add_subplot(gs[1,j]); lfes(ax,xc,'depth_km')
    for k,gg in enumerate(gl):
        q=E[E.grp==gg]; ax.scatter(q[xc],q.dep,s=16,color=col(k%10),edgecolor='k',lw=0.3,zorder=3)
    xs=np.linspace(*((-124.0,-123.45) if xc=='lon' else (39.98,40.2)),60)
    for kk,ls in (('t','-'),('m','--')):
        zz=[float(I[kk]((40.08,x))) if xc=='lon' else float(I[kk]((x,-123.75))) for x in xs]; ax.plot(xs,zz,color='k',lw=0.8,ls=ls,label=f'Bloch {kk}')
    ax.set_ylim(34,12); ax.set_xlabel(lab); ax.set_ylabel('Depth (km)'); ax.legend(fontsize=5.5,loc='lower left',frameon=False)
    if xc=='lon': ax.set_xlim(-124.0,-123.45)
    ax.set_title(('b  East–west section (slab lines at 40.08 N)' if xc=='lon' else 'c  North–south section (slab lines at 123.75 W)'),loc='left',fontsize=7.5)
ax=fig.add_subplot(gs[2,:]); w=cnt.rolling(30,center=True).mean(); ax.plot(days,w,color='0.4',lw=0.7,label='LFEs per day (30-d mean, all families)')
for k,gg in enumerate(gl):
    q=E[E.grp==gg]; ax.vlines(q.date,0,w.max()*0.25,color=col(k%10),lw=1)
ax.set_ylabel('LFEs per day'); ax.set_xlim(pd.Timestamp('2008-01-01'),pd.Timestamp('2026-12-31')); ax.legend(fontsize=6,frameon=False,loc='upper left')
for t,lb in (('2021-12-20','doublet'),('2022-12-20','M6.4'),('2024-12-05','M7.0')): ax.axvline(pd.Timestamp(t),color='r',lw=0.6,ls=':'); ax.text(pd.Timestamp(t),w.max()*0.95,lb,color='r',fontsize=6)
ax.set_title('d  LFE activity through time; ticks = your earthquakes (coloured by group)',loc='left',fontsize=7.5)
fig.savefig(f'{R}/figures/user_clusters_lfe.png',dpi=220,bbox_inches='tight')
