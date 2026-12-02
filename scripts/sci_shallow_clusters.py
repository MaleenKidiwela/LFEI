"""Shallow (<= 13 km) earthquake clusters south of the LFE patch (user's atlas selection: 39.45-40.02 N, 123.85-123.10 W), 2008-2026:
(1) clusters by the Zaliapin & Ben-Zion (2013) nearest-neighbour distance (b 1, d_f 1.6, q 0.5; threshold from the 2-mode split),
    events >= Mc; per cluster size, duration, largest M, swarm vs mainshock-aftershock (share of events before the largest), radius, depth;
(2) trends: cluster starts per year, swarm share by period, starts after the large quakes (0-30 d, 30-365 d) vs random dates;
(3) LFE-coda dv/v (pooled per-station curves, data/dvv/pool) around cluster starts within 10 km of a station: mean 60 d after minus
    60 d before, vs the same at random dates (superposed epochs). Outputs data/sci/shallow_clusters/, figures/shallow_clusters.png."""
import sys, os, glob, re, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC, paperfig as P
O=f'{R}/data/sci/shallow_clusters'; os.makedirs(O,exist_ok=True); rng=np.random.default_rng(0)
A=pd.DataFrame(json.load(open(f'{R}/web/slip_atlas/data/catalog.json')),columns=['ty','lat','lon','dep','mag','id'])
Q=A[A.lat.between(39.45,40.02)&A.lon.between(-123.85,-123.10)&(A.dep<=13)].sort_values('ty').reset_index(drop=True)
h,e=np.histogram(Q.mag,np.arange(0.35,4.6,0.1)); Mc=round(e[h.argmax()]+0.05,2)
for a,b in ((2008,2013),(2014,2019),(2020,2026)): q=Q[(Q.ty>=a)&(Q.ty<b+1)]; hh,ee=np.histogram(q.mag,np.arange(0.35,4.6,0.1)); print(f'Mc {a}-{b}: {ee[hh.argmax()]+0.05:.2f} ({len(q)} events)')
Mc=1.0; Q=Q[Q.mag>=Mc].reset_index(drop=True); print('clustering uses all M >=',Mc,'->',len(Q),'events (rates over time use M >= 1.8)')
kx=111.2*np.cos(np.radians(39.75)); X=np.c_[Q.lon*kx,Q.lat*111.2]; t=Q.ty.values; m=Q.mag.values
par=np.full(len(Q),-1); eta=np.full(len(Q),np.inf); Tn=np.full(len(Q),np.nan); Rn=np.full(len(Q),np.nan)
for j in range(1,len(Q)):
    dt=t[j]-t[:j]; r=np.maximum(np.hypot(*(X[:j]-X[j]).T),0.1); ok=dt>0
    v=np.where(ok,dt*r**1.6*10**(-1.0*m[:j]),np.inf); i=np.argmin(v); par[j]=i; eta[j]=v[i]; Tn[j]=dt[i]*10**(-0.5*m[i]); Rn[j]=r[i]**1.6*10**(-0.5*m[i])
le=np.log10(eta[np.isfinite(eta)])
# 2-component 1-D Gaussian mixture by EM (no sklearn); threshold where the two weighted components are equal
w_=np.array([0.3,0.7]); mu=np.percentile(le,[15,70]); sg=np.array([le.std()/2]*2)
for _ in range(300):
    pdf=np.array([w_[k]*np.exp(-0.5*((le-mu[k])/sg[k])**2)/sg[k] for k in range(2)]); rr=pdf/pdf.sum(0)
    w_=rr.mean(1); mu=(rr*le).sum(1)/rr.sum(1); sg=np.sqrt((rr*(le-mu[:,None])**2).sum(1)/rr.sum(1))
grid=np.linspace(mu.min(),mu.max(),400); dd=[w_[k]*np.exp(-0.5*((grid-mu[k])/sg[k])**2)/sg[k] for k in range(2)]
eta0=grid[np.argmin(np.abs(dd[0]-dd[1]))]; print('log10 eta0 threshold %.2f (modes %.2f, %.2f; weights %.2f/%.2f)'%(eta0,*mu,*w_))
lab=np.arange(len(Q))
for j in range(1,len(Q)):
    if np.log10(eta[j])<eta0: lab[j]=lab[par[j]]
Q['cl']=lab; G=Q.groupby('cl')
C=G.agg(n=('id','size'),t0=('ty','min'),t1=('ty','max'),Mmax=('mag','max'),lat=('lat','median'),lon=('lon','median'),dep=('dep','median')).reset_index()
C['dur_d']=(C.t1-C.t0)*365.25
C['frac_before_max']=[ (lambda q: (q.ty<q.ty.values[q.mag.values.argmax()]).sum()/max(1,len(q)-1))(q) for _,q in G]
C['radius_km']=[np.median(np.hypot((q.lon-q.lon.median())*kx,(q.lat-q.lat.median())*111.2)) for _,q in G]
C=C[C.n>=3].copy(); C['type']=np.where((C.frac_before_max>=0.3)|(C.Mmax-C.cl.map(lambda c: np.sort(Q[Q.cl==c].mag.values)[-2])<0.5),'swarm-like','mainshock-aftershock')
print('clusters with >= 3 events:',len(C),C.type.value_counts().to_dict()); print('per year:',C.groupby(C.t0.astype(int)).size().to_dict()); C['n18']=C.cl.map(Q[Q.mag>=1.8].groupby('cl').size()).fillna(0)
for a,b in ((2008,2013),(2014,2019),(2020,2026)):
    q=C[(C.t0>=a)&(C.t0<b+1)]; print(f'  {a}-{b}: {len(q)/(min(b,2026.83)-a+1):.1f} clusters/yr, swarm-like {np.mean(q.type=="swarm-like"):.2f}, median n {q.n.median():.0f}, median depth {q.dep.median():.1f} km')
print('largest clusters:'); print(C.sort_values('n',ascending=False).head(12)[['t0','n','dur_d','Mmax','lat','lon','dep','radius_km','type']].round(3).to_string(index=False))
QK={'2010 M6.5':2010.027,'2014 M6.8':2014.188,'2021 doublet':2021.970,'2022 M6.4':2022.970,'2024 M7.0':2024.929}
def nstart(T,a,b): return ((C.t0>T+a/365.25)&(C.t0<=T+b/365.25)).sum()
print('cluster starts after the large quakes (observed vs random-date null 95 %):')
for k,T in QK.items():
    for a,b in ((0,30),(30,365)):
        o=nstart(T,a,b); nul=[nstart(x,a,b) for x in rng.uniform(2008.5,2025.8,3000)]; print(f'   {k} {a}-{b} d: {o}  (null median {np.median(nul):.0f}, 97.5 % {np.percentile(nul,97.5):.0f}, P {np.mean(np.array(nul)>=o):.3f})')
C.to_csv(f'{O}/clusters.csv',index=False); Q.to_csv(f'{O}/events.csv',index=False)
# (3) LFE dv/v superposed epochs
st=LC.stations(); curves={}
for f in glob.glob(f'{R}/data/dvv/pool/*_curve.csv'):
    ch=f.split('/')[-1].replace('_curve.csv',''); code='.'.join(ch.split('.')[:2])
    if code not in st.index: continue
    c=pd.read_csv(f,parse_dates=['t']); c['y']=c.t.dt.year+c.t.dt.dayofyear/365.25; curves[ch]=(code,c.y.values,c.dvv_pct.values)
def step(y,v,T,w=60/365.25):
    a=(y>=T-w)&(y<T); b=(y>=T)&(y<T+w)
    return v[b].mean()-v[a].mean() if a.sum()>=1 and b.sum()>=1 else np.nan
rows=[]
for ch,(code,y,v) in curves.items():
    d=np.hypot((C.lon-st.loc[code,'lon'])*kx,(C.lat-st.loc[code,'lat'])*111.2); near=C[(d<=10)&(C.t0>y.min()+0.2)&(C.t0<y.max()-0.2)]
    for r in near.itertuples(): rows.append(dict(ch=ch,sta=code,cl=r.cl,t0=r.t0,n=r.n,dist=float(np.hypot((r.lon-st.loc[code,'lon'])*kx,(r.lat-st.loc[code,'lat'])*111.2)),step=step(y,v,r.t0)))
S=pd.DataFrame(rows).dropna(); print('LFE dv/v at cluster starts within 10 km of a station: %d channel-cluster pairs, %d clusters, stations %s'%(len(S),S.cl.nunique(),sorted(S.sta.unique())))
def stat(S_): return S_.groupby('cl').step.median().median()
obs=stat(S); nul=[]
for _ in range(1000):
    Sr=S.copy(); Sr['step']=[step(curves[c][1],curves[c][2],rng.uniform(curves[c][1].min()+0.3,curves[c][1].max()-0.3)) for c in Sr.ch]; nul.append(stat(Sr.dropna()))
print('   median step (60 d after - before) over clusters %+.4f %%; random-date null 95 %% [%+.4f, %+.4f], P(|null|>=|obs|) %.3f'%(obs,*np.nanpercentile(nul,[2.5,97.5]),np.mean(np.abs(nul)>=abs(obs))))
big=S[S.n>=10]; print('   clusters >= 10 events: %d, median step %+.4f %%'%(big.cl.nunique(),big.groupby('cl').step.median().median() if len(big) else np.nan))
S.to_csv(f'{O}/lfe_dvv_steps.csv',index=False)
# figure
P.style(); fig=plt.figure(figsize=(7.5,7.4)); gs=fig.add_gridspec(3,2,height_ratios=[1.3,0.8,0.9],hspace=0.45,wspace=0.28)
ax=fig.add_subplot(gs[0,:]); cst=pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv'); [ax.plot(q.lon,q.lat,color='0.7',lw=0.5) for _,q in cst.groupby('seg')]
ax.scatter(Q.lon,Q.lat,s=2,c='0.75',lw=0)
sc=ax.scatter(C.lon,C.lat,s=6+3*C.n,c=C.t0,cmap='viridis',edgecolor='k',lw=0.3,marker='o',zorder=3)
ss=st[st.lat.between(39.45,40.15)&st.lon.between(-124.0,-123.05)]; ax.scatter(ss.lon,ss.lat,marker='^',s=22,c='w',edgecolor='k',lw=0.6,zorder=4)
for k,r in ss.iterrows(): ax.text(r.lon+0.008,r.lat+0.006,k.split('.')[1],fontsize=5)
F=LC.families(); ax.scatter(F.lon,F.lat,s=6,c='r',zorder=4,label='LFE families')
ax.set_xlim(-123.95,-123.08); ax.set_ylim(39.45,40.12); ax.set_aspect(1/np.cos(np.radians(39.8))); cb=fig.colorbar(sc,ax=ax,pad=0.01,shrink=0.8); cb.set_label('cluster start (year)',fontsize=7)
ax.set_title(f'a  {len(C)} shallow clusters (≥ 3 events, M ≥ {Mc}, depth ≤ 13 km; size ~ events); grey = all events; triangles = stations',loc='left',fontsize=7.5); ax.legend(fontsize=6,loc='lower left')
ax=fig.add_subplot(gs[1,:]); yrs=np.arange(2008,2027)
for ty,c in (('mainshock-aftershock','#0072B2'),('swarm-like','#D55E00')):
    q=C[C.type==ty]; ax.scatter(q.t0,q.dep,s=6+3*q.n,c=c,alpha=0.7,edgecolor='k',lw=0.3,label=ty)
for k,T in QK.items(): ax.axvline(T,color='r',lw=0.6,ls=':'); ax.text(T,0.3,k,fontsize=5,rotation=90,va='top',color='r')
ax.set_ylim(13,0); ax.set_xlim(2008,2026.9); ax.set_ylabel('depth (km)'); ax.legend(fontsize=6,ncol=2,loc='lower left',frameon=False)
ax.set_title('b  Clusters through time (size ~ events); dotted: large quakes',loc='left',fontsize=7.5)
ax=fig.add_subplot(gs[2,0]); ax.hist(nul,bins=30,color='0.7'); ax.axvline(obs,color='k',lw=1.5); ax.set_xlabel('median LFE-coda dv/v step at cluster starts (%)'); ax.set_ylabel('random dates')
ax.set_title('c  LFE dv/v at stations ≤ 10 km from a cluster',loc='left',fontsize=7.5)
ax=fig.add_subplot(gs[2,1]); ax.scatter(S.groupby('cl').n.first(),S.groupby('cl').step.median(),s=10,c='k'); ax.axhline(0,color='0.5',lw=0.5,ls=':'); ax.set_xscale('log')
ax.set_xlabel('events in cluster'); ax.set_ylabel('dv/v step (%)'); ax.set_title('d  Step vs cluster size',loc='left',fontsize=7.5)
fig.savefig(f'{R}/figures/shallow_clusters.png',dpi=220,bbox_inches='tight')
