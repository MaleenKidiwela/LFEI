"""Figure: LFE-coda dv/v during the 2016-19 lull by family and station (data/sci/decline/famchan_yearly.csv;
data/sci/user_clusters_lfe/lfe_dvv_lull_famchan.csv from sci_lull_lfe_dvv_famsta.py)."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC, paperfig as P
P.style(); rng=np.random.default_rng(0)
Y=pd.read_csv(f'{R}/data/sci/decline/famchan_yearly.csv'); X=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/lfe_dvv_lull_famchan.csv')
F=LC.families(); st=LC.stations(); U=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/events_annotated.csv'); U=U[U.grp.isin([2,3])]
near={3,8,11,19,26}; keep=set(zip(X.fam,X.chan))
W=Y[[ (f,c) in keep for f,c in zip(Y.fam,Y.chan)]].pivot_table(index=['fam','chan'],columns='year',values='x_pct').loc[:,2009:2021]
W=W.sub(W.loc[:,2011:2015].mean(1),axis=0)                       # each series relative to its own 2011-15 mean
idx=W.index.to_frame(index=False); idx['sta']=idx.chan.str.split('.').str[:2].str.join('.')
fig=plt.figure(figsize=(7.5,7.6)); gs=fig.add_gridspec(3,2,height_ratios=[1.1,1,1],hspace=0.45,wspace=0.3)
# (a) map
ax=fig.add_subplot(gs[0,0]); S=X.groupby('sta').D.median(); s=st.loc[S.index]
ax.scatter(F.lon,F.lat,s=10,c='0.7',label='LFE families'); ax.scatter(F.loc[list(near)].lon,F.loc[list(near)].lat,s=18,facecolor='none',edgecolor='k',lw=0.8,label='5 nearest the band')
ax.scatter(U.lon,U.lat,s=6,c='#009E73',label='your earthquakes')
sc=ax.scatter(s.lon,s.lat,c=S.values,cmap='RdBu',vmin=-0.03,vmax=0.03,marker='^',s=60,edgecolor='k',lw=0.5,label='stations 2011-19 (colour = change)')
for k,r in s.iterrows(): ax.text(r.lon+0.02,r.lat,k.split('.')[1],fontsize=5.5)
ax.set_aspect(1/np.cos(np.radians(40.3))); ax.set_ylim(39.75,40.55); ax.legend(fontsize=5,loc='lower left',frameon=True,ncol=2,bbox_to_anchor=(0,-0.02)); ax.tick_params(labelsize=6)
cb=fig.colorbar(sc,ax=ax,shrink=0.8,pad=0.01); cb.set_label('2016–19 minus 2011–15 (%)',fontsize=6)
ax.set_title('a  The only 10 stations covering 2011–19',loc='left',fontsize=7.5)
# (b) per family vs distance to band
ax=fig.add_subplot(gs[0,1]); Fm=X.groupby('fam').agg(D=('D','median'),n=('D','size'))
dband=pd.Series(np.sqrt(((F.lon.values[:,None]-U.lon.values[None])*111.2*np.cos(np.radians(40.08)))**2+((F.lat.values[:,None]-U.lat.values[None])*111.2)**2+(F.depth_km.values[:,None]-U.dep.values[None])**2).min(1),index=F.index)
for f,r in Fm.iterrows():
    q=X[X.fam==f].D.values; bs=[np.median(rng.choice(q,len(q))) for _ in range(500)]; lo,hi=np.percentile(bs,[2.5,97.5])
    ax.errorbar(dband[f],r.D,yerr=[[r.D-lo],[hi-r.D]],fmt='o',ms=3,color='#C0392B' if f in near else '0.3',lw=0.7)
ax.axhline(0,color='0.5',lw=0.5,ls=':'); ax.set_xlabel('LFE family distance to your earthquake band (km)'); ax.set_ylabel('2016–19 minus 2011–15 (%)')
ax.set_title('b  Each LFE family (median over stations, 95 %)',loc='left',fontsize=7.5)
# (c) yearly series per selection
ax=fig.add_subplot(gs[1,:]); yrs=W.columns.values
sels=[('all 493 series',np.ones(len(W),bool),'k'),('5 families nearest the band',idx.fam.isin(near).values,'#C0392B'),('station KMR (17 km)',(idx.sta=='NC.KMR').values,'#0072B2'),('boreholes',idx.chan.str.startswith('PB.').values,'#E69F00')]
for nm,m,c in sels:
    V=W.values[m]; med=np.nanmedian(V,0); B=np.array([np.nanmedian(V[rng.integers(0,len(V),len(V))],0) for _ in range(500)])
    ax.fill_between(yrs,*np.nanpercentile(B,[5,95],0),color=c,alpha=0.12,lw=0); ax.plot(yrs,med,'-o',color=c,ms=3,lw=1.2,label=f'{nm} ({m.sum()})')
ax.axvspan(2015.5,2019.5,color='#E69F00',alpha=0.1); ax.axhline(0,color='0.5',lw=0.5,ls=':'); ax.set_xlim(2008.5,2021.5); ax.set_ylim(-0.06,0.06)
ax.set_ylabel('LFE-coda dv/v (%)\nrelative to 2011–15'); ax.legend(fontsize=6,ncol=2,loc='lower left',frameon=False)
ax.set_title('c  Yearly LFE-coda dv/v (annual cycle removed); shaded = the 2016–19 lull; bands = 90 % bootstrap over series',loc='left',fontsize=7.5)
# (d) lull vs other period pairs
ax=fig.add_subplot(gs[2,:])
def per(a,b,c,d):
    A=W.loc[:,a:b]; Bb=W.loc[:,c:d]; ok=A.notna().all(1)&Bb.notna().all(1); return (Bb.mean(1)-A.mean(1))[ok]
pairs=[((2009,2012),(2013,2016)),((2010,2013),(2014,2017)),((2009,2011),(2012,2015)),((2012,2015),(2016,2019)),((2011,2015),(2016,2019))]
for k,(a,b) in enumerate(pairs):
    for j,(nm,m,c) in enumerate(sels):
        d=per(*a,*b)[m] if len(per(*a,*b))==len(m) else per(*a,*b)
        d=per(*a,*b).reindex(W.index)[m].dropna(); bs=[np.median(rng.choice(d.values,len(d))) for _ in range(500)]
        x=k+(j-1.5)*0.15; ax.errorbar(x,np.median(d),yerr=[[np.median(d)-np.percentile(bs,2.5)],[np.percentile(bs,97.5)-np.median(d)]],fmt='o',ms=3.5,color=c,lw=0.8)
ax.set_xticks(range(len(pairs))); ax.set_xticklabels([f'{a[0]}–{a[1]} → {b[0]}–{b[1]}' for a,b in pairs],fontsize=6.5); ax.axhline(0,color='0.5',lw=0.5,ls=':')
ax.axvspan(2.5,4.5,color='#E69F00',alpha=0.1); ax.set_ylabel('change between periods (%)')
ax.set_title('d  The lull comparisons (shaded) against comparisons of other periods (same colours as c)',loc='left',fontsize=7.5)
fig.savefig(f'{R}/figures/lull_lfe_dvv.png',dpi=220,bbox_inches='tight')
