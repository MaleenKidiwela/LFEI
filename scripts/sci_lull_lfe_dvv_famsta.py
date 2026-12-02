"""LFE-coda dv/v during the 2016-19 lull by family and by station (user: 'depends which families and stations'). Input
data/sci/decline/famchan_yearly.csv (per family x channel yearly level, annual cycle removed). Per family-channel: D = mean(2016-19) -
mean(2011-15) (all 9 years required); error from the scatter of yearly levels about the two period means. Selections declared before
looking: families nearest the earthquake band (5) vs the rest; stations within 20 km of the LFE centroid vs farther; borehole vs surface.
Null: the same estimator for shifted period pairs that avoid 2016-19 (2009-12 vs 2013-15 ... ) -> how often a selection's median is this far from 0."""
import sys, numpy as np, pandas as pd
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC
Y=pd.read_csv(f'{R}/data/sci/decline/famchan_yearly.csv'); W=Y.pivot_table(index=['fam','chan'],columns='year',values='x_pct')
F=LC.families(); kx=111.2*np.cos(np.radians(40.08)); ky=111.2
U=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/events_annotated.csv'); U=U[U.grp.isin([2,3])]
dband=pd.Series(np.sqrt(((F.lon.values[:,None]-U.lon.values[None])*kx)**2+((F.lat.values[:,None]-U.lat.values[None])*ky)**2+(F.depth_km.values[:,None]-U.dep.values[None])**2).min(1),index=F.index)
near_fams=set(dband.nsmallest(5).index)
st=LC.stations() if hasattr(LC,'stations') else None
def per(a,b,c,d):
    A=W.loc[:,a:b]; B=W.loc[:,c:d]; ok=A.notna().all(1)&B.notna().all(1)
    D=(B.mean(1)-A.mean(1))[ok]; s=np.sqrt(((A.sub(A.mean(1),axis=0)**2).sum(1)+(B.sub(B.mean(1),axis=0)**2).sum(1))/(A.shape[1]+B.shape[1]-2))[ok]
    se=s*np.sqrt(1/A.shape[1]+1/B.shape[1]); return pd.DataFrame({'D':D,'se':se})
X=per(2011,2015,2016,2019).reset_index()
X['sta']=X.chan.str.split('.').str[:2].str.join('.'); X['bh']=X.chan.str.startswith('PB.')
lfec=F[['lat','lon']].mean()
if st is not None:
    X['dist']=[np.hypot((st.loc[s,'lon']-lfec.lon)*kx,(st.loc[s,'lat']-lfec.lat)*ky) if s in st.index else np.nan for s in X.sta]
X['near_fam']=X.fam.isin(near_fams)
print('family-channel series with all 2011-19 years:',len(X),'| families',X.fam.nunique(),'| stations',X.sta.nunique())
print('5 families nearest the earthquake band:',sorted(near_fams),'distances %.1f-%.1f km'%(dband.nsmallest(5).min(),dband.nsmallest(5).max()))
sel={'all':X.index==X.index,'5 families nearest band':X.near_fam,'other families':~X.near_fam,'stations < 20 km':X.dist<20,'stations >= 20 km':X.dist>=20,
     'boreholes':X.bh,'surface':~X.bh,'nearest families x stations < 20 km':X.near_fam&(X.dist<20)}
nulls=[per(a,a+3,a+4,a+7) for a in (2009,2010)]+[per(2009,2011,2012,2015),per(2008,2011,2012,2015)]
rng=np.random.default_rng(0)
for k,m in sel.items():
    q=X[m]; bs=[np.median(rng.choice(q.D.values,len(q))) for _ in range(3000)] if len(q)>2 else [np.nan]
    nm=[]
    for N in nulls:
        Nn=N.reset_index(); Nn['sta']=Nn.chan.str.split('.').str[:2].str.join('.'); Nn['bh']=Nn.chan.str.startswith('PB.'); Nn['near_fam']=Nn.fam.isin(near_fams)
        Nn['dist']=Nn.sta.map(X.drop_duplicates('sta').set_index('sta').dist)
        mm={'all':Nn.index==Nn.index,'5 families nearest band':Nn.near_fam,'other families':~Nn.near_fam,'stations < 20 km':Nn.dist<20,'stations >= 20 km':Nn.dist>=20,'boreholes':Nn.bh,'surface':~Nn.bh,'nearest families x stations < 20 km':Nn.near_fam&(Nn.dist<20)}[k]
        if mm.sum()>2: nm.append(Nn[mm].D.median())
    print(f'{k:38s} n {len(q):4d}  median D {q.D.median():+.4f} % [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]  negative {int((q.D<0).sum())}/{len(q)}  z-median {np.median(q.D/q.se):+.2f} | other-period medians {np.round(nm,4).tolist()}')
S=X.groupby('sta').agg(D=('D','median'),n=('D','size'),dist=('dist','first')).sort_values('dist'); print('per station (median over families):'); print(S.round(4).to_string())
Fm=X.groupby('fam').D.median().to_frame().join(dband.rename('d_band')).sort_values('d_band'); print('per family (median over channels):'); print(Fm.round(4).T.to_string())
X.to_csv(f'{R}/data/sci/user_clusters_lfe/lfe_dvv_lull_famchan.csv',index=False)
