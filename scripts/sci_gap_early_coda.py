"""Is a coda dv/v change across the 2024 M7.0 detectable for paths from (a) gap families (< 124.80 W) and (b) creeping-zone families
(40.27-40.345 N, 124.645-124.455 W)? Same estimator as sci_gap_dvv refit (robust line delay = a + 10 b t over the window, dv/v = -b, cc >= 0.6,
snr >= 3, >= 6 windows spanning >= 8 s; pairs sep < 100 m, 2-4 Hz, tau 5), but windows defined per path relative to S:
  E = S+4..S+16 s (early coda, most sensitive near the source), M = S+16..S+30 s, plus L = the existing common late window (rows c8).
Statistic per zone and post-M7 delay window: median over families of the family median dv/v (pairs: first event before, second after).
Noise: random-date null test with creeping-zone families at quake-free dates 2011-2021 (for the gap zone with the same number of families).
Also the coda sensitivity inside each zone for E and L (3-D diffusion kernel, l* 30 km) to turn apparent limits into local limits."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g
SC='/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad'
D=f'{R}/data/sci/repeater_coda_all'
C=g.load_cat(); fam=C.fixed_90.values
A=C[C.fixed_90>=0].groupby('fixed_90').agg(lon=('Longitude','median'),lat=('Latitude','median'))
zone=pd.Series(np.where(A.lon<-124.80,'gap',np.where((A.lon>=-124.645)&(A.lon<=-124.455)&A.lat.between(40.27,40.345),'creep','x')),index=A.index)
P=pd.read_parquet(f'{D}/pairs_fit.parquet',columns=['i','j','sep','band','tau']); P=P[(P.band=='2-4')&(P.tau==5.0)].drop_duplicates(['i','j'])
P=P[(P.sep<100)&(fam[P.i]>=0)&(fam[P.i]==fam[P.j])].copy(); P['fam']=fam[P.i]; P['zone']=P.fam.map(zone); P=P[P.fam.isin(A.index[A.lat.between(40.15,40.6)&A.lon.between(-125.4,-124.3)])]; P['zone']=P.zone.fillna('other')
W=pq.read_table(f'{D}/windows.parquet',filters=[('band','=','2-4')],columns=['i','j','sta','t','tl','delay_ms','cc','snr']).to_pandas()
W=W.merge(P[['i','j']],on=['i','j']); W=W[~W.sta.isin(g.INST)]
Q=g.sh.load_comcat(); qt=Q.yr.values.astype(float); qm=Q.mag.values; o=np.argsort(qt); qt,qm=qt[o],qm[o]
def contaminated(ev,tmax):
    t0=C.ty.values[ev]; m0=C.Magnitude.values[ev]; lo=np.searchsorted(qt,t0+3.0/86400/365.25); hi=np.searchsorted(qt,t0+(tmax+5)/86400/365.25)
    return np.array([(qm[a:b]>=mm-1.0).any() for a,b,mm in zip(lo,hi,m0)])
rows=[]
for wname,(a,b) in {'E':(4,16)}.items():
    q0=W[(W.tl>=a)&(W.tl<=b)&(W.cc>=g.CC_MIN)&(W.snr>=g.SNR_MIN)&np.isfinite(W.delay_ms)]
    for (i,j,st),q in q0.groupby(['i','j','sta']):
        if len(q)<6 or np.ptp(q.t.values)<8: continue
        Gm=np.c_[np.ones(len(q)),10.0*q.t.values]; w0=np.clip(q.cc.values**2/(1-q.cc.values**2+0.01),0,50)
        m,r,s_,wr=g.robust(Gm,q.delay_ms.values,w0); sw=np.sqrt(wr)
        try: cov=np.linalg.inv((Gm*sw[:,None]).T@(Gm*sw[:,None]))
        except np.linalg.LinAlgError: continue
        s2=np.sum(wr*r**2)/max(1,len(q)-2)
        rows.append(dict(i=i,j=j,sta=st,win=wname,dvv=-m[1],se=np.sqrt(s2*cov[1,1]),tS=float((q.t-q.tl).iloc[0]),tmax=float(q.t.max())))
    print('window',wname,'rows',sum(r_['win']==wname for r_ in rows),flush=True)
X=pd.DataFrame(rows).merge(P[['i','j','sep','fam','zone']],on=['i','j'])
X['contam']=contaminated(X.i.values,X.tmax.values)|contaminated(X.j.values,X.tmax.values)
X['kmr_bad']=(X.sta=='NC.KMR')&((C.ty.values[X.i]>2025.58)|(C.ty.values[X.j]>2025.58))
L=pd.read_parquet(f'{g.O}/rows_fixed_90_primary.parquet'); L=L[(L['var']=='c8')]; L['zone']=L.fam.map(zone); L=L[L.zone.isin(['gap','creep','x'])]
L=L.rename(columns={'dvv_se':'se'}); L['win']='L'
X=pd.concat([X,L[['i','j','sta','win','dvv','se','tS','sep','fam','zone','contam','kmr_bad']]],ignore_index=True)
X=X[~X.contam&~X.kmr_bad&np.isfinite(X.dvv)].copy(); X['ti']=C.ty.values[X.i]; X['tj']=C.ty.values[X.j]
X.to_parquet(f'{R}/data/sci/gap_dvv/early_coda_rows.parquet'); print(X.groupby(['win','zone']).agg(rows=('dvv','size'),fams=('fam','nunique'),stas=('sta','nunique')))
