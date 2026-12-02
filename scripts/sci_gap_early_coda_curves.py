# dv/v(t) after the M7.0 per side, relative to before the M7.0, from all pairs: spanning pairs give v(t2) - 0, post-post pairs give
# v(t2) - v(t1); v at log-spaced nodes in days after the M7.0, linear in log time, light smoothing; family bootstrap band.
import sys, numpy as np, pandas as pd
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g
X=pd.read_parquet(f'{R}/data/sci/gap_dvv/early_coda_rows.parquet'); X=X[X.win=='E']
C=g.load_cat(); C=C[C.fixed_90>=0]; A=C.groupby('fixed_90').agg(lon=('Longitude','median'))
X['side']=np.where(X.fam.map(A.lon)<-124.70,'gap','creep')
Q=X[(X.tj>g.T7+2*g.DAY)&((X.ti<g.T7)|(X.ti>g.T7+2*g.DAY))&(X.tj>X.ti)]
Pp=Q.groupby(['fam','i','j']).agg(dvv=('dvv','median'),nsta=('sta','nunique'),ti=('ti','first'),tj=('tj','first'),side=('side','first')).reset_index()
Pp=Pp[Pp.nsta>=5]; Pp['span']=Pp.ti<g.T7; Pp['d1']=np.where(Pp.span,np.nan,(Pp.ti-g.T7)*365.25); Pp['d2']=(Pp.tj-g.T7)*365.25
Pp=Pp[Pp.span|(np.log10(Pp.d2/Pp.d1)>0.05)]
N=np.array([2,5,10,20,50,100,200,400,750.]); L=np.log10(N)
def row(d):
    l=np.clip(np.log10(d),L[0],L[-1]); k=np.clip(np.searchsorted(L,l)-1,0,len(L)-2); w=(l-L[k])/(L[k+1]-L[k]); r=np.zeros((len(d),len(N))); r[np.arange(len(d)),k]=1-w; r[np.arange(len(d)),k+1]+=w; return r
def solve(q,lam=0.02):
    G=row(q.d2.values); pp=~q.span.values; G[pp]-=row(q.d1.values[pp]); d=q.dvv.values; w=np.ones(len(d))
    D=np.zeros((len(N)-2,len(N))); 
    for k in range(len(N)-2): D[k,k:k+3]=[1,-2,1]
    for _ in range(6):
        Aa=np.vstack([G*w[:,None],D/lam]); b=np.r_[d*w,np.zeros(len(N)-2)]; v=np.linalg.lstsq(Aa,b,rcond=None)[0]
        r=(d-G@v)/0.05; w=np.sqrt(np.minimum(1,1.5/np.maximum(np.abs(r),1e-9)))
    return v
out={}
rng=np.random.default_rng(0)
for sd in ('gap','creep'):
    q=Pp[Pp.side==sd]; v=solve(q); fams=q.fam.unique(); B=[]
    for _ in range(300): fb=rng.choice(fams,len(fams)); B.append(solve(pd.concat([q[q.fam==f] for f in fb])))
    B=np.array(B); out[sd]=(v,np.percentile(B,5,0),np.percentile(B,95,0))
    print(sd,'spanning pairs',int(q.span.sum()),'post-post',int((~q.span).sum()),'families',q.fam.nunique())
    print('  days',N.astype(int).tolist()); print('  dv/v',np.round(v,3).tolist()); print('  5%',np.round(out[sd][1],3).tolist()); print('  95%',np.round(out[sd][2],3).tolist())
np.savez(f'{R}/data/sci/gap_dvv/early_coda_curves_split12470.npz',N=N,**{k+'_'+n:a for k,(v,l,u) in out.items() for n,a in (('v',v),('lo',l),('hi',u))})
Pp.to_csv(f'{R}/data/sci/gap_dvv/early_coda_curve_pairs.csv',index=False)
