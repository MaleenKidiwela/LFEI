"""Thorough look at the earthquakes beside the LFE patch vs the Shelly v2 LFEs (user 2026-11-30, follow-up to sci_user_clusters_lfe.py).
Uses ALL catalogue events (repeater-search catalogue, M >= 1.5) in the band defined by the user's selection (within 3 km horizontally of a
selected group-2/3 event, 15-26 km), not only the 45 selected. Tests:
 A completeness per period (max-curvature Mc, counts M >= 2.0 by year);
 B per-event LFE activity of the NEAREST LFE family (and network) in windows 1/3/7/30 d before and after, relative to that family's own
   +-90 d background; one event per 10 d per group (clusters counted once); random-date null test (each event shifted 30-365 d, same family);
 C reverse: band earthquake rate on LFE-episode days (nearest family daily count >= max(5, 3x its 90-d running median)) vs other days;
   null by circularly shifting each family's episode series (keeps episode clustering);
 D yearly band earthquake rate (M >= 2.0) vs yearly LFE count; band events in the 30 d after the doublet, M6.4, M7.0."""
import sys, numpy as np, pandas as pd
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g, sci_lfe_phases_common as LC
O=f'{R}/data/sci/user_clusters_lfe'; rng=np.random.default_rng(0)
U=pd.read_csv(f'{O}/events_annotated.csv'); U=U[U.grp.isin([2,3])]
F=LC.families(); kx=111.2*np.cos(np.radians(40.08)); ky=111.2
C=g.load_cat(); C=C[(C.depth>=15)&(C.depth<=26)].copy()
dh=np.sqrt(((C.Longitude.values[:,None]-U.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-U.lat.values[None])*ky)**2)
C=C[dh.min(1)<=3.0].copy(); C['day']=pd.to_datetime(C.Time).dt.normalize() if 'Time' in C else None
C['day']=pd.to_datetime(C.Time.astype(str).str[:10])
D3=np.sqrt(((C.Longitude.values[:,None]-F.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-F.lat.values[None])*ky)**2+(C.depth.values[:,None]-F.depth_km.values[None])**2)
C['nf']=F.index[D3.argmin(1)]; C['dnf']=D3.min(1); C['grp']=np.where(C.depth<20.5,'shallow cluster (~19 km)','band (~22.5 km)')
print('A. band catalogue: %d events, M %.1f-%.1f; by group'%(len(C),C.Magnitude.min(),C.Magnitude.max()),C.grp.value_counts().to_dict())
def mc(m): h,e=np.histogram(m,bins=np.arange(1.45,4.0,0.1)); return e[h.argmax()]+0.05
box=g.load_cat(); box=box[(box.Longitude>-124.0)&(box.Longitude<-123.45)&(box.Latitude>39.98)&(box.Latitude<40.2)&(box.depth>14)&(box.depth<35)]
for a,b in ((2008,2014),(2014,2019),(2019,2027)):
    q=box[(box.ty>=a)&(box.ty<b)]; print(f'   LFE-area box {a}-{b-1}: {len(q)} events, Mc ~{mc(q.Magnitude):.2f}, M>=2.0 per yr {np.sum(q.Magnitude>=2.0)/(b-a):.1f}')
y=C.groupby(C.ty.astype(int)); print('   band events per year (all / M>=2.0):',{k:(len(v),int((v.Magnitude>=2).sum())) for k,v in y})
# LFE daily counts per family
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
L['day']=pd.to_datetime(dict(year=L.year,month=L.month,day=L.day)); days=pd.date_range('2008-01-01',L.day.max()); T=len(days)
M=L.groupby(['idnum','day']).size().unstack(0).reindex(days).fillna(0); M['all']=M.sum(1); A=M.values; col={c:i for i,c in enumerate(M.columns)}
cs=np.vstack([np.zeros(A.shape[1]),np.cumsum(A,0)])
def win(i,a,b,c): a=max(0,i+a); b=min(T,i+b); return (cs[b,c]-cs[a,c])/max(1,b-a)
def ratio(i,c,w,side):
    bg=(win(i,-90,-w-1,c)*(90-w-1)+win(i,w+1,90,c)*(90-w-1))/(2*(90-w-1))
    v=win(i,-w,0,c) if side=='before' else win(i,0,w,c)
    return v/bg if bg>0 else np.nan
C=C[(C.day>=days[100])&(C.day<=days[-100])].sort_values('day')
keep=[]; last={}
for k,r in C.iterrows():
    if r.grp in last and (r.day-last[r.grp]).days<10: continue
    keep.append(k); last[r.grp]=r.day
Cd=C.loc[keep]; idx=np.array([days.get_loc(d) for d in Cd.day]); fc=np.array([col[f] for f in Cd.nf])
print(f'B. {len(Cd)} independent events (one per 10 d per group), median distance to nearest LFE family {Cd.dnf.median():.1f} km')
res=[]
for w in (1,3,7,30):
    for side in ('before','after'):
        for tgt in ('nearest family','network'):
            cc=fc if tgt=='nearest family' else np.full(len(idx),col['all'])
            obs=np.nanmedian([ratio(i,c,w,side) for i,c in zip(idx,cc)]); nul=[]
            for _ in range(1000):
                sh=rng.integers(30,366,len(idx))*rng.choice([-1,1],len(idx)); ii=np.clip(idx+sh,100,T-100)
                nul.append(np.nanmedian([ratio(i,c,w,side) for i,c in zip(ii,cc)]))
            nul=np.array(nul); res.append(dict(window_d=w,side=side,lfe=tgt,obs=obs,null_lo=np.percentile(nul,2.5),null_hi=np.percentile(nul,97.5),P_high=np.mean(nul>=obs)))
Rb=pd.DataFrame(res); print(Rb.round(3).to_string(index=False))
# C: episodes
eps={}
for f in F.index:
    x=M[f].values; med=pd.Series(x).rolling(90,center=True,min_periods=30).median().values; eps[f]=(x>=np.maximum(5,3*med))
Ci=np.array([days.get_loc(d) for d in C.day]); cf=C.nf.values
def epirate(shift=None):
    inn=out=0; din=dout=0
    for f in F.index:
        e=eps[f] if shift is None else np.roll(eps[f],shift[f]); m=cf==f
        if not m.any(): continue
        hit=e[Ci[m]]; inn+=hit.sum(); out+=(~hit).sum(); din+=e.sum(); dout+=(~e).sum()
    return (inn/din)/(out/dout) if out>0 else np.nan, inn
rr,nin=epirate(); nul=[epirate({f:int(rng.integers(60,T-60)) for f in F.index})[0] for _ in range(2000)]
print(f'C. band earthquakes on LFE-episode days of their nearest family: {nin} of {len(C)}; rate ratio episode/other {rr:.2f}; circular-shift null 95 % [{np.percentile(nul,2.5):.2f}, {np.percentile(nul,97.5):.2f}], P(>=obs) {np.mean(np.array(nul)>=rr):.3f}')
print('   episode-day fraction (nearest families):',{int(f):round(float(eps[f].mean()),3) for f in pd.Series(cf).value_counts().index[:5]})
# D
yr=pd.DataFrame({'eq_M2':C[C.Magnitude>=2].groupby(C.ty.astype(int)).size(),'lfe':L.groupby('year').size()}).fillna(0).loc[2009:2025]
from scipy.stats import spearmanr
print('D. yearly band M>=2 count vs LFE count 2009-2025: Spearman %.2f (P %.2f)'%spearmanr(yr.eq_M2,yr.lfe)); print(yr.T.to_string())
for nm,t in (('doublet','2021-12-20'),('M6.4','2022-12-20'),('M7.0','2024-12-05')):
    t=pd.Timestamp(t); n_after=((C.day>t)&(C.day<=t+pd.Timedelta(days=30))).sum(); rate=len(C[(C.day<t)&(C.day>=t-pd.Timedelta(days=730))])/730*30
    i=days.get_loc(t); print(f'   {nm}: band events in 30 d after {n_after} (expected {rate:.2f} from the 2 yr before); LFEs 30 d after / 90 d before: {win(i,0,30,col["all"])/win(i,-90,0,col["all"]):.2f}')
Rb.to_csv(f'{O}/timing_tests.csv',index=False); C.to_csv(f'{O}/band_catalogue.csv',index=False)
