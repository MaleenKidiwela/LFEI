"""Long-term: does a station's LFE-coda dv/v decline (mean 2024-25 minus mean before 2021, full calendar years) scale with the shallow
seismicity near it (events <= 13 km within 15 km of the station, 2021-2025: count M >= 1.8 and summed moment)? Pooled curves data/dvv/pool."""
import sys, glob, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_lfe_phases_common as LC
st=LC.stations(); A=pd.DataFrame(json.load(open(f'{R}/web/slip_atlas/data/catalog.json')),columns=['ty','lat','lon','dep','mag','id']); A=A[A.dep<=13]
rows=[]
for f in glob.glob(f'{R}/data/dvv/pool/*_curve.csv'):
    ch=f.split('/')[-1].replace('_curve.csv',''); code='.'.join(ch.split('.')[:2])
    if code not in st.index: continue
    c=pd.read_csv(f,parse_dates=['t']); y=c.t.dt.year
    pre=c[(y>=max(2009,y.min()+1))&(y<=2020)]; post=c[(y>=2024)&(y<=2025)]
    if pre.t.dt.year.nunique()<2 or len(post)==0: continue
    rows.append(dict(ch=ch,sta=code,D=post.dvv_pct.mean()-pre.dvv_pct.mean(),pre_from=int(pre.t.dt.year.min())))
D=pd.DataFrame(rows).groupby('sta').agg(D=('D','median'),pre_from=('pre_from','min'))
kx=111.2*np.cos(np.radians(40.2))
for s in D.index:
    d=np.hypot((A.lon-st.loc[s,'lon'])*kx,(A.lat-st.loc[s,'lat'])*111.2); q=A[(d<=15)&(A.ty>=2021)&(A.ty<2026)]
    D.loc[s,'n_M1.8']=(q.mag>=1.8).sum(); D.loc[s,'logM0']=np.log10((10**(1.5*q.mag+9.1)).sum()+1)
    q0=A[(d<=15)&(A.ty>=2015)&(A.ty<2020)]; D.loc[s,'n_M1.8_2015_19']=(q0.mag>=1.8).sum()
D['change_n']=D['n_M1.8']-D['n_M1.8_2015_19']
print(D.sort_values('D').round(3).to_string())
for c in ('n_M1.8','logM0','change_n'):
    r,p=spearmanr(D[c],D.D); print(f'dv/v decline vs {c}: Spearman {r:+.2f} (P {p:.2f}), {len(D)} stations')
D.to_csv(f'{R}/data/sci/shallow_clusters/dvv_decline_vs_local_seismicity.csv')
