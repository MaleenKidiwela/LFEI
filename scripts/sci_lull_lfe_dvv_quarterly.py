"""Quarterly (3-month) LFE-coda dv/v per family x channel (same model as sci_decline_famchan.py: levels per bin + annual sin/cos, pair
differences, cc weights, Huber), to look at the 2016-19 lull at better than yearly resolution. Output data/sci/user_clusters_lfe/famchan_quarterly.csv"""
import glob, os, re, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_decline_famchan as Dm
from dvv_cwire import epoch_s
def fam_job(F):
    p=pd.read_parquet(f'data/dvv/fam{F}_cwire_pairs.parquet'); m=pd.read_csv(f'data/dvv/fam{F}_cwire_channels.csv')
    p=p[p.chan.isin(set(m[m.median_cc_ref>=0.4].chan))&(p.cc>=0.2)]
    s=pd.read_csv(f'data/dvv/fam{F}_cwire_stacks.csv'); t=pd.to_datetime(s.t,format='mixed')
    key=np.full(s['stack'].max()+1,-1); frac=np.zeros(s['stack'].max()+1)
    key[s['stack'].values]=(t.dt.year*4+(t.dt.month-1)//3).values; frac[s['stack'].values]=(epoch_s(t)-Dm.Y0)/(365.25*86400)
    out=[]
    for c,q in p.groupby('chan'):
        if len(q)<300: continue
        r=Dm.fit_one(q.reset_index(drop=True),key,frac).rename(columns={'year':'qkey'}); out.append(r.assign(fam=F,chan=c))
    return pd.concat(out) if out else None
if __name__=='__main__':
    fams=sorted(int(re.search(r'fam(\d+)_cwire',f).group(1)) for f in glob.glob('data/dvv/fam*_cwire_pairs.parquet'))
    with Pool(4) as pool: res=pool.map(fam_job,fams)
    Q=pd.concat([r for r in res if r is not None],ignore_index=True); Q['t']=Q.qkey//4+(Q.qkey%4)/4+0.125
    Q.to_csv('data/sci/user_clusters_lfe/famchan_quarterly.csv',index=False); print(len(Q),Q.fam.nunique(),Q.chan.nunique())
