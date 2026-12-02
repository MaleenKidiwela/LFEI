import numpy as np, pandas as pd
M=pd.read_csv('/home/seismic/LFE/data/sci/decline/monthly_bins.csv',parse_dates=['month']); M=M[np.isfinite(M.dvv_pct)]
M['yr']=M.month.dt.year; Y=M.groupby(['chan','yr']).agg(v=('dvv_pct','mean'),n=('dvv_pct','size')).reset_index(); Y=Y[Y.n>=8]
W=Y.pivot(index='chan',columns='yr',values='v')
def diff(a,b,c,d):
    x=W.loc[:,a:b].mean(1,skipna=True); y=W.loc[:,c:d].mean(1,skipna=True); ok=(W.loc[:,a:b].notna().sum(1)>=3)&(W.loc[:,c:d].notna().sum(1)>=3)
    return (y-x)[ok]
rng=np.random.default_rng(0)
d=diff(2011,2015,2016,2019); bs=[np.median(rng.choice(d.values,len(d))) for _ in range(4000)]
print('LFE-coda dv/v, 2016-19 minus 2011-15, per channel: median %+.4f %% [%+.4f, %+.4f], %d channels, %d negative'%(d.median(),*np.percentile(bs,[2.5,97.5]),len(d),(d<0).sum()))
bh=d[d.index.str.startswith('PB.')]; sf=d[~d.index.str.startswith('PB.')]
print('   boreholes %+.4f (%d), surface %+.4f (%d)'%(bh.median(),len(bh),sf.median(),len(sf)))
for (a,b,c,e) in ((2009,2012,2013,2016),(2010,2013,2014,2017),(2012,2015,2017,2020),(2016,2019,2020,2021)):
    x=diff(a,b,c,e); print(f'   comparison {a}-{b} -> {c}-{e}: median {x.median():+.4f} % ({len(x)} ch)')
