"""The LFE-coda dv/v result itself (pooled CWIRE curves, data/dvv/pool/*_curve.csv, scripts/dvv_cwire_pool.py) around the 2016-19 lull:
all channels covering 2011-2019, thin = each channel (relative to its own 2011-15 mean), thick = median; per channel 2016-19 minus 2011-15
(full calendar years, so the annual cycle cancels) against the same difference for the other 4-yr-vs-earlier windows."""
import glob, re, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import paperfig as P
P.style(); rows=[]
for f in sorted(glob.glob(f'{R}/data/dvv/pool/*_curve.csv')):
    ch=re.sub(r'_curve.csv','',f.split('/')[-1]); c=pd.read_csv(f,parse_dates=['t']); c['t']=c.t.dt.year+c.t.dt.dayofyear/365.25
    if c.t.min()>2011.0 or c.t.max()<2020.0: continue
    c=c[(c.t>=2009)&(c.t<2021.9)]; b=c[(c.t>=2011)&(c.t<2016)].dvv_pct.mean(); rows.append(c.assign(chan=ch,rel=c.dvv_pct-b))
C=pd.concat(rows); chans=C.chan.unique(); print(len(chans),'channels:',sorted(set(x.split('.')[0]+'.'+x.split('.')[1] for x in chans)))
grid=np.arange(2009.0,2021.9,1/24)
M=np.array([np.interp(grid,q.t,q.rel,left=np.nan,right=np.nan) for _,q in C.groupby('chan')])
bh=np.array([c.startswith('PB.') for c,_ in C.groupby('chan')])
def yr(q,a,b): return q[(q.t>=a)&(q.t<b+1)].dvv_pct.mean()
D=pd.Series({c:yr(q,2016,2019)-yr(q,2011,2015) for c,q in C.groupby('chan')})
alt={f'{a}-{a+4} -> {a+5}-{a+8}':pd.Series({c:yr(q,a+5,a+8)-yr(q,a,a+4) for c,q in C.groupby('chan')}) for a in (2009,2010)}
alt['2009-11 -> 2012-15']=pd.Series({c:yr(q,2012,2015)-yr(q,2009,2011) for c,q in C.groupby('chan')})
print('2016-19 minus 2011-15: median %+.4f %% (%d of %d channels negative); boreholes %+.4f, surface %+.4f'%(D.median(),(D<0).sum(),len(D),D[bh].median(),D[~bh].median()))
for k,v in alt.items(): print('   other windows',k,'median %+.4f (%d of %d negative)'%(v.median(),(v<0).sum(),len(v)))
fig,axs=plt.subplots(2,1,figsize=(7.5,5.6),sharex=True,gridspec_kw=dict(hspace=0.25))
for ax,m,nm,c in ((axs[0],bh,'PB boreholes','#E69F00'),(axs[1],~bh,'surface stations','#0072B2')):
    for row in M[m]: ax.plot(grid,row,color=c,lw=0.4,alpha=0.35)
    ax.plot(grid,np.nanmedian(M[m],0),color='k',lw=1.6,label=f'median of {m.sum()} {nm} channels')
    ax.axvspan(2015.75,2020.0,color='#E69F00',alpha=0.1); ax.axhline(0,color='0.5',lw=0.5,ls=':'); ax.set_ylim(-0.12,0.12)
    for x,l in ((2010.03,'2010 M6.5'),(2014.19,'2014 M6.8')): ax.axvline(x,color='r',lw=0.5,ls=':')
    ax.set_ylabel('LFE-coda dv/v (%)\nrel. to 2011–15'); ax.legend(fontsize=6.5,loc='lower left',frameon=False)
    ax.set_title(f'{"ab"[int(not m[0]) if False else (0 if nm.startswith("PB") else 1)]}  {nm}: 2016–19 minus 2011–15 = {D[m].median():+.3f} % (median; {(D[m]<0).sum()} of {m.sum()} negative)',loc='left',fontsize=7.5)
axs[1].set_xlim(2009,2022); axs[1].set_xlabel('Year')
fig.savefig(f'{R}/figures/lull_lfe_pool.png',dpi=220,bbox_inches='tight')
