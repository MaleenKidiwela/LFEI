"""Quarterly LFE-coda dv/v around the 2016-19 lull (data/sci/user_clusters_lfe/famchan_quarterly.csv). Series = family x channel at the
10 stations covering 2011-19, each relative to its own 2011-15 mean; medians over series with 90 % bootstrap; step scan: mean after minus
mean before for every break date 2011-2020 (2010-2021.9 window) on the median curve, compared with the LFE (2016.0) and earthquake (2015.75)
turn-down dates."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import paperfig as P
P.style(); rng=np.random.default_rng(0)
Q=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/famchan_quarterly.csv'); X=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/lfe_dvv_lull_famchan.csv')
Q=Q[Q.chan.isin(X.chan.unique())&(Q.t>=2009)&(Q.t<2022)]
W=Q.pivot_table(index=['fam','chan'],columns='t',values='x_pct'); base=W.loc[:,2011:2015.99]
ok=base.notna().sum(1)>=12; W=W[ok].sub(base[ok].mean(1),axis=0); idx=W.index.to_frame(index=False); ts=W.columns.values
near=[3,8,11,19,26]
sels=[('all series',np.ones(len(W),bool),'k'),('5 LFE families nearest the band',idx.fam.isin(near).values,'#C0392B'),('boreholes',idx.chan.str.startswith('PB.').values,'#E69F00'),('station KMR',idx.chan.str.startswith('NC.KMR').values,'#0072B2')]
def curve(m):
    V=W.values[m]; med=np.nanmedian(V,0); B=np.array([np.nanmedian(V[rng.integers(0,len(V),len(V))],0) for _ in range(400)]); return med,np.nanpercentile(B,5,0),np.nanpercentile(B,95,0)
fig,axs=plt.subplots(3,1,figsize=(7.5,7.6),gridspec_kw=dict(height_ratios=[1.2,1.1,0.8],hspace=0.4))
ax=axs[0]
for nm,m,c in sels:
    med,lo,hi=curve(m); ax.fill_between(ts,lo,hi,color=c,alpha=0.12,lw=0); ax.plot(ts,med,'-',color=c,lw=1.2,label=f'{nm} ({m.sum()} series)')
ax.set_ylim(-0.08,0.08); ax.set_ylabel('LFE-coda dv/v (%)\nrelative to 2011–15'); ax.legend(fontsize=6,ncol=2,loc='lower left',frameon=False)
ax.set_title('a  Quarterly LFE-coda dv/v (annual cycle removed), medians over family × channel series; bands 90 % bootstrap',loc='left',fontsize=7.5)
ax=axs[1]; cols={8:'#C0392B',19:'#7B241C',26:'#E74C3C',3:'#F1948A',11:'#922B21'}
for f in (8,19,26):
    m=(idx.fam==f).values; med,lo,hi=curve(m); ax.fill_between(ts,lo,hi,color=cols[f],alpha=0.12,lw=0); ax.plot(ts,med,'-',color=cols[f],lw=1.2,label=f'LFE family {f} ({m.sum()} channels)')
ax.set_ylim(-0.12,0.12); ax.set_ylabel('dv/v (%)'); ax.legend(fontsize=6,ncol=3,loc='lower left',frameon=False)
ax.set_title('b  The three well-sampled families nearest the band (3 and 11 have 1–2 stacks per year)',loc='left',fontsize=7.5)
for a in axs[:2]:
    a.axvspan(2015.75,2020.0,color='#E69F00',alpha=0.1); a.axhline(0,color='0.5',lw=0.5,ls=':'); a.set_xlim(2009,2022)
    for x in (2015.75,2016.0): a.axvline(x,color='0.3',lw=0.6,ls='--')
ax=axs[2]
for nm,m,c in sels[:3]:
    med,_,_=curve(m); s=pd.Series(med,index=ts).loc[2010:2021.99]; br=np.arange(2011.0,2020.76,0.25); D=[]
    for b in br:
        a_=s.loc[max(2010,b-4):b-0.01]; c_=s.loc[b:min(2021.99,b+4)]; D.append(c_.mean()-a_.mean())
    ax.plot(br,D,'-o',ms=2.5,color=c,lw=1,label=nm)
ax.axvline(2016.0,color='0.3',lw=0.6,ls='--'); ax.axvline(2015.75,color='0.3',lw=0.6,ls='--'); ax.axhline(0,color='0.5',lw=0.5,ls=':')
ax.set_xlim(2009,2022); ax.set_xlabel('Break date'); ax.set_ylabel('4 yr after minus\n4 yr before (%)'); ax.legend(fontsize=6,frameon=False,loc='upper left')
ax.set_title('c  Step scan: is the change at the LFE/earthquake turn-down (dashed, 2015.75–2016.0) unusual among all break dates?',loc='left',fontsize=7.5)
fig.savefig(f'{R}/figures/lull_lfe_dvv_quarterly.png',dpi=220,bbox_inches='tight')
for nm,m,c in sels[:3]:
    med,_,_=curve(m); s=pd.Series(med,index=ts).loc[2010:2021.99]; br=np.arange(2011.0,2020.76,0.25)
    D=np.array([s.loc[b:min(2021.99,b+4)].mean()-s.loc[max(2010,b-4):b-0.01].mean() for b in br]); k=np.argmin(np.abs(br-2016.0))
    print(f'{nm}: step at 2016.0 {D[k]:+.4f} %; rank among {len(br)} break dates (most negative = 1): {int((D<D[k]).sum())+1}; most negative at {br[D.argmin()]:.2f} ({D.min():+.4f})')
for f in (8,19,26):
    m=(idx.fam==f).values; med,_,_=curve(m); s=pd.Series(med,index=ts); print(f'family {f}: mean 2016-19 minus 2011-15 {s.loc[2016:2019.99].mean()-s.loc[2011:2015.99].mean():+.4f} %')
