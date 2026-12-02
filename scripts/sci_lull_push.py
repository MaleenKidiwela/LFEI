"""Pushing the 2016-2019 lull (user 2026-11-30): (a) independent change-point dates for strong LFEs (cc/thr >= 1.5) and for earthquakes at
the user's spots (M >= 1.8) -> do both turn down and up at the same time? (b) LFE dip per family vs distance to the earthquake band;
(c) LFE episode recurrence vs episode size per period (slower loading should lengthen intervals); (d) GNSS rolling 2-yr LFE-patch slip-rate
anomaly (data/sci/gnss/q3_rolling_patch_rate.csv) by period."""
import sys, numpy as np, pandas as pd
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g, sci_lfe_phases_common as LC
rng=np.random.default_rng(0)
U=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/events_annotated.csv'); U=U[U.grp.isin([2,3])]; kx=111.2*np.cos(np.radians(40.08)); ky=111.2
C=g.load_cat(); d3=np.sqrt(((C.Longitude.values[:,None]-U.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-U.lat.values[None])*ky)**2+(C.depth.values[:,None]-U.dep.values[None])**2).min(1)
S=C[(d3<=1.5)&(C.Magnitude>=1.8)]
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
L['t']=L.year+(pd.to_datetime(dict(year=L.year,month=L.month,day=L.day)).dt.dayofyear-1)/365.25; Ls=L[L['cc/thr']>=1.5]
def two_break(t, a=2010.0, b=2021.9, grid=np.arange(2012.0,2021.01,0.25)):
    """piecewise-constant rate with 2 breaks (b1 < b2) on [a, b): max Poisson likelihood"""
    t=np.sort(t[(t>=a)&(t<b)]); best=(-np.inf,None)
    for b1 in grid:
        for b2 in grid[grid>=b1+1.0]:
            ll=0
            for lo,hi in ((a,b1),(b1,b2),(b2,b)):
                n=np.sum((t>=lo)&(t<hi)); ll+= n*np.log(max(n,1e-9)/(hi-lo))-n
            if ll>best[0]: best=(ll,(b1,b2))
    return best[1]
print('(a) best two change points, 2010-2021.9 (before the doublet; constant LFE network):')
bl=two_break(Ls.t.values); be=two_break(S.ty.values); print('    strong LFEs:',bl,'  earthquakes at spots:',be)
B=[]
for _ in range(200): B.append(two_break(np.sort(rng.choice(S.ty.values[(S.ty>=2010)&(S.ty<2021.9)],np.sum((S.ty>=2010)&(S.ty<2021.9))))))
B=np.array(B); print('    earthquake break dates, bootstrap 90 %%: down %.2f-%.2f, up %.2f-%.2f'%(*np.percentile(B[:,0],[5,95]),*np.percentile(B[:,1],[5,95])))
# (b) dip per family vs distance to the band
F=LC.families(); per=lambda a,b: Ls[(Ls.year>=a)&(Ls.year<=b)].groupby('idnum').size()/(b-a+1)
r=(per(2016,2019).reindex(F.index).fillna(0)/per(2011,2015).reindex(F.index)); ok=np.isfinite(r.values)&(per(2011,2015).reindex(F.index).values>=20)
dband=np.sqrt(((F.lon.values[:,None]-U.lon.values[None])*kx)**2+((F.lat.values[:,None]-U.lat.values[None])*ky)**2+(F.depth_km.values[:,None]-U.dep.values[None])**2).min(1)
from scipy.stats import spearmanr
print('(b) LFE 2016-19 / 2011-15 per family: median %.2f; vs distance to the earthquake band: Spearman %.2f (P %.2f); nearest 5 families %.2f, farthest 5 %.2f'%(
    np.median(r.values[ok]),*spearmanr(dband[ok],r.values[ok]),np.median(r.values[ok][np.argsort(dband[ok])[:5]]),np.median(r.values[ok][np.argsort(dband[ok])[-5:]])))
print('    families with >= 20 strong LFEs/yr in 2011-15: %d; lower in 2016-19: %d'%(ok.sum(),(r.values[ok]<1).sum()))
# (c) episodes: per family, daily counts; episode = run of days with >= max(5, 3x 90-d median); interval between episode starts and size
days=pd.date_range('2009-01-01','2021-12-01'); res=[]
Ld=pd.to_datetime(dict(year=Ls.year,month=Ls.month,day=Ls.day)); Mx=Ls.assign(day=Ld).groupby(['idnum','day']).size().unstack(0).reindex(days).fillna(0)
for f in Mx.columns:
    x=Mx[f].values; base=np.median(x[x>0]) if (x>0).any() else 0; on=x>=max(3,3*base)
    st=np.where(on&~np.r_[False,on[:-1]])[0]
    for k in range(1,len(st)):
        res.append(dict(f=f,yr=days[st[k]].year+days[st[k]].dayofyear/365.25,interval=(st[k]-st[k-1]),size=x[st[k]:st[k]+7].sum()))
E=pd.DataFrame(res); E['per']=pd.cut(E.yr,[2011,2016,2020,2021.9],labels=['2011-15','2016-19','2020-21'])
print('(c) LFE episodes (strong LFEs), medians per period:'); print(E.groupby('per',observed=True).agg(n=('f','size'),interval_d=('interval','median'),size=('size','median')).round(1).to_string())
# (d) GNSS
Gq=pd.read_csv(f'{R}/data/sci/gnss/q3_rolling_patch_rate.csv',parse_dates=['mid']); Gq['y']=Gq.mid.dt.year+Gq.mid.dt.dayofyear/365.25
for a,b in ((2011,2016),(2016,2020),(2020,2021.9)):
    q=Gq[(Gq.y>=a)&(Gq.y<b)]; print(f'(d) GNSS rolling 2-yr patch slip-rate anomaly, windows centred {a}-{b}: median {q.slip_rate_anom_mm_yr.median():+.1f} mm/yr (n {len(q)}, scatter {q.slip_rate_anom_mm_yr.std():.1f})')

from scipy.stats import binomtest
pf=E.groupby(['f','per'],observed=True).interval.median().unstack()
q=pf[['2011-15','2016-19']].dropna(); k=(q['2016-19']>q['2011-15']).sum()
print('    per family: episode interval longer in 2016-19 than 2011-15 in %d of %d families (sign test P %.3f); median ratio %.2f'%(k,len(q),binomtest(int(k),len(q)).pvalue,(q['2016-19']/q['2011-15']).median()))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, paperfig as P
P.style(); fig,axs=plt.subplots(3,1,figsize=(7.2,6.4),sharex=True,gridspec_kw=dict(hspace=0.25))
bins=np.arange(2009,2026.01,0.5)
ax=axs[0]; h,_=np.histogram(Ls.t,bins); ax.step(bins[:-1],h/0.5/1000,where='post',color='k',lw=1,label='strong LFEs (thousands per yr)')
ax2=ax.twinx(); he,_=np.histogram(S.ty,bins); ax2.bar(bins[:-1]+0.25,he/0.5,width=0.45,color='#009E73',alpha=0.6,label='earthquakes at your spots, M ≥ 1.8 (per yr)')
for x,c in ((bl[0],'k'),(bl[1],'k'),(be[0],'#009E73'),(be[1],'#009E73')): ax.axvline(x,color=c,ls='--',lw=0.8)
ax.set_ylabel('strong LFEs\n(thousands / yr)'); ax2.set_ylabel('earthquakes / yr'); h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,fontsize=6,loc='upper left',frameon=False)
ax.axvspan(2022.9,2026.5,color='0.9',zorder=0); ax.text(2023,0.2,'LFE network grows\n(not comparable)',fontsize=6,transform=ax.get_xaxis_transform())
ax.set_title(f'a  Change points (dashed): LFEs down {bl[0]:.2f}, up {bl[1]:.2f}; earthquakes down {be[0]:.2f}, up {be[1]:.2f}',loc='left',fontsize=7.5)
ax=axs[1]; ax.scatter(E.yr,E.interval,s=3,c='0.6',lw=0)
for (a,b),lab in zip(((2011,2016),(2016,2020),(2020,2021.9)),('2011-15','2016-19','2020-21')):
    q=E[(E.yr>=a)&(E.yr<b)]; ax.hlines(q.interval.median(),a,b,color='r',lw=2)
ax.set_yscale('log'); ax.set_ylabel('days between LFE\nepisodes (each family)'); ax.set_title('b  LFE episodes came less often in 2016–19 (21 of 21 families; median 1.7× longer)',loc='left',fontsize=7.5)
ax=axs[2]; ax.plot(Gq.y,Gq.slip_rate_anom_mm_yr,'k-',lw=1); ax.fill_between(Gq.y,Gq.slip_rate_anom_mm_yr-2*Gq.formal_sd*Gq.slip_rate_anom_mm_yr/Gq.Pdot_MP_per_yr.where(Gq.Pdot_MP_per_yr!=0),Gq.slip_rate_anom_mm_yr+2*Gq.formal_sd*Gq.slip_rate_anom_mm_yr/Gq.Pdot_MP_per_yr.where(Gq.Pdot_MP_per_yr!=0),color='0.85') if False else None
ax.axhline(0,color='0.5',lw=0.5,ls=':'); ax.set_ylabel('GNSS LFE-patch slip-rate\nanomaly, 2-yr windows (mm/yr)'); ax.set_title('c  GNSS: lower in 2016–19 (−3.5 vs +2.6 mm/yr) but within its ±8 mm/yr scatter',loc='left',fontsize=7.5)
for a in axs: a.axvspan(2016,2020,color='#E69F00',alpha=0.08,zorder=0)
ax.set_xlim(2009,2026.5); fig.savefig(f'{R}/figures/lull_2016_2019.png',dpi=220,bbox_inches='tight')
