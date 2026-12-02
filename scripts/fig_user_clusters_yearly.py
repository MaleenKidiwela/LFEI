"""Yearly earthquakes at the user's cluster spots (within 1.5 km 3-D of the selected group-2/3 events) vs yearly Shelly v2 LFE counts."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g, paperfig as P
U=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/events_annotated.csv'); U=U[U.grp.isin([2,3])]; kx=111.2*np.cos(np.radians(40.08)); ky=111.2
C=g.load_cat(); d=np.sqrt(((C.Longitude.values[:,None]-U.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-U.lat.values[None])*ky)**2+(C.depth.values[:,None]-U.dep.values[None])**2)
Q=C[d.min(1)<=1.5].copy(); Q['yr']=Q.ty.astype(int); Q['g']=np.where(Q.depth<20.5,'shallow cluster ~19 km','band ~22.5 km')
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
yrs=np.arange(2009,2026); ly=L.groupby('year').size().reindex(yrs)
P.style(); fig,ax=plt.subplots(figsize=(7.0,3.0)); b=np.zeros(len(yrs))
for gg,c in (('band ~22.5 km','#009E73'),('shallow cluster ~19 km','#E69F00')):
    v=Q[(Q.g==gg)&(Q.Magnitude>=1.8)].groupby('yr').size().reindex(yrs,fill_value=0).values; ax.bar(yrs,v,bottom=b,color=c,width=0.8,label=f'earthquakes M ≥ 1.8, {gg}'); b+=v
ax.set_ylabel('Earthquakes per year (M ≥ 1.8)'); ax2=ax.twinx(); ax2.plot(yrs,ly.values/1000,'k-o',ms=3,lw=1.2,label='LFEs per year (thousands)'); ax2.set_ylabel('LFEs per year (thousands)')
ax2.set_ylim(0,17); h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,fontsize=6,loc='upper left',frameon=False)
ax.set_title('Earthquakes at your cluster spots and LFE activity, per year (2026 incomplete, not shown)',loc='left',fontsize=8)
fig.savefig(f'{R}/figures/user_clusters_yearly.png',dpi=220,bbox_inches='tight')
