#!/usr/bin/env python
"""Page figure (user 2026-11-30): earthquakes beside the deep LFE patch. (a) map, (b) section normal to the LFE plane (Shelly 293/40),
(c) half-year rates of strong LFEs and of earthquakes at the band spots 2009-2026 with change points, (d) focal-mechanism types.
Inputs: data/sci/user_clusters_lfe/{band_catalogue,events_annotated,band_mechanisms,halfyear_rates}.csv, Shelly v2 LFE catalogue."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g, sci_lfe_phases_common as LC, paperfig as P
P.style(); O=f'{R}/data/sci/user_clusters_lfe'
F=LC.families(); B=pd.read_csv(f'{O}/band_catalogue.csv'); M=pd.read_csv(f'{O}/band_mechanisms.csv')
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
lc=L.groupby('idnum').size(); lat0,lon0,z0=F.lat.mean(),F.lon.mean(),F.depth_km.mean(); kx=111.2*np.cos(np.radians(lat0))
GB,GS,GL='#009E73','#E69F00','0.45'
band=B[B.depth>=20.5]; sh=B[B.depth<20.5]
fig=plt.figure(figsize=(7.5,6.6)); gs=fig.add_gridspec(2,2,width_ratios=[1.25,1],height_ratios=[1,1],hspace=0.42,wspace=0.3)
# (a) map
ax=fig.add_subplot(gs[0,0]); cst=pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv'); [ax.plot(q.lon,q.lat,color='0.75',lw=0.5) for _,q in cst.groupby('seg')]
ax.scatter(band.Longitude,band.Latitude,s=5,c=GB,lw=0,alpha=0.8,label=f'earthquakes, band (~22.5 km; {len(band)})')
ax.scatter(sh.Longitude,sh.Latitude,s=5,c=GS,lw=0,alpha=0.8,label=f'earthquakes, cluster (~19 km; {len(sh)})')
ax.scatter(F.lon,F.lat,s=6+np.sqrt(lc.reindex(F.index).fillna(0).values)/4,facecolor='white',edgecolor='k',lw=0.6,label='LFE families (size ~ number)',zorder=3)
sv=np.array([np.sin(np.radians(293)),np.cos(np.radians(293))]); xs=np.array([-12,26])
ax.plot(lon0+xs*sv[0]/kx,lat0+xs*sv[1]/111.2,'k--',lw=0.7,label='LFE plane strike (293°)')
ax.set_xlim(-124.0,-123.45); ax.set_ylim(39.98,40.22); ax.set_aspect(1/np.cos(np.radians(40.1))); ax.legend(fontsize=5.5,loc='upper right',frameon=True)
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); P.letter(ax,'a')
# (b) section normal to the plane: x = along strike, y = height above the LFE plane
ax=fig.add_subplot(gs[0,1])
def proj(lat,lon,z):
    X=np.c_[(np.asarray(lon)-lon0)*kx,(np.asarray(lat)-lat0)*111.2,np.asarray(z)-z0]
    s,d=np.radians(293),np.radians(40); n=np.array([np.sin(d)*np.cos(s),-np.sin(d)*np.sin(s),-np.cos(d)])
    return X[:,0]*np.sin(s)+X[:,1]*np.cos(s), X@n
for q,c in ((band,GB),(sh,GS)):
    a,h=proj(q.Latitude,q.Longitude,q.depth); ax.scatter(a,h,s=5,c=c,lw=0,alpha=0.8)
a,h=proj(F.lat,F.lon,F.depth_km); ax.scatter(a,h,s=8+np.sqrt(lc.reindex(F.index).fillna(0).values)/4,facecolor='white',edgecolor='k',lw=0.6,zorder=3)
ax.axhline(0,color='k',ls='--',lw=0.7); ax.set_xlabel('Distance along strike, NW positive (km)'); ax.set_ylabel('Distance above the LFE plane (km)')
ax.set_ylim(-4,8); ax.text(0.02,0.04,'LFE plane (Shelly: strike 293°, dip 40°)',transform=ax.transAxes,fontsize=6); P.letter(ax,'b')
# (c) rates
ax=fig.add_subplot(gs[1,0]); H=pd.read_csv(f'{O}/halfyear_rates.csv')
Ls=L[L['cc/thr']>=1.5]; t=Ls.year+(pd.to_datetime(dict(year=Ls.year,month=Ls.month,day=Ls.day)).dt.dayofyear-1)/365.25
bins=np.arange(2009.0,2026.51,0.5); l,_=np.histogram(t,bins)
U=pd.read_csv(f'{O}/events_annotated.csv'); U=U[U.grp.isin([2,3])]; C=g.load_cat()
d3=np.sqrt(((C.Longitude.values[:,None]-U.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-U.lat.values[None])*111.2)**2+(C.depth.values[:,None]-U.dep.values[None])**2).min(1)
e,_=np.histogram(C[(d3<=1.5)&(C.Magnitude>=1.8)].ty,bins)
ax.bar(bins[:-1]+0.25,e*2,width=0.45,color=GB,alpha=0.7,label='earthquakes at the band, M ≥ 1.8 (per yr)'); ax.set_ylabel('earthquakes per year')
ax2=ax.twinx(); ax2.step(bins[:-1],l*2/1000,where='post',color='k',lw=1.1,label='strong LFEs (thousands per yr)'); ax2.set_ylabel('strong LFEs (thousands per yr)')
ax.axvspan(2015.75,2020.0,color=GS,alpha=0.15,lw=0); ax.axvspan(2022.9,2026.5,color='0.92',lw=0,zorder=0)
for x in (2015.75,2016.0): ax.axvline(x,color='k',lw=0.6,ls='--')
for q in (2021.97,2022.97,2024.93): ax.axvline(q,color='r',lw=0.5,ls=':')
ax.text(2023.0,0.55,'LFE network\ngrows',transform=ax.get_xaxis_transform(),fontsize=5.5,va='top')
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,fontsize=5.5,loc='upper left',frameon=False)
ax.set_xlim(2009,2026.5); ax.set_xlabel('Year'); P.letter(ax,'c')
# (d) mechanisms
ax=fig.add_subplot(gs[1,1]); cats=['normal','left-lateral','right-lateral','reverse']
allc=M.sense.value_counts().reindex(cats).fillna(0); near=M[M.angle_to_LFE_plane<=30].sense.value_counts().reindex(cats).fillna(0)
x=np.arange(4); ax.bar(x-0.2,allc.values,0.4,color='0.6',label=f'all {len(M)} mechanisms'); ax.bar(x+0.2,near.values,0.4,color='k',label=f'nodal plane within 30° of the LFE plane ({int(near.sum())})')
ax.set_xticks(x); ax.set_xticklabels(['normal','left-lat.','right-lat.','reverse'],fontsize=6.5); ax.set_ylabel('number of mechanisms')
ax.legend(fontsize=5.5,frameon=False,loc='upper right'); ax.text(0.98,0.62,'sense on the nodal plane\nclosest to the LFE plane;\nLFEs slip right-laterally',transform=ax.transAxes,ha='right',fontsize=5.5)
P.letter(ax,'d')
P.save(fig,'fig_band_lfe')
