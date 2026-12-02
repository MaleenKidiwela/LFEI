"""(1) Do the band earthquakes lie on the LFE plane (Shelly: strike 293, dip 40 NNE) extended, and do their focal mechanisms show
right-lateral slip on it? (2) Half-year earthquake vs LFE rates 2009-2021.9 with lags (constant LFE network)."""
import sys, numpy as np, pandas as pd
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g, sci_lfe_phases_common as LC
rng=np.random.default_rng(0)
F=LC.families(); U=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/events_annotated.csv'); band=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/band_catalogue.csv')
lat0,lon0,z0=F.lat.mean(),F.lon.mean(),F.depth_km.mean(); kx=111.2*np.cos(np.radians(lat0))
def xyz(lat,lon,z): return np.c_[(np.asarray(lon)-lon0)*kx,(np.asarray(lat)-lat0)*111.2,np.asarray(z)-z0]   # E, N, down
def normal(strike,dip):
    s,d=np.radians(strike),np.radians(dip)   # Aki-Richards: normal (N,E,Down) = (-sin d sin s, sin d cos s, -cos d); here (E,N,D)
    return np.array([np.sin(d)*np.cos(s),-np.sin(d)*np.sin(s),-np.cos(d)])
nS=normal(293,40); dF=xyz(F.lat,F.lon,F.depth_km)@nS
print('(1) normal distance to Shelly plane (293/40) through the LFE centroid: LFE families median %.1f km (IQR %.1f..%.1f)'%(np.median(dF),*np.percentile(dF,[25,75])))
# best-fit plane through LFE families (SVD) for comparison
P0=xyz(F.lat,F.lon,F.depth_km); _,_,vt=np.linalg.svd(P0-P0.mean(0)); nF=vt[-1]*np.sign(vt[-1][2] if vt[-1][2]!=0 else 1)
dip=np.degrees(np.arccos(abs(nF[2]))); strike=(np.degrees(np.arctan2(-nF[1],nF[0]))) % 360   # approximate
print('    plane fitted to the 27 families: dip %.0f deg; families rms off it %.2f km'%(dip,np.sqrt(np.mean(((P0-P0.mean(0))@nF)**2))))
for nm,q in (('band ~22.5 km',band[band.depth>=20.5]),('shallow cluster ~19 km',band[band.depth<20.5])):
    X=xyz(q.Latitude,q.Longitude,q.depth); dS=X@nS; dFit=(X-P0.mean(0))@nF; along=X[:,0]*np.sin(np.radians(293))+X[:,1]*np.cos(np.radians(293))
    print(f'    {nm}: n {len(q)}; along strike from LFE centroid {np.median(along):+.1f} km; normal distance to Shelly plane median {np.median(dS):+.1f} km (IQR {np.percentile(dS,25):+.1f}..{np.percentile(dS,75):+.1f}); to fitted family plane {np.median(dFit):+.1f} km')
# focal mechanisms of band events (match by location within 3 km of band events and time)
M=pd.read_csv(f'{R}/data/sci/eq_above/focal_mechanisms.csv',parse_dates=['time'])
dh=np.sqrt(((M.lon.values[:,None]-band.Longitude.values[None])*kx)**2+((M.lat.values[:,None]-band.Latitude.values[None])*111.2)**2+(M.depth.values[:,None]-band.depth.values[None])**2).min(1)
Mb=M[dh<1.0].copy()
def rake_on(strike,dip,rake,ns):
    return np.degrees(np.arccos(abs(normal(strike,dip)@ns)))
rows=[]
for r in Mb.itertuples():
    a1=rake_on(r.strike1,r.dip1,r.rake1,nS); a2=rake_on(r.strike2,r.dip2,r.rake2,nS)
    k=1 if a1<=a2 else 2; s,d,rk=(r.strike1,r.dip1,r.rake1) if k==1 else (r.strike2,r.dip2,r.rake2)
    rows.append(dict(id=r.id,time=r.time.date(),depth=round(r.depth,1),mag=r.mag,strike=s,dip=d,rake=rk,angle_to_LFE_plane=round(min(a1,a2)),
                     sense=('right-lateral' if (abs(rk)>135) else 'left-lateral' if abs(rk)<45 else ('reverse' if rk>0 else 'normal')),P_az=r.p_az,T_az=r.t_az))
B=pd.DataFrame(rows); print(f'    focal mechanisms of band events (within 1 km of a band event): {len(B)}'); print(B.sort_values('time').to_string(index=False))
# (2) lags
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
L['t']=L.year+(pd.to_datetime(dict(year=L.year,month=L.month,day=L.day)).dt.dayofyear-1)/365.25; Ls=L[L['cc/thr']>=1.5]
C=g.load_cat(); Uu=U[U.grp.isin([2,3])]
d3=np.sqrt(((C.Longitude.values[:,None]-Uu.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-Uu.lat.values[None])*111.2)**2+(C.depth.values[:,None]-Uu.dep.values[None])**2).min(1)
S=C[(d3<=1.5)&(C.Magnitude>=1.8)]
bins=np.arange(2009.0,2022.01,0.5); l,_=np.histogram(Ls.t,bins); e,_=np.histogram(S.ty,bins)
def xc(a,b,k): return np.corrcoef(a[max(0,k):len(a)+min(0,k)],b[max(0,-k):len(b)+min(0,-k)])[0,1]   # k>0: earthquakes lead LFEs by k bins
lags=range(-4,5); obs={k:xc(e,l,k) for k in lags}
nul=np.array([[xc(np.roll(e,rng.integers(3,len(e)-3)),l,k) for k in lags] for _ in range(2000)])
print('(2) half-year bins 2009-2021.9 (constant LFE network), earthquakes M>=1.8 at the spots vs strong LFEs; lag > 0 = earthquakes lead:')
for i,k in enumerate(lags): print(f'    lag {k*0.5:+.1f} yr: r {obs[k]:+.2f}  (circular-shift null 95 % {np.percentile(nul[:,i],97.5):.2f}, P {np.mean(nul[:,i]>=obs[k]):.3f})')
print('    max over lags: r %.2f at lag %+.1f yr; P(max of null >= it) %.3f'%(max(obs.values()),0.5*max(obs,key=obs.get),np.mean(nul.max(1)>=max(obs.values()))))
pd.DataFrame({'t0':bins[:-1],'lfe_strong':l,'eq_spots_M1.8':e}).to_csv(f'{R}/data/sci/user_clusters_lfe/halfyear_rates.csv',index=False); B.to_csv(f'{R}/data/sci/user_clusters_lfe/band_mechanisms.csv',index=False)
