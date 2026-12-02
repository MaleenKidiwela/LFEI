"""Detection check for the yearly earthquake-LFE co-variation (user 2026-11-30). (1) earthquake catalogue: Mc per period in the wider deep
region; yearly rate of deep earthquakes elsewhere (control: 39.9-40.4 N, 124.2-123.4 W, 12-35 km, > 5 km from the cluster spots);
(2) LFE catalogue: yearly median stations (NSta), threshold, and counts of strong detections only (cc/thr >= 1.5, NSta-independent check);
(3) correlation redone with detection-robust counts."""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
R='/home/seismic/LFE'; sys.path.insert(0,f'{R}/scripts'); import sci_gap_dvv as g
U=pd.read_csv(f'{R}/data/sci/user_clusters_lfe/events_annotated.csv'); U=U[U.grp.isin([2,3])]; kx=111.2*np.cos(np.radians(40.08)); ky=111.2
C=g.load_cat(); C['yr']=C.ty.astype(int); yrs=np.arange(2009,2026)
d3=np.sqrt(((C.Longitude.values[:,None]-U.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-U.lat.values[None])*ky)**2+(C.depth.values[:,None]-U.dep.values[None])**2).min(1)
dh=np.sqrt(((C.Longitude.values[:,None]-U.lon.values[None])*kx)**2+((C.Latitude.values[:,None]-U.lat.values[None])*ky)**2).min(1)
spots=C[d3<=1.5]; reg=C[C.Latitude.between(39.9,40.4)&C.Longitude.between(-124.2,-123.4)&C.depth.between(12,35)]; ctl=reg[dh[reg.index]>5]
def mc(m): h,e=np.histogram(m,bins=np.arange(1.45,4.0,0.1)); return round(e[h.argmax()]+0.05,2)
print('(1) Mc (max curvature), deep region:',{f'{a}-{b}':mc(reg[(reg.yr>=a)&(reg.yr<=b)].Magnitude) for a,b in ((2009,2012),(2013,2015),(2016,2019),(2020,2022),(2023,2025))})
for m in (1.5,2.0):
    print(f'    control deep events M>={m} per yr', ctl[ctl.Magnitude>=m].groupby('yr').size().reindex(yrs,fill_value=0).to_dict())
L=pd.read_csv(f'{R}/data/shelly2026_MTJ_v2/LFEcatV2_MTJ_2008-2026.csv'); L.columns=[c.strip('%') for c in L.columns]
Y=L.groupby('year').agg(n=('ID','size'),nsta=('NSta','median'),thr=('thresh','median'),strong=('cc/thr',lambda v:(v>=1.5).sum()),strong2=('cc/thr',lambda v:(v>=2.0).sum())).reindex(yrs)
print('(2) LFE catalogue per year:'); print(Y.T.to_string())
fam=L[L['cc/thr']>=1.5].groupby(['year','idnum']).size().unstack(1).reindex(yrs).fillna(0)
r_f=fam.loc[2016:2019].mean()/fam.loc[[2011,2012,2013,2014,2015,2021,2022,2023,2024,2025]].mean()
print('    strong LFEs 2016-19 / other years, per family: median %.2f, range %.2f-%.2f, families below 0.9: %d of %d'%(r_f.median(),r_f.min(),r_f.max(),(r_f<0.9).sum(),len(r_f)))
print('(3) correlations, 2009-2025:')
for m in (1.5,1.8,2.0):
    e=spots[spots.Magnitude>=m].groupby('yr').size().reindex(yrs,fill_value=0)
    for nm,lf in (('all LFEs',Y.n),('strong LFEs cc/thr>=1.5',Y.strong),('strong LFEs cc/thr>=2',Y.strong2)):
        r,p=spearmanr(e.values,lf.values); print(f'    spots M>={m} vs {nm}: rho {r:.2f}, P {p:.3f}')
    c=ctl[ctl.Magnitude>=m].groupby('yr').size().reindex(yrs,fill_value=0); r,p=spearmanr(c.values,Y.strong.values); print(f'    CONTROL M>={m} vs strong LFEs: rho {r:.2f}, P {p:.3f}')
print('(4) constant-network years only (LFE NSta 40-45, quake Mc 1.7-1.9), 2009-2020:')
from scipy.stats import binomtest
y2=np.arange(2009,2021)
for m in (1.8,2.0):
    e=spots[spots.Magnitude>=m].groupby('yr').size().reindex(y2,fill_value=0); c=ctl[ctl.Magnitude>=m].groupby('yr').size().reindex(y2,fill_value=0)
    r,p=spearmanr(e.values,Y.strong.reindex(y2).values); rc,pc=spearmanr(c.values,Y.strong.reindex(y2).values)
    a=e.loc[2011:2015].sum(); b=e.loc[2016:2019].sum(); ca=c.loc[2011:2015].sum(); cb=c.loc[2016:2019].sum()
    pb=binomtest(int(b),int(a+b),p=(4*cb/ (4*cb+5*ca)) if False else 4/9).pvalue
    print(f'    M>={m}: spots vs strong LFEs rho {r:.2f} P {p:.3f}; control rho {rc:.2f} P {pc:.3f}; spots 2011-15 {a/5:.1f}/yr -> 2016-19 {b/4:.1f}/yr (ratio {b/4/(a/5):.2f}, P {pb:.2f}); control {ca/5:.1f} -> {cb/4:.1f} (ratio {cb/4/(ca/5):.2f})')
s=Y.strong; print('    strong LFEs 2011-15 %.0f/yr -> 2016-19 %.0f/yr (ratio %.2f), NSta 40 both'%(s.loc[2011:2015].mean(),s.loc[2016:2019].mean(),s.loc[2016:2019].mean()/s.loc[2011:2015].mean()))
