import pandas as pd, numpy as np
D='/home/seismic/LFE/data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks'
S=pd.read_csv(f'{D}/source_series.csv',parse_dates=['date']).set_index('date'); t=S.index.year+S.index.dayofyear/365.25
fams=[c for c in S.columns if c not in ('03','26','05')]   # families measured since 2008-09
br=np.arange(2010.0,2021.6,1/6); out=[]
for b in br:
    a=S[(t>=b-2)&(t<b)][fams].mean(); c=S[(t>=b)&(t<b+2)][fams].mean(); d=(c-a)
    out.append((b,d.abs().mean(),(d.abs()>0.03).sum(),d.mean()))
O=pd.DataFrame(out,columns=['break','mean_abs_change','n_fams_gt_0.03','mean_change'])
print(O.sort_values('mean_abs_change',ascending=False).head(8).round(4).to_string(index=False))
k=O.iloc[(O['break']-2016.0).abs().argmin()]; print('at 2016.0:',k.round(4).to_dict(),' rank',int((O.mean_abs_change>k.mean_abs_change).sum())+1,'of',len(O))
print('mean_abs_change over all break dates: min %.4f, median %.4f, max %.4f'%(O.mean_abs_change.min(),O.mean_abs_change.median(),O.mean_abs_change.max()))
# null: circularly shift each family's series independently (keeps each family's own time structure, breaks any shared timing)
rng=np.random.default_rng(0); X=S[fams].values; mx=[]
for _ in range(500):
    Y=np.column_stack([np.roll(X[:,j],rng.integers(10,len(X)-10)) for j in range(X.shape[1])]); Ys=pd.DataFrame(Y,index=S.index)
    v=[]
    for b in br:
        a=Ys[(t>=b-2)&(t<b)].mean(); c=Ys[(t>=b)&(t<b+2)].mean(); v.append((c-a).abs().mean())
    mx.append(max(v))
print('null max over break dates: 95th pct %.4f; observed max %.4f; P %.3f'%(np.percentile(mx,95),O.mean_abs_change.max(),np.mean(np.array(mx)>=O.mean_abs_change.max())))
