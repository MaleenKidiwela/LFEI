#!/usr/bin/env python
"""Quake-step significance for the source/receiver separation against an EMPIRICAL null: the same step statistic (mean of up to 4
sampled bins in the 400 d after minus up to 4 before) at quake-free placebo dates, per term, using each family's / station's real data
coverage. Usage: python -I scripts/sci_srcrcv_empirical_null.py <inversion out dir> <measurement csv glob>"""
import sys, glob, re
import numpy as np, pandas as pd
D, PAT = sys.argv[1], sys.argv[2]
cov_s, cov_r = {}, {}
for f in glob.glob(PAT):
    m = re.search(r'swave_dvv_(?:family|shelly)([A-Za-z0-9]+?)_.*_tau[0-9.]+-[0-9.]+_(?:joint_)?([A-Z0-9]+)\.csv$', f)
    if not m: continue
    fam, sta = m.groups(); d = pd.read_csv(f, parse_dates=['date'])
    d = d[np.isfinite(d.dvv_joint_pct) & (d.dvv_joint_pct.abs() < 1.9) & np.isfinite(d.err_joint_pct)]
    cov_s.setdefault(fam, set()).update(d.date); cov_r.setdefault(sta, set()).update(d.date)
C = pd.read_csv(f'{D}/common.csv', parse_dates=['date']).set_index('date').C
S = pd.read_csv(f'{D}/source_series.csv', parse_dates=['date']).set_index('date'); R = pd.read_csv(f'{D}/receiver_series.csv', parse_dates=['date']).set_index('date')
Q = {'Petrolia': pd.Timestamp('2021-12-20T20:10'), 'Ferndale': pd.Timestamp('2022-12-20T10:34'), 'M7': pd.Timestamp('2024-12-05T18:44')}
NW = max(2, int(round(360 / np.median(np.diff(C.index.values).astype('timedelta64[D]').astype(float)))))   # ~1 yr each side
def step(s, q, n=None):
    n = NW if n is None else n
    pre = s[(s.index < q) & (s.index >= q - pd.Timedelta(days=400))].tail(n); post = s[(s.index >= q) & (s.index < q + pd.Timedelta(days=400))].head(n)
    return post.mean() - pre.mean() if len(pre) >= 2 and len(post) >= 2 else np.nan
plac = pd.date_range('2009-06-01', '2021-06-01', freq='91D').append(pd.date_range('2023-03-01', '2024-06-01', freq='91D'))
def zrow(s, cov):
    s = s[s.index.isin(cov)] if cov is not None else s
    null = np.array([step(s, p) for p in plac]); null = null[np.isfinite(null)]
    return {k: step(s, q) for k, q in Q.items()}, (np.std(null) if len(null) >= 6 else np.nan), len(null)
st, sd, n = zrow(C, None)
out = [f'COMMON: empirical-null sd {sd:.3f}% (n={n}); ' + ', '.join(f'{k} {v:+.3f}% (z {v / sd:+.1f})' for k, v in st.items())]
for lab, T, cov in [('SOURCE', S, cov_s), ('RECEIVER', R, cov_r)]:
    rows = []
    for c in T.columns:
        key = c if lab == 'RECEIVER' else (f'{int(c):02d}' if str(c).isdigit() else c)
        st, sd, n = zrow(T[c], cov.get(key, set()))
        if np.isfinite(sd): rows.append(dict(term=c, null_sd=sd, n_null=n, **st, **{f'z_{k}': st[k] / sd for k in Q}))
    X = pd.DataFrame(rows); X.to_csv(f'{D}/{lab.lower()}_steps_empirical_null.csv', index=False)
    out.append(f'{lab}: {len(X)} terms with >=6 placebo steps; median null sd {X.null_sd.median():.3f}%')
    for k in Q:
        zz = X[f'z_{k}']; nv = zz.notna().sum()
        out.append(f'  {k}: |z|>2: {(zz.abs() > 2).sum()}/{nv} (chance ~{0.05 * nv:.1f}); median step {X[k].median():+.3f}%; largest: ' +
                   ', '.join(f'{r.term} {getattr(r, k):+.2f}% (z {getattr(r, "z_" + k):+.1f})' for r in X.loc[zz.abs().sort_values(ascending=False).index].head(5).itertuples() if np.isfinite(getattr(r, 'z_' + k))))
print('\n'.join(out)); open(f'{D}/empirical_null_summary.txt', 'w').write('\n'.join(out) + '\n')
