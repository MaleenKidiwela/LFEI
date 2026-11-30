#!/usr/bin/env python3
"""Summarise the repeater 4-D 'all' run (data/sci/repeater_4d/): main blocks vs bootstrap and placebo nulls, steps vs
placebo step nulls, global max|t| test, injection recovery/leakage, sensitivity agreement.
Writes data/sci/repeater_4d/summary_blocks.csv, summary_steps.csv, summary_injections.csv, summary_sensitivity.csv."""
import json
import numpy as np
import pandas as pd
O = '/home/seismic/LFE/data/sci/repeater_4d'
pd.set_option('display.width', 200)
tb = pd.read_parquet(f'{O}/estimates_main.parquet')
Pl = pd.read_parquet(f'{O}/placebo.parquet')
st = pd.read_parquet(f'{O}/steps_main.parquet')
inj = pd.read_parquet(f'{O}/injections.parquet')
sen = pd.read_parquet(f'{O}/sensitivity.parquet')
K = ['kind', 'name', 'phase']

# 1. blocks: est vs bootstrap sd and placebo null95 (|est| pooled over epochs)
b = tb[tb.kind == 'block'].copy()
b['t_formal'] = b.est / b.sd; b['t_boot'] = b.est / b.sd_boot; b['ratio_null'] = b.est.abs() / b.null95
b['resolved'] = b.R_diag > 0.6
b.to_csv(f'{O}/summary_blocks.csv', index=False)
print('== blocks (resolved, R>0.6): |est|/placebo-null95 > 1 ==')
print(b[b.resolved & (b.ratio_null > 1)][['name', 'phase', 'epoch', 'est', 'sd', 'sd_boot', 'null95', 'ratio_null']].round(4).to_string())
print('bootstrap/formal sd ratio, blocks: median', round((b.sd_boot / b.sd).median(), 2),
      ' 5-95 %', np.percentile(b.sd_boot / b.sd, [5, 95]).round(2))

# 2. global test: main max|t| over resolved blocks vs placebo runs (same set)
res_names = set(map(tuple, b[b.resolved][['name', 'phase', 'epoch']].values))
Pb = Pl[Pl.kind == 'block'].copy()
Pb = Pb[[t in res_names for t in map(tuple, Pb[['name', 'phase', 'epoch']].values)]]
mt_pl = Pb.groupby('run').t.apply(lambda x: np.nanmax(np.abs(x)))
mt_main = b[b.resolved].t_formal.abs().max()
print(f'== global: main max|t| (resolved blocks) {mt_main:.2f}; placebo 50/95 % {np.percentile(mt_pl, [50, 95]).round(2)}; '
      f'p = {(mt_pl >= mt_main).mean():.3f}')
# placebo rms of block est vs main rms
rms_pl = Pb.groupby('run').est.apply(lambda x: np.sqrt(np.mean(x ** 2)))
rms_main = np.sqrt(np.mean(b[b.resolved].est ** 2))
print(f'   rms est (resolved blocks): main {rms_main:.4f} %; placebo 50/95 % {np.percentile(rms_pl, [50, 95]).round(4)}; '
      f'p = {(rms_pl >= rms_main).mean():.3f}')

# 3. steps vs placebo step nulls (consecutive epoch differences in placebo runs)
Ps = Pl.sort_values('epoch').groupby(K + ['run']).est.apply(lambda x: np.diff(x.values)).explode().astype(float)
sn = Ps.abs().groupby(level=[0, 1, 2]).quantile(0.95).rename('null95_step')
st = st.join(sn, on=K)
st['t'] = st.step / st.sd; st['ratio_null'] = st.step.abs() / st.null95_step
st = st.merge(b.groupby(['name', 'phase']).R_diag.median().rename('R'), left_on=['name', 'phase'], right_index=True, how='left')
st.to_csv(f'{O}/summary_steps.csv', index=False)
print('== block steps exceeding placebo step null95 (resolved) ==')
q = st[(st.kind == 'block') & (st.R > 0.6) & (st.ratio_null > 1)]
print(q[['name', 'phase', 'boundary', 'step', 'sd', 'sd_boot', 'null95_step', 'ratio_null']].round(4).to_string() if len(q) else ' none')
print(f'   resolved block steps: {((st.kind == "block") & (st.R > 0.6)).sum()}, expected false exceedances at 5 %: '
      f'{0.05 * ((st.kind == "block") & (st.R > 0.6)).sum():.1f}')
q = st[(st.kind == 'station') & (st.ratio_null > 1)]
print(f'== station steps exceeding placebo null95: {len(q)} of {(st.kind == "station").sum()}')
print(q.sort_values('ratio_null', ascending=False).head(15)[['name', 'phase', 'boundary', 'step', 'sd', 'null95_step', 'ratio_null']].round(3).to_string())

# 4. injections
rows = []
bi = inj[inj.kind == 'block'].copy()
bi = bi.merge(b[['name', 'phase', 'epoch', 'R_diag']], on=['name', 'phase', 'epoch'])
for p, g in bi.groupby('pattern', sort=False):
    tgt = g.truth.abs() > 1e-9
    gr = g[g.R_diag > 0.6]
    tg = gr[gr.truth.abs() > 1e-9]
    slope = np.polyfit(tg.truth, tg.recovered, 1)[0] if len(tg) > 2 else np.nan
    rows.append(dict(pattern=p, n_target=int(tgt.sum()), truth_max=g.truth.abs().max(),
                     rec_slope_vs_truth=slope,
                     misfit_vs_filtered_rms=np.sqrt(np.mean((g.recovered - g.truth_filtered) ** 2)),
                     leak_max_nontarget_resolved=gr[gr.truth.abs() <= 1e-9].recovered.abs().max(),
                     leak_where=(gr[gr.truth.abs() <= 1e-9].sort_values('recovered', key=abs).iloc[-1][['name', 'phase', 'epoch']].tolist()
                                 if (gr.truth.abs() <= 1e-9).any() else None)))
I = pd.DataFrame(rows); I.to_csv(f'{O}/summary_injections.csv', index=False)
print('== injections (blocks with R>0.6) =='); print(I.round(4).to_string())
si = inj[inj.kind == 'station']
print('station-term response (max |recovered| ms) per pattern:', si.groupby('pattern').recovered.apply(lambda x: x.abs().max()).round(2).to_dict())

# 5. sensitivity: agreement with main on resolved blocks
m0 = b.set_index(['name', 'phase', 'epoch'])
meta = json.load(open(f'{O}/sensitivity_meta.json'))
rows = []
for r, g in sen[sen.kind == 'block'].groupby('run'):
    g = g.set_index(['name', 'phase', 'epoch']).join(m0[['est', 'sd', 'resolved']], rsuffix='_main')
    g = g[g.resolved & (g.R_diag > 0.3)]
    if r == 'band_1-4_Sonly':
        g = g[g.index.get_level_values('phase') == 'S']
    d = g.est - g.est_main
    rows.append(dict(run=r, n=len(g), corr=np.corrcoef(g.est, g.est_main)[0, 1] if len(g) > 2 else np.nan,
                     rms_diff=np.sqrt(np.mean(d ** 2)), max_absdiff=d.abs().max(), rms_est=np.sqrt(np.mean(g.est ** 2)),
                     chiP=meta[r]['chi']['P'], chiS=meta[r]['chi']['S'], nkeys=meta[r]['nkeys']))
S = pd.DataFrame(rows); S.to_csv(f'{O}/summary_sensitivity.csv', index=False)
print('== sensitivity vs main (resolved blocks) =='); print(S.round(4).to_string())
