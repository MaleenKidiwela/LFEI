# Follow-up plan: gap dv/v — source-effect tests, west catalogue, figure (user 2026-11-30: "do all 3")

Context: scripts/sci_gap_dvv.py results (NOTES 2026-11-30 GAP dv/v RESULTS): G (gap sources) minus C (creeping zone) at the
same stations and common lapse window: jump -0.062 % at 30 d, -0.035 % at 1 yr (label permutation p 0.005, family bootstrap
intervals touch 0), healing +0.025 %/decade (model) / +0.009 (post-pair regression, p 0.14) / +0.003 magnitude-matched.
Synthetic kernel test: a change confined to the FFM >= 20 % slip hull gives only ~1e-4 % G-C contrast, ~100x below the observed
contrast -> the contrast must come from a broader zone, stronger near-source coda sensitivity, or source-side effects.

## 1. Source-effect tests (existing east-catalogue data; new stage 'source' in sci_gap_dvv.py)
a) Magnitude matching: rerun model (J, J+1.085A, A) and the jump stage on pairs with |Mi - Mj| <= 0.3 and pair-mean M in
   2.2-2.8 for both groups (G median M 2.6 vs C 2.2). Also the reverse check: within G, contrast vs pair-mean M.
b) Source offsets: per-pair direct-wave source fit (data/sci/repeater_coda/srcfit_pairs.csv: dt0, dx, dy, dz) for exclusive
   and multi M7.0 pairs: |offset| distribution G vs C; within G, per-pair (station-relative) dv/v vs |offset|; G-C contrast for
   pairs with separation < 50 m only.
c) Where does the contrast live: G-C (station-relative, per family) vs station distance to the slip hull and vs azimuth.
   A broad damage zone near the gap should give larger contrast at stations whose paths/ellipses come near it; a source-side
   effect should be station-independent. Also c8 vs c15 (later lapse forgets the source) on matched rows.
d) Kernel sensitivity: recompute the synthetic test with (i) a damage zone = slip hull buffered by 5, 10, 20 km, (ii) depth
   ignored vs 0-25 km, to say how large a zone/drop would be needed to give -0.035 % at 1 yr.
Each test: family bootstrap + label permutation as in the model stage; numbers pre-declared: J+1.085A (G-C at 1 yr) and A.

## 2. West catalogue (west flank W, far west F crossing paths; G families shared with the east catalogue measured once)
- Generalise scripts/sci_repeater_delays.py and scripts/sci_repeater_coda_joint.py with env/flags for the input directory
  (data/sci/repeaters_west: clusters.csv west_95/west_90, pairs_cc.parquet, snr.npz, arrays/, wf/) and output directory,
  defaults unchanged. Travel times from tt1d.npz (Gil7 1-D); gradients gp/gs by central finite differences (+-0.5 km in x, y, z)
  of the same 1-D travel-time function used in sci_repeaters_west.py (write tt1d_grad.npz).
- Run calib/refine/measure (direct P/S + coda) for all west within-family pairs, then the per-pair source fit and the coda
  windows (2-4, 1-2 Hz). Records reach +150 s but the analysis uses the same common-lapse rule as the east (Thi <= 54 s).
- Analysis: W and F families vs C at the same stations (station-relative jump and healing, descriptive given ~4-5 W and 2 F
  families with exclusive pairs); crossing fraction of each path through the slip hull; coda-decorrelation separation check
  (the 1-D source fit is weaker with one-sided azimuths); events shared with the east catalogue are dropped from W/F.
- Caveats stated: 1-D gradients, one-sided azimuths (stations all east), offshore depths fixed at 10 km.

## 3. Figure (draft to the user; scripts/paperfig.py style)
(a) G minus C through time: station-relative dv/v of exclusive/multi M7.0 pairs per family (dots) vs post-M7 delay, with the
model curve J + A lg(t) and bootstrap band; (b) healing: post-post pair dv/v vs log10(t2'/t1') for G and C with fitted slopes;
(c) map: G and C families, stations used, slip hull; inset/annotation of the kernel caveat.
