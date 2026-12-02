# Repeater delay measurements (P, S, coda) — plan (2026-11-27)

Input: 2008-now repeater catalog (scripts/sci_repeaters_2008_2026.py): clusters.csv (main variant fixed_95; fixed_90
as a sensitivity set), per-station float16 arrays (arrays/{NET.STA}.npy, 100 Hz grid anchored at origin-10 s, scale in
meta.npz), snr.npz, tt3d.npz (Furlong 3-D P/S times), 56 stations.
Goal: for every cluster x station x phase, a delay time series tau(event) with uncertainty, ready for a time-lapse
inversion (yearly steps + quake steps + seasonal; station x era terms; per-event origin-time terms; coarse 3-D cells).

## 1. Pairs to measure
All within-cluster event pairs (i < j) at every station where both events: same band and location code (instrument
changes, e.g. NC SH->EH Nov 2011, BK.JCC loc ''->'00' 2010-08, are NOT compared across: the phase response differs),
SNR >= 5, gap-free windows. Fixed_95 clusters: ~1700 within-cluster pairs x up to ~30 stations.

## 2. Windows and filters (event i's 3-D predicted times, same window for both events)
Primary band 2-8 Hz (as the earlier repeater dv/v); also 1-4 and 4-12 Hz for frequency dependence (depth proxy, Sheng
et al. 2021). Zero-phase Butterworth (4 poles) on the full 70 s trace.
- P : Z component, window P-0.5 .. P+1.5 s (taper 10 %); 3-C stations also N/E reported separately.
- S : horizontal components (N, E; vertical-only stations: Z, flagged), window S-0.5 .. S+2.5 s.
- Coda: sliding 4 s windows, 50 % overlap, from S+3 s to the last window with coda SNR >= 3 (coda RMS vs pre-P noise
  of both events), all components.
Delay per window: lag of the CC maximum, max lag +-0.25 s (direct) / +-0.1 s (coda), sub-sample by fitting a parabola to
the 3 CC samples around the peak (or cross-spectral phase slope over the band, report both in a test; pick one).
Keep CC per window. Sign: tau > 0 = event j later than event i.
Coda dv/v per pair: weighted LS line through coda delays vs lapse time (delay = a + b*t_lapse; dv/v = -b), also
stretching (as sci_dvv_deep_shallow_rep.stretch) over S+3 .. end for comparison.

## 3. Quality
Direct windows: CC >= 0.9; coda windows CC >= 0.7. Uncertainty per window from the CC value and bandwidth
(sigma_t ~ sqrt(1-CC^2) / (2 pi f_c CC sqrt(T B)), Clarke et al. 2011-style) and from the within-cluster closure.

## 4. Per-cluster event delays (closure inversion)
For each cluster x station x phase(x band): d_ij = tau_j - tau_i + e_ij, weighted (1/sigma^2), Huber-robust, constraint
sum(tau) = 0 (cluster mean reference). Report tau_k, sigma_k (from the LS covariance x closure misfit), closure RMS,
and flag pairs with |residual| > 3 sigma. Clusters linked by cl90 (co-located) solved jointly only in a later step.

## 5. Sanity checks (before any inversion)
(a) Within-burst pairs (< 30 d apart, no PGV>=1 cm/s quake between): delay distribution = noise floor per station/phase.
(b) Per event, the median delay across stations (all phases): origin-time error estimate; its distribution.
(c) P vs S delay ratio per station across clusters (clock problems give equal P and S shifts; KMR/KMPB known drifts).
(d) Example figures: one long-lived offshore cluster (>10 yr) at 4 stations: tau(t) for P, S, coda; overlay quake dates.
(e) Synthetic: shift event j by a known 0.3 ms + stretch 0.02 % in the arrays, recover.

## Outputs
data/sci/repeater_delays/: pair_delays.parquet (cluster, i, j, sta, comp, phase, band, win_t0, lag_ms, cc, sigma_ms),
event_delays.parquet (cluster, event, sta, phase, band, tau_ms, sigma_ms, closure_rms), coda_dvv_pairs.parquet,
sanity figures. Script scripts/sci_repeater_delays.py (stages: pairs, closure, sanity). 16 procs, normal priority.

## Notes / risks
- Same-band rule removes cross-2011 pairs at NC short-period stations (loses long baselines there; PB boreholes and
  broadbands keep them). Alternative later: instrument-response correction then compare across eras.
- Catalog origin-time errors (~0.1-0.5 s) are removed by the windows being the same for both events + per-event terms
  in the inversion; but the window must contain the phase for both events: max lag 0.25 s may be too small if origin
  errors are larger -> pre-align each pair on the broad P-S CC lag from pairs_cc.parquet (lag column) before windowing.
- Source location differences within a cluster (tens of m) give azimuth-dependent delays ~ dx/v (10 m / 3.5 km/s ~
  3 ms!) — larger than the velocity signal; must be handled by per-event location terms in the inversion or by using
  only delay *changes* that are common in time... (to be discussed with reviewer).
