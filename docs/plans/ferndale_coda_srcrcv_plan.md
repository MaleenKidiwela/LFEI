# Plan: source / station / common separation of repeater coda dv/v near the Ferndale fault (2026-12-02)

User question: can the LFE-style separation (common + per-source + per-station dv/v) show a dv/v change near the
repeating families of the 2022 M6.4 Ferndale area? User: "Use repeating earthquakes".

## Data (existing, no new waveform work)
- data/sci/repeater_coda_all/station_fit.parquet: per pair (i, j) x station coda dv/v, band 2-4 Hz, var c8 (lapse >= 8 s after S),
  dvv, dvv_se, sep (m). i, j index rows of data/sci/repeaters_2008_2026/clusters.csv (verified: times match to 1 s).
- Same selection as scripts/sci_steps_allquakes.py: sep < 100 m, both events in the same fixed_90 family, finite dvv;
  data sd = sqrt(se^2 + (S0 sfac(sep))^2), S0 0.03 %, Huber IRLS. Region-wide: ~636 families, ~60 stations.
- Ferndale box (fault coordinates of scripts/poster_ferndale_fault_slip.py, cc-v2 hypoDD positions where relocated):
  x -15..45, y -10..8, 12-28 km: 611 pairs (any label), 7440 station rows (c8), 53 stations.
  Across the M7.0: 58 pairs / 9 families (52 pairs / 7 families on the fault, |y| <= 3). Both events after the M6.4: 239 pairs.
  Across the M6.4: 21 pairs / 7 families (2 on-fault pairs) -> limit only.

## Model
d_{ij,s} = [C(tj) - C(ti)] + [R_s(tj) - R_s(ti)] + [F_g(tj) - F_g(ti)] + noise
- C(t): common term, monthly nodes, random walk (SRW 0.008 %/sqrt(quarter), as steps8) + free steps at the 8 quake times of
  sci_steps_allquakes.py (EQ list).
- R_s(t): one per station, random walk (same SRW) + free steps at the 8 quake times; gauge: sum over stations of each step and
  node = 0 (C carries the mean).
- F_g(t): source term, ONLY for Ferndale-box families (all other families have no source term: they define C and R_s).
  Parameterised (no free random walk; too few events):
    * steps at 2021-12 doublet, 2022-12 M6.4, 2024-12 M7.0;
    * a post-M6.4 healing term a_g * log10(1 + (t - T64)/1 d) for t > T64 (as the S-P healing model);
    * a linear interseismic trend 2014-2022.9 (only families with >= 2 pre-M6.4 events).
  g = group: (1) on the fault, Fortuna end x >= 25; (2) on the fault, x < 25; (3) south (y < -3); main fit by group,
  second fit per family (ridge shrinkage towards the group value, sd 0.02 %).
- Solve: sparse least squares (scipy.sparse lsqr / spsolve on normal equations), Huber IRLS 3-5 iterations.

## Quantities (declared before running)
Q1 (primary): M7.0 step of the on-fault Ferndale source term (groups 1+2 pooled, and each), i.e. extra slowing near the Ferndale
   sources beyond the region-wide (C) and station (R_s) change.
Q2: post-M6.4 healing coefficient a_g in on-fault groups (coda analogue of the S-P healing, 1.5 +- 0.5 ms/decade).
Q3: M6.4 step of the south group (and on-fault, if any) -> expected limit only.
Q4: interseismic trend 2014-2022 of the south group (interseismic clusters).

## Errors and tests
- Family bootstrap (resample Ferndale families with replacement; region families fixed) and event delete-20 % jackknife;
  report max of the two.
- Random-date null for Q1/Q3: the same model with the source-term step moved to random dates (one per 30-d bin, > 120 d from
  any quake, where >= 3 Ferndale families have spanning pairs); z indicative (neighbouring dates share events).
- Random family-label test for Q1: give the "Ferndale on-fault" label to the same number of random families elsewhere that
  straddle the M7.0 (same pre/post event count class), refit, compare.
- Synthetic recovery:
  (a) inject a -0.03 % source step at the M7.0 in the on-fault Ferndale families only -> recovery;
  (b) inject a -0.03 % step at the M7.0 in the STATION terms only (all stations) -> leakage into the source term (must be ~0);
  (c) inject a gradual -0.03 % over the year after the M7.0 in the source term -> how much appears as a step.
- Variants: sep < 150 m; SRW x0.25 / x4; c15 lapse (>= 15 s; less source-side weight) as a sensitivity check of where the
  change is (source term should shrink at later lapse if it is near the source? -> report only, no claim).

## Caveats to state
- Coda at >= 8 s, 2-4 Hz samples a volume ~10-20 km around source and station; "source term" = near-source region at that scale,
  not the fault zone alone; on-fault vs south groups (4-8 km apart) separate only partly.
- On-fault families have no pre-M6.4 events: no M6.4 step for them; healing is relative to the first days.
- Stations see the same few pre-quake events per family: station counts are not independent; family-level resampling is the error.

## Outputs
scripts/sci_fd_coda_srcrcv.py -> data/sci/ferndale_coda_srcrcv/ (fits.csv, family_terms.csv, null.csv, synth.csv, C_R_series.csv);
scripts/fig_fd_coda_srcrcv.py -> figures/fd_coda_srcrcv.png. Shared machine: OMP_NUM_THREADS=1, <= 24 processes.

## Power (declared before running; added 2026-12-02 after the Fable plan review, numbers from the review and the coded selection)
- True counts with the declared selection (sep < 100 m, same fixed_90 family, c8, 2-4 Hz, stations >= 20 rows; cc-v2 positions;
  buffer = 8 km): on_W 25 families / 74 pairs; on_E (Fortuna) 15 / 66; south 34 / 80; north 3 / 3; buffer 34 / 44;
  reference 386 / 1883. Exclusive pairs across the M7.0 (pairs / families / pre / post events): on_W 16/5/14/8, on_E 3/1/3/1,
  south 1/1/1/1, reference 68/36/43/61. Across the M6.4: south 2/1/1/2 -> Q3 NOT MEASURABLE; on-fault none.
- Gate (steps8): >= 5 exclusive pairs, >= 3 pre, >= 3 post distinct events, >= 2 families; healing >= 5 post-M6.4 pairs from
  >= 2 families; trend >= 5 pairs inside 2014..M6.4 spanning >= 1 yr from >= 2 families. -> Q1 is pooled on-fault only (Fortuna
  alone fails); doublet and M6.4 source steps dropped for the on-fault groups; Q3 not measurable; Q4 reported only if the gate
  passes and then as 'no lever arm' (review: 3 long pairs from 2 families).
- Q1 expected sd ~0.012-0.015 % (6 families x family scatter ~0.025 %) before the healing trade-off -> 2-sigma ~0.03 %, about the
  whole region-wide 2024 step: the expected outcome is a limit.
- Reference effect: F is Ferndale MINUS the data-weighted reference families at the same stations. The reference families are closer to
  the M7.0 (median ~44 km vs 60-83 km), and 2024 family steps fall off with distance, so 'nothing special at Ferndale' predicts
  F_M7.0 ~ +0.005 to +0.015 % (less slowing). Reported raw and distance-corrected (covariate; distance-matched reference variant).
- Q2: S-P healing 1.5 +- 0.5 ms/decade = Vs change 0.11 %/decade (fixed Vp) or 0.25 %/decade (equal Vp, Vs) along ~1.35 s of S path
  near the sources; the c8 coda spends perhaps 5-10 % of its time in a near-source volume of that size -> predicted coda source-term
  slope +0.006..+0.025 %/decade, central +0.015 %/decade (= A_SP used for the 'healing fixed' fit and synthetic d).
  Expected sd ~0.01-0.02 %/decade (median dlog10 t per pair 0.34, ~24 families) -> marginal against the prediction. Q2 tests only a
  source-LOCAL healing: a healing common to all sources lives in R_s and is invisible to F.
- Random-date null for the on-fault step: dates only 2023-04..2024-08 and 2025-04..2026-06; the number of usable dates is printed
  before the fits; < 15 -> descriptive only. Primary Q1 significance: distance- and class-matched random family-label test.
