# Repeater time-lapse inversion (method 1, repeaters only; LFE stacks added later) — plan (2026-11-28)

Goal: test "no measurable velocity change at depth 2008-2026; changes shallow" with crossing fixed repeater paths.
Output: per coarse 3-D cell and year, dlnVp / dlnVs with uncertainty and a *minimum detectable change* (injection-
recovery), plus per-station shallow terms (yearly + quake steps + seasonal).

## Inputs (done)
- data/sci/repeater_delays/direct.parquet: 1.17 M pair x station x comp x phase x band windows (5675 within-family
  pairs, 56 stations); keep CC >= 0.9, not edge (68 %). sigma_ms from CC/bandwidth (0.2 ms floor).
- coda_fit.parquet (per pair x station x comp: intercept a_ms, slope -> dv/v).
- tt3d.npz: Furlong 3-D P/S times and take-off gradients gp/gs (s/km) per event x station.
- clusters.csv (fixed_95 main; fixed_90 sensitivity), quake_steps/quake_candidates.csv (17 dates PGV >= 1 cm/s at >= 5 sta).
Exploratory facts: raw delays dominated by origin time (|d| ~165 ms common); per-pair source fit (dx,dy,dz,dt0) via
gradients gives |dxy| ~106 m, |dz| ~39 m; residual MAD 1.7-2.2 ms (P/S, 2-8 Hz), no growth with separation
(<30 d vs >5 yr). Coda pair dv/v correlates with the source shift (Spearman 0.61 with the S-shift projection g_s.dx;
0.91 with intercept a): early coda inherits the direct-wave location shift, which decays with lapse -> fake slope.

## Forward model (direct P, S; primary band 2-8 Hz, other bands as a consistency check)
For pair (i,j) of family f, station s, phase ph:
  d_ijs = (t0_j - t0_i) + g_is^ph . (x_j - x_i)                       event terms (4 per event; sum-zero per family)
        + [S_s^ph(t_j) - S_s^ph(t_i)]                                 station terms (shallow + clock + site)
        + sum_c L_fsc^ph * u_c^ph * [m_c^ph(t_i) - m_c^ph(t_j)]        deep cells (m = dlnV, positive = faster)
        + e
- L_fsc = ray length of family f -> station s in cell c (PyKonal rays in Furlong 3-D model, as fig_repeater_raypaths_3d),
  u = background slowness. Rays per family (median hypocentre), not per event.
- Station term S_s^ph(t): yearly values (2008..2026) + step at each quake date with exponential recovery (fixed tau
  grid {0.5, 2, 5} yr chosen by model selection, or log-recovery) + annual cos/sin. Station terms absorb everything
  common to all paths into a station (top km, instrument, clock drifts KMR/KMPB).
- Event terms absorb everything common to all stations for one event, including any change in the source region
  itself -> NOT resolvable: change confined right at a family (seen identically by all rays). State this explicitly.
- What IS resolvable: changes that affect some paths into a station and not others (path-crossing differences).
- Cells: coarse grid ~20 x 20 km horizontally over the study box (39.8-40.8 N, 125.2-123.2 W), depth layers
  0-5 (mostly absorbed by station terms), 5-12, 12-20, 20-30, 30-40 km; only cells with ray length from >= 3 families
  and >= 3 stations kept. m_c(t): yearly values with first-difference (in time) penalty and damping toward 0
  (tomo4d-style joint all-epoch inversion), lambda chosen by L-curve + null test (below). Separate P and S models.
- Sizes: ~300 cells x 2 phases x 19 yr ~ 11 k + station terms 56 x 2 x ~25 ~ 3 k + events ~1300 x 4 ~ 5 k params;
  ~800 k data -> sparse weighted LSQR with Huber IRLS. Weights 1/(sigma^2 + sigma_floor^2), sigma_floor per station x
  phase from within-burst (< 30 d, no quake between) pairs. Pairs: within-family all-pairs are not independent ->
  down-weight each family-station-phase by 1/sqrt(n_events-1) (or invert per-event tau from closure first, then
  event-level model; choose the one Fable recommends).

## Coda (separate check, not jointly inverted)
Per pair x station x comp: dvv_obs = dvv_medium(t_i,t_j) + k_s * (g_is^S . dx_ij) + e, with dx_ij from the direct-wave
event terms; k_s per station. Medium part: station x (yearly + quake steps + seasonal) like S_s. Coda samples a
volume around station + source -> compare with direct station terms (shallow) and with deep-cell results. Also try
fitting only lapse >= S+6 s as a check of the decorrelation.

## Tests (define the deep-change claim)
1. Null / permutation: shuffle event times within each family (keeping coverage), re-invert 200x -> false-positive
   amplitude per cell x year.
2. Injection-recovery: on real ray set + bootstrap residuals, inject (a) a step -0.1 % / -0.3 % / -1 % dlnVs in
   12-20 km and 20-30 km cells below the LFE zone after 2014 and after Dec 2024; (b) a 2-yr transient; (c) shallow-only
   changes to check they are not leaked to depth. Result = minimum detectable change per cell x year (the bound we
   quote).
3. Checkerboard in space (2 x 2 cells) x time (alternating 3-yr blocks).
4. Leave-one-station-out and leave-one-family-out jackknife; fixed_90 catalogue; 1-4 and 4-12 Hz bands.
5. Coverage: the repeater path set is fixed per family; but which families are active changes with time ->
   report per cell x year resolution-matrix diagonal and number of families/pairs; a year with no events in families
   crossing a cell is unconstrained (damped to the neighbouring years) -> masked in figures.

## Outputs
data/sci/repeater_tl_inv/: cells.csv, model.parquet (cell, phase, year, dlnv, sigma, R_diag, n_fam, mdc), station_terms.parquet,
event_terms.parquet, residuals, tests/; figures: depth-slice maps per year, cell time series with mdc bands,
station term time series with quake dates. Script scripts/sci_repeater_tl_inv.py (stages: rays, build, invert, tests).
16 procs, normal priority.

## Open questions for review
- Pair-level vs event-level (closure first) inversion; correct weighting of correlated within-family pairs.
- Event location terms: fixed from a first pass or joint? Trade-off with deep cells near the family.
- Station terms per phase (P, S separate) or shared plus Vp/Vs ratio?
- Is 20 km cell size reasonable given ~100 families mostly along the Mendocino FZ (poor E-W crossing)?
- Recovery parameterisation for quake steps.
