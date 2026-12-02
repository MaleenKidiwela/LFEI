# Repeater 4-D tomography, resolution-matched — plan v2 (2026-11-28)

Replaces v1 (plans/repeater_timelapse_inversion_plan.md) after two Fable reviews (plan; code of
scripts/sci_repeater_bulk_dvv.py). User goal: spatial pattern of velocity change over time (4-D tomography), not only
a bulk number. Approach: map at the resolution the data support; state blind spots.

## Lessons carried over (from review + simple test)
- Independent data ~ event-level (n-1 per family x station x phase), not pairs; 448 families, 281 have 2 events.
- Per-event (dt0, dx) terms absorb any station-common pattern (incl. change confined at a source) -> null space.
- Path-average |dv/v| < ~0.01 % at any date; apparent quake steps were matched by placebo dates (common-mode structure:
  catalog origin-time epochs at 2010/2014/2019, station-set changes ~2019/2022, s-dz trade-off 0.022 %/100 m).
- Injection must go through the whole chain; nulls must include placebo dates.

## Stage 1: event-level delays
Per family f x station s x phase ph (2-8 Hz, CC >= 0.9, not edge; P = Z, S = horizontals only; Z-only S dropped):
closure of pair delays (Huber at pair level to reject cycle skips) -> tau_k (ms) with sum-zero per (f,s,ph) and full
covariance block. Keep (f,s,ph) with >= 2 events. Main set: fixed_95 families; cl90 as sensitivity.

## Stage 2: rays
PyKonal (Furlong 2024 3-D model, as scripts/sci_repeaters_tt3d.py / fig_repeater_raypaths_3d.py): trace P and S rays
from each family's median hypocentre to each station; path length per model cell L_fsc and slowness u_c.

## Stage 3: joint 4-D inversion (one linear system, P and S together)
tau_k(s,ph) = a_{f,s,ph}                      (offset: sum-zero reference of each family-station-phase series)
            + dt0_k + g_ks^ph . dx_k           (event terms, shared by P and S; joint, so trade-offs are explicit)
            + K_s(t_k)                         (station clock term, common to P and S; yearly, damped)
            + S_s^ph(t_k)                      (shallow station term per phase: epochs/yearly, temporally smoothed)
            + sum_c L_fsc u_c^ph m_c^ph(t_k)   (deep cells; m = -dlnV)
            + e
- Cells: data-driven coarse blocks: 3 regions along the ray fan (offshore MFZ west of ~124.5 W; Cape/near-shore;
  inland incl. LFE zone east of ~124.0 W) x layers 5-12, 12-20, 20-30 km (0-5 km left to station terms; layer
  boundaries adjusted to source depths 9-20 km). Refine a block into 2 only where checkerboard recovery > 0.5.
- Time: two parameterisations, compared: (a) yearly values with first-difference smoothing; (b) epochs between the
  six big quakes (2010 M6.5, 2014 M6.8, 2019 M5.6, 2021 M6.2, 2022 M6.4, 2024 M7.0). Damping toward 0.
- Identifiability by construction: clock vs shallow-P vs shallow-S at a station are separated only through Vp/Vs
  structure -> report K_s + S_s^P and S_s^S - S_s^P (clock-free) as the shallow map products.
- Weights from closure covariance; uncertainties from block bootstrap over families; lambda chosen by injection
  recovery (not L-curve). Sparse LSQR.

## Stage 4: tests (all through stages 1-3 from raw pair delays)
1. Placebo nulls: 200 random epoch-boundary sets (for b) and 200 random time shifts of the yearly grid (for a) ->
   null95 per block x epoch; max-|t| over all coefficients for multiplicity.
2. Family bootstrap (500) and sign-flip null.
3. Injection-recovery at raw-delay level with ray path lengths: (i) block checkerboard in space x alternating epochs;
   (ii) deep step (12-30 km) under the LFE zone and under the Cape after 2014 / 2022 / 2024; (iii) shallow-only change at
   a subset of stations; (iv) dVs != dVp; (v) single-station clock step; (vi) post-seismic log decay. Report recovered
   amplitude, leakage to other blocks, detection threshold = null95 / recovery.
4. Sensitivity: fixed station set (present 2008-2026 only); leave-one-station-out (KMR, KMPB first); cl90 families;
   |dx| < 50 m events; 1-4 and 4-12 Hz.
Map products: per block x epoch dv/v with sigma and detection threshold, masked where recovery < 0.5; station shallow
map per epoch (56 stations); a list of unresolvable geometries.

## Later (same framework)
Add LFE family stacks as deep (25-35 km) inland sources (extra crossing paths), then ordinary-earthquake data
(method 2) for denser coverage.

## Code
scripts/sci_repeater_4d.py (stages: closure, rays, build, invert, tests); outputs data/sci/repeater_4d/; 16 procs,
normal priority.
