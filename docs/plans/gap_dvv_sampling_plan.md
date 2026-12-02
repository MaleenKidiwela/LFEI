# Plan: dv/v change inside the M7.0 slip zone from the continuous 3-D sampling fraction of each path (user 2026-11-30)

Why: G/C labels by longitude mix what paths sample (deep "gap" families ~20 km below the 0-17 km slip sample like creeping-zone
paths; user), so subset choices make results inconclusive. Replace labels with each path's coda-sensitivity fraction inside the
slip zone and regress the jump / healing / lead-up on it across ALL G and C families. Leakage already ruled out (NOTES 2026-11-30
LEAK STAGE RESULTS: covariate coef ~1, opposite sign, contrast unchanged at -0.034 %).

## Sampling fraction w per row (pair x station, common window [Tlo, Thi] from origin)
- Sensitivity kernel: 3-D diffusion kernel of Pacheco & Snieder (2005), closed form
  K(x, t) = 1/(4 pi D) (1/R1 + 1/R2) exp(-((R1 + R2)^2 - R^2) / (4 D t)), R1 = |s - x|, R2 = |x - r|, R = |s - r|, D = v l*/3,
  v = 3.5 km/s. Half-space: fraction = integral of K over the zone / integral over z >= 0 (numerical, same quadrature); averaged over
  the window times t (1.5 s step) of the row. Source = family median location with the catalogue depth (offshore fixed-depth
  families flagged), receiver = station at the surface.
- Zone: USGS FFM nc75095651 subfaults with slip >= 20 % of peak, as a vertical slab of half-thickness b around the fault plane
  (b = 1, 3, 5 km; primary 3 km = damage-zone scale), Monte-Carlo points inside; also slip-weighted (each subfault weighted by
  slip/peak) as a variant.
- Bracket l* = 10, 30, 100 km (primary 30 km); single-scattering uniform ellipsoid as a fourth kernel. Report all; pre-declare primary.

## Model (sci_gap_dvv.py fit_model with labels replaced)
Same shared station curves (+ per-station log healing column, common post/lg network terms, tS covariates). The G-indicator columns
are replaced by w: w*ramp (lead-up), w*post (jump), w*lg (healing). Coefficients = dv/v (%) INSIDE the zone (apparent dv/v =
w x zone dv/v). Pre-declared numbers: zone change at 1 yr (Jz + 1.085 Az) and zone healing Az (per decade), primary kernel.
Rows: all G and C families (the 32 stations with >= 3 families of each), same as the model stage.

## Nulls and checks
- Zone-shift null: recompute w for the same slab translated along strike (+-20, 40, 60 km east/west) and in depth (+15 km), fit
  each; is the real zone's coefficient (in units of its own w) extreme among shifted zones? (spatial random-zone null)
- Family bootstrap (200, stratified by G/C) for intervals; random-date (C-only) noise floor as before.
- Synthetic recovery test: inject a -0.5 % drop inside the zone with log healing to 0 at 3 yr through the primary kernel; recover
  with the same kernel and with the mismatched kernels (l* 10 vs 100) -> kernel dependence of the zone amplitude.
- Leverage: distribution of w over rows (G vs C, shallow vs deep G); the coefficient is only meaningful if w varies enough.
- Label checks: shallow G (0-15 km) vs C and deep G (>= 15 km) vs C with the existing label model.
Outputs data/sci/gap_dvv/sampling_*.json; figure update (panel with dv/v vs w, and w in the cross-section) as a draft to the user.
