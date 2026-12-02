# Plan: are the deep gap families' paths really speeding up because slip below the M7.0 keeps loading them? (user 2026-11-30)

First look (NOTES 2026-11-30, exploratory): post-post pairs (> 30 d after the M7.0), station-matched healing per decade: creeping zone
C -0.004 % [-0.015, +0.004] (25 fams), shallow gap Gs (< 15 km) +0.005 [-0.001, +0.014] (23), deep gap Gd (>= 15 km, below the
0-17 km slip) +0.017 [+0.009, +0.064] (9); Gd - C +0.018 [+0.007, +0.063]; Gd > Gs in 97 % of family-bootstrap draws. Repeat timing:
Gd steady ~1.7 repeats/family/yr with no clear decay for 800 d; Gs aftershock-like burst; C ~0.9. Hypothesis (user): sustained slip
below the rupture loads the deep gap families' surroundings -> local stiffening (crack closure) / recovery near their sources.
Alternative: the afterslip-driven repeats themselves change (rupture/location/magnitude) and mimic a velocity trend.

## 0. Robustness of the first look (pre-declared number: Gd - C healing per decade, station-matched)
- Formal version in sci_gap_dvv.py (new stage 'deepheal'): family bootstrap (1000), label permutation among Gd and C families (and
  among Gd and Gs), depth threshold 12 / 15 / 18 km, fixed_95, c15 (later coda) and 1-2 Hz (b12c8), magnitude-matched subset,
  delete-one-family range (9 Gd families -> leverage per family), pairs with both events > 90 d.

## 1. Speed-up vs each family's own slip history
- Per Gd and C family: cumulative Nadeau & Johnson slip after the M7.0 from its repeats (slip_history events.csv, allM, slip_nj_cm)
  as a step function of time. For each post-post pair: dslip = slip(tj) - slip(ti) of its own family, and x = log10(t2'/t1').
- Models (station-specific intercept-free slopes as in heal): dvv ~ a*x vs dvv ~ c*dslip vs both, fitted for Gd and C; compared by
  family-holdout cross-validation. Loading predicts dv/v tracks the family's slip (c > 0, beats x for Gd); passive healing predicts x.
  Also the Gd-C contrast in c.

## 2. Where in the coda: early vs late half (same rows, same absolute windows)
- Healing per half for Gd, Gs, C (refit from windows.parquet as in the source stage), station-matched.
- Predicted ratio early/late for a change local to the Gd source region from the 3-D diffusion kernel (sampling stage code: zone =
  sphere of radius 5 / 10 km around each Gd family; l* 30 km) vs a path-uniform change (ratio 1). Report observed ratio with errors.

## 3. Are the deep repeats themselves changing? (source-stability checks, Gd vs C)
- Per post-post pair: direct P and S CC (data/sci/repeater_delays/direct.parquet), coda cc_mean and cc_slope (rows), magnitude
  difference Mj - Mi, direct-wave source offset |dx| (srcfit_pairs.csv) — each vs time since the M7.0 of the later event and vs x.
- A source trend that correlates with the dv/v trend across pairs (partial correlation given x) would point to source evolution.
- Also the dv/v trend within the subset of pairs with |Mj - Mi| <= 0.2 and |dx| < 30 m.

Outputs data/sci/gap_dvv/deepheal_*.json; figure draft (healing curves C / Gs / Gd with repeat timing) to the user.
Pre-declared: Gd - C healing (station-matched, % per decade); slip-vs-log-time CV comparison for Gd; early/late ratio for Gd.
