# Plan v2: velocity change in and across the 2024 M7.0 slipped stretch (repeater gap) — lead-up, jump, healing
User 2026-11-30: pool many families crossing/inside the gap into a stitched interferometric curve; also do the single-number
lead-up statistic per path with a table, and healing. Supersedes plans/gap_dvv_plan.md; Fable review of v1 (GO-with-changes,
bounded-contrast test) adopted: true counts, path-length/lapse matching, common record length, label permutation + C-only
random-date null, multi pairs allowed and declared, boundary sensitivity primary, kernel-based synthetic recovery, values
already seen are stated (near15 2024 result; raw G -0.049 vs C -0.018 % that flips sign when matched on S time).

## Data (existing east-catalogue measurements; west catalogue is a later stage)
data/sci/repeater_coda_all/ (pairs_fit.parquet, station_fit.parquet; 2-4 Hz, coda from S+8 s (c8); also c15 and 1-2 Hz as
checks). Families fixed_90 (fixed_95 as sensitivity), 40.2-40.6 N. Groups fixed now:
G gap sources 125.10-124.65 W (86 families, 369 co-located pairs < 100 m); C creeping zone 124.65-124.45 W (144, 910);
W west flank < 125.10 W (east catalogue: 7, 8 — descriptive only until the west catalogue is measured).
Boundary sensitivity (primary): +-0.05 deg and the USGS FFM >= 20 % slip polygon (nc75095651); report the number of families
unambiguously inside. Pairs: separation < 100 m (per-pair source fit), coda8 present; 'multi' pairs (spanning >1 big quake)
allowed in curves (they only link times).
Matching: per station, G and C pairs are compared over a common absolute lapse range (from origin) — strata of predicted
S time (tS) where both groups have data; common tmax = the shorter record (east records end ~56 s lapse).
Exclusions: windows containing another catalogue event; pre-P noise gate; stations/epochs with instrument changes
(KCPC 2023-06/2024-05, HALS 2023-09, JEWT 2023-08/2024-02) excluded in the primary run, included as a variant; KMR from
2025-08 excluded (bad data).

## A. Stitched curves (primary for lead-up, jump and healing in one model)
Method of scripts/sci_continuous_curves.py (Fable-reviewed): per station, v_s(t) on monthly nodes with a double node at each
of the 8 quakes (jump allowed), random-walk smoothing chosen by family-holdout CV (also x0.25 / x4), Huber on increments.
New: separate curves from G pairs and from C pairs at the same station and tS stratum; network G and C curves = weighted
medians over stations; difference D(t) = G - C. Read off: (i) lead-up = D and G slopes over 2022-12-20 -> 2024-12-05 and
the final year; (ii) jump = D at the M7.0 node; (iii) healing = D over 2025-2026.
Uncertainty: family bootstrap (families are the unit), delete-one-family and delete-one-station ranges.
Nulls: random-date null on D (pseudo-quake jump node and pseudo lead-up window at dates with no M>=5.5 within 100 km,
same smoothing) — G and C both available, so this exists for curves; label permutation (G/C labels shuffled among families
at the same stations). Synthetic recovery test: inject into G pairs only, through a coda-sensitivity weighting (fraction of
the coda volume inside the slipped stretch per family-station, single-scattering ellipse at the lapse window), (a) a -0.03 %
ramp over the 2 yr before the M7.0, (b) a -0.05 % local step at the M7.0 with 1-yr healing; report recovered fraction and
the minimum detectable lead-up ramp and local step.

## B. Single-path lead-up table (descriptive, user request)
Path = family x station. For each G (and W, C for context) path with at least one CLEAN pre-M7 pair (both events after
2022-12-20 10:34, span >= 0.25 yr) or a late pair ending within 2 yr before the M7.0: dv/v of the pair, rate per yr, error,
dates, span, separation, n stations, quake spanned, 2-4 Hz and 1-2 Hz, c8 and c15. One number per path = median over its
clean pairs (rate %/yr). Table sorted by end date; compared with the distribution of C paths at the same stations and tS
(percentile of each G path among C paths). 2024 west-flank burst pairs (both events Apr-Jun 2024) labelled 'burst', excluded
from rates; for families with >= 3 events, an in-burst pair is a source-repeatability check. Upper limit stated from the
synthetic ramp of A injected into exactly these pairs.

## C. Healing from post-M7 pairs (best populated)
Pairs with both events after the M7.0: G (61 families, 288 pairs) vs C at matched stations/tS; statistic = healing rate
(dv/v per log-time decade of the pair midpoint, and per-year rate in 0-1 yr / > 1 yr) G minus C; family bootstrap, label
permutation; aftershock-period windows (first 180 d) only with the event-in-window exclusion and noise gate. Checks: coda CC
vs lapse and source-fit dx for G vs C post events (afterslip-era source changes), magnitude (G larger, M 2.6 vs 2.2) as a
covariate.

## D. Jump across the M7.0 as a bound
Exclusive pairs (G 6 families/15 pairs fixed_90; C 17/34) at matched stations and tS, 180-365 d and > 1 yr post bins only;
multi pairs as a secondary column; per-family dot plot; reported as an upper limit on the G-C contrast with A's synthetic test.

## E. Later: west catalogue measurement for W/F crossing paths (separate plan; 1-D Gil7 gradients, one-sided azimuths).

Outputs data/sci/gap_dvv/; figure drafts (paperfig style) to the user before the page. Code review before the production run.
