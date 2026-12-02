# Plan: velocity change in and across the 2024 M7.0 slipped stretch (the repeater gap), from repeating earthquakes (user 2026-11-30)

## Question
The M7.0 broke a repeater-poor stretch of the Mendocino fault (125.1–124.65 W; 0/70 M≥2.9 events were repeaters before it).
Do families that sample that stretch across time show (1) a larger coseismic dv/v drop inside the slipped stretch than in the
creeping zone next to it, and (2) larger changes on paths that cross the slipped stretch than on paths that do not?

## Families (counts from data/sci/repeaters_*/clusters.csv, 40.2–40.6 N, ≥1 event before and ≥1 after 2024-12-05 18:44)
| group | definition (family median location) | strict (fixed_95/west_95, dedup by shared EventIDs) | looser (_90) |
| G gap sources | 125.10–124.65 W | ~16 | ~27 |
| W west flank | 125.30–125.10 W (waves to the onshore stations cross G) | 12–14 | 14–16 |
| F far west | < 125.30 W | 4 | 9 |
| C creeping-zone control | 124.65–124.45 W | 53 | 59 |
Most G/W/F families have ONE pre-M7 event (so they were not "families before the M7" in the gap test); a single pre event is
enough for pre–post pairs. Notable: F2383/2211 (2 → 8, 5 km), F5055/4609 (2 → 11–16, 16 km), pre events in 2024
(F5545 = F6107 12 h before; F5327 Apr 2024; F4979 Sep 2024), deep families 20–24 km under the slip's east end (looser rule).
Group definitions are fixed now, before any measurement; sensitivity: boundaries ±0.05° and the FFM ≥ 20 % slip polygon
(USGS nc75095651) instead of longitude bands.

## Data and measurements
1. East catalogue (fixed_95/fixed_90): pairs already measured (data/sci/repeater_delays, data/sci/repeater_coda_all: 2–4 Hz
   and 1–2 Hz coda, co-located pairs < 100 m from the per-pair direct-wave source fit). Re-use; check which G/C pairs exist.
2. West catalogue (west_95/west_90; waveforms data/sci/repeaters_west/wf, 56 stations, records to +150 s): NOT measured yet.
   Generalise scripts/sci_repeater_delays.py and scripts/sci_repeater_coda_joint.py with --in DIR (catalogue dir) and
   --out DIR (no change to defaults); run delays + per-pair source fit (dt0, dx, dy, dz; Furlong 3-D gradients — check the
   3-D model covers 125.3–126.4 W, else 1-D Gil7 gradients as in sci_repeaters_west.py) → coda windows → fits.
   Families present in both catalogues are measured once (east catalogue preferred, same EventIDs).
3. Measured quantities per pair × station: coda dv/v (2–4 Hz, coda from S+8 s; also S+15 s; 1–2 Hz), and the direct S and P
   residual after the 4-parameter source fit (secondary).

## Statistics (pre-declared)
- Pairs used: exclusive M7.0 pairs (first event before, second after the M7.0, no other M≥5.5 within 100 km between, except
  pairs whose pre event is ≥ 1 yr after the 2022 M6.4 — reported separately as "clean" pairs).
- Primary statistic S1 (question 1): family-level median coda dv/v step, G minus C, at matched stations (stations with data
  for both groups), in matched bins of post-event delay after the M7.0 (0–30 d, 30–180 d, 180–365 d, > 1 yr), combined with
  equal bin weights. Matching by post delay is required because healing is fast and G post events cluster early (afterslip).
  Also match by pre-event age (pre event < 3 yr vs older) as a sensitivity.
- Primary statistic S2 (question 2): for W and F families, per-station coda and direct-S changes vs the fraction of the
  source–station ray inside the slipped stretch (straight ray in map view and the 3-D ray from sci_repeater_4d_rays where
  available); compare with C families at the same stations (whose rays do not cross G).
- Uncertainty: family bootstrap (families are the independent unit; stations share events).
- Nulls: (a) random-date null test — the same pair structure with a pseudo-quake date (pairs spanning a random date, no M≥5.5
  within 100 km between, same post-delay bins), G minus C; (b) label permutation — G/C labels shuffled among the families of
  the two groups with the same station matching.
- Synthetic recovery test: inject −0.05 % into windows of G families only (and into crossing paths only for S2), run the whole
  chain, report recovered fraction and the minimum detectable G−C difference.
- Report effect sizes with intervals; with ~16 G families expect only large contrasts to be detectable — state it as an
  upper limit if not detected.

## Known issues / questions for review
- Coda at 8–20 s lapse samples tens of km around source and station, so G and C coda volumes overlap; S1 measures a diluted
  contrast. Is a short-lapse window (S+3–8 s, sensitive nearer the source) usable despite source-offset leakage?
- Early post events are in the aftershock sequence: high background noise and possibly aftershock coda in the window → SNR gate
  using pre-P noise of each record; drop windows where another catalogue event falls within the record.
- Offshore depths fixed at 10 km and 4–6 km location scatter: group boundaries vs scatter (±0.05° sensitivity).
- Single pre event per family: all pairs of a family share it → family-level medians, not pair counts.
- Source changes: post-M7 repeats may be slightly different ruptures (larger slip rate) — check coda CC vs lapse and the
  source-fit dx between pre and post events for G vs C.
Outputs: data/sci/gap_dvv/; figures drafts to the user before any page (figures/paper style, scripts/paperfig.py).
