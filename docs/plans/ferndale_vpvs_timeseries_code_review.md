# Code + results review: S-P time series, region 1 (aftershock zone, 2022-26) — 2026-12-01

Reviewed: scripts/sci_fd_vpvs_timeseries.py (765 lines; region-1 path and the slope model), logs/fd_vpvs_ts_v2_ccpos.log,
logs/fd_vpvs_ts_v2hn_mainpos.log, data/sci/ferndale_vpvs_ts/ts_v2_ccpos_*.csv.
Own checks (read only): scratchpad/ts_rev/s1..s4.py — the slope fit re-run through the script's own functions on the
v2 products with cc positions, with subsets and extra terms. Reproduced: cc08 -2.68 +- 0.87, cc07 -2.44 +- 0.95,
wide -0.92 +- 1.05 ms/decade.
NOT reviewed: regions 2-4 (interseismic, fortuna, faultcross), the figure script, the HN products themselves, the
synthetic code path line by line.

## Verdict: GO-with-fixes

- Code: no error found in the region-1 path. The slope model does what the docstring says.
- "No bin-to-bin change resolved; no M7.0 step (limit 10-20 ms)": agree, reportable.
- The negative slope with log time is a real time-ordered structure in the cc08 / cc07 rows, but it is NOT yet
  a recovery signal. It is one measurement (the three products are nested), it halves with other reasonable
  choices, it sits in the eastern half, and it depends on the direction of the along-strike offset of the pair,
  which a change of the medium should not. Report it as a candidate with the range, not as a detection.

## What the slope is, in numbers

- Common term -2.7 ms/decade, but only 2-3 % of a station-constant signal survives the position fit
  (retained_med 0.02-0.03). The pattern actually seen in the data is ~0.5 ms/decade over the stations
  (2.7 x sqrt(0.03)), against ~5 ms per row.
- Toy comparison: later events lie 0.08 km further east per decade (cc08). A 10 % gradient error gives
  0.12 s/km x 10 % x 0.08 km = 1 ms/decade of station pattern. So a migration leak is large enough.

## The questions asked (ms/decade; cc08 / cc07 / wide; +- = event bootstrap)

| check | cc08 | cc07 | wide |
|---|---|---|---|
| as run (fixed stations: 14 / 14 / 11) | -2.68 +- 0.87 | -2.44 +- 0.95 | -0.92 +- 1.05 |
| all stations | -1.63 +- 0.88 | -1.52 +- 0.88 | -1.06 +- 0.65 |
| events later than 0.3 d only | -2.20 +- 1.05 | -1.76 +- 1.22 | +0.31 +- 1.19 |
| events later than 3 d only | -3.72 +- 2.24 | -3.83 +- 2.05 | -2.14 +- 3.07 |
| events of the first 3 d only | -4.34 +- 1.99 | -3.17 +- 2.32 | -0.12 +- 2.86 |
| pairs spanning > 1 decade (71 / 99 / 149 pairs) | -2.97 +- 0.92 | -2.68 +- 1.00 | -1.31 +- 1.13 |
| pairs spanning <= 1 decade | -0.76 +- 1.81 | -0.69 +- 2.44 | +0.84 +- 2.73 |
| with offset terms (along strike, across, depth) | -2.31 +- 0.85 | -1.91 +- 0.74 | -0.99 +- 0.92 |
| ... along-strike coefficient, ms per km | -12.0 +- 3.8 | -13.8 +- 3.7 | -24.6 +- 5.6 |
| offsets <= 0.1 km in all three directions | -3.36 +- 1.19 | -2.75 +- 1.16 | -1.91 +- 1.61 |
| later event EAST of the earlier one | -3.53 +- 0.93 | -3.28 +- 1.12 | -2.43 +- 1.37 |
| later event WEST of the earlier one | +0.15 +- 1.73 | +0.29 +- 2.07 | +2.63 +- 1.81 |
| east half (x >= 8 km; 85 / 109 / 141 pairs) | -2.93 +- 0.86 | -2.81 +- 0.98 | -1.34 +- 1.14 |
| west half (191 / 249 / 347 pairs) | -0.96 +- 2.61 | -0.14 +- 2.55 | +1.12 +- 2.97 |
| separation <= 0.3 km | -3.03 +- 0.93 | -2.51 +- 0.95 | -1.79 +- 1.39 |
| log + linear time together: log term | -2.50 +- 1.03 | -2.40 +- 1.03 | -0.83 +- 1.28 |
| shuffled event times, 150 draws: sd; share beyond observed | 0.43; 0 / 150 | 0.46; 0 / 150 | 0.45; 10 / 150 |

1. Aftershock migration / along-strike trend: present and it leaks.
   - Mean along-strike offset of a pair per decade of time: +0.080 / +0.065 / +0.033 km.
   - The common term depends on the along-strike offset at 3-4 sigma (-12 to -25 ms/km). This is the imperfect
     gradient at work, measured on the real data.
   - A linear offset term removes only 0.4-0.5 ms/decade, and pairs with offsets <= 0.1 km keep the slope.
   - But the slope is -3.5 where the later event lies east and ~0 where it lies west (difference 3.6 / 3.6 / 5.1,
     about 2 sigma each, same sign in all three). A change of the medium does not know which event lies east.
   - So migration is not the whole slope and is not excluded as its cause either.
2. Depth trend: -0.010 km/decade, coefficient +20 +- 12 ms/km -> -0.2 ms/decade. Small at face value. Depth is the
   direction that mimics a common term, so this is the least constrained part.
3. Early-event quality, first hours, log-time weighting: not the cause.
   - Dropping the first 0.1 / 0.3 / 1 / 3 days keeps -2.2 to -3.7 (cc08), with growing errors.
   - cc median is 0.93-0.94 and stations per pair 6-7 at all times.
   - The slope is carried by the 71 (99) pairs that span more than a decade: 45 (56) earlier and 47 (59) later
     events; earlier events 18 in the first 0.3 d, 16 in 0.3-3 d, 10 in 3-30 d (cc08).
   - No single event: leaving out each of the four most connected events gives -2.55 to -2.82.
   - Log is preferred over linear time (linear term -0.9 +- 3.2 ms/yr beside the log term).
4. Station availability: the set is fixed (14 stations in cc08 / cc07, 11 in wide, checked in the log).
   With all stations the slope is -1.6 / -1.5 / -1.1. Leaving out BK.KNEE gives -1.34, NC.KCT -1.57 (cc07);
   the other twelve give -2.3 to -2.6.
5. Era terms and cross-era rows: not the cause. Wide with same-era rows only -1.07 +- 1.00; wide without era
   terms -0.87 +- 1.02.
6. Position trade-off: see "What the slope is". The estimate is unbiased only if the gradients are right;
   point 1 shows they are not, at the level that matters.
7. cc08 / cc07 against wide: explained, and not a confirmation.
   - cc08 rows are a subset of cc07, and every cc07 row is in wide with the identical value. They are one data
     set at three strictness levels.
   - Wide rows restricted to the cc07 rows: -2.44 (identical). Adding the sel_NE-only rows on the same 14
     stations: -1.42 +- 0.99. cc07 on the 11 stations of wide: -2.02 +- 1.29.
   - So the drop comes from the rows that fail the N-E agreement test, not from stations or era terms. The
     difference (1.0-1.5) is about 1 sigma of the added rows.
8. Error size: the synthetic no-change scatter (0.5) and the shuffled-time sd (0.45) are half the bootstrap sd
   (0.8-1.0). Use the bootstrap. "5 x the synthetic scatter" must not be quoted.

## Fixes

1. (must, reporting) The pre-declared main product for region 1 is wide. Lead with wide (-0.9 +- 1.0) and give
   cc07 / cc08 as the strict-selection checks, not the other way round.
2. (must, code) Add to the slope table: with offset terms (and the along-strike coefficient), offsets <= 0.1 km,
   later event east / west, all stations, events after 0.3 d and after 3 d, pairs spanning > / <= 1 decade,
   east / west half, shuffled-event-time null. All are one fit each.
3. (must, reporting) Slope noise = max(bootstrap, station jackknife); do not use the synthetic scatter. State
   that the products are nested.
4. (should, code) Report the raw size: slope x sqrt(retained) in ms/decade of station pattern, and the pattern
   itself (mean residual per station vs log time for the pairs spanning > 1 decade), so the reader sees what
   is fitted.
5. (should, test) Migration test with the measured leak: fit the per-station gradient correction on same-bin
   pairs ('grad_corr' exists for the bins) and re-fit the slope; and a synthetic with the observed offsets
   and a gradient error fixed to reproduce -12 to -25 ms/km.
6. (should, test) The east half carries it: split the east half by along-strike position and give the
   slope per cluster with event counts (59-77 events in total).
7. (minor) Print in the log which bins / pairs the slope uses and the 0.01 d clip (14 min).

## Reportable statements

- Bins: "For aftershock sources on the M6.4 plane, the S-P time common to the stations shows no resolved change
  between any two time bins from 7 hours to 3 years after the M6.4 (each +-3-9 ms, 1 sigma), and no step at the
  M7.0 (+0.8 +- 10 ms; 2-sigma limit 10-20 ms)." The M6.4 step itself is not measured here.
- Trend: "The common S-P time decreases with log time since the M6.4 by 0.9 to 2.7 ms per decade depending on
  the data selection (wide -0.9 +- 1.0; strict selection -2.4 +- 1.4 and -2.7 +- 0.8; all stations -1.1 to
  -1.6 +- 0.7-0.9). This is 1 to 3 sigma, and the selections share their data."
- Caveats to print with it:
  - sign is that of a recovery (S-P shrinking), size -0.03 to -0.13 % per decade if it all lies in the box;
  - a change at shallow depth shared by the stations gives the same signal and cannot be separated in this region;
  - only 2-3 % of a station-constant signal survives the position fit, so the fitted pattern is ~0.5 ms/decade;
  - the common term depends on the along-strike offset of the pair (-12 to -25 ms/km), later events lie
    0.03-0.08 km further east per decade, and the trend is seen only where the later event lies east
    (-2.4 to -3.5) and not where it lies west (+0.2 to +2.6);
  - it comes from the eastern half (x >= 8 km, 59-77 events).
- Wording: "candidate trend, consistent in sign with recovery, not separable from aftershock migration or from
  a shallow change". Not "recovery detected", not "seen in every product" (they are one data set).
- E minus A (0-3 d to 90-365 d): -5.3 +- 4.0 ms (cc08), -5.1 +- 5.1 (cc07), wide E minus A1 -0.7 +- 4.7:
  not resolved.

---

# Fault-crossing + M6.4 v2 review — 2026-12-01

Read: logs/fd_vpvs_ts_v2_ccpos.log, logs/fd_vpvs_ts_v2hn_mainpos.log (faultcross and slope sections),
logs/fd_pair_timelapse_v2{cc07,cc08}_{ccpos,mainpos}.log, logs/fd_pair_timelapse_v2hn0{7,8}_*.log,
figures/fd_vpvs_fault_v2_ccpos.png, fd_vpvs_timeseries_v2_ccpos.png. Code read: load_rows era_major / sp_extra and
the --rays-extra merge in sci_fd_pair_timelapse.py; prep / run_fit of the fault-crossing model. Small checks: ray codes
of the three ray sets, HN link rows by era rule. No re-fits.

## Verdict: GO-with-fixes

- M6.4 before/after with HN: GO. This is now the best number of the project, and its limit is justified.
- Fault-crossing series: code correct, but the headline P4-P2 -0.62 +- 0.24 % is NOT an M6.4 result
  (fixes F1-F3).
- Region-1 fixes 1-7: all applied (wide leads; slope table with subsets, shuffle null, per-station pattern,
  gradient correction, east clusters; products stated as nested; clip printed).

## Checklist

1. Fault-crossing model (X clip, common term, all stations): coded as described.
   - X < 0.3 s set to 0 so that partly crossing stations help fit the common term: fine.
   - The path term is "crossing stations minus the others". Crossing link rows: wide BK.JCC 30, NC.KHMB 23
     (an edge path); cc07 / cc08 BK.JCC 10 / 4.
   - Any change under BK.JCC / NC.KHMB, or on their paths outside the zone, maps 1:1 into it.
   - Without the common term (no_common) P4-P2 is +0.1 +- 0.3 and P4-P3b +0.0: the negative values come with
     the common term.
   - The common term is a constant at all stations, which is the pattern of a depth shift. The later sources
     are 0.33-0.37 km deeper (off_z of P3b-P2 and P4-P2). With the gradient correction, P3b-P2 becomes
     -0.0 +- 0.1 and P4-P2 -0.4 +- 0.2.
2. era_major and the HN / 56 ray merge: correct.
   - Ray codes do not collide: the 56-station sets have none of the HN codes; ferndale_4d_hn has 8 codes.
   - HN rays are run_main positions only, so HN runs are mainpos. That is consistent; 56-station mainpos and
     ccpos differ by < 0.05 %.
   - era_major matters for NP.1586 only: 24 of its 28 era_major link rows cross the strict 2022-06-30 boundary
     (strict keeps 4). A pure time offset or a constant group delay cancels in S-P at one station; gain changes
     do not matter. Only a frequency-dependent phase change between Z (P) and the horizontals (S) would.
   - The boundary test of the HN review (+0.2 +- 4.8 ms, n 49) does not exclude ~5 ms = 0.3 % on NP.1586 rows.
     Leaving NP.1586 out moves the main estimate by +0.16. Keep strict / major / HN-out side by side.
3. Per-event synthetic noise: synthetic scatter is still about half the bootstrap (M6.4 0.11 vs 0.17; fault
   0.08-0.13 vs 0.2-0.3; slope 0.52 vs 1.0). The limits use 2 x max(bootstrap, jackknife) / recovery, which I
   checked against the columns. Fine; keep the synthetic for recovery only.
4. 'without BK.JCC', top_share and jackknife: consistent in the M6.4 runs (jk ~ |est - without|, e.g.
   cc08 ccpos 0.08 vs -0.36, jk 0.45). Two problems:
   - fault-crossing cc08 / cc07 print jk_sigma 1380 % / 18-62 %. The contrast is (near) not estimable without
     BK.JCC; print "not measured without BK.JCC" (F4);
   - share_path_sta is NaN whenever the path station is not the top station (p1586, p15821 runs); compute it
     always (F6).
5. Slope: done as asked. New facts:
   - wide+hn all stations -1.15 +- 0.42 (shuffle 1 of 150);
   - the east / west asymmetry remains in every product: later event east -2.1..-3.6, west +0.4..+2.4;
   - the per-station pattern in cc07 is half from BK.KNEE (weight 0.30) and NC.KCT (0.22);
   - the per-station gradient correction gives -0.4 (wide), -2.2..-2.4 (cc07 / cc08), -0.56 +- 0.70 (wide+hn).
   - The candidate status stands.
6. Figures:
   - The % axis of region 1 is right (10 ms over 1.40 s = 0.71 %).
   - Fault-crossing panel: the P1 point (+-21 %) sets the y range and squashes the rest. Drop non-estimable
     points (P1 in wide, all P5) or mark them; use +-2 %.
   - Grey bands: they are the noise of one no-quake contrast, not a median of several. Label them that way.

## The fault-crossing numbers (% at fixed Vp along the fault-zone path; est +- noise)

| contrast | wide | wide+hn | cc07 | cc08 | no_common (wide) |
|---|---|---|---|---|---|
| P3a-P2 (doublet, before the M6.4) | +0.09 +- 0.54 | +0.01 +- 0.52 | -0.13 +- 1.5 | -0.07 +- 1.6 | +0.2 |
| P3b-P2 (swarm, before the M6.4) | -0.30 +- 0.20 | -0.31 +- 0.20 | -0.37 / -0.39, not measured without JCC | -0.41, idem | +0.1 |
| P3b-P3a (floor) | -0.39 +- 0.56 | | -0.26, idem | -0.34, idem | -0.1 |
| P4-P3b (across the M6.4) | -0.32 +- 0.29 | | -0.05 +- 0.30 | -0.07 +- 0.44 | -0.0 |
| P4-P2 | -0.62 +- 0.32 | -0.61 +- 0.26 | -0.41..-0.43, idem | -0.48, idem | +0.1 |

P4 has 6 events and 4 later events in the links. P5 has 1 event.

## Fixes

F1. (must, reporting) Do not report P4-P2 as an M6.4 effect. Half of it (-0.3) is P3b-P2, before the M6.4
    (during the swarm, sources moving 0.3 km deeper). The pre-declared contrast is P4-P3b: -0.3 +- 0.3 (wide),
    -0.05 +- 0.3 (cc07).
F2. (must, reporting) Print no_common and grad_corr next to the main row, and state that the path term equals
    "crossing stations minus the rest": a change near BK.JCC / NC.KHMB or anywhere on their paths reads the same.
F3. (must, reporting) Report wide and cc07 together. The difference (-0.32 vs -0.05 across the M6.4) comes
    with NC.KHMB (edge path, N fails in its link rows) and the cross-era rows of wide.
F4. (must, code) Jackknife: when a station's removal leaves the contrast not estimable or near-singular, print
    "not measured without <station>" instead of a number. Mark P1-P2 (wide sd 21 %) and every P5 contrast as not
    estimable. Drop them from the figure.
F5. (should) In the M6.4 path-residual table, give each station's link mean minus its own pre-M6.4 median
    (baseline).
    - NP.15821: +7.7 - (-3.7) = +11 ms = +0.75 %.
    - BK.JCC: +3.7 ms = +0.26 %.
    - NP.1586: -3.1 ms = -0.21 %.
    Station-to-station spread ~0.4 %, as expected from 6 later events.
F6. (minor) share_path_sta computed for the path station always.
F7. (minor, figure) as in point 6.

## Reportable statements

- M6.4, slip patch, path average along the rays from the southern sources (19-21 km) north to BK.JCC and the
  strong-motion stations NP.1586 (Loleta), NP.15821 and CE.89255 (Fortuna); cc0.7, era_major, links only:
  +0.07 +- 0.25 % (noise = station jackknife; bootstrap 0.17).
  - Support: 80 link pairs, 73 crossing rows at 11 stations, 13 later events.
  - Variants: strict era +0.14 +- 0.26; cc0.8 -0.06 +- 0.17; HN left out +0.25 (bootstrap 0.29, jackknife
    0.89); 56 stations cc0.8 with cc positions +0.08 +- 0.45 (jackknife); range over the link options
    -0.06..+0.27.
  - Leaving out any one crossing station: -0.03..+0.22.
  - "No change resolved across the M6.4."
- 2-sigma detection limit for that path average: 0.5 % (0.35-0.51 over the variants), if there is no change
  near the crossing stations.
  - With free station x time-bin terms at every station: 1.3 % (+0.14 +- 0.66).
  - With the north block in the model the estimate stays +0.02 +- 0.36: with HN the patch is now separable
    from the path north of the fault (before HN it was not).
  - A change confined to |y| <= 1 km reads half.
- Fault-crossing, sources = interseismic clusters: "Across the M6.4 the path term changes by -0.3 +- 0.3 %
  (wide; cc07 -0.05 +- 0.3); no change resolved. A change of the same size appears before the M6.4
  (P3b-P2 -0.3 +- 0.2 %) while the sources moved 0.3 km deeper; the term depends on the source-side common term
  and on two crossing stations."
- Aftershock zone slope: unchanged from the section above. With wide+HN on all stations -1.15 +- 0.42 ms/decade;
  candidate trend, not separable from migration (east / west asymmetry) or from a shallow change.
