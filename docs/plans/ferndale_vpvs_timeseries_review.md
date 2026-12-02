# Plan review: Vp/Vs time series where sources repeat (Ferndale) — 2026-12-01

Reviewed: plans/ferndale_vpvs_timeseries_plan.md, with plans/ferndale_vpvs_refine_advice.md,
plans/ferndale_vpvs_cc_code_review.md, plans/ferndale_ccdt_code_review.md (R4-R6), scripts/sci_fd_pair_timelapse.py
(docstring and loaders of the version being fixed).
Own checks (read only, seconds each): scratchpad/ts_rev/k1..k8.py. Positions run_cc_main, fault coordinates of
poster_ferndale_fault_slip.py, rays data/sci/ferndale_4d_all56 (run_main positions; the _cc ray directory is still empty).
No project file changed except this one. No Vp/Vs estimate was computed; only counts, geometry and noise levels.

## Verdict: GO-with-changes

The idea is right and regions 1 and 2 have enough links for a time series. Four things must change before code:

- Region 1 has no pre-M6.4 baseline (2 link pairs). Its series starts at the first aftershocks. It can show recovery
  after the M6.4 and a step across the M7.0, not the M6.4 step itself.
- Region 3 as declared (2014 vs post-M6.4) is not feasible: 0 link pairs in every product. The later events at the
  Fortuna end are not at the 2014 source (2 of 59 within 1 km; the others 2-6.5 km away, mostly shallower or deeper).
- A term common to all stations is 90-97 % absorbed by the per-pair position fit (stations lie on one side of the
  sources). The measurement survives, but with 3-6 x larger sigma than the row count suggests, and it leans on the
  model gradients. This sets the detection limit and the tests.
- What is measured is an S-P time change common to the stations, in ms. Calling it "Vp/Vs change in the region" needs
  three stated assumptions (answer to the key question below).

## Key question: how to separate, and what the result means

Physical picture, toy numbers. Two events 0.5 km apart inside the region, 7 stations. S-P difference per station:
1. relative position: (gS - gP) . dx, |gS - gP| = 0.12 s/km, so 0.5 km gives up to 60 ms, pattern over stations
   follows the take-off directions;
2. a change of the medium near the source between the two origin times: X_k c. For sources inside the region X_k is the
   S time from the source to where the ray leaves the box: region 1 median 1.4 s (0.8-3.2), region 2 1.1 s (0.8-1.6),
   region 3 0.5 s (0.3-0.85). 1 % gives 14 / 11 / 5 ms, nearly the same at every station (spread over stations 20-40 %);
3. a change near a station: one value per station x time bin, any pattern.

What can and cannot be separated:

- (2) against (1). Measured: the fraction of a station-constant signal that survives the elimination of dx is
  0.03 (region 1), 0.08 (region 2), 0.27 (region 3) (median over pairs with >= 5 stations; 0.014 at 5-6 stations,
  0.04-0.05 at >= 10 in region 1). Fixing dz barely helps (0.04 / 0.11 / 0.37): the trade-off is with a shift
  towards or away from the network, not only with depth. Using the box X_k instead of a constant: 0.07 / 0.06 / 0.44.
  The estimate stays unbiased if the gradients are right; its variance is sigma_row^2 / sum(retained x rows).
  Pairs with 4 stations carry no information on a common term (4 unknowns): the link criterion must be >= 5.
- (2) against (3). With one source cluster a common term and a set of free station x bin terms are the same thing:
  not separable. The plan's "station x time-bin terms as the check" only works as deviations from the station mean
  (sum to zero). They then test whether the change is uniform over stations; they do not tell a source-region change
  from a shallow change that all stations share. After a M6.4 all near stations were shaken, so a shared shallow
  S-velocity drop is the expected alternative. Size: 0.5 % over 1 s of shallow S path = 5 ms, the same as 0.4 %
  over 1.4 s at the source.
  Only a second source group seen by the same stations in the same bins removes the station side. Checked:
  off-plane events after the M6.4 (|y| > 4 km, 118 events) have 0-3 link pairs per bin pair: no such control for
  region 1. Available instead: (a) region 2 across the M6.4 (swarm b -> post-M6.4, 15-30 links, sources 6 km south of
  the plane): station side + region-2 source side over 2022 -> 2023-26; (b) west half minus east half of region 1
  (difference free of station terms, common part lost).
- Vp/Vs against velocity. S-P is origin-free, P alone is not: a P delay common to all stations goes into the origin
  time. So only S-P is measured. A drop of Vp and Vs by the same 1 % (Vp/Vs unchanged) gives 0.44 x 1 % x TS in S-P
  and would be read as +0.44 % "Vp/Vs". The number is "S-P change expressed as Vp/Vs change at fixed Vp".
- Source migration. dx is fitted per pair, so migration is harmless with exact gradients. With a gradient error
  the leftover is dG . dx; it averages out only if the link pairs have no preferred direction. Measured mean signed
  offset of link pairs (later minus earlier, km; scatter in brackets):
  region 1: <= 0.2 (0.3-0.5) in every contrast: acceptable;
  region 2: 2015-16 -> 2018-21 dy -0.57 (0.36); 2018-21 -> swarm a dz -0.23 (0.15); 2018-21 -> swarm b dz +0.27 (0.10);
  swarm b -> post dy +0.24 (0.30); region 3: 2014 -> 2015-22 dx +0.42 (0.03), dy +0.41 (0.08).
  Bin centroids in region 2 move by 1-2 km (x 9.1 -> 7.7 -> 6.8 -> 7.5; y -4.3 -> -5.6 -> -6.1 -> -5.6; depth 18.2 ->
  19.0 -> 18.6 -> 19.5 km). Region 2 is a migrating source, linked by the tails of the clusters. Toy size:
  0.25 km x 0.12 s/km x 20 % gradient error = 6 ms per row, coherent over the link pairs, against a predicted
  sigma of 1.2-2.5 ms. This is the main risk in region 2.

Is the result "Vp/Vs change in the region"? Not as it stands. Reportable wording: "change of S-P time common to the
stations, for sources in region R, between bins A and B: d ms (+- noise); equal to p % Vp/Vs over the X s of S path
inside the box if (i) the change lies in the box, (ii) Vp did not change, (iii) no shallow change is shared by the
stations". (i) cannot be tested from inside one region (the whole shared path is equivalent); (iii) is bounded only
by region 2 across the M6.4 and by the station-deviation terms.

## Feasibility counts

Link pair = both events in the region, one in each bin, separation <= 1.5 km. Products: cc08 = ferndale_ccdt sel_main
same era; cc07 = ferndale_ccdt_s07 sel_main same era; wide = ferndale_ccdt_s07 sel_NE all eras (needs station x era
terms, R5). Stations per pair: median 2-3 in the product, 7 among pairs with >= 5.

Noise preview (pairs inside one bin, common term after the dx fit, pair level; real sigma will be larger because
events repeat in pairs): per-row equivalent 6-9 ms (cc08), 10-13 ms (wide). Predicted 1-sigma of one direct contrast:
- region 1: 2.5-6 ms (cc08), 2.0-3.8 ms (wide) = 0.15-0.4 % at X = 1.4 s; 2-sigma limit about 0.5-1 % per bin;
- region 2: 1.3-2.5 ms (cc08), 1.2-1.9 ms (wide) = 0.1-0.2 % at X = 1.1 s, before the migration term;
- region 3 inside 2014: 0.7-1.5 ms = 0.15-0.3 % at X = 0.5 s.
A logarithmic recovery of 1 % at 1 day to 0 at 1000 days is 0.33 % per decade: 0-0.3 d to 90-365 d = 3.3 decades in
bin centres, about 1 % = 14 ms, against 3-6 ms for that contrast: resolvable at 2-4 sigma if it exists at that size;
0.3 % total would not be.

## Final bins per region (events; link pairs with >= 4 / >= 5 stations in cc08 | cc07 | wide)

Region 1, aftershock zone (|y| <= 3, x -10..35, depth 14-24 km), events after the M6.4 only (396):

| bin | events |
|---|---|
| A1 M6.4 + 0-0.3 d | 101 |
| A2 0.3-3 d | 78 |
| B 3-30 d (plan's 3-10 and 10-30 merged; 10-30 d has 12 events) | 37 |
| D 30-90 d | 24 |
| E 90-365 d = REFERENCE | 72 |
| F 1 yr - M7.0 (halves F1 / F2 split at 2024-04-28 for the floor) | 47 (23 / 24) |
| H after M7.0, first year (first event 2025-03-03, 88 d after) | 23 |
| I more than 1 yr after M7.0 | 14 |
| plan's M7.0 + 0-30 d | 0: drop |

| contrast | cc08 | cc07 | wide |
|---|---|---|---|
| A1 - A2 | 22 / 11 | 36 / 17 | 89 / 62 |
| A1 - B | 8 / 6 | 18 / 11 | 42 / 28 |
| A1 - E | 5 / 2 | 8 / 4 | 31 / 10 |
| A2 - B | 20 / 14 | 28 / 21 | 46 / 33 |
| A2 - E | 15 / 12 | 29 / 19 | 44 / 25 |
| B - E | 18 / 9 | 27 / 19 | 46 / 34 |
| B - D | 3 / 2 | 4 / 3 | 10 / 8 |
| D - E | 17 / 16 | 23 / 18 | 30 / 25 |
| D - F | 7 / 6 | 9 / 7 | 28 / 20 |
| E - F | 39 / 28 | 50 / 37 | 126 / 96 |
| F1 - F2 (floor) | 9 / 8 | 9 / 9 | 17 / 14 |
| E - H | 11 / 6 | 16 / 10 | 51 / 37 |
| E - I | 10 / 4 | 15 / 4 | 53 / 43 |
| F - H (M7.0 step) | 18 / 14 | 25 / 17 | 45 / 33 |
| F - I | 27 / 21 | 30 / 23 | 43 / 36 |
| H - I | 10 / 9 | 15 / 14 | 20 / 19 |
| pre-M6.4 - any post bin | 2 / 1 | 2 / 1 | 8 / - |

- Reference: E (90-365 d), not 30-90 d. D has 24 events and 1-8 links to A, B and H; E links to every bin.
- Largest-station share of link rows 0.09-0.25 (no BK.JCC-type dependence); 10-28 stations per contrast.
- In cc08, merge H + I ("after M7.0") and A1 + A2 for the main series; keep them separate in wide.
- Station set changes: BK.BLAS, GHOP, JCC, PETL, WLKR, JEWT have no rows in 0-30 d; 16-17 stations with >= 10 link rows
  in A-B, 25 from E on.

Region 2, interseismic clusters (x 5-10.5, y -8.5..-3.5, depth 15-22 km; the plan's "4-6 km south" misses the
2021-22 swarm, which sits at y -7..-6 in the cc positions), 105 events:

| bin | events |
|---|---|
| P1 2015-16 (2015-16 swarm) | 21 |
| 2014; 2017 (7 events at y -4, no links to any bin) | 1; 7: drop |
| P2 2018 - doublet (plan's yearly bins 2018-2021 merged: 4, 2, 6, 9 events) | 21 |
| P3a doublet - 2022-01-27 | 23 |
| P3b 2022-01-27 - M6.4 | 24 |
| P4 after M6.4 (2023-02 .. 2024-07, one in 2026-07) | 8 |

| contrast | cc08 | cc07 | wide |
|---|---|---|---|
| P1 - P2 | 5 / 0 | 13 / 0 | 62 / 51 |
| P1 - P3a | 12 / 9 | 16 / 10 | 33 / 30 |
| P2 - P3a (swarm onset) | 22 / 15 | 37 / 25 | 55 / 41 |
| P2 - P3b | 35 / 26 | 59 / 46 | 89 / 76 |
| P3a - P3b (floor inside the swarm) | 38 / 29 | 60 / 43 | 99 / 71 |
| P3b - P4 (across the M6.4) | 20 / 15 | 24 / 21 | 31 / 30 |
| P2 - P4 | 9 / 2 | 12 / 6 | 26 / 18 |

- Reference: P2. The plan's floor "2014-18 vs 2019-21" does not exist here (P1-P2 has 0 links at >= 5 stations in the
  same-era products); use P3a - P3b, and P1 - P2 in wide only.
- P4 rests on 4-6 later events: say so.

Region 3, Fortuna (x 26-31, |y| <= 2, depth 16-20 km), events before the M6.4 (83):

| bin | events |
|---|---|
| Q1 2014 Mar-Jun | 31 |
| Q2 2014 Jul | 24 |
| Q3 2014 Aug-Dec | 17 |
| Q4 2015-22 (2015: 5, 2018: 4, 2021-22: 2) | 11 |
| after M6.4 | 4 in the box, 0 links: not a bin |

| contrast | cc08 | cc07 | wide |
|---|---|---|---|
| Q1 - Q2 | 56 / 30 | 79 / 52 | 151 / 104 |
| Q2 - Q3 | 38 / 30 | 48 / 36 | 91 / 71 |
| Q1 - Q3 | 13 / 5 | 24 / 9 | 100 / 64 |
| Q3 - Q4 | 7 / 6 | 14 / 8 | 28 / 20 |
| Q2 - Q4 | 5 / 1 | 8 / 3 | 35 / 26 |
| Q1 - Q4 | 1 / 0 | 2 / 0 | 51 / 40 |
| 2014 - post-M6.4 | 0 | 0 | 0 (wide 2.5 km product: 6 pairs at >= 4, none at >= 5) |

- Role: the quiet-period floor (months inside 2014) and 2014 -> 2015-22 in wide. Best geometry of the three
  (retained 0.27), smallest X (0.5 s).

## Numbered changes

1. (must) Region 3: drop "2014 vs post-M6.4" from the pre-declared list. Use region 3 as the no-large-earthquake
   floor (Q1-Q2, Q2-Q3) plus 2014 -> 2015-22.
2. (must) Region 1: events after the M6.4 only; state that the M6.4 step is not measured. Bins as above, reference E.
   Pre-declared: A1 (or A) to E recovery, slope per decade of time, and F -> H across the M7.0 (first event 88 d after).
3. (must) Region 2: box y -8.5..-3.5; bins P1, P2, P3a, P3b, P4; reference P2; pre-declared P2 -> P3 (swarm onset) and
   P3b -> P4 (across the M6.4, read as station side + source side).
4. (must) Links need >= 5 stations (exact dx elimination + common term). Report links at >= 5; a dx-prior variant may
   use 4 as a check only.
5. (must) Model: per region one common term per bin (X = constant, result in ms) as the main version, and the box-X
   version (per cent) next to it. Print per contrast: sum(retained x rows), retained median, links, events on each
   side, stations, largest-station share. Bin terms from link pairs only ('links' form of the script).
6. (must) Station x time-bin terms as deviations from the station mean (sum to zero per bin), only for stations
   with >= 10 link rows in both bins. Report their scatter and any dependence on distance from the rupture. State
   that a shallow change shared by all stations is not separable inside one region.
7. (must) Station side across the M6.4: report region 2 P3b -> P4 on the stations common with region 1, and the
   west-minus-east difference inside region 1 (split near x = 8 km) as the station-free quantity.
8. (must) Fixed station set per contrast chain: main run with stations present in every bin of the chain (0-30 d
   lacks six BK stations); all-station run as a variant. The retained part of the common term depends on the set.
9. (must) Migration control: print the mean signed offset of link pairs per contrast with its scatter; variant with
   link pairs weighted or thinned to zero mean offset; variant with a static per-station gradient correction fitted
   on same-bin pairs. Matching bin centroids is not enough (links are the cluster tails).
10. (must) Synthetic recovery test with the real pairs and stations, signal added before the dx fit, 30+ realisations:
    (a) nothing; (b) steps -0.3 / -1 / -3 % x X at the M7.0 and the swarm onset; (c) logarithmic curve in region 1,
    -1 % and -0.3 % at 1 day, zero at 1000 days, evaluated at each event time (not at bin centres); (d) the same with
    20 % gradient error AND a systematic offset of the later events equal to the measured mean offsets (region 2
    values above); (e) a shallow change: station-constant 5 ms, and 5 ms at the 8 nearest stations only; (f) equal
    Vp and Vs drop of 1 % (shows the 0.44 factor). Detection limit = 2 x scatter of (a) with (d) / recovery.
11. (must) Floors from real data: F1 - F2 (region 1), P3a - P3b (region 2), Q1 - Q2 and Q2 - Q3 (region 3). Report each
    as one sample with its links, not as a distribution. The plan's "2014-18 vs 2019-21" is available only in wide.
12. (must) Wording and units: main axis ms of S-P common to the stations; second axis per cent "Vp/Vs-equivalent
    at fixed Vp over X s in the box". Conditions (i)-(iii) in the caption.
13. (should) Main product by region: region 1 needs wide (all eras + station x era terms) for A1, D, H, I; cc08 and
    cc07 as checks with merged bins. Regions 2 and 3: cc07 same era as main, wide for P1-P2 and Q4.
14. (should) Region 1 recovery: besides bins, fit one slope per decade of time since the M6.4 using event times
    (uses the 49-74 pairs inside A1 as well). 101 of the 179 events of the first 3 days fall in the first 7 hours.
    Check that A1 rows are not dominated by overlapping-event windows (cc and SNR by bin).
15. (should) Rays and gradients from the cc positions (ferndale_4d_all56_cc, still empty) before the production
    run; run_main as the variant. dz fixed vs free is not the relevant pair of variants here; use dx free vs dx from
    the cc hypoDD positions, noting that hypoDD used the same cc times.
16. (should) Figure: one row per region. Left: time series in ms (right axis per cent), 1- and 2-sigma bars, floor
    band from change 11, detection-limit line from change 10, the recovered -1 % logarithmic curve as a thin line,
    vertical lines at the M6.8 2014, doublet, M6.4, M7.0; region 1 on a log time axis since the M6.4 with a break at
    the M7.0. Strip below: links at >= 5 stations and events per bin. Right: map and section, true scale, sources
    coloured by bin, link pairs as line segments (shows migration), stations sized by link rows. No pre-M6.4 point in
    region 1; region 3 labelled "no large earthquake: floor".
17. (minor) Keep R5 / R6: same era or era terms, errors as relative weights, noise = max(bootstrap over events,
    station jackknife), 2.5-97.5 % ranges. Same-bin pairs in region 1 wide show a non-zero mean common term
    (+1.8 ms, later minus earlier): check its origin in the code review before reading any contrast.
