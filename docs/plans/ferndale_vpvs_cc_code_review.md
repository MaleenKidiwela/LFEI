# Code + results review: cross-correlation Vp/Vs time-lapse and in-situ Vp/Vs (Ferndale) — 2026-12-01

Reviewed: scripts/sci_fd_pair_timelapse.py (620 lines), scripts/sci_fd_insitu_cc.py (444 lines), outputs
data/sci/ferndale_vpvs_cc/*, logs/fd_pair_timelapse_cc0{7,8}.log, logs/fd_insitu_cc0{7,8}.log.
Own checks (read only, small): scratchpad/vpvs_rev/c1..c6.py. No project file changed except this one.

## Verdict: GO-with-fixes

- The code does what its docstring says. No sign, mapping or algebra error found (checks below).
- The headline as worded is NOT reportable. "Slip-patch change vs 2014-21 within +-0.2-0.6 % in every bin" reads
  as a block measurement in six bins. It is a measurement on ONE path (sources south of the fault at 19-21 km
  depth -> station BK.JCC), in ONE post-M6.4 bin (E3b), from 7 rows (cc0.8) / 12 rows (cc0.7).
- The detection limit of 0.5-1.1 % holds only if nothing changed near BK.JCC or elsewhere on that path.
  With a free station term the limit is 4-5 %.
- In-situ: agree with the author, not usable below ~5-10 %; its synthetic test is 5-10 x too optimistic (fix 9).

## What the before/after M6.4 number rests on (main finding)

Pairs with >= 5 stations, cc0.8 (cc0.7 in brackets):

| | count |
|---|---|
| pairs in the fit | 804 (1097) |
| pairs that straddle the M6.4 | 27 (41); 18 earlier events, 12 later events |
| rows of those pairs with > 0.3 s of S path in the patch | 9 (17) |
| ... of which at BK.JCC (X = 1.42 s each) | 7 (12) |
| later events of the BK.JCC rows | 4-5, all in E3b (2023-02-11 .. 2024-01-12) |

- The column `n_straddle_pairs` (107 for E3b) counts pairs with one event in the bin and one in ANY other bin,
  mostly E3a-E3b and E3b-E5. It is not the number of pairs across the M6.4.
- Test, reference E1 pooled, patch E3b-E1 (est +- bootstrap 16-84 % half-range):

| fit | cc0.8 | cc0.7 |
|---|---|---|
| as run | +0.30 +- 0.45 | +0.53 +- 0.32 |
| without the BK.JCC rows of the straddling pairs (33 / 53 rows) | -0.51 +- 1.50 | +0.36 +- 1.04 |
| without the straddling pairs | -0.27 +- 1.45 | -0.52 +- 1.31 |
| only the straddling pairs, two bins (post - pre) | +0.37 +- 0.49 | +0.46 +- 0.47 |
| all pairs, two bins (post - pre) | +0.23 +- 0.34 | +0.35 +- 0.40 |
| station x time-bin terms (author's variant) | +0.04 +- 2.0 | — |

- The raw data behind it, cc0.8: BK.JCC S-P residual after the position fit by the other stations, for the 7
  straddling pairs with X = 1.42 s: -1.4, -2.3, +9.7, +11.6, +13.1, -7.5, +15.2 ms (mean +5.5 ms = +0.39 %).
  Same residual for 182 pairs inside 2014-22: median -1.0 ms, robust sigma 10.4 ms (0.7 % per row).
  So +-0.45 % is a fair sampling error for ~5 independent events on this one path.
- What is left when the straddling pairs are removed (+-1.3-1.5 %) comes from pairs inside one bin: the term
  (X_j - X_i)(c0 + c[bin]). That compares the model error seen by different source groups (aftershocks inside the
  patch vs earlier sources south of it). It is a difference in space, not in time. It carries ~10 % of the weight
  in the main fit.
- E3a-E1 and E5-E1 have no direct link to the pre-M6.4 bins with path in the patch. They are E3b-E1 plus the
  source-side differences E3a-E3b and E5-E3b. Do not report them as separate before/after measurements.
- E2-E1 (+0.07 +- 0.18 boot) is also BK.JCC: 80 of 101 rows with X > 0.3 s; leaving BK.JCC out moves it to +1.5 %
  (jackknife sigma 1.4 %). The bootstrap sigma is not the uncertainty there.

## The author's 11 points

1. Signs: correct. sp = (S-P)_j - (S-P)_i, t_j > t_i for 100 % of rows; pred = SP_j - SP_i; slope sp on pred is
   positive. Gradients are d(travel time)/d(source position) in the TM frame; the frame and the sign of G do
   not matter because dx is eliminated (they matter only for dz_fixed and the prior, both consistent).
   X columns: +X_j for the later event's bin, -X_i for the earlier: correct. Injection uses the same signs.
2. Station codes and blocks: correct. 36 stations, no duplicate STA code across networks, every row finds its
   rays, no duplicate (eid, code, phase). My own block sums equal XP / XC / XN exactly (max difference 0.0).
   Cell sums equal the ray time to 1e-14 s; ray time / eikonal time = 1.0007 (0.989-1.010).
3. Position elimination: correct. The SVD projector removes the 3 columns of weighted G from data and design.
   The prior form h = 1 - 1/sqrt(s^2 + 1) is the right square root of (I + G S^2 G^T)^-1. The prior strength
   assumes that sig is an absolute error (rule R6 says relative only): say so; the 0.1 and 0.3 km variants
   bracket it. Residual correction sqrt(m / (m - 3)) and the formal scaling are reasonable; formal is for
   comparison only, as stated.
4. Huber on projected residuals with re-projection: correct iteratively reweighted least squares for the joint
   problem. Injection in the model's own geometry leaves the residuals and so the weights unchanged.
5. Bootstrap: design correct (event draws, pair weight m_i x m_j, projection unaffected because the weight is
   constant inside a pair). Tails are heavy: E3b-E1 cc0.8 draws 2.5 / 16 / 50 / 84 / 97.5 % = -1.18 / -0.07 /
   +0.30 / +0.84 / +1.47; sd 0.71; 5 % of draws beyond 3 x the half-range. The draws that lose the few
   BK.JCC rows fall back on the +-1.5 % solution. Report the 2.5-97.5 % range as well; the 16-84 % half-range
   alone understates the 2-sigma limit (95 % half-width is 1.3 %, not 0.9 %).
6. Random-date null tests: construction correct, information small.
   - 2014-21: the 200 dates give ~4 distinct results (patch -0.34, -0.01, -0.40, -0.44 by year of the date)
     because few events carry X and 2015-2020 has 12-32 events per year. The "median -0.40, sigma 0.04" is one
     split (E1b-E1a = -0.41 +- 0.37) drawn 200 times. It is not evidence of a drift, and its robust sigma is
     not a floor. As a single sample it says: later-minus-earlier inside 2014-21 is 0.4 % (1.1 sigma).
   - 2023-24: patch +0.29 for dates in 2023, +0.14 for dates in 2024, all positive. Same size and sign as
     E5-E3b (+0.24). So the "M7.0 step" is not distinguishable from a later-minus-earlier trend inside 2023-24
     (true recovery, or aftershock sources moving with time; these data cannot tell which).
   - The '+inside' 2014-21 patch result (median +2.6 %, sigma 4 %) shows what happens without the links: unusable.
7. Floor assignment: abs68 of |null| equals |median| when all draws agree, so the floor column is that one
   split. No null test has the geometry of the M6.4 contrast (earlier source -> BK.JCC, straddling). The 2023-24
   null is a source-side test and does not apply to E3b-E1. Use: bootstrap, BK.JCC jackknife, and the BK.JCC
   residual scatter inside 2014-22 (10 ms per row) as the floor for the M6.4 contrast.
8. Slope 0.63-0.68: mostly relative-position error of run_main, not a sign or model problem.
   Slope by separation: 0.51 (< 0.2 km), 0.59, 0.64, 0.63 (1-1.5 km); the inverse regression gives 2.8, 1.4,
   1.05, 0.94. The per-pair position correction has median 0.31 km against a median separation of 0.40 km
   (ratio 0.87). Positions from catalogue picks are wrong by about the pair separation, so the prediction is
   noisy and the slope is pulled down. Residual after the position fit: 5 ms. Harmless for the fit (dx is
   free), but X and G at wrong positions matter for sources inside the block. Use the cc hypoDD positions
   (run_cc_*) for rays and predictions once a run is chosen.
9. In-situ cost function: effective-variance (York) form with median demeaning and Huber: sound. Search range
   1.2-2.6 with the at_bound flag: fine (cc0.7 E3b same-station value sits at 2.6: must be dropped, it is still
   printed as a difference of -28 %).
   Synthetic optimism: confirmed and large. The synthetic uses the model dtP (tt3d) as truth; its spread over
   stations is 26 ms, the observed one is 9 ms (observed on model slope 0.21, correlation 0.43). So the
   synthetic has ~3 x the real lever: recovered scatter 0.005-0.012 against a bootstrap sigma of 0.04-0.08.
   The synthetic "passes" say nothing about the real data. Lever (7-12 ms) is about equal to the residual
   (6.5-8 ms); plain regressions give 1.55 (S on P) and 1.81 (P on S), so the absolute value depends on the
   assumed P:S error ratio by +-0.13. The docstring's toy numbers (+-77 ms lever, +-0.01) are 10 x too good.
10. diff_job: independent bootstraps are acceptable (different events per bin). The differences are not
    reproducible between products: interseismic box E1b->E2 is -10.3 +- 4.4 % (cc0.8) and -3.2 +- 4.6 % (cc0.7);
    N-only vs NE values differ by 0.09-0.18. Real uncertainty of a difference is ~+-5-10 %.
    Verdict thresholds: 2 x sqrt(sum sd^2) on max-min passes because sd is large; it is not a test of quality.
11. Control volume: contains the pre-M6.4 sources (interseismic box). For E1a / E1b / E2 it is a source volume
    (retained 0.08-0.09), not a path control. Its E1b-E1a = -0.88 +- 0.45 (cc0.8), -0.81 +- 0.41 (cc0.7), 1.9-2.0
    sigma, is the best available sample of what a source-side contrast does with no large earthquake:
    ~0.9 %. A control for the M6.4 contrast must be a block on the BK.JCC path outside the patch, or a block
    with through-going rays and no sources (e.g. north of the fault).

## Injection test and detection limit

- "Recovered exactly by construction" is a code check only (signs, bins). It contains no information on
  detectability; recovery = 1 in the summary makes the limit 2 x bootstrap sigma.
- My synthetic recovery test (cc0.8 geometry, 30 realisations): synthetic e = (G + dG) . dx + noise, dx = the
  fitted per-pair corrections (0.31 km median), dG = a fixed error of the gradient per station, noise scaled to
  the observed residual, with and without a -1 % step at the M6.4:

| gradient error | residual | E3b-E1, no change | E3b-E1, -1 % step |
|---|---|---|---|
| 0 % | 2.6 ms | +0.01 +- 0.15 | -0.99 +- 0.15 |
| 10 % | 3.2 ms | +0.04 +- 0.30 | -0.96 +- 0.30 |
| 20 % | 4.2 ms | +0.06 +- 0.44 | -0.94 +- 0.44 |

  The observed residual (4.6 ms) matches ~20 %. So the bootstrap sigma (0.45) is the right size, the recovery
  is 0.94-0.99, and imperfect gradients add scatter but no bias. This is the test to put in the script.
- Still missing from any test: a change that is not the model's X. (a) narrow zone |y| <= 1 km: author's run
  gives 0.45-0.55, so a 2 km zone needs twice the change; (b) a change under BK.JCC or on its path outside the
  patch: maps 1:1 into the patch term (not testable with one station; sta_bin_terms gives +-2-4 %).
- Is 0.5-1.1 % justified? As a 2-sigma limit for the average along the one path, assuming no change elsewhere
  on that path: ~1 % (cc0.8: 2 x 0.45-0.5; 95 % half-width of the bootstrap 1.3 %). Not as a block limit, and
  not for E3a or E5 separately. With a station term free: 4-5 %. Without BK.JCC: ~3 %, and that number is
  the spatial comparison, not a time-lapse.

## Numbered fixes

1. (must, reporting) Replace the six-bin table as the main result by one before/after M6.4 contrast (two bins,
   or E3b-E1), and state its support: number of straddling pairs, rows with X > 0.3 s, stations, events.
2. (must, code) Rename `n_straddle_pairs`; add per contrast: pairs linking the bin to the reference directly,
   rows with X > 0.3 s in those pairs, and the share of the information from the largest station
   (e.g. formal variance without that station's rows / with).
3. (must, code) Replace the injection by the synthetic recovery test above (position error + gradient error +
   noise, before the position fit), 30+ realisations, with and without the step; take `recovery` and the
   noise-only scatter from it. Keep the exact injection as a unit check only.
4. (must, reporting) Noise for the summary = max(bootstrap, station jackknife sigma); print the 2.5-97.5 %
   bootstrap range. E2-E1: +-1.4 % (jackknife), not +-0.18.
5. (must, reporting) Random-date nulls: report the distinct splits (4 in 2014-21), not 200 draws; do not use
   their robust sigma or abs68 as a floor. Say that no null test matches the M6.4 contrast.
6. (should, code) Separate time from space: give pairs inside one bin their own static term per bin (or per
   source group), so c[bin] comes only from pairs that link bins. Report both versions.
7. (should, code) Station test for the M6.4 contrast: a BK.JCC x time-bin term alone (not all stations), and a
   control block on the BK.JCC path outside the patch. Replace or complement the control volume with one that
   holds no sources.
8. (should, data) More links across the M6.4. 27 pairs is the limit of sel_main & same_era & >= 5 stations.
   Try: min 4 stations with the 0.3 km prior (99 + straddling pairs in that variant: count the BK.JCC rows),
   sel_NE / sel_E, cc0.7 (already +5 rows), all eras with era terms, max-sep 2 km for straddling pairs only;
   look for a second station whose rays cross the patch (NC.KRP has 3 rows at cc0.7, X = 1.1 s).
9. (must, in-situ code) Synthetic: scale the true dtP to the observed lever (x ~0.34) or build it from the
   observed dtP; then the recovered scatter should match the bootstrap. Fix the toy numbers in the docstring.
10. (should, in-situ) Drop at_bound rows from the differences table; replace the verdict thresholds by fixed
    ones (e.g. spread over separation, cc and component each < 0.03) so that noisy clusters do not pass.
11. (minor) Use sd = 16-84 % half-range in both scripts or std in both; rays and predictions from the cc
    hypoDD positions when chosen; note in the docstring that the dx prior assumes absolute errors.

## Numbers I consider reportable (1 sigma; cc0.8 first, cc0.7 in brackets)

- Path-average Vp/Vs change in the slip patch, after minus before the M6.4, on the path from sources south of
  the fault (19-21 km) to BK.JCC, 1.42 s of S path in the patch, later events 2023-02 .. 2024-01:
  +0.4 +- 0.5 % (+0.5 +- 0.5 %); straddling pairs only +0.37 +- 0.49 (+0.46 +- 0.47); all pairs, two bins
  +0.23 +- 0.34 (+0.35 +- 0.40). In time: +5.5 ms of S-P at BK.JCC against 10 ms scatter per row.
  No change resolved. Support: 27 (41) pairs, 7 (12) rows at one station.
- 2-sigma detection limit for that path average: ~1 % if nothing changed near BK.JCC; 4-5 % with a free
  station term. A change confined to |y| <= 1 km must be twice as large.
- Pre-M6.4 behaviour of the same method: E1b-E1a patch -0.41 +- 0.37 (-0.51 +- 0.36); source-side (control
  volume) -0.88 +- 0.45 (-0.81 +- 0.41). So ~0.4-0.9 % appears with no large earthquake.
- Across the M7.0 (E5-E3b, aftershock sources inside the patch, source side): +0.24 +- 0.23 (+0.20 +- 0.21);
  station jackknife +-0.29 (+-0.22); variants +0.06 .. +0.54 (dz fixed). Random dates inside 2023-24 give
  +0.14 .. +0.29. Report as +0.2 +- 0.3 %, not distinguishable from the trend inside 2023-24; 2-sigma limit ~0.6 %,
  with the depth trade-off stated.
- NOT reportable: E3a-E1 and E5-E1 as separate before/after values; E2-E1 with +-0.18; the null-test floors;
  "retained 0.05-0.12" as the cost of the position fit for the M6.4 contrast (the rows that carry it have
  retained 0.53); the 0.5-1.1 % limit as a block limit.
- In-situ: slip patch static 1.70 +- 0.04 (1.74 +- 0.03) with a further +-0.13 from the P:S error ratio and
  N / NE differences of 0.09-0.18; differences between bins +-5-10 %; no change resolved; not a constraint at
  the 1 % level. Synthetic "passes" not to be quoted until fix 9.
- Data check to quote: sp vs eikonal slope 0.63 (0.68) is explained by position errors of about the pair
  separation (median correction 0.31 km at 0.40 km separation); residual after the position fit 5 ms.

---

# Re-review — 2026-12-01 (after fixes 1-11, re-run cc08 / cc07 / wide, in-situ re-run)

Reviewed: revised scripts/sci_fd_pair_timelapse.py (865 lines), scripts/sci_fd_insitu_cc.py (472 lines),
logs/fd_pair_timelapse_{cc08,cc07,wide}.log, logs/fd_insitu_cc0{7,8}.log, data/sci/ferndale_vpvs_cc/*.
Own checks: scratchpad/vpvs_rev/c7.py (path residuals at BK.JCC and NC.KHMB per selection), c8.py (component
gates per station). Outputs read only. Not checked: the *_ccpos runs and scripts/sci_fd_vpvs_timeseries.py.

## Verdict: GO

- Fixes 1-11 are implemented as asked; the time-lapse code is fit for use. Two small fixes remain (A, B below)
  and three reporting rules (C-E).
- I agree with the author's conclusion: no change resolved across the M6.4.
- BK.JCC and NC.KHMB do not disagree significantly, and nothing points to a station-side effect at either.
  Everything rests on 4-5 later events; that, not the row count, is the sample size.

## Fixes 1-11: status

| fix | status | note |
|---|---|---|
| 1 one main contrast + support | done | two_bins post-pre, links only, is the main row |
| 2 support columns | done | n_link_pairs, n_link_rows_X, link_sta_X, events, top_station / top_share |
| 3 synthetic recovery | done | recovery 0.96-1.03; scatter 0.19-0.31 %, see rule D |
| 4 noise = max(bootstrap, jackknife), 95 % range | done | E2-E1 now +-1.1-1.4 |
| 5 distinct random-date splits | done | labelled as samples, not floors |
| 6 static per bin for pairs inside a bin ('links') | done, checked in code | columns of c[bin] are zero for pairs inside one bin |
| 7 BK.JCC term, control on the path, control without sources | done | north block cannot be separated from the patch, see below |
| 8 more links | done | rows 9 -> 37-139, but later events 5 -> 5-10 |
| 9 in-situ synthetic scaled to the observed lever | done | synthetic sd 0.026 vs bootstrap 0.032 (slip patch): now consistent |
| 10 at-bound rows dropped, fixed limits 0.03 | done | no cluster passes |
| 11 one sd definition, prior note, cc positions option | done | side effect in the in-situ differences: fix A |

## Are the new selections valid uses of the product (R4-R6)?

- sel_NE, sel_E, sel_N with >= 5 stations and same_era: valid (R4 names them). They give up the N-E agreement
  test of sel_main, and it shows: the BK.JCC link rows added by sel_NE include +87, +47, +44, +41 ms
  (pairs with 4-5 other stations), and the BK.JCC mean moves from +7 ms (sel_main) to +16 ms (sel_NE).
  Report them as options, not as the main number.
- NC.KHMB: the N component fails the gate in 55 % of all rows and in every link row; that is why KHMB is absent
  from sel_main. Where N exists it agrees with E less well than at BK.JCC (|N-E| <= 15 ms in 77-86 % of rows,
  BK.JCC 92-97 %). E-only at KHMB is usable but unguarded.
- NC.KHMB is an edge path. X in the patch is 0.4-1.0 s, and X_i and X_j differ by up to 0.57 s inside one pair
  (events 0.4-1 km apart: the ray of one event is in the block, the ray of the other is not). With position
  errors of 0.3 km and an S Fresnel width of ~4 km this X is not known to better than a factor ~2.
  BK.JCC: X = 1.41-1.43 s for every row, X_i = X_j.
- sel_NEZ (Z at vertical-only stations): valid for the position fit; those stations do not cross the patch.
- All eras + era terms: valid (R5).
- >= 4 stations with dx prior 0.3 km: valid; the prior matches the observed corrections (median 0.31 km).
  R6 caveat as stated in the docstring.
- >= 3 and >= 2 stations with prior 0.1 km: NOT valid with the run_main positions. The prior is 3 x tighter than
  the observed corrections, the residual rises from 4.6 to 7-8 ms, and position error goes into the patch term.
  The author's note ("use with the cc hypoDD positions") is right; do not report these from the present runs.
- Wide product (links to 2.5 km): valid, adds nothing (sep > 0.5 km links: +-3-5 %).

## BK.JCC against NC.KHMB

S-P residual at the station after the position fit by the OTHER stations (neither BK.JCC nor NC.KHMB used),
link pairs across the M6.4 with X > 0.3 s, product cc0.7, same era:

| | BK.JCC sel_main | BK.JCC sel_E | BK.JCC sel_NE | NC.KHMB sel_E | NC.KHMB sel_NE |
|---|---|---|---|---|---|
| rows | 12 | 21 | 25 | 30 | 26 |
| later events | 4 | 4 | 5 | 4 | 4 |
| mean / median, ms | +7.1 / +5.9 | +10.8 / +11.6 | +15.7 / +8.5 | -3.9 / -5.3 | -2.5 / -4.7 |
| as Vp/Vs change | +0.50 % | +0.76 % | +1.11 % | -0.52 % | -0.29 % |
| pairs inside 2014-22, robust sigma per row | 11.5 ms | 14.7 ms | 12.7 ms | 12.3 ms | 10.4 ms |

Mean residual per later event (ms):

| later event | BK.JCC (sel_main / sel_E / sel_NE) | NC.KHMB (sel_E / sel_NE) |
|---|---|---|
| 2023-02-11 | +10 / +9 / +9 | -4 / -4 |
| 2023-06-09 | +15 / +4 / +10 | +4 / +25 |
| 2023-08-13 | -1 / -2 / +2 | -18 / -20 |
| 2024-01-12 | +4 / +15 / +22 | +4 / +1 |

- The residuals are common to a later event, and their sign differs between the two stations for the same event.
  The sample is 4 events. Event-to-event scatter: BK.JCC ~8 ms over X = 1.42 s -> +-0.3-0.4 %;
  NC.KHMB ~15-18 ms over X ~0.55 s -> +-1.3-1.6 %.
- BK.JCC +0.5..+1.1 % (+-0.4) against NC.KHMB -0.3..-0.5 % (+-1.4): a difference of about 1 sigma. Not a
  disagreement. NC.KHMB adds rows but little weight, and its X is uncertain (edge path).
- Station-side effect, three checks:
  - Response eras: every link row is same-era (BK.JCC era 2, NC.KHMB era 6). No era change in between.
  - Drift before the M6.4: residual of pairs inside 2014-22 against their time separation (0-0.5 / 0.5-2 /
    2-9 yr): BK.JCC -2.4 / +3.9 / +0.3 ms (sel_main), NC.KHMB +2.5 / +0.2 / +5.9 ms (sel_E). No drift.
  - Link pairs at the same station whose rays miss the patch (X <= 0.05 s): BK.JCC 6-9 rows, median +0.4..+3.6
    ms (robust sigma 5.5-8.5); NC.KHMB 7-12 rows, median -8.9..+6.4 ms (sigma 10-21).
    No step at BK.JCC to about +-3 ms (+-0.2 % in patch units), from few rows.
- So nothing indicates a station-side change, and the data cannot exclude one of a few ms. The patch rows at
  BK.JCC (+6..+12 ms) are not distinguishable from its no-patch rows at 2 sigma either.
- Along-path position: with the north block (y 4..8 km, same BK.JCC rays) in the model, the patch term is
  +0.09 +- 3.6 % (cc0.8), +0.09 +- 1.2 % (cc0.7). The measurement is "somewhere along the BK.JCC path north of the
  sources", not located in the patch.

## Remaining fixes and reporting rules

A. (must, in-situ code) In the differences table `sd` (16-84 % half-range) collapses: vpvs_a 1.681 +- 0.004 from
   32 pairs, 1.831 +- 0.007 from 59 pairs, against sd_std 0.03-0.09. The slope draws stick to a few values.
   It turns slip patch E3a->E3b into +6.7 +- 2.6 % (2.6 sigma); with sd_std it is +6.7 +- 5.0 %. Use
   max(sd, sd_std) in the in-situ script, and do not quote the 2.6 % anywhere.
B. (must, labels) "E1b-E1a patch (no large earthquake)" has n_link_rows_X = 0 and one link pair: under the shared
   static it is a comparison in space, not a sample of what the time-lapse does. Same for the south block
   (1 link pair). Remove both from the summary or label them so; my earlier "0.4-0.9 % appears with no large
   earthquake" should not be quoted. The usable samples are the random-date splits that have link rows
   (2014-21: -0.46..+0.04 with 1-4 rows at BK.JCC; too few to give a floor).
C. (rule) Sample size = later events with crossing rows (4-5), stated next to every M6.4 number.
D. (rule) Synthetic scatter (0.19-0.31 %) is below the bootstrap (0.4-0.5 %) because its noise is independent
   per row while the real residuals are common to an event. Use the synthetic for recovery only (as the summary
   already does); or add a per-event term (~8 ms at BK.JCC) to the synthetic noise.
E. (rule) The jackknife sigma of a contrast with 56 % of its information at one station is the shift when that
   station is removed. Quote the two things separately: sampling error (bootstrap), and "not measured without
   BK.JCC".

## Reportable numbers now (1 sigma; cc0.8, cc0.7 in brackets)

- Across the M6.4, path average along the rays from the southern sources (19-21 km) to BK.JCC, links only:
  +0.4 +- 0.5 % (+0.5 +- 0.4 %); 95 % range -0.15..+4.9 (-0.13..+2.0). No change resolved.
  Support: 27 (41) link pairs, 9 (17) rows with > 0.3 s in the patch, 7 (12) at BK.JCC, 4-5 later events
  (2023-02 .. 2024-01). In time: +5.5 (+7) ms of S-P at BK.JCC against 10-12 ms scatter per row.
- Range over the valid options (single horizontals, NE or Z, all eras, >= 4 stations with 0.3 km prior):
  +0.07..+0.78 %, each +-0.3-0.7 %. Without BK.JCC: -0.2..-0.9 % from the edge path NC.KHMB (+-1.4 %).
- 2-sigma limit for that path average: ~1 % from sampling alone; 2.3-2.6 % with the station dependence
  included (the script's number); 4-6 % with free station x time-bin terms. A change confined to
  |y| <= 1 km reads half (0.50-0.52). Not located along the path (patch vs north block not separable).
- South block, across the M6.4, links only: -0.19 +- 0.40 % (cc0.8), 141 rows at 19 stations. Well supported;
  nothing resolved.
- Across the M7.0 (E5-E3b, source side, links only): +0.27 +- 0.25 % (+0.23 +- 0.23 %), jackknife 0.29 (0.23),
  360 (416) rows at 25 + stations, with BK.JCC term +0.29 +- 0.24. Random dates inside 2023-24 give -0.13..+0.38,
  median +0.18. Report +0.2 +- 0.3 %, not distinguishable from the trend inside 2023-24; 2-sigma limit ~0.6 %.
  North block for the same contrast: +0.05 +- 0.23 (jackknife 0.49).
- Synthetic recovery of a -1 % step at the M6.4: -0.96 (cc0.8), -0.99..-1.03 (cc0.7, wide).
- In-situ: no cluster passes the fixed limits; differences between bins +-5-10 % with sd_std; no change resolved;
  not a constraint at the 1 % level.
- NOT reportable: E3b-E1 'links only' (2-5 rows; jackknife 4-7 %); E1b-E1a rows (fix B); the >= 2 / >= 3 station
  variants with 0.1 km prior from the run_main positions; sel_NE / sel_E values as the main number; the
  in-situ +6.7 +- 2.6 %; the synthetic scatter as the noise.
