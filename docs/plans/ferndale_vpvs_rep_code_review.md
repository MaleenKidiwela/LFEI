# Code + results review: repeater-only S-P time-lapse after the M6.4 — 2026-12-01

Reviewed: scripts/sci_fd_vpvs_rep.py (373 lines), logs/fd_vpvs_rep.log, data/sci/ferndale_vpvs_rep/*.
Own checks (read only): scratchpad/rep_rev/r1.py, r2.py. They use the script's own load / post_rows and the fit of
sci_fd_pair_timelapse.py on the main set (hn_NE_major, fixed_90). Reproduced: 3158 rows, 212 pairs.
Not reviewed: fig_fd_vpvs_rep.py.

## Verdict: GO-with-fixes

- No code error found. The slope is robust to every choice I tried: -1.1 to -1.5 ms/decade, 2.2-3 sigma.
- The author's sign reading is correct. The synthetic is labelled in a way that invites the wrong reading (fix 1).
- This is the strongest time-lapse signal in the project. It is a candidate, not yet a detection:
  - it is a subset of the region-1 data, not independent;
  - no no-quake calibration exists at the 1 ms/decade level;
  - it rests mostly on 14 pairs that link the first 3 days to > 30 days.

## Sign (verified)

- sp = (S-P)_j - (S-P)_i with t_j > t_i (100 % of rows, checked in the first review). The column is
  L = log10 t_j - log10 t_i > 0. So S-P(t) = const + s log10 t, and s < 0 means S-P was LARGER early and shrinks.
- In the code's convention, c > 0 (Vp/Vs up at fixed Vp, i.e. S slower) adds +X c to S-P. The synthetic 'syn_log'
  has c = -1 % at 1 d rising to 0 at 1000 d. That is a Vp/Vs DEFICIT early: S-P smaller early, rising, +5.0
  ms/decade (log: +5.02; expected about 13.5 ms over 3 decades = +4.5, plus the clip at 1 d).
- The observed -1.46 is the opposite: an S-P EXCESS early that decays. Two readings:
  - Vs-only change (fixed Vp): Vp/Vs higher early by 0.11 % per decade of time over the 1.35 s of S path in the box.
  - Equal Vp and Vs drop: S-P = T_S - T_P scales with both, so a drop delta raises S-P by 0.44 delta T_S. Then
    1.46 ms/decade = a velocity drop of 0.25 % per decade over the same path.
  - Both are the usual post-seismic picture: velocities reduced at the M6.4 and healing with log time.
- Sampled span: ~0.25 d to ~4 yr, 3.2 decades. Total about 4.7 ms: 0.35 % Vp/Vs (Vs-only) or 0.8 % velocity
  (equal drop), first day minus 4 years, IF the change lies along those 1.35 s of path.
- Bins agree: A2-E +2.2 +- 0.7 ms, B-E +3.9 +- 0.9 ms, F-E -3.4 +- 1.6 ms (S-P larger early). These are
  bootstrap only.
- The M7.0 step H = +1.6 +- 2.3 ms: a coseismic drop would make it positive; not resolved, 2-sigma ~5 ms (0.35 %).

## Checklist

1. Prior choice and co-location.
   - The prior damps corrections to the CATALOGUE relative position: hypoDD run_main offsets, median 346 m.
   - For true repeaters the correct correction is minus the catalogue offset. A tight prior around the catalogue
     forbids exactly that, so the residual sequence 18.6 / 11.5 / 6.5 / 5.1 / 4.7 ms measures the catalogue
     error, not a lack of co-location.
   - Check: free per-pair corrections point back toward co-location (cos with the offset: median -0.95; 83 % of
     pairs < -0.7). |correction + offset| / |offset| has median 0.37, i.e. ~0.1 km apart within the data noise.
   - With the co-located reference (residual + G . offset) and a tight prior: residual 7.9 ms at 0.01 km
     (catalogue reference 18.6), 6.2 at 0.03, 5.1 at 0.1. The slope is -1.32 +- 0.66, -1.47 +- 0.46, -1.41 +- 0.46.
   - So the fixed_90 families are co-located to ~0.1 km, and the slope does not depend on the position treatment.
2. Retained share: weighted L column after the projection divided by before it (Huber weights in both). Correct.
   - 0.39 vs 0.06-0.11 in region 1 is real: 15 stations per pair (6-7 in region 1), HN azimuths, and the prior.
   - Free position still gives 0.37.
3. Synthetic: response exact by linearity (+5.02 for syn_log, 10 for the step). Scatter 0.25 is below the
   bootstrap 0.59, as in the other scripts. Use it for response only (the script already uses max(bootstrap, jk)).
4. Bins: bootstrap sigma only, and few links (A1: 1 link pair; A2 / B: 8 pairs, 6 later events). Add the
   jackknife; drop A1.
5. Shallow change, clock or response drift.
   - Clock: cancels in S-P at one station.
   - Response: a pure delay or gain change cancels. A drift common to 17+ stations of five networks with a
     log-time shape is not plausible.
   - Shallow change from shaking: such damage scales with shaking, so near stations should carry more.
     - Stations <= 25 km from the rupture centre: -1.63 +- 0.63; the rest (median 41 km, to 74 km): -1.39 +- 0.62.
     - Strong-motion (NP / CE, soft Eel River sites): -1.54 +- 0.90; the rest: -1.43 +- 0.69.
     - Per-station slopes against distance: +0.05 ms/decade per 10 km. Far stations (B935 64 km -3.4 +- 1.3;
       KMR 64 km -1.1 +- 0.7) show it as well.
     - So no shaking-scaled near-station effect at the +-0.6 level. A uniform shallow change at every station
       out to 70 km cannot be excluded by these data, but it would be unusual.
6. HN / era handling: consistent with the reviewed products (hn_v2_s07 sel_NE, all eras + station x era terms,
   era_major column). Strict -1.46 +- 0.52; HN left out -1.36 +- 0.81; strict cc07 / cc08 -1.42 / -1.67 +- 0.9.
   The jackknife is computed for the main variant only (NaN elsewhere).

Other facts from my checks:
- Magnitude trend: later family members are smaller (-0.09 magnitude units per decade; correlation -0.18). With a
  magnitude-difference term: L -1.14 +- 0.53 (dM +1.9 +- 2.1 ms per unit). The slope shrinks by 20 %.
- Which pairs carry it:
  - earlier event in the first 3 d, later after 30 d: -1.25 +- 0.43 (14 pairs);
  - both in the first 3 d: -1.7 +- 4.3 (20 pairs);
  - both after 30 d: -1.4 +- 2.6 (149 pairs).
  The long-span pairs are families 4309 / 4318 at the Fortuna end (x ~30 km; first events 5.6 h and 7.6 h after
  the M6.4). Without the x >= 25 km families: -1.96 +- 1.31; without 4309: -1.67 +- 0.86.
- East / west asymmetry of region 1 is gone (later east -1.45 +- 1.17, west -1.31 +- 1.68). That was the point of
  the test.
- Independence: the repeater pairs are rows of the same products and mostly of the region-1 box. This is the
  migration-free SUBSET of region 1 giving the same sign and size, not a second data set.
- No-quake reference: sd 2-2000 ms/decade, unusable. The method's systematic error at 1 ms/decade is therefore
  uncalibrated. The shuffled-time null (sd 0.28) tests the time order only.

## Fixes

1. (must, wording) Rename syn_log to "Vp/Vs deficit of 1 % at 1 d recovering by 1000 d (+5 ms/decade)", or flip it to
   an excess / velocity drop (-5 ms/decade) so that it matches the hypothesis. State the physical reading of the
   sign in the log and the figure.
2. (must) Main position treatment: free position (>= 5 stations) or the co-located reference with a tight prior.
   Replace the docstring sentence "the fixed_90 families are not co-located to ~10 m" by: catalogue offsets are
   wrong by ~0.3 km; the data place family members within ~0.1 km.
3. (must) Bins: station jackknife, noise = max; drop A1 (one link pair).
4. (must) Add to the output: magnitude-difference variant; near / far and HN / rest station split; per-station
   slopes vs distance; the 'first 3 d to > 30 d' subset.
5. (should) Jackknife for every product variant (NaN now) and for the leave-family-out runs.
6. (must, reporting) State that this is a subset of region 1 (same products), carried by the pairs linking the
   first 3 days to later times and by two Fortuna-end families; no no-quake calibration.
7. (should) No-quake test that has power: same-family pairs from 2014-21 against log time since the 2014 M6.8, or
   random pseudo-origins with the same pair-span distribution.

## Reportable statement (correct sign)

"For pairs of repeating earthquakes in the same family on the 2022 M6.4 fault (212 pairs, 41 families, 126
events, 42 stations, 2022-26), the S-P time common to the stations decreases with log time since the M6.4 by
1.5 +- 0.6 ms per decade (1 sigma; -1.1 to -2.5 over position treatments, products, era rules, family sets and a
magnitude term). S-P was larger early. This is the sign of a seismic-velocity reduction at the M6.4 that heals
with log time.
- If it lies along the 1.35 s of S path around the sources, it is a Vp/Vs excess of 0.11 % per decade at fixed Vp,
  or an equal Vp and Vs reduction of 0.25 % per decade: about 0.35 % or 0.8 % between the first day and four years.
- It is the same at stations 7 to 70 km away, so it is not a near-station shaking effect at the +-0.6 ms/decade
  level.
- It cannot be located along the path (a shallow change of the same size at every station gives the same
  signal), and Vp cannot be separated from Vs.
- It rests mainly on 14 pairs linking the first three days to later times, chiefly two families at the Fortuna
  end. The method has no no-quake calibration at this level.
- No step at the M7.0 (+1.6 +- 2.3 ms)."

Plain version: early aftershock repeaters show 2-4 ms more S-P than the same sources months later, about 2.5
sigma; consistent with healing, not yet a detection.

---

# Re-check — 2026-12-01 (after fixes 1-7)

Read: logs/fd_vpvs_rep.log (new run), figures/fd_vpvs_rep.png. No re-fits.

## Verdict: GO

Fixes 1-7 are in. Two quoting corrections (no-quake test, figure title) and two cosmetic ones remain; none
changes a number.

## Fixes

| fix | status |
|---|---|
| 1 sign and synthetic | done. syn_heal (+1 % Vp/Vs excess at 1 d decaying by 1000 d) reads -5.1 ms/decade; SIGN line in the log; figure x label "negative = S-P larger early = velocity reduction healing" |
| 2 position | done. Main = co-located reference, prior 0.03 km: -1.47 +- 0.52. Co-located 0.01 / 0.1, catalogue 0.1 and free give -1.32..-1.46 |
| 3 bins | done. Jackknife in; A1 merged. A-E +3.4 +- 1.2, B-E +3.1 +- 1.4, D-E +1.2 +- 1.7, F-E -0.3 +- 1.0 ms: S-P larger early, decaying |
| 4 extra outputs | done. Magnitude term -1.38 +- 0.58; first 3 d -> after 30 d -1.59 +- 0.64 (14 pairs); station splits; per-station slopes vs distance |
| 5 jackknife everywhere | done (jk 0.40-0.84 over the variants; noise = max) |
| 6 reporting | done. OBSERVATION / UNRESOLVED ASPECTS block in the log and on the figure |
| 7 no-quake test | done, but quote it differently (below) |

New numbers to note:
- log + linear: log term -1.58 +- 0.66, linear +0.4 +- 1.2 ms/yr. A drift does not take the log signal.
- Both events after 30 d: +0.9 +- 2.2 (no constraint late). Both in the first 3 d: -3.8 +- 1.7.
- Without the Fortuna-end families: -1.14 +- 1.26. West families: -0.6 +- 1.9. The two largest western families
  read +7.0 +- 5.5 and +1.8 +- 3.3. The family chi2 is fine (6.2 / 8).
- Near stations alone: -0.67 +- 2.04 (11 stations; no power). Far stations: -1.37 +- 0.73. Per-station slopes
  against distance: -0.39 +- 0.22 ms/decade per 10 km, i.e. if anything larger at far stations. That is the
  opposite of a near-station effect scaled by shaking.
  - This replaces my earlier "same at near and far (-1.63 vs -1.39)", which came from a joint split fit.
  - Quote the distance trend and the far-station value.

## The no-quake test: construction and how to quote it

- (a) Same-family pairs beside the fault, 2014-21, against log time since the 2014 M6.8: -6.3 +- 4.2 ms/decade.
  - The period is not quake-free. It is 0.3-7 years after the 2014 M6.8.
  - The spans are 0.04 decades (median), and no pair links the first days to later times (n_early_late 0).
    So the column is in effect linear time: s / (t ln 10).
  - At t = 2-7 yr this is a common S-P trend of roughly -0.2 to -0.6 ms/yr, 1.5 sigma. It does not test an
    early-time log signal.
  - Do NOT quote -6.3 +- 4.2 next to -1.47 on the same ms/decade axis. That reads as a "null four times larger
    than the signal", which it is not.
  - Quote it as a linear trend: "repeaters beside the fault in 2014-21 show no resolved common S-P trend
    (about -0.4 +- 0.3 ms/yr)". Better, fit a linear-time column (ms/yr) to those pairs and print that number.
  - The post-M6.4 fit with a free linear term already absorbs any such drift (log -1.58 +- 0.66).
- (b) Pseudo-origins with the post-M6.4 span distribution: 11 pairs per origin, sd 11-14 ms/decade. No power;
  quote it as such.
- So: "The method has no quake-free calibration for an early-time log signal" stays an unresolved aspect.

## Figure

- The sign is stated correctly: x label, synthetic note, and panel (c) shows S-P above the reference early.
- Title: add the condition. "~0.35 % Vp/Vs or ~0.8 % equal Vp, Vs" holds only "if the change lies along the
  1.35 s of S path near the sources". Panel (b)'s top axis says so; the title does not.
- Panel (b): remove the 2014-21 point from the ms/decade axis, or give it in ms/yr in a note, labelled
  "2014-21, after the 2014 M6.8".
- Cosmetic: the value labels of 'west half' and 'both events after 30 d' overlap their bars.

## Final reportable statement

"Observation. After the 2022 M6.4, pairs of repeating earthquakes in the same family on the fault (212 pairs, 41
families, 126 events, 42 stations, 2022-26) show the S-P time common to the stations decreasing with log time
since the M6.4: -1.5 +- 0.5 ms per decade (1 sigma, max of event bootstrap and station jackknife; 2.8 sigma;
-1.3 to -1.9 over position treatment, products, response-era rules, family sets, a magnitude term and a free
linear-time term). S-P was larger early: relative to 90-365 days it was +3.4 +- 1.2 ms in the first 3 days and
+3.1 +- 1.4 ms at 3-30 days. This is the sign of a seismic-velocity reduction at the M6.4 that heals with log time.
If the change lies along the 1.35 s of S path near the sources, it is a Vp/Vs excess of 0.11 +- 0.04 % per decade
at fixed Vp, or an equal Vp and Vs reduction of 0.25 +- 0.09 % per decade: about 0.35 % or 0.8 % between day 1 and
year 4. No step at the M7.0 (+1.3 +- 1.8 ms).

Unresolved aspects:
- location along the path: a change in the fault zone near the sources and a shallow change shared by the
  stations give the same signal. It is not larger at stations near the rupture (per-station slopes -0.4 +- 0.2
  ms/decade per 10 km; stations beyond 25 km alone -1.4 +- 0.7), so a shaking-scaled near-station effect is
  not favoured;
- Vp against Vs: only S-P is measured;
- support: carried mainly by the 14 pairs linking the first 3 days to later times (-1.6 +- 0.6), chiefly the
  families at the Fortuna end (without them -1.1 +- 1.3). The repeater pairs are the migration-free subset of the
  region-1 data (same sign and size there), not a second data set;
- calibration: no quake-free period tests an early-time log signal. Repeaters beside the fault in 2014-21
  (after the 2014 M6.8) show no resolved linear trend of the common S-P (about -0.4 +- 0.3 ms/yr)."

---

# Time-split and afterslip review — 2026-12-01

Read: scripts/sci_fd_vpvs_timesplit.py (189 lines), scripts/sci_fd_vpvs_afterslip.py (223 lines; docstrings, bin
merging, chi2 and shuffle code), logs/fd_vpvs_timesplit.log, logs/fd_vpvs_afterslip.log. No re-fits; figures not
reviewed.

## Verdict: GO

Both scripts do what they say. The numbers are right as printed, but two quoting rules apply (Δchi2 and the
time-split). Neither test locates the healing.

## Time-split of the M6.4 before / after contrast

| later events | estimate | link pairs | later events | rows through the patch |
|---|---|---|---|---|
| 0-180 d (median 88 d) | +0.18 +- 0.30 % | 34 | 7 | 36 |
| > 180 d (median 388 d) | -0.01 +- 0.35 % | 46 | 6 | 37 |

- Continuous coefficient: +0.15 +- 1.12 % per decade. Prediction: -0.11 % per decade, i.e. 0.07 % between the
  bin medians. No power: the noise is 4-5 x the predicted difference. The observed sign agrees, but that means
  nothing here.
- Bin merging: a rule fixed in the code (merge a bin with fewer than --min-links link pairs into its neighbour,
  not across the M7.0). It is not tuned on the result. Fine; print which bins were merged and why.
- Sign convention: c = post - pre in the patch, > 0 = Vp/Vs up. A decaying excess gives c(t) = C - 0.109 % log t.
  Correct.
- What it tests: the patch term compares crossing with non-crossing stations. A change common to all stations
  (shallow at every station, or at the sources) does not enter it. So it tests only "the healing lies in the slip
  patch along the crossing rays", and it cannot test even that.
- 56-station version: no power (+0.29 +- 1.0 and +0.36 +- 0.93).

## Healing against afterslip

1. Deficit sign: deficit = afterslip still to come (cm), large early, decreasing. "Excess follows afterslip"
   predicts b > 0. Observed +0.015 +- 0.029 alone and -0.03 +- 0.03 beside the log term: zero. Rate: +1.5e-4 +-
   1.2e-4 ms per cm/yr, 1.2 sigma. Convention correct.
2. chi2 comparison: chi2 = |projected residual|^2 with the Huber weights of EACH fit. The weights differ between
   models.
   - The errors are relative (rule R6): chi2 / row ~2.6.
   - Rows of one event are correlated.
   - So +56 / +51 are not chi2(1) differences, and must not be quoted as significance.
   - The shuffled-family null is the right calibration. Observed Δchi2 +56 against a shuffled median +71; 63 of
     200 shuffled curves fit as well as the family's own.
   - Fix (should): compare with the Huber weights frozen from the log fit, and quote Δchi2 / (chi2 per row) or
     the shuffle rank only.
3. Nadeau-Johnson slip, first event of a new family adds no slip: correct as coded. All 9 families with >= 4 pairs
   are new after the M6.4.
   - NJ scaling is an assumption for new aftershock families: their slip per repeat is uncertain by about x2,
     which matters because one coefficient b is shared across families.
   - The deficit is cut at the catalogue end (2026-12-01), so late deficits are slightly low. Minor.
   - The fixed_90 / allM mismatch does not matter: the script uses fixed_90 throughout, for both the pairs and the
     curves.
4. Across families: +0.09 +- 0.04 ms/decade per cm. Its weight sits on 4309 / 4318 (34 cm, -1.3 / -1.9 +- 0.7-0.9)
   against 4507 / 4580 (76-78 cm, +1.9 +- 1.9, +4.7 +- 3.9). That is two eastern against two western families:
   - quote it as "no sign that larger afterslip goes with a larger S-P excess";
   - not as a positive relation. The earlier family chi2 (6.2 for 8) says the family slopes are consistent with
     one common value.

## What this means for locating the healing

- The excess follows log time since the M6.4 as well as or better than the family's own afterslip. A random
  family's afterslip curve does as well as its own. So there is no evidence that the change is tied to slip on
  the family's patch.
- This favours, but does not prove, a process with one time law for all sources:
  - a shallow change shared by the stations (no increase toward the rupture: -0.4 +- 0.2 ms/decade per 10 km);
  - broad crustal healing around the sources;
  - fault-zone healing that follows log time since the M6.4 everywhere rather than local afterslip.
  The data do not separate these three.
- The slip-patch path (time-split, before / after) is not a constraint. Its 2-sigma limit (~0.5 %) is 5 x the
  healing seen across the bin medians.

## Reportable statements

- "Split by the time of the later event, the M6.4 before / after change along the rays through the slip patch is
  +0.18 +- 0.30 % (later events 0-180 days) and -0.01 +- 0.35 % (after 180 days). The repeater healing predicts a
  difference of 0.07 %; the split cannot test it."
- "The repeater S-P excess follows log time since the M6.4 (-1.3 +- 0.5 ms per decade) and not the remaining
  afterslip or the repeat rate of each family. Coefficients of both are consistent with zero, and another
  family's afterslip curve fits as well as the family's own (63 of 200 permutations). There is no sign that
  larger afterslip goes with a larger excess."
- "The healing is therefore not tied to the local afterslip. It is consistent with a change that follows one
  time law at all sources — near the surface under the stations, in the crust around the sources, or in the fault
  zone — which the data cannot tell apart."

---

# Straddle review — 2026-12-01

Read: scripts/sci_fd_vpvs_straddle.py (docstring and model), logs/fd_vpvs_straddle.log. No re-fits; figure not
reviewed.

## Verdict: GO (two small additions)

The model is right and the numbers are right as printed. Nothing is resolved; the limits are the result.

## Author's checklist

1. Co-located reference over 8-year gaps.
   - Same treatment as the main repeater fit (e' = e + G . catalogue offset, prior 0.03 km). Sound for fixed_90
     families: the main review found members within ~0.1 km.
   - But the step column is a constant over stations, and ~60 % of a constant looks like a position shift
     (retained 0.39).
   - A residual position error of 0.05-0.1 km not allowed by the 0.03 km prior could leak a few ms into the step.
     This matters more here than for the slope: older pick geometry for the pre-M6.4 events.
   - Fix (should): add prior 0.1 km and position free (>= 5 stations) for the step and cross models, as the main
     repeater fit has.
2. Fault-zone box 12-24 km against sources at 19.5-27 km.
   - Families 1829, 1919, 3913 and 4194 lie at 25.5-27 km, below the box, and their rays enter it from below on
     the way north. That is fine: X is the ray's own S time inside the box.
   - The large X of 4194 (5.6 s) is a ray that runs along strike inside |y| <= 3 km to a station at the other end.
     Legitimate, but such along-strike rays weight the term heavily. State it.
   - The term is "crossing rays minus the rest". A change common to all stations is in the step, not here.
3. Era terms for straddling pairs.
   - When a station changes response era between 2021 and 2023, its era term coincides with the step at that
     station, and those rows lose their weight for the step. That costs power, not bias.
   - Same-era cc07 gives the same step (+1.25 +- 1.30 ms). Fine.
4. Family 4012: +2.7 +- 1.3 ms, 2 sigma, from 2 earlier and 4 later events. One family of seven at 2 sigma is what
   chance gives. Report it in the per-family table only, not as a finding.
   - Crossing rows: 4012 31 of 59, 3913 12, 2301 10.
   - Per-family fault-zone noise: 3913 0.27 % (two later events, both at 88 d), 4012 1.8 %, 2301 2.5 %.
   - So the pooled +-0.16 % rests on the shared common term and mostly on 3913 and 4012. Say "families 3913 and
     4012", not 4012 alone.

## Other points

- Healing comparison is right in sign and size. The repeater curve predicts -0.28 ms at these later events
  relative to 90-365 d, so this test measures what remained of the M6.4 change 2 months to 3.5 years later, not
  the early healing.
- No-quake pseudo step: +2.7 +- 3.9 ms (10 pairs). No power; quote it as such.
- The synthetic recovers the +3 ms step and the +1 % along X exactly; scatter 0.83 ms and 0.07 % is below the
  noise, as usual.

## Reportable statements (plain)

- "Seven repeating families south of the fault had events both before and after the M6.4: 26 pairs, with later
  events 53 days to 3.5 years after it. Across the M6.4 their S-P time common to the stations changed by
  +1.3 +- 1.3 ms (1 sigma; +1.25 to +1.37 over products and response-era rules). No change is resolved.
  2-sigma limit about 2.6 ms: 0.2 % in Vp/Vs at fixed Vp, or 0.45 % for an equal drop of Vp and Vs, if spread over
  1.35 s of S path."
- "Along the S paths through the fault zone (rays crossing the zone compared with the others) the change is
  -0.14 +- 0.16 % (2-sigma limit about 0.3 %), mostly from families 3913 and 4012."
- "These later events come after most of the healing seen by the on-fault repeaters (predicted difference
  -0.3 ms), so the test bounds the part of the M6.4 change that remained after two months, not the early part."
- Open points:
  - positions over 8-year gaps (only the 0.03 km prior run);
  - no quake-free reference with power (+2.7 +- 3.9 ms);
  - the single family 4012 at +2.7 +- 1.3 ms is not significant among seven.

### Position check run (author, 2026-12-01)
prior 0.1 km: step +0.5+-1.7 ms, fault-zone -0.11+-0.13 %; free positions (>=5 sta): step -0.2+-3.3 ms, fault-zone -0.10+-0.13 %. Conclusion unchanged.
