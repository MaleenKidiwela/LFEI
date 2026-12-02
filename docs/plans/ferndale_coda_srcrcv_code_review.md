# Code review: scripts/sci_fd_coda_srcrcv.py (+ fig_fd_coda_srcrcv.py), Fable, 2026-12-02

Reviewed against plans/ferndale_coda_srcrcv_plan.md and plans/ferndale_coda_srcrcv_review.md (13 items), the smoke outputs, and
the finished provisional production run (data/sci/ferndale_coda_srcrcv/, logs/fd_coda_srcrcv.log). Small checks were run in the
scratchpad: single fits, at most about 20 refits, OMP=1.

## Verdict: GO after fixes

The core fit is correct, and the Q1 value with its jackknife sd can be reported now. The checks behind that:
- i/j map to rows of clusters.csv, and t_i < t_j in all 23 510 rows.
- The step and healing columns have the right signs. Positive values mean faster; the healing term a·log10(1+Δt/1 d) is positive for recovery.
- The R_s gauge is well posed: no free C, a soft level row and free steps per station.
- Huber IRLS matches steps8.
- The delete-one-family, delete-20 %-event and delete-20 %-reference jackknife factors are right.
- The two-stage fit lines up with the joint fit column for column.

Two pieces need fixing before their numbers are quoted. The random-date null has a real bug (fix 1). The label test does not control
what the author's departures say it controls (fix 2). The S-P conversion (departure 4) overstates the prediction (fix 3).

## Checks of the author's departures
1. **8 km buffer, 12 km as buf12.** Accepted. buf12 gives Q1 +0.0153 against +0.0112, inside the error.
2. **Label pool (36 families, |dr| ≤ 15 km widened to 30).** The code is correct, but the test is weak. The pool has only 9 families beyond 50 km and 2 beyond 60 km
   (695 at 74 km and 4763 at 102 km). The on-fault families sit at 54-84 km, with a median of 63 km. Families **259 and 2929 are in all 200 draws**, and
   the label median distance is 50 km (43-57). So the draws are far from independent, and label_sd 0.0049 understates family-to-family scatter.
   Within the label draws, lab value against distance has a correlation of -0.31.
3. **Gates: the null keeps the steps8 gate, the jackknife keeps the full-data gate.** The jackknife choice is right. The null gating causes the bug in fix 1.
4. **S-P to coda conversion (+0.015 %/decade).** The arithmetic of the plan is right:
   0.0015 s / 1.35 s = 0.11 %/decade (fixed Vp), or 0.25 %/decade (equal Vp and Vs) for the S-P time of about 0.59 s, times f = 5-10 %.
   The picture behind f does not fit how station_fit dv/v is measured, though. sci_repeater_coda_joint.py fits **delay = intercept + E·t per station
   and pair**, and dv/v = -slope. A change confined to a compact near-source zone delays every coda wave by about the same amount
   (one outgoing pass, a/v ≈ 1.35 s × δ). That delay is constant in lapse time, so the station intercept absorbs it. In 3-D diffusion the
   time spent within radius a of the source also tends to a constant, a²/2D. Only the growth of near-source time with lapse
   enters the slope, so 0.006-0.025 %/decade is an **upper bound**, and the true sensitivity could be several times smaller.
   The 'healing fixed at S-P' fit (Q1 +0.003) is therefore an extreme case, not a central one.
   The same argument applies to Q1: F measures changes over a broad near-source volume (≳10-20 km, which grows with lapse), not the fault zone.
5. **Synthetic b''.** The shape is as in the review: -0.16 % flat to 50 km, then decaying to -0.03 % at 140 km, applied as the mean of the source and station values. The code matches.
   Result: Q1 reads **+0.017** (pooled), +0.018 (heal0) and +0.014 (dcov). That is larger than the observed +0.011.
6. **Per-station chi2 with formal sds.** Chi2 is 48.5/36. The formal sd of Q1 (0.0040) is 2.3 times smaller than the jackknife sd (0.0092), and pair-level noise is
   common to all stations of a pair. The chi2 is not calibrated in either direction, so it is descriptive only (fix 6).

## Bugs and required fixes
1. **Random-date null drops the real M7.0 step (bug).** In Model.__init__, the exclusivity gate of each component is computed against qt = QT + tr.
   For tr on or after about 2024-04, the on-fault pre-M7.0 events lie before tr, so on:s_M7.0 fails the gate and is left out.
   Production null.csv shows real_on:s_M7.0 = NaN for 2024-04-18, 2024-05-29 and 2024-07-08. In those fits on:s_null soaks up the M7.0 step:
   +0.0072, +0.0074 and +0.0081. With the main-model columns forced, I get +0.0038, +0.0033 and +0.0043.
   Fix: gate the real components on QT only, use the main model's component set in every null fit, and gate only s_null against QT + tr.
   Also restrict dates to the windows the plan declares (2023-04..2024-08 and 2025-04..2026-06). Drop 2014-07-13, which has 2 different families.
   The corrected 16 dates give a mean of -0.0014, sd 0.0039 and z ≈ 3.2. **This must not be reported as significance.**
   - All usable dates lie in one 15-month window before the M7.0, and none after it passes the gate.
   - Neighbouring dates share events.
   - The values rise steadily from -0.008 (mid-2023) to +0.004 (mid-2024). That is a trend, not scatter. It is the signature of time structure in the
     on-fault data that the log-healing term does not capture.
   - The null sd (0.004) is less than half the event-jackknife sd of Q1 (0.009).

   Report it as descriptive, with that trend shown.
2. **Label test: say what it calibrates, and calibrate it against the distance confound.**
   - With the injected b'' (real data plus the pattern), Q1 moves +0.0165 while three fixed label draws move -0.001, +0.003 and -0.001.
     The pool families sit at ≤ 58 km, on the flat part of the pattern, so **the label test does not absorb a smooth distance pattern beyond 50 km**.
   - Required:
     - (a) Print the per-slot candidate counts and the number of distinct families used, and flag fixed slots.
     - (b) Re-run the label test (same 200 draws) on data plus b'' and on data plus d (healing). Report the z under each confound.
     - (c) Report the label mean evaluated at the on-fault median distance (a regression on lab_r70_med within the draws), alongside z.
     - (d) Run the label test for pooled_heal0 too. Label families mostly have pre-M6.4 events, so their M7.0 step and healing trade off differently
       from the on-fault families: corr_heal_famjk is -0.60 for on.
   - Wording: the label test measures family-to-family scatter of the M7.0 step at about 50 km. The distance effect is covered only by dcov, ref40_90 and b''.
3. **Change A_SP to an upper bound** (departure 4). Keep healSP as an "upper-bound healing" variant. Add a lower value (for example A = 0.005) and state that the slope-based coda dv/v with
   station intercepts is insensitive to a compact near-source change. Fix the fig_fd_coda_srcrcv subtitle, which currently says
   "S-P-implied +0.006..+0.025", to say "≤".
4. **Healing-shape synthetic.** d_heal_only is absorbed exactly by the free log term in 'pooled' (0.0000). Like a, it is a code check only.
   - Add a shape the model does not contain. My check: exponential recovery of 0.03 % with τ = 1 yr in the on-fault families, healing free → Q1 **+0.008**.
   - Add this as e_heal_exp (τ = 0.5, 1 and 2 yr). Together with fix 1's null trend, this is the main open alternative for a positive Q1.
5. **Errors for the variants.** fits.csv 'sd' of the variants is famjk only. In the main fit the event jackknife dominates (0.0092 against 0.0058), so every variant sd is
   too small by about 1.6×. Run evjk (40 draws) for the variants too (cheap: about 1 s per fit), or mark variant sds as family-only in the figure.
   Minor: famjk uses n = 77 box families, but only 6 carry Q1. That makes the sd about 9 % conservative, which is fine, but say so.
6. **Station homogeneity.** Calibrate chi2 and the distance slope with the stasta config refit on the evjk draws (per-station jackknife sds) or on noise
   realisations. Otherwise label it "formal sds, descriptive only".
7. **Synthetic 'noise' column.** It is fit(pred + noise + inj) - m0, so it carries the noise draw. My antithetic check confirmed it is unbiased; smoke's +0.007 offsets were 2 unlucky
   draws. With NSYN = 20 the noise mean has sd ≈ 0.0013. Report syn_*_noise with its standard error (sd/√n), or pair each injection with the same
   noise fit without injection.

Fine as coded: gate_counts for s_null takes tr as qt[-1], which is correct; the two-stage column alignment (subset keeps 'stas'); famdev shrinkage
(sd·DEVW, with trend scaled by TRYR); keep-mask handling of empty columns; refwin keeping box and buffer; dates (datetime64[ns] throughout, healf clipped
at T64, trendf clipped to 2014..T64).

## Production numbers (provisional; before fixes 1-2)
- Q1 (pooled, healing free) is **+0.0112 ± 0.0092 %** (sd = event jackknife; famjk 0.0058, refjk 0.0027, formal 0.0040). corr(Q1, a) = -0.60 (famjk), -0.41 (formal).
- Q1 in the other configurations: heal0 +0.0147 ± 0.0067; healSP +0.0030 ± 0.0089; dcov +0.0065 ± 0.0096; two-stage +0.0098 ± 0.0036 (formal); stations < 60 km
  +0.013 ± 0.004 (formal) and ≥ 60 km +0.003 ± 0.009 (formal).
- Q1 in the variants: +0.009..+0.015 (sep150, srw, y/x boundaries, near70, ref40_90, buf12), except c15 -0.008 ± 0.012 and b12 +0.023 ± 0.035.
- Label test: z = +0.7 (mean +0.0076, sd 0.0049). Network-mean (descriptive) M7.0 step: -0.037 %.
- Q2: on:heal +0.0045 ± 0.0076 %/decade (formal 0.0021, 3.6 times too small). Q3: not measurable (2 pairs). Q4: south trend +0.0004 ± 0.0027 %/yr, which passed
  the gate with 6 pairs from 4 families and has no lever arm.

## Statements the results support (neutral framing)
- **Plain statement (robust across all fits and variants):** at the 2024 M7.0, the on-fault Ferndale repeaters show no extra coda slowing
  beyond the station terms and the reference families at the same stations. The source step is +0.011 ± 0.009 % (positive = less slowing than the reference).
  An extra on-fault slowing larger than about 0.007 % (2σ) is excluded, against a network-mean step of about -0.037 %. All fits and variants agree within errors.
- The small positive value is of the size expected if the 2024 change simply weakens with distance from the M7.0: the synthetic smooth pattern gives +0.017,
  and the review's estimate was +0.005..+0.015. The matched random families give +0.008 ± 0.005. **Nothing here needs a Ferndale-specific change.**
- Open points, not claims:
  - (i) A healing whose time shape differs from log(t) can produce a Q1 of this size (+0.008 for exponential τ = 1 yr), and the on-fault random-date steps
    rise steadily through 2023-24.
  - (ii) The station dependence is not resolved (near +0.013, far +0.003).
  - (iii) The c15 lapse gives -0.008 ± 0.012.
- Q2: a source-local healing after the M6.4 is not resolved (+0.005 ± 0.008 %/decade). Because of the slope-with-intercept measurement, this does not test the S-P healing at its
  predicted level. A healing common to all sources would sit in R_s.
- Not to state: any significance from the random-date null (z ≈ 3.2 after fix 1 is a trend artefact; see fix 1), or "source-local" in the sense of the fault zone.

## Notes for the LONG-TERM epoch version (coordinator request)
1. **Gauge per group.** Only epoch differences are observed. Fix one epoch per group explicitly, for example M6.4-M7.0 for the on-fault groups, which have no data before the M6.4.
   Do not leave it to the 1e-3 ridge, which sets an arbitrary level and makes the formal sds meaningless.
2. **Station prior on yearly nodes.** The random-walk weight in Model uses w = 1/(SRW·√(1/3)), which is monthly spacing (quarter → month). For yearly nodes the step sd must be
   SRW·√4, so the weight must be rescaled. Otherwise the stations are about 3.5 times too stiff, and station drift leaks into the source epochs.
3. **Gate every epoch boundary per group** with exclusive pairs, as gate_counts does now. Do not chain epochs that no pair spans; report them as NaN. Epoch boundaries
   that are not quake times (2014-01, 2018-01) have no matching R_s step. The source-epoch difference there is relative to the station random walk only, so state that.
4. **Healing.** The difference between the M6.4-M7.0 and M7.0-end epoch means is the heal0 analogue. A post-M6.4 recovery of the S-P-bound size adds about +0.012 to it
   (synthetic d under heal0). Report it next to a version with a healing term, and say "includes any post-M6.4 recovery".
5. **Null and label.** Apply fix 1 (main-model columns forced in null fits) and fix 2 (pool diversity and distance calibration) to every epoch boundary. The label pool
   for older boundaries will differ, so match per boundary.
6. **Errors.** The event jackknife dominates, and formal sds are 2-4 times too small. Use jackknife sds for all epoch values and variants.
7. **Interpretation.** The measurement is per-station slope with intercept, so epoch source terms describe a broad near-source volume, not the fault zone (departure 4 above).

---------------------------------------------------------------------------------------------------------------------------------
# Code review: scripts/sci_fd_coda_srcrcv_longterm.py (+ fig_fd_coda_srcrcv_longterm.py), Fable, 2026-12-02

## Verdict: GO after fixes

The model is sound and handles the long-term notes above:
- Yearly station nodes are rescaled correctly (sd SRW·√4 per year).
- Each group has its own reference epoch, and the gate is applied per link.
- Epoch membership (edge < t ≤ next edge) is consistent with the station quake steps (TT > tq).
- Unmeasured epochs keep their own free columns. So there is no chaining through them, and their ridge-only values (formal sd 707) are correctly reported as NaN.
- The monthly-node variant reproduces the result (+0.0148 against +0.0147).

The fixes concern the error bars and the wording, not the fit.

## Required fixes
L1. **Jackknife sds miss the buffer (bug in the sd, not the value).** famjk deletes box families only (on, south, north) and evjk deletes box events only, so the buffer
    epochs' own families and events are never resampled. Their 'sd' is effectively the reference jackknife: 0.0015-0.0032 against formal 0.0071-0.0104. As printed,
    buffer 2014-2017 reads +0.0136 ± 0.0027, which looks like 5σ, and the figure plots these bars.
    Fix: include buffer families and events (all non-reference groups) in famjk and evjk, and use sd = max(jackknives, formal) for every epoch value.
    With 5-pair links, the buffer epochs are 'limit only' (formal: 2014-17 +0.014 ± 0.009, which is 1.6σ). The same blind spot exists in the main script, but there the buffer has no measurable term.
L2. **The label z (+1.87) is overstated.** It is the same pool as in the main script:
    - Families 259 and 2929 are in all 200 draws, and only 24 distinct families are used in total.
    - The label sd (0.0038) is **smaller than the on-fault contrast's own jackknife sd (0.0068)**, which cannot be right for a 6-family group drawn from a population.
    - Comparing against the on-fault measurement error instead gives (0.0147 - 0.0075)/0.0068 ≈ 1.1, or 0.9 with the label sd added in quadrature.
    - The labels sit at about 50 km against 63 km for the on-fault families. Within the draws, the label contrast falls with distance (regression at 63.5 km: +0.0057).
    - My check on the main script showed that the matched labels do not follow a smooth distance pattern beyond 50 km.

    So **"excess beyond distance ≈ +0.007 %" is not supported**. Report the label mean and z with these caveats, and the combined-sd z, or apply fix 2 of the main review.
L3. **State what E5 - E4 is.** It equals the main script's Q1 with healing fixed at 0: +0.0147 in both, the same model up to the station nodes. It therefore includes any recovery after the M6.4
    between the M6.4-M7.0 events (1-635 d after) and the post-M7.0 events (2.4-3.9 yr after). The on-fault families sit on the M6.4 rupture, and the label families do not.
    A source-local post-M6.4 recovery therefore predicts exactly a positive E5 - E4 relative to the labels:
    - +0.012 for the upper-bound S-P healing (synthetic d under heal0);
    - about +0.0035 at the fitted a = +0.0045 %/decade (heal-free Q1 +0.011 against +0.015).

    The 2-year bins (2022-23 = 0, 2024-25 +0.004 ± 0.007, 2026 +0.015 ± 0.009) rise steadily and do not show a step at the M7.0. They fit continued recovery
    as well as, or better than, an M7.0 step, but the errors do not separate the two. Put this in the caption and text.
L4. Figure: plot sd = max(jackknife, formal) (L1). Give the panel (b) title z with the L2 caveat or the combined-sd z. Do not plot the buffer epochs as measured values, or mark them as 'limit only, 5-pair links'.

## Statements the long-term results support (neutral)
- **Plain:** after the M7.0 (2025-26), the on-fault Ferndale repeaters' coda velocity, relative to the reference families at the same stations,
  is +0.015 ± 0.007 % above its M6.4-M7.0 level (positive = less slowing / more recovery). It is +0.010 ± 0.007 with the distance covariate. That is 1.5-2σ, with the same sign and size as
  the main fit (+0.011 ± 0.009 with healing free). **No extra on-fault slowing at the M7.0 is seen.** Its 2σ range is +0.001..+0.028 % (any extra on-fault slowing is excluded at 2σ), against a network-mean step of about -0.037 %.
- Open point: the positive value lies between what matched random families show (+0.006..+0.008) and what a post-M6.4 recovery of the on-fault sources would add.
  The 2-yr bins rise steadily (2024-25 +0.004, 2026 +0.015) rather than stepping at the M7.0. Distinguishing "less 2024 slowing at Ferndale because it is far from the M7.0" from
  "continued recovery after the M6.4 near its rupture" needs more post-2026 events or a longer lever arm. Neither is claimed.
- South, north and Fortuna-alone have no measurable epochs. The buffer has 5-pair links only and gives limits.
- Not to state: "excess beyond distance +0.007 %" or z ≈ 1.9 as significance (L2); a long-term trend of the interseismic clusters (not measurable).

---------------------------------------------------------------------------------------------------------------------------------
# Re-check after fixes (Fable, 2026-12-02): GO

All fixes are in the code and the outputs:
- **Fix 1 (random-date null):** real components are gated on the quake times only (line 258). The null uses 16 dates from 2023-04-20 to 2024-07-08, and real_on:s_M7.0 is finite in every one. Its z is labelled descriptive, and the trend of +0.009 %/yr is printed.
- **Fix 2 (label test):** pool diversity is printed: 24 distinct families, with 259 and 2929 in every draw. label_summary.csv gives the z against the on-fault sd as well as the label sd, and the value at the on-fault distance. It also has the label runs on data plus the regional pattern, plus healing, plus exponential recovery, and with healing fixed at 0.
- **Fixes 3-6:** A_SP is marked as an upper bound, with A_LO = 0.005 added. The e_heal_exp synthetics are in. The event jackknife runs for the variants. The station chi2 is labelled formal and descriptive.
- **Fix 7:** the noise standard errors are in.
- **L1-L4:** the jackknife now covers all non-reference groups, and sd = max(jackknife, formal). The buffer is now ±0.035-0.041 and shown as limits only. The z caveats are in the log and the figure, and the caption explains the E5 - E4 contrast and the post-M6.4 recovery.

The label calibration in label_summary.csv supports the wording in the reviews:
- The smooth regional pattern alone gives a combined-sd z of +1.9.
- Exponential recovery gives +1.1.
- With healing fixed at 0, the upper-bound healing gives +3.3.
- The observed values are +0.34 (healing free) and +1.7 (healing fixed at 0).

So the confounds can produce what is observed, and no claim of a Ferndale-specific excess is made.

Figures (wording and error bars fine). Optional cosmetic points:
- (i) In fd_coda_srcrcv (b), the two-stage and 'stations < / >= 60 km' rows use formal sds. Add "(formal sd)" to those labels.
- (ii) The blue band 'expected if the 2024 change weakens with distance (+0.005..+0.015)' could read '..+0.017' to match the regional-pattern synthetic.
- (iii) In the long-term (b), the ±1 sd band overlaps the histogram, and the colours mix. Lighten it or draw it as an outline.

The reportable statements in the two sections above stand unchanged:
- Q1 = +0.011 ± 0.009 %.
- The long-term contrast is +0.015 ± 0.006 %, and +0.010 ± 0.006 % with the distance covariate.
- No extra on-fault slowing is seen at the M7.0.
- The small positive value is consistent with the change weakening with distance and/or post-M6.4 recovery; this is an open point and not claimed.
