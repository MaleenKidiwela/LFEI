# Review: plans/ferndale_coda_srcrcv_plan.md (Fable plan review, 2026-12-02)

**Verdict: GO with changes.** The decomposition is the right tool and reuses reviewed data and machinery. As written, though, the
counts are for a different selection than the one the model uses, two of the four quantities have almost no data, the gauge
is singular, and the Q1 null is not zero. Q1 should be expected to give a limit of about ±0.03 % (2σ). Fix the items below
before coding.

## Quick data check (station_fit.parquet, 2-4 Hz, c8, sep < 100 m, same fixed_90 family; catalogue positions, trace az 72.3°)
These are approximate because group membership here uses catalogue positions, not the cc-v2 positions. The plan should recount with the real positions.

| group | pairs | across M7.0: pairs / fams / pre ev / post ev | across M6.4 | both after M6.4 |
|---|---|---|---|---|
| on-fault, x < 25 | 73 | 16 / 5 / 14 / 8 | 0 | 73 (24 fams) |
| on-fault, Fortuna x ≥ 25 | 65 | **3 / 1 (4318) / 3 / 1** | 0 | 14 (5 fams) |
| south | 79 | 3 / 2 | **5 / 3** | 11 |
| reference (rest) | 1929 | 375 / 97 | 481 / 121 | 513 / 164 |

- The plan's "58 pairs / 9 families across the M7.0" matches **all separations up to 300 m with any label** (my count: 50 pairs, 7 families). With
  the declared selection (sep < 100 m, same family) the on-fault M7.0 data are **19 pairs, 6 families, 15 pre and 9 post events, about 180 station rows**.
  With sep < 150 m: 30 pairs, 7 families.
- Post-M7.0 on-fault events fall 143-534 d after the quake. Pre-M7.0 events fall 1-635 d after the M6.4.
- On-fault post-M6.4 pairs: the median Δlog10(t) per pair is only 0.34 (IQR 0.13-0.71). The first event is at about 1 d for only about 10 % of pairs.
- South group 2014 to M6.4: 56 pairs (20 families), median span 0 yr (burst pairs), and only 3 pairs from 2 families span more than 1 yr, so **Q4 has no lever arm**.
- Distance to the M7.0 epicentre: the reference families that straddle the M7.0 have a median of 44 km (10-90 %: 17-56). On-fault x < 25 has a median of 60 km, Fortuna 83 km.

## Required changes
1. **Recount with the actual selection and declare data gates.** Put the true sep < 100 counts per group and quantity into the plan.
   Fit a parameter only if it passes the steps8 gate: ≥ 5 exclusive pairs, ≥ 3 pre and ≥ 3 post distinct events, ≥ 2 families. Otherwise report "not measurable".
   As things stand, this means:
   - Q1 is **pooled on-fault only**. The Fortuna group cannot be fitted alone: 1 family, 1 post event.
   - Drop the 2021-12 doublet and M6.4 step columns for the on-fault groups (no data).
   - Q3 (south M6.4: 5 pairs, 3 families) and Q4 (south trend: 3 long pairs) become "limit only / not measurable", declared as such now.
   - Empty columns are set to NaN, as in sci_steps_allquakes.
2. **Gauge is singular as written.** Sum-to-zero over *all* stations of each R_s step and node, plus a free C, is not identified. This happens whenever a station has no data
   spanning a step or node: its R_s is free, so C can shift with no change in the data (WEAV, HUNT, the new BK stations and KMR after 2025-08 all hit this).
   - Simplest fix: **drop C from the fit**. Fit R_s (random walk plus 8 steps, exactly as steps8) plus F, and compute C afterwards as a data-weighted
     station mean, as a description only. Q1 does not depend on C.
   - If C is kept, constrain only over stations with data spanning each parameter, and match the total smoothing to steps8. C + R_s each at SRW
     doubles the prior variance of each station's curve.
3. **State the reference explicitly, and make the Q1 null non-zero where it should be.** F is Ferndale **minus the data-weighted average of the reference families at the same
   stations**. The reference families sit mostly at the Cape and are closer to the M7.0: median 44 km against 60-83 km for Ferndale. The 2024 family steps fall off with distance:
   <30 km -0.050, 30-60 -0.019, 60-100 -0.005 (NOTES 2026-11-28 path maps). So "nothing special at Ferndale" predicts **F_M7 > 0** (less slowing), roughly +0.005 to +0.015 %.
   Do one of the following:
   - (a) Add a source-term distance covariate for the M7.0 step for *all* families (b·log or linear distance to the M7.0 rupture or aftershock zone) and
     report the Ferndale residual from it.
   - (b) Use a distance-matched reference: families 40-90 km from the epicentre.

   Report the raw F and the distance-corrected F together.
4. **Buffer the reference.** Families just outside the box (e.g. within 10-15 km of it, including the 4 "box_other" families and the 3 < |y| ≤ 8 north family) can share
   the Ferndale-area change. Leaving them in the reference lets that change leak into R_s and cancel F. Give them their own group or exclude them. **Every**
   Ferndale-box family needs an explicit assignment: unlabelled families currently fall into the reference.
5. **M7.0 step vs M6.4 healing trade-off (the main systematic for Q1).** The on-fault M7.0 pairs start 1-635 d after the M6.4 and end about 2.4-3.9 yr after it, so
   the log healing term changes by up to about 2.6 decades across them. Its lever arm comes mostly from these same few pairs, because the median Δlog is 0.34.
   - Report the posterior correlation between the M7.0 step and a_g.
   - Report Q1 with a_g free, with a_g = 0, and with a_g fixed at the S-P-implied value (item 7).
   - Run synthetic (d): inject the S-P-scaled log healing in F with no M7.0 step and report the apparent M7.0 step.
6. **Synthetic tests: fix the uninformative ones and add the key leak test.**
   - (a) A pure step injected into an unpenalised column is recovered exactly. Its only use is as a code check (as found for steps8). Keep (c) and add (d) from item 5.
   - (b) A pure station step at the M7.0 is also absorbed exactly by the R_s step columns, so a leak of 0 is guaranteed and says nothing.
   - Replace (b) with **(b') a −0.03 % source-side step in the reference families near the M7.0** (e.g. the aftershock-zone / Cape families), applied to their rows at every
     station. Report what F_Ferndale reads; it should be about +share. This is the real confound of the gauge.
   - Add **(b'') a smooth regional pattern** decaying with distance from the M7.0 rupture, applied by source and by station location (shape from the noise results: about −0.16 % near the coast to −0.03 % at 140 km).
   - Run every synthetic with a resampled noise realisation as well as on the real data plus the injection.
7. **Units and power expectations, written in before running.**
   - Convert the S-P healing (1.5 ± 0.5 ms/decade; Vp/Vs-excess 0.11 %/decade, or 0.25 %/decade for equal Vp and Vs, over about 1.35 s of near-source S path) into a predicted
     coda source-term slope. Use the fraction of c8 coda time spent in a near-fault volume of plausible width; this is likely ≲ 0.01-0.03 %/decade.
   - Give the expected σ:
     - Q1: about 6 families × family scatter of about 0.025 % gives σ ≈ 0.012-0.015 % before the healing trade-off, so 2σ ≈ 0.03 %. That is comparable to the
       whole region-wide 2024 step, so the expected outcome is a limit.
     - Q2: Δlog lever arm 0.34, about 24 families; σ ≈ 0.01-0.02 %/decade (marginal against the prediction).
   - Q2 tests only a source-local healing. A healing common to all sources (the S-P healing showed no distance trend) lives in R_s and is invisible to F. Say so.
8. **Station homogeneity check (source vs path).** At S + 8 s, the 2-4 Hz coda at stations 100-150 km away samples mostly the path ellipse, not the source region, and Ferndale vs Cape paths to the
   same station differ. Fit (or post-fit) F_M7 per station or per station group (near < 60 km / far; azimuth sectors) and report χ² homogeneity and the trend with station distance.
   A source-local change should be station-independent and strongest at near stations. Variant: stations < 70 km only.
9. **Two-stage check.** Fit R_s from the reference families alone, hold it fixed, then fit F from the Ferndale rows. Compare with the joint fit. At stations where Ferndale rows
   are a large share (KNEE 19 on-fault vs 44 reference rows across the M7.0; WEAV 0 reference rows; HUNT 3), a mis-specified F can reshape R_s in the joint fit.
10. **Errors.** With 6 families across the M7.0 (several with 1 pair), use a **delete-one-family jackknife** for Q1, not a with-replacement bootstrap, and report the leave-one-out values.
    Also resample the **reference** families (they define R_s, and their scatter enters F). Report the larger of the family, event and reference terms. Report the Gaussian posterior σ as a check.
11. **Tests.**
    - Make the random-family-label test the **primary significance test for Q1**. Draw from the 97 reference families that straddle the M7.0, matched on pre/post event-count class **and distance to the M7.0**
      (item 3). Remove the drawn families from the reference in each draw; this is already done in steps8 nearfar. Exclude buffer families from the draw pool.
    - The random-date null for the Ferndale source step has few usable dates (on-fault data start 2022-12; 120 d exclusions around 2022-12 and 2024-12 leave about 2023-04..2024-08
      and 2025-04..2026-06). Give the number of dates before running. Keep the real M7.0 F step and a_g in every null fit. If there are fewer than about 15 dates, report it as descriptive only.
12. **Per-family ridge fit.** With 1-5 pairs per family, the 0.02 % ridge towards the group value dominates. Report shrinkage (posterior/prior sd) per family and do not interpret family values
    where the ratio is > 0.7.
13. **Positions.** Group membership uses cc-v2 positions where available and catalogue positions otherwise. Add a variant that moves the boundaries by ±1 km (|y| ≤ 2 and ≤ 4; Fortuna x ≥ 23 and ≥ 27) and list any families that switch.

## Fine as planned
- The Huber IRLS, sparse solve, data sd model and sep variants.
- The c15 lapse variant as report-only (also consider the 1-2 Hz band in station_fit as a report-only variant).
- The caveats section. Add to it that F is relative to the reference families (item 3).
- Q1 declared as the single primary.
- The neutral framing.
