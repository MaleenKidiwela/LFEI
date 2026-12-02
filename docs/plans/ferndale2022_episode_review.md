# Review: plans/ferndale2022_episode_plan.md (2026-11-30)

**Verdict: GO-with-changes.** Structure is right and reuses reviewed code. But the GPS product is partly blind in the target window,
the C3 check is cut at the wrong date, and the seismicity control strip is contaminated by the doublet.

## Quick checks (read-only, scratch only)
- **Model absorption** (synthetic, sci_gnss design, daily data; C2 statistic for a ramp to 1 mm that stays): 60-d ramp true +0.49 ->
  +0.33 after the full model; 120-d ramp +0.50 -> +0.25; 1-yr linear from the doublet +0.16 -> 0.00. Fit truncated at 2022-08-21
  and extrapolated keeps 100 %, but noise of the statistic is x1.6.
- Doublet terms trade off: U log median +3.8 mm against U velocity change -9.1 mm/yr (Petrolia->Ferndale), +8.0 back after.
- C2 on near_resid (50 stations): network median E +0.23, N +0.08, U -0.53 mm; same-season sd 0.19 / 0.17 / 0.40 (84 windows).
  Nothing. Null sd is not larger after 2021.
- Tremor (<41.5 N, E of 124 W), 28-d count: to 2022-12-19 40th pct, to 2022-11-20 59th, to 2021-12-19 60th. No burst.
- Seismicity (M>=1.5, 12-28 km, -5..35 km along az 74, within 3 km): 0-10 per yr 2015-2021; 1 event in 60 d after the doublet;
  2 in 60 d before the M6.4 (both 2022-10-22, 30 km along = Fortuna end), 0 in the 60 d before; 224 after. South strip
  (6-12 km): 55 in 60 d after the doublet, 52/yr in 2021 and 2022; north strip 0-8/yr. The 2021-22 new families
  (~40.48 N 124.31 W) are 7.8 km along and **7.4 km south of the line**: in the south strip, not on the fault strip.

## REQUIRED changes
1. **C3 cut date**: 2022-09-30 is inside the reference window (2022-08-22..10-20). Fit through 2022-08-21, extrapolate, and build
   the null the same way (truncate 120 d before each null date). Report both versions.
2. **Detection thresholds by injection before the fit**: add model displacements (60-d and 120-d ramps ending at the quake) to the
   raw series, rerun base_model, then C2. Thresholds from near_resid alone are optimistic by 1.5-2x.
3. **State the blind spot**: acceleration lasting most of the year after the doublet is absorbed by the velocity-break term. Cite
   the existing q3 velocity-change result for that timescale; C2 tests <= ~4 months only.
4. **Null design**: primary = same-season windows 2009-2021. Add two matched controls, reported individually: Oct 21-Dec 19 of 2023
   and 2025 (same season, same 10-12 month lag after a log + break term; quick check E -0.18 / U -0.02 and E +0.03 / U -0.44).
   Exclude windows within 66 d of all six quakes (2010, 2014, 2016, 2021, 2022, 2024). The windows before the doublet and before
   the M7 are extra targets, never nulls.
5. **Fix windows now**: primary 60 d vs previous 60 d; one secondary 30 d vs previous 90 d; seismicity 60 d and 365 d. Drop the
   tremor-defined window (rule: only if 28-d count >= 95th pct; it is not). Tremor percentiles vs +-2 yr (yearly totals vary
   2.6k-18k).
6. **A1/A2 controls**: do not pool side strips. After 2021-12-20 use the north strip only; compare the on-line count with (a) its
   own 2008-2021 history excluding 2014 (quote counts; medians are 0) and (b) an Omori fit to the doublet sequence. Repeat
   with M >= 2.0.
7. **New families**: decide before plotting whether "on the fault" means within 3 km (then they are not); check their location
   error / DD positions; describe them as between the doublet and the fault if they stay south.
8. **D2**: same-season null (first autumn rains lower dv/v, most at 1-3 Hz) plus the 2023 and 2025 controls; list near-pair counts
   per 10-d bin through 2022 (PB long-period gap, NOTES 2026-11-29) and after the M6.4 (outages).

## Optional
- Simpler pre-slip test: project the pre-event offsets on each station's fitted M6.4 coseismic step -> pre-slip as a fraction of
  coseismic moment, no Okada. Give thresholds separately for the offshore hypocentral patch and the onshore extension.
- Keep model T and mean-removed vectors; quote "n of N windows".
- E: the big storms came after the quake (late Dec-Jan); check first.
- Expect nulls in B and C: plan the figure as "quiet before, line lights up after", with limits in Mw.
