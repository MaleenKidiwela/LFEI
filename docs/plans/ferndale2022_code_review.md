# Code review: sci_ferndale2022_dvv.py + sci_ferndale2022_gps_look.py (2026-11-30)

**Verdict: GO-with-fixes for both scripts. Of the smoke conclusions, only the SC 1-3 Hz step survives (thinly); the GPS "uniform westward drift" interpretation is wrong as written.**

Checked OK: units (LP and IS fractions x100; SC `dvv_pct` already %, no duplicate rows); LP/IS bin centres and DAY0; `dist_fault`/`dist_mid`; null exclusion (quake 140 d before .. 50 d after; stricter than the docstring); `stat_drift` matches the observed windows; rain units; GPS CME alignment by mjd; equipment steps.

## Required fixes: dv/v script
1. **Straddling bin (l.115-123).** The bin containing the event goes wholly to one side: LP (12-13..12-22) and IS (12-11..12-20) count as *pre*-M6.4, also inside the pre-M6.4 window; SC (12-16..12-25) counts as *post*. Drop bins within 6 d of t0 from both windows, observed and null alike.
2. **Changing entity sets (l.139-143).** The near set halves inside the test windows (IS 0.1-1: 29 -> 15 from 2022-12-06 -> 12; IS 0.5-1: 20 -> 14; LP: 34 -> 19). Use per-entity steps over entities present on both sides, then median(near) - median(far).
3. **REF demean drops stations (l.52-56).** BK.KNEE (18 km, 1-3 Hz step -0.30 %) is lost for lack of 2021 data. After fix 2 the REF is needed only for the figure.
4. **Controls (l.158-159).** `ctl2023` of "doublet step" *is* the M6.4. Drift controls 2023/2025 start 30-90 d after the M6.4 / M7. Replace or drop.
5. **LP exclusions (l.62):** `EV_SITE_EXCL['Ferndale_2022']` (DCMP sensor change 2022-11-17, SHWD) not applied; 19 pairs, none near.
6. **IS mask (l.88-89):** no `s2_both_cc < 0.3` mask (is_net l.294), no minimum days per bin.
7. **l.161-162:** NaN obs gives 0 %; return NaN.
8. **Effective N.** Null dates overlap: 210 IS dates ~ 35 independent; same-season 18 = 4 years (2019, 2020, 2023, 2025), so "0 of 18" cannot mean better than ~1 in 5. 64 one-sided tests are run.
9. Add SC 0.1-1 Hz (near stations -0.05..-0.16 %, far median -0.16 %: no near excess); print skipped SC stations.

## Required fixes: GPS script
10. **The CME cannot remove a 2022 ramp.** Far-station residuals come from `base_model` (sci_gnss l.200-213) with velocity breaks at 2021-12-20 and 2022-12-20, which absorb any year-long common drift. CME east Jan->Dec: 2021 -1.96, **2022 +0.05**, 2023 +1.40 mm. Build the CME from far stations processed like the near ones (trend 2015-01..2021-11, no quake terms).
11. **Fair year comparison.** One-year-ahead forecasts, 6.9-yr fit window ending Nov 30 of Y-1 (my run; near minus CME, east, mm): 2014 +2.99, 2015 -0.39, 2016 -0.15, **2017 -2.09 (94 % west)**, 2018 -0.45, 2019 -1.41, 2020 -0.93, 2021 +0.56, 2022 -1.70. In-sample 2016-2021 drifts are biased toward zero.
12. Commit the drift-table code (gps_drift_2022.csv is not reproducible from the script); use `dist_fault` (MID is ~6 km from the dv/v segment midpoint); l.62 `axvspan` is a no-op.

## Smoke conclusions
- **(c) GPS uniform westward drift: UNSAFE.** Far stations (150-400 km) show the same: east 2022 raw -2.14 mm (95 % of 88 west), after CME -1.83. It is a signal wider than 400 km (frame or large-scale loading) that the CME missed, not motion relative to far stations, and 2022 is not the largest year (fix 11).
- **(a) SC 1-3 Hz M6.4 step: real but thin.** Clean bins give near-far about -0.18 %. Per station: KCT -0.27, B045 -0.27, KNEE -0.30, B046 -0.28, RBOW -0.22; but KMPB -0.02, BJES +0.03; far-station scatter sd 0.27 %. Report "5 of 8 stations within 30 km", not "0.5 % of null".
- **(a) IS 0.1-1 Hz -0.037 %: UNSAFE, a composition artefact.** Fixed pairs, straddling bin dropped (my run, no cc mask): -0.013 % (13 near pairs; 21 % of null).
- **(b) IS 0.5-1 Hz pre-M6.4: UNSAFE as a precursor.** The 40-d drop (-0.05 %, 2 % of all dates, no other Nov-Dec reaches it) was picked after looking; the last bin contains the mainshock; n_near 20 -> 14 on 12-06; near pairs also sag in Nov-Dec 2021, 2023, 2024. Fixed pairs, 60 vs 60 d: -0.006 % (39 % of null). LP 0.1-0.2 Hz fixed-pair pre-change -0.033 % (7 % of null): not significant, worth watching. Needs a rain-regressed fixed-pair test.

Check scripts: scratchpad `gps_check.py`, `dvv_check.py` (not in repo).
