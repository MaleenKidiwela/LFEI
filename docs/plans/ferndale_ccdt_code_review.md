# Code review: scripts/sci_fd_ccdt.py (cross-correlation P and S differential times, Ferndale) — 2026-12-01

Reviewed: the script (638 lines), the fine-lag / band-pass / era code it imports, the array loader
(time axis), the author's 3-station test (scratchpad/ccdt_test) and the provisional 56-station run
(data/sci/ferndale_ccdt_provisional, 2.22 M rows, dt.cc with 378,591 observations).
Checks were run on those outputs only (scratchpad/ccdt_review/c1..c6.py); no project file changed, no heavy job.

## Verdict: GO-with-fixes

The measurement core is correct: time axes, sign conventions, pair indexing, window placement, component and
band/location matching and the dt.cc format all check out. The selection that turns measurements into dt.cc is
not good enough yet: the provisional dt.cc must not be used. measurements.parquet can be kept; the fixes are
mostly in selection, plus two columns that need a re-run of `measure`.

## What was checked and is correct

- Time axis. Array sample n = catalogue origin (ncedc_events.txt) - 10 s + n/100 s (Lanczos resampling onto that
  grid). Windows at PRE + t_pred + o + static are consistent with it.
- Lag sign. slide_cc index m and the fine lag both give "j later than i = positive"; delay_s = sh + lag. The
  synthetic recovery test (213.70 ms in, 213.69 ms out, with and without pre-alignment) confirms it.
- Pre-alignment sign. lag_ij = o_j - o_i, so o = observed minus predicted arrival; the window and sh use it with
  the right sign.
- Flag (1), origin reference: correct. reloc.csv `time` equals the phase.pha origin for all events (event.dat is the
  same rounded to 10 ms). dt = -delay_s + ot_corr_i - ot_corr_j is the hypoDD convention tt_i - tt_j. Independent
  test: dt.cc against run_main/dt.ct for 17,828 common pair x station x phase rows: correlation +0.42 (P) and
  +0.71 (S), median difference 0.8 and 1.7 ms; a flipped sign gives -0.42 / -0.71. For event 75091996
  (ot_corr -0.64 s) the corrected values agree with the catalogue picks to 0.04-0.26 s; uncorrected they would
  be 0.64 s off. The parquet delay_s is uncorrected, which is right for S-P (the correction cancels) but is a
  trap for any other use (fix 9).
- Pair indexing: i < j in time order, ki/kj = rows of meta.npz; sep_km join is asserted.
- dt.cc format: `# id1 id2 0.0` then `STA DT WGHT PHA`, free format, station codes <= 5 characters, no duplicate
  code among the 56 stations, all 56 in station.dat. Correct for hypoDD 2.1b.
- Flag (3), P window: fine. Smallest predicted S-P is 1.75 s (KMPB), 1 % level >= 2.9 s; the P window ends at
  onset + 1.1 s. Latest S is 46 s, well inside the 60 s arrays.
- fine_lag_mc reproduces RD.fine_lag; direct.parquet repeater delays are reproduced to 0.4-0.5 ms robust sigma.
- Flag (11), unused import: cosmetic.

## Findings from the provisional run

A. Dead or noise-only channels pass the selection. 17 % of the dt.cc observations (65,223) come from
   station-events with SNR < 3 in snr.npz, 40,267 with SNR < 2. Many station-years have median SNR ~1.0
   (NC.LBP 2020-26, NC.LGP 2019-26, NC.KRK most years, NC.KTJ 2023-26, NC.KCO 2021-22, NC.KBS 2017-21,
   NC.KCS 2017-20, BK.DMOR 2023 and others). Narrow-band noise correlates at cc >= 0.7: at KCO 2021-22 about
   half of such rows sit in triplets that do not close. Rows with SNR < 2 are in mostly-failing closures
   27 % (P) / 16 % (S) of the time, against 7 % / 2 % at SNR > 10. All 11,909 pairs reach >= 4 "passing"
   observations, which is itself a sign of false passes.
   snr.npz is a 1-12 Hz S-window value, so it also flags good data (most low-SNR rows at PB.B934 close fine):
   a per-window, per-band SNR is the right gate.
B. Thresholds are too loose for P. Share of rows that sit in mostly-failing (> 20 ms) closures, full run:
   script selection P 9.7 %, S 4.3 %; with SNR >= 3: 7.5 / 2.6 %; plus ratio <= 0.8: 4.1 / 1.8 %;
   plus cc >= 0.8: 1.5 / 0.6 % (57 % and 60 % of the rows kept). At ratio 0.85-0.9 the share is 15-30 %,
   at 0.9-0.95 20-45 %. So 0.9 is too high; 0.8 is the knee.
C. Wrong-phase and clock outliers survive cc and ratio. P dt minus the pair median over stations exceeds 0.3 s
   (not possible for <= 1.5 km separation) in 12 % of the dt.cc P rows; still 3.2 % after SNR >= 3, ratio <= 0.8,
   cc >= 0.8. About 20 % of those are clock-like (same offset in P and S: PB.B046 2020-22 at 4-5 s,
   BK.DMOR 2023 and 2026, BK.RBOW 2025, NC.KBS 2015, BK.BRIC 2022); the rest are P locked on another phase
   (BK.PRDS 2023-24 +0.4 s, PB.B932 2018 -0.54 s, NC.KBU 2022 -0.5 s).
D. Flag (8), N vs E: the disagreement is not measurement noise. N-E differs by 8-27 ms robust sigma, but triplet
   closure of (N-E) is 0.7-2.5 ms. So each event carries its own N-vs-E offset at each station (polarisation,
   splitting, mechanism). Triplet closure cannot see it. The true S error for separated pairs is ~5-10 ms,
   not the 1.5 ms from closure, and sigma_s (sub-ms) is not an error estimate.
E. Cross-era pairs shift S-P. S-P (2-8 Hz both) of cross-era minus same-era pairs, per station median:
   -14 ms (NC.KMR) to +21 ms (NC.KCO), typically 4-10 ms. Cross-era pairs are also the pairs that span time,
   so this is the same size as the target signal (1 % = 6-12 ms) and confounded with it.
F. Band mixing. dt.cc takes the band with the higher cc per phase: 66 % of pair x station rows combine
   P 2-8 Hz with S 1-4 Hz. Band-to-band differences are 4.2 ms (P) and 6.7 ms (S) robust sigma.
G. S on the vertical (18 vertical-only stations): 4.9 % in failing closures after gating against 1.0 % for NE.

## Fixes

Must fix before (a) hypoDD relocation

1. SNR gate (flag 7). In `measure_one`, compute per event the window rms over the rms of a pre-P noise window in
   the same band and components; store snr_i and snr_j per row. Require min >= 3 in `passmask`. Until the re-run,
   gate with snr.npz >= 3 (loses some good PB.B934 S rows).
2. Thresholds (flag 6): ratio-max 0.8; cc-min 0.8 for P, 0.7 or 0.8 for S. Keep the ratio definition. Print the
   closure-failure share of the selected rows in `test` so the choice is visible on each run.
3. Physical outlier cut per pair. With m = median over stations of (delay_s - dpred_s) per pair and phase, drop
   rows with |delay_s - dpred_s - m| > sep/v + 0.05 s (v = 6 km/s for P, 3.4 km/s for S). Removes the wrong-phase
   picks and the clock offsets (finding C). Needs >= 4 stations per pair and phase; otherwise drop the pair.
4. Do not write S from vertical-only stations to dt.cc, or give it half weight (finding G).
5. Count min-obs after fixes 1-4, and per phase if hypoDD is run with OBSCC > 0.
6. Rewrite dt.cc with `dtcc` only; the provisional file is to be discarded. In hypoDD.inp set IDAT 3 and real
   WTCCP / WTCCS / WRCC / WDCC values (now -9), and check the compiled MAXDATA against ~250 k cc rows + dt.ct.

Must fix before (b) Vp/Vs (S-P) time-lapse (in addition to 1-3)

7. One band for both phases: P and S both at 2-8 Hz from the same pair x station; no best-cc band choice
   (finding F). Use 1-4 Hz S only as a separate sensitivity run.
8. Response eras (finding E): use same-era pairs only for the first result, or fit station x era-pair terms as
   in the step-4 plan. Report both. Never mix silently.
9. Add a column dt_reloc_s = -delay_s + ot_corr_i - ot_corr_j (or apply the correction to a clearly named
   column) so no later script uses delay_s as a travel-time difference by mistake. S-P itself needs no correction.
10. Errors: replace sigma_s by an empirical error per separation and cc bin taken from the N-E difference
    (finding D); keep N, E and NE rows. Require N and E both passing and |N - E| below a stated limit
    (e.g. 15 ms) for the main run, and show the result for N only, E only and NE. Because the offset belongs to
    the event, bootstrap over events, not rows.
11. S-P outlier cut: |d(S-P) - predicted| <= sep x 0.15 s/km + 0.03 s, then a robust fit; cycle skips of one
    period (125-500 ms) otherwise dominate (as in the pilot).
12. Selection drift: pass rate falls from ~0.64 (2014) to ~0.25 (2023-26) for S. Compare time bins only with
    matched separation, cc and station sets (already in the plan; make it a hard check in step 3/4 code).

Should fix (robustness, not blocking)

13. Flag (9): merge all parts present in `parts/`, not only the stations of the call; write the parameters
    (max-sep, windows, bands, script hash) to a json and make --resume refuse a mismatch.
14. Flag (4): in `event_terms`, if the 5-pass loop ends without convergence, x belongs to the previous keep set:
    solve once more with the final set. Set o = 0 for events tied by a single pair when |o| > 0.5 s
    (9-20 such events per station). Events > 3 s off stay missed; list them in the log (B046 2020 is recovered
    through chains, max 4.9 s).
15. Flag (2): one static per station is acceptable (a window offset is common to both events and does not bias
    dt). Add a per-group check (stack per connected group with >= 20 events) and print groups whose half-rise is
    > 0.2 s from the station static. S static at NC.KCO rests on a stack SNR of 3.08: raise the limit to 5.
16. Flag (5): keep as is; also require cc_slide >= 0.6 (the tapered cc exceeds the sliding cc by up to 0.2).
17. Flag (10): thinning is fine. State in the log that closure is a lower bound (finding D).
18. Flag the 10 pairs with origin times < 70 s apart (the later event is inside the earlier event's array).
19. Flag (11): remove the unused import. Docstring: "Pairs with >= --min-obs (4)" should say after which gates.

Side note, not this script: run_main/event.dat has one event with seconds field 60.00 (2015-04-05 23:35:60.00).

## Order of work

Fixes 1, 9, 13, 14 need a re-run of `measure` (about the cost of the provisional run). Fixes 2-8, 10-12 are
selection and can be tested on the provisional measurements.parquet first (snr.npz as a stand-in for fix 1).

---

# Re-review — 2026-12-01 (after fixes 1-19, per-group static, full re-run, hdd_run.py --cc)

Reviewed: revised scripts/sci_fd_ccdt.py (1008 lines), data/sci/ferndale_ccdt/ (run.log, measurements.parquet,
sp_pairs.parquet, dt.cc, prealign.parquet), scripts/hdd_run.py and the three finished runs run_cc_d200/400/800.
Checks in scratchpad/ccdt_review/r1..r3.py; outputs read only.

## Verdict: GO

- (a) dt.cc is fit for hypoDD relocation. One fix in hdd_run.py (R1) is needed before any station-filtered run.
- (b) sp_pairs.parquet is fit for the Vp/Vs time-lapse, with the usage rules R4-R6 below.

## Fixes 1-19: status

All implemented as asked. Checked independently:
- Selection (fixes 1-3, 5, 16, 18): my own re-implementation of gate + physical cut gives the same 518,926 ok rows
  (23.4 %). Window SNR is finite for 99.99 % of rows (NaN fails the gate, as it should).
  After the cut the largest P deviation from the pair median is 0.29 s, S 0.48 s (limit sep/v + 0.05 s).
- Fix 4: dt.cc S rows are NE only. Fix 6: dt.cc has 178,256 well-formed rows, max |dt| 1.04 s, every pair in
  event.sel; MAXDATA 1.5 M against 739,527.
- Fix 9: dt_reloc_s = -delay_s + ot_corr_i - ot_corr_j exactly (max difference 0.0).
- Fix 13: params.json with code hash; all parts merged. Fix 14: final solve belongs to the final pair set;
  single-pair events with |o| > 0.5 s reset. Fix 15: stack SNR limit 5.
- Closure of the ok rows: 0.007-0.05 % of rows in mostly failing closures (was 4-10 %).

## Per-group static: cannot bias the delay

- By construction: delay_s = sh + lag, and the matched segment of j is found by the correlation, not by sh.
  The static only moves the search centre and i's window.
- Tested against the station-static run (286,808 rows that pass in both):
  - cross-group pairs whose pre-shift changed (3014 P, 240 S rows): median difference 0.000 ms, robust sigma
    0.2 ms (P), 0.01 ms (S);
  - same-group pairs (window moved, same shift for both events): median 0, robust sigma 0.24 ms (P), 0.33 ms (S);
  - S-P, new minus old: median 0.000 ms, robust sigma 0.47 ms (46,875 rows).
- A weak trend of 1.1-1.2 ms per second of changed pre-shift (correlation 0.16-0.22) comes from a few rows
  that pick another cycle when the search range moves; the median stays 0. Not a bias at the 1 ms level.
- Remaining limit (loss, not bias): 2.4 % of cross-group and 4.7 % of ungrouped S ok rows have |lag| > 0.8 s,
  next to the +-1 s search limit, so some true lags of such pairs fall outside and are lost.

## S-P product (fixes 7-12): does what was asked

- sp_NE equals S(NE, 2-8 Hz) minus P(Z, 2-8 Hz) from measurements.parquet exactly; no duplicate pair x station.
- sel_main equals ok_N and ok_E and |N - E| <= 15 ms and ok_NE and the S-P cut, row for row (12,950 rows,
  3525 pairs). same_era matches the era ids; 87.9 % of sel_main rows are same-era.
- Error columns are filled for every row. In sel_main: err_S_NE 1.1 / 2.8 / 4.4 ms (5 / 50 / 95 %), err_P
  1.0 / 2.4 / 4.3 ms, combined median 3.5 ms. N - E divided by sqrt(2) err_S has robust sigma 0.94, so the
  table is consistent with the data it describes.
- S-P triplet closure in sel_main: 1.05 ms per measurement, 0 % > 20 ms, 0.25 % > 10 ms.
- Time-bin tables (fix 12) are written; matching itself is left to the step 3/4 code, as planned.

## hdd_run.py --cc: valid

- hypoDD.inp parses as intended (IDAT 3, 5 sets; hypoDD echoes WT_CCP 0.01 then 1.0, WRCC 6 then 4, WDCC 2
  then 1.5). hypoDD reads 100,914 P and 75,575 S cc times, "no origin time correction for 0 pairs".
- All three runs finish with 1162 events. d200: cc rms 62 -> 7 ms, ct rms 47 ms, 936 events with cc links,
  median shift from run_main 135 m horizontal, 119 m depth; centroid shift <= 20 m.

## Remaining fixes

R1. (must, hdd_run.py) --sta-drop / --sta-keep filter phase.pha only; dt.cc is copied unfiltered. A station
    jackknife with --cc would keep the dropped station's cc rows. Filter dt.cc by the same station sets (and
    drop pair headers left without rows) before the 28-run check set is repeated with --cc.
R2. (must, choice of run) Damping: at 200 the two cc sets have CND 88-104, above the 40-80 target; at 800 CND is
    16 (over-damped), at 400 between. Use five values, e.g. 200,200,200,300,300, and confirm CND 40-80 in the
    cc sets before taking a run as the result.
R3. (minor, hdd_run.py) 1767 dt.cc rows of KFP, KRK and KCPC are ignored by hypoDD because these stations are not
    in station.sel (no catalogue picks kept). Print that count. Remove the unused `dl` / duplicate damping lines.
R4. (use, Vp/Vs) sel_main is strict. Pairs that straddle the M6.4: 175 pairs, only 33 with >= 5 stations, which
    is what the step-4 position fit needs. sel_NE gives 225 / 56, sel_E 235 / 64, NE-or-Z 229 / 70.
    The run.log shows S 2-8 Hz NE at cc >= 0.7 has only 0.04 % failing closures with 54 % more rows. Add a second
    S-P product at --cc-min-s 0.7 (other gates unchanged) and report results for both; decide the main one by
    the injection test, not in advance.
R5. (use, Vp/Vs) Cross-era rows are still in sel_main (12 %), and cross-era minus same-era station medians reach
    -23 ms (BK.WLKR), -16 ms (NC.KMPB), -15 ms (NC.KCT). Downstream code must take `sel_main & same_era` or fit
    station x era terms; never plain sel_main.
R6. (use, Vp/Vs) Error columns are per separation x cc bin, not per station, and err_P is a proxy from the
    2-8 minus 4-12 Hz difference. Use them as relative weights; take absolute uncertainties from the event
    bootstrap and the random-date null test.
R7. (optional) Log the number of gated rows with |lag_s| > 0.8 s per station (search-limit losses), and widen
    the search to +-1.5 s for pairs with an ungrouped event if that number matters for the straddling pairs.

---

# HN extension review — 2026-12-01 (strong-motion stations, --extra, era_major)

Reviewed: scripts/sci_fd_hn.py (new), the --extra diff of scripts/sci_fd_ccdt.py, the --stations diff of
scripts/sci_fd4d_rays.py, data/sci/ferndale_hn (raw, arrays, cha_hn.txt, tt.npz), ferndale_ccdt_hn (run.log,
hn_report.log, measurements, stations.csv). Checks in scratchpad/ccdt_review/h1..h4.py; outputs read only.

## Verdict: GO-with-fixes

Download, arrays and the merge are correct. Two things must change before the HN rows enter the Vp/Vs result:
the era_major rule (H1, H2) and the prediction used in the physical cut (H3, which also affects the 56 stations).

## Checked and correct

- Time axis: stored arrays against my own reprocessing of the raw loc-10 traces (5 stations, ~120 traces each,
  2-8 Hz, S window): lag median 0.0001 ms, largest 0.009 ms, cc >= 0.999999. float16 storage is harmless.
- Resampling: 200 Hz data get a zero-phase 40 Hz low-pass and Lanczos onto the 100 Hz grid: no delay from the
  script. The two streams themselves differ: at CE.89255, loc '' (200 Hz) arrives 2.9 ms later than loc 10
  (100 Hz) on all three components (4 events with both). So the location codes must never be mixed.
- Location codes are never mixed: one loc per station and event, and sci_fd_ccdt pairs only equal loc codes.
- Components: all modern epochs are HNZ / HNN / HNE (dip -90, az 0 / 90 +-1 deg); no numbered channels.
  CE.89462 HNE has azimuth 270 in every epoch, so it is consistent within the station.
- NP.1582 site split matches cha_hn.txt (loc 10/01 at 40.69765, -124.19183 from 2018-10-19 to 2024-12-10;
  everything else at 40.69901, -124.20100).
- Travel times: P and S station statics of the HN stations are -0.03..-0.36 s and 0.0..+0.47 s, inside the
  range of the 56 stations (P -0.29..+0.26, S -0.34..+0.80). The ray command itself was not re-run.
- --extra merge: all 2,217,154 rows of the 56 stations are identical to data/sci/ferndale_ccdt in every column
  (delay, lag, cc, SNR, eras, dt_reloc; max difference 0.0).
- HN quality: triplet closure 0.5-1.0 ms, no failing closures; N-E sigma 6.0 ms against 5.8 ms at the 56 stations.
  Low P pass rates (3-35 %) are a noise matter, not an error.

## Findings

A. era_major misses sensor replacements. The rule looks at scale (> 1 %), ScaleFreq, sample rate and gaps only.
   - CE.89462, 2023-05-09: Kinemetrics FBA-11 -> EpiSensor on all components. era_major calls it the same era
     (all 660 events in era_major 1). This is a hardware change, not a 0.2 % sensitivity edit.
   - NP.1023, 2025-12-04: EpiSensor ES-T -> ES-DECK, 30 min gap, scale 0.2 %: also "same era".
     The 8 P rows across it (not across a large earthquake) sit at +17.7 +- 6.0 ms.
   - NP.1586, 2022-06-30: same sensor model, same sample rate and ScaleFreq, azimuth 90 -> 91 and 0 -> 1 deg,
     scale 0.1-0.2 %. This reads as a metadata revision.
B. Test of the NP.1586 boundary (residual = delay - hypoDD-location prediction - pair median over the 56
   stations; pairs inside 2018-10-16..2024-12-10):

   | pairs | P (ms) | S (ms) | S-P (ms) |
   |---|---|---|---|
   | within one side | +0.8 +- 1.0 (n 1808) | +1.6 +- 2.1 (n 1011) | -0.6 +- 1.3 (n 600) |
   | across 2022-06-30, not across the M6.4 | -1.4 +- 3.0 (n 146) | -4.7 +- 6.7 (n 84) | +0.2 +- 4.8 (n 49) |
   | across 2022-06-30 and the M6.4 | -6.0 +- 2.6 (n 76) | -5.0 +- 7.2 (n 41) | -16.0 +- 4.3 (n 19) |

   No step at the boundary: S-P +0.2 +- 4.8 ms, so a step larger than ~10 ms is excluded at 2 sigma.
   The M6.4-straddling rows differ (-16 +- 4 ms). That is not a result yet (position terms, 19 rows), but it
   shows why the era decision at this station carries the outcome and must be reported both ways.
   CE.89462 has no row across its boundary that avoids the large earthquakes, so it cannot be tested.
C. The physical cut uses two kinds of prediction. dpred_s of the 56 stations comes from catalogue locations
   (tt3d.npz), that of the HN stations from hypoDD locations. Scatter of (delay - prediction - pair median over
   the 56 stations), gated rows, 2-8 Hz:

   | prediction | 56 P | 56 S | HN P | HN S | rows over the cut limit (56 P / 56 S / HN S) |
   |---|---|---|---|---|---|
   | as in the script | 42 ms | 79 ms | 70 ms | 141 ms | 8.4 % / 14.9 % / 21.8 % |
   | hypoDD locations for all | 15 ms | 24 ms | 30 ms | 54 ms | 2.5 % / 0.6 % / 1.1 % |
   | none | 22 ms | 22 ms | 59 ms | 66 ms | 2.8 % / 0.9 % / 2.7 % |

   The catalogue-location prediction makes the residual worse than no prediction, and the cut removes about
   6 % of the P and 14 % of the S rows that are fine. This traces back to my fix 3, which named dpred_s.
D. Adding stations changes the 56-station selection: of 518,926 ok rows, 14,226 are gained and 6,387 lost in the
   HN run, because the pair median and the >= 4 station count now include HN rows. Measurements are identical;
   selections are not.
E. HN timing scatter is mostly geometry. With hypoDD-location predictions the HN stations have 30 ms (P) /
   54 ms (S); the 56-set stations at the same distance (median P time < 6 s) have 25 / 40 ms (NC.KCT 28 / 45,
   NC.KMPB 28 / 48). HN medians are +1.0 ms (P) and 0.0 ms (S). The repeater substitute in hn_report.log is
   1.5-2x wider for the same reason (near stations see position differences more strongly).
F. Triggered loc '' records have poor clocks. Gated loc '' rows: scatter 225 ms (P, n 39) and 184 ms (S, n 56);
   NP.1023 2017 -0.23 s, NP.15820 2017 -0.09..-0.16 s, NP.1725 2016 -0.6 s.
G. clip: no row is flagged, and the flag is not part of the gate.

## Fixes

H1. (must, sci_fd_hn.py) era_major must also start a new era when the Instrument text changes, when azimuth
    changes by > 5 deg or dip changes, and when coordinates move by > 20 m; read all three components, not HNZ
    only. Result: NP.1586 2022-06-30 stays one era; CE.89462 2023-05-09 and NP.1023 2025-12-04 become boundaries.
H2. (must, sci_fd_ccdt.py sp stage) era_major is acceptable for S-P at NP.1586 on the evidence of finding B, with
    the limit stated (no step > ~10 ms, 2 sigma). Carry it as a separate column (same_era_major) next to the
    strict same_era, add the boundary test of finding B to the report stage, and give every HN-dependent number
    three ways: strict era, era_major, HN stations left out. CE.89462 across 2023-05-09 stays cross-era.
H3. (must before the Vp/Vs runs; all 64 stations) take the prediction of the physical cut from hypoDD locations
    for every station (T_eik of ferndale_4d_all56 and ferndale_4d_hn rays_summary), keep the limit sep/v + 0.05 s.
    Do the same for dsp_pred_s in the sp stage. Expect ~6 % more P and ~14 % more S rows; re-run dtcc, sp, test.
H4. (must, reporting) after H3, state that selections depend on the station set (finding D); for a 56 vs 64
    comparison use rows that are ok in both.
H5. (must for dt.cc) leave loc '' HN rows out of dt.cc (clock errors of 0.1-0.6 s, finding F). They may stay in
    sp_pairs with a flag, since S-P is clock-free.
H6. (should) add `not clip` to the gate when the column exists.
H7. (should, report) replace the repeater substitute by the comparison of finding E (HN against 56-set stations
    at the same distance, hypoDD-location predictions), and print HN rows by location code.
H8. (minor) the 2.9 ms offset between loc '' and loc 10 at CE.89255 belongs in the docstring as the reason for
    the same-loc rule.

---

# HN v2 re-check — 2026-12-01 (after H1-H8; products ferndale_ccdt_v2, ferndale_ccdt_hn_v2)

Checked with scratchpad/ccdt_review/v2.py against the pre-change copies and the v1 products; outputs read only.

## Verdict: GO

H1-H8 are implemented correctly and nothing else in the reviewed behaviour changed. The v2 products replace v1.

## What was verified

- Nothing else changed: all 2,217,154 rows of the 56 stations are identical between ferndale_ccdt and
  ferndale_ccdt_v2 in every old column; the only new columns are dpred_hdd_s, eram_i, eram_j, loc. The
  56-station rows of ferndale_ccdt_hn_v2 are identical to ferndale_ccdt_v2. With `--pred catalogue` the
  selection returns the v1 count exactly (518,926 ok rows). arrays/meta.npz differs from the pre-H1 copy in
  era_major only.
- H3: dpred_hdd_s is missing for 0 rows in both runs. It equals my own lookup in
  ferndale_4d_all56/rays_summary.parquet (200,000 sampled rows, max difference 1.5e-8 s) and tt.npz for the HN
  stations (difference 0). Selection reproduced: 642,319 gated, 580,979 ok (26.2 %), cut removes 61,340.
  Quality did not drop with the larger yield: rows in mostly failing closures 0.007 % (P) and 0.006 % (S) of the
  dt.cc kind; N-E sigma 5.2 ms (5.3 before); S-P minus prediction 20.3 ms (47.9 before); the S-P cut now removes
  62 NE rows instead of 3708.
- H1: era_major keeps NP.1586 as one era across 2022-06-30 and breaks at CE.89462 2023-05-09, NP.1023
  2025-12-04, NP.1586 2024-12-10 and NP.1725 2024-12-07. The identical CE.89462 HNN epoch of 2023-10-25 does not
  break. The strict era table is unchanged.
- H2: sp_pairs has same_era, same_era_major, hn, hn_loc_blank; same_era_major equals same_era at every non-HN
  row. HN sel_main rows: 1567, of which 1427 strict same-era and 1493 era_major. The report prints the boundary
  test and it reproduces my table (NP.1586 across 2022-06-30, not across the M6.4: S-P +0.2 +- 4.8 ms, n 49).
- H5: 79 HN rows with loc '' are left out of dt.cc; 21,004 loc-10 rows stay. 13 loc '' rows remain in sel_main,
  flagged by hn_loc_blank.
- H6: clip is in the gate (no row is flagged in this data set). H4, H7, H8: in the logs and docstrings.
- Reported counts confirmed: sel_main 19,634 rows (56) and 21,483 (64); M6.4-straddling sel_main pairs with
  >= 5 stations 64 (56) and 69 (64).

## Notes for use (no code change needed)

N1. "HN left out" inside the 64-station product (19,916 sel_main rows) is not the 56-station product (19,634):
    the selection depends on the station set. Quote one of them consistently.
N2. NP.1586 carries most of the HN box rows across the M6.4, and its M6.4-straddling S-P residual (-16 +- 4 ms,
    19 rows) is the number that the strict-era / era_major choice switches on or off. Report the three variants
    (strict, era_major, HN left out) side by side, as the sp stage now prints them.
N3. The cc hypoDD runs (run_cc_d200/400/800) used the v1 dt.cc. Repeat them with the v2 dt.cc; hdd_run.py now
    filters dt.cc by --sta-keep / --sta-drop (earlier fix R1), and the damping choice (R2: CND 40-80 in the cc
    sets) still has to be made on the new runs.
