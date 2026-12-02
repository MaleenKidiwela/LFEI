# Review: plans/ferndale_timelapse_vpvs_plan.md (time-dependent Vp and Vp/Vs, Ferndale fault) — 2026-12-01

## Verdict: GO-with-changes (large ones)

The static 3-D Vp, Vp/Vs model is feasible as planned. The per-cell, per-epoch change maps are NOT supportable with
these data: the epochs are separated in space almost as cleanly as in time, so a cell-wise "change" is mostly the
difference between two source regions seen through an imperfect static model, and a change confined near the sources
trades with per-event origin time + depth. Run it as (A) a data-space fixed-path S-P comparison and (B) a 2-3 block
inversion giving upper bounds, with (C) in-situ Vp/Vs as an independent check where clusters exist in both epochs.
The 5 x 4 x 4 km epoch maps can stay as an exploratory figure only, behind the nulls below.

Expected outcome, to say up front: the repeater 4-D work found path-average |dv/v| < ~0.01 % and ms-level S shifts;
catalogue picks resolve ~1-3 % at best. The realistic product is "no Vp/Vs change larger than X % in block Y"
(X from injections), which is a usable limit for the multi-method paper, not a map of changes.

## Checks I ran (scratch only, no project files touched)

Epoch counts (1162 events; boundaries 2021-12-20 20:10, 2022-12-20 10:34, 2023-12-20, 2024-12-05 18:44):

| | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|
| events (plan: ~420/124/~380/~110/98) | 449 | 124 | 408 | **83** | 98 |
| P picks <= 100 km | 8512 | 3094 | 9954 | 2418 | 3884 |
| S picks <= 100 km | 3202 | 1251 | 3805 | 821 | 1223 |
| station codes with P / S | 59 / 39 | 58 / 40 | 66 / 44 | 62 / 36 | 89 / 62 |
| events within 1.5 km of the plane | 31 | 4 | 175 | 29 | 27 |

- Totals for the 1162 events: 34,159 P / 10,314 S (<= 150 km); 27,862 P / 10,302 S at <= 100 km (S is almost all <= 100 km).
- E3: 200 of 408 events fall in the first 2 days, 264 in the first 30 days. E1: 124 events in 2014, then 33-54 per year;
  322 in 2014-18, 127 in 2019-21.
- Spatial overlap of epochs is poor. Fraction of epoch events with an E1 event within 1 / 2 km: E2 0.53 / 0.73,
  E3 0.11 / 0.23, E4 0.27 / 0.46, E5 0.17 / 0.49. Plan cells (5 x 4 x 4 km) holding >= 5 events in both E1 and the
  epoch: E2 3 cells, E3 2 cells (12 of 408 events), E4 0, E5 1. No cell has >= 10 in both.
- E2 is one place: 89 of 124 events at x -5..5, mostly y -8..-4 (interseismic cluster + deep doublet aftershocks).
- Network: stations carrying much of E3 start late — KPR, KBU, PETL, HAYF, BRIC, BJES 2019; RBOW 2020; PRDS, KNEE, GHOP
  2022. Codes with >= 10 picks in every epoch: 29 (P), 13 (S); they carry 79 % / 79 % / 63 % / 44 % of P picks in
  E1 / E3 / E4 / E5 (S: 71 / 66 / 66 / 41 %). Several of those 13 S codes only have "E1" data from 2019-21.
- Instrument mix changes: S picks on HN (strong motion) 13 % in E1, 36-40 % in E2-E3; EH 48 % -> 26 %. S pick class
  also changes (weight 0.5: 37 % of E1 S picks, 17 % of E3). Median magnitude 2.01 / 2.28 / 2.17 / 1.85 / 1.92.
- Coverage of the slip patch (straight rays, >= 1 km inside x 0..16, |y| <= 2, z 14..22 km), rays from sources outside
  the box: E1 1039 P / 360 S, E2 351 / 127, E3 1572 / 431, E4 231 / 54, E5 274 / 80. So a single slip-patch block is
  sampled before and after (E1 from below/south, E3 from in-plane sources); 16 cells of 5 x 4 x 4 km in that box are not
  (~20-25 S rays per cell per epoch, fewer in E4-E5).
- Interseismic-cluster box (x 4..10, y -8..-3, z 16..21): E1 772 P / 291 S, E2 318 / 127, E3 236 / 70.
- Noise level from a location-free quantity (per-event Wadati slope, >= 5 stations with P and S): event scatter 0.05-0.08
  in Vp/Vs; epoch medians (13 common codes) E1 1.696 (n 255), E2 1.727 (81), E3 1.693 (281), E4 1.699 (55), E5 1.718
  (48); medians of single years inside E1 already range 1.681-1.734. Single-station S-P/P ratios are steadier
  (e.g. B047 1.775 / 1.767 / 1.768 / 1.764 / 1.759) but drift down by ~0.01-0.02 at PB stations across the epochs —
  a size comparable to the target signal, and unexplained (locations, origin times or pick practice).
- Size of the plan's own test signal: -3 % Vp/Vs over 6 km of S path = ~50 ms on S. That equals ~0.4 km of hypocentral
  distance in S-P, is ~1/6 of the S pick scatter (catalogue S residual sd 0.29-0.38 s), and changes a path-average
  ratio by ~0.01. Detectable only as an average over >= several hundred S picks with systematics held below ~20 ms.
- Pairs of events within 2 km in the same epoch (for in-situ Vp/Vs): E1 4591, E2 835, E3 5444, E4 219, E5 235.

## Main problems

1. Epoch = place. E1 has 31 events on the plane, E3 has 175; E2 sits in one cluster. Rays through a given cell come from
   different sources and directions in each epoch, so the epoch term measures how well the static model predicts one
   source region from another. Catalogue residual sd (0.2 s P, 0.3 s S) shows unmodelled static structure is several
   times the target signal.
2. Source-side trade-off. A Vp/Vs change confined around the events delays S at all stations alike; dt0 plus a depth
   shift reproduces most of it (dt0 = -a, deeper by a Vp / cos i gives S +0.78 a). Only take-off-angle spread separates
   them, and with 50-300 ms picks that is weak. This is the lesson already written in the repeater v2 plan
   ("per-event terms absorb any station-common pattern, incl. change confined at a source").
3. The hypoDD locations were made from the same picks with a time-constant model, so part of any real change is already
   in the depths and origin times. Fixing hypocentres there and then freeing dx with damping makes the damping decide
   the answer.
4. Epoch-mean Vp change of the source volume is unconstrained once dt0 is free per event (upgoing rays share it).
   Only S-P (Vp/Vs) and spatial contrasts are measurable. P-only "Vp change" (test 3) will mostly show this null space.
5. Station terms: constant per code does not handle the network change. Stations absent in E1 (PRDS, KNEE, GHOP; and
   KPR, RBOW, KBU, PETL, BJES before 2019) have terms set by the later epochs only, so they trade freely with epoch terms.
   Same-site sensor changes (EH -> HH/HN) can shift picks by tens of ms.
6. Outer structure as "one block per station-azimuth sector" is too crude for a 20-km-wide box with stations out to
   100 km; most ray time is outside the box and differs between E1 (off-fault) and E3 (on-fault) sources.
7. Random-epoch null as written cannot be built for E3-E5: only 11-27 % of their events have an E1 event within 1 km.
   It also leaves out the network change and the main artefact (different geometry through a wrong static model).
8. Different P and S ray sets (28k vs 10k) produce Vp/Vs artefacts wherever Vp is resolved and S is not.

## Changes (numbered)

1. Reframe the deliverable: static Vp, Vp/Vs model + block-level change with upper bounds. Pre-declare 2 blocks:
   slip patch (x 0..16, |y| <= 2-3, z 14..22) for E3 vs E1; interseismic cluster box for E2 vs E1. Cell-wise epoch maps
   are exploratory and shown only with the nulls of change 9.
2. Epochs: fix the counts (449 / 124 / 408 / 83 / 98). Replace the arbitrary Dec 2023 boundary: E3a = M6.4 + 0-30 d
   (264 events), E3b = 30 d - M7.0 (227); keep E2 and E5 but label them low-power (E2 one cluster; E5 has 44 % of its
   picks on common stations). Also report E1 without 2014 (Fortuna swarm, M6.8 offshore) as a sensitivity run.
3. Do the data-space comparison first, before any 4-D inversion: after the static inversion, form S-P residuals
   (same event, same station; origin-time free) and compare epochs for fixed station x source-block groups, stations
   with data in both epochs only, same instrument band, matched magnitude range. Give the mean shift in ms with a
   bootstrap over events. If nothing exceeds ~20-30 ms here, the 4-D inversion cannot find more.
4. Invert Vp/Vs from S-P differential times of the ~10.3k event-station pairs with both phases (shared ray assumption
   or S ray), not from separate P and S absolute times. Removes dt0 and clock terms and fixes problem 8.
5. Event terms: dt0 free per event (P and S shared). dx not free by default; run a ladder of dx priors
   (0, 0.2, 0.5, 1 km sd) and report the block estimates against it. A result that changes sign or size along the
   ladder is not a result. State in the text that epoch-mean Vp is not constrained.
6. Station terms: one per code x phase x instrument band (EH / HH / HN), constant in time. Epoch columns only receive
   rays to station-phases with >= ~30 picks in E1 and >= ~30 in the epoch; later stations feed the static model only.
   Make this common-station system the primary run (not check 3). Add a run with per-epoch station terms: a block
   change that disappears there is shallow/site/pick-practice, not at depth.
7. Static model over the whole ray volume (coarse grid, e.g. 10 x 10 x 5 km outside the box, the plan's cells inside),
   not sector blocks. Before interpreting anything, report static residual rms by epoch and by source block; they should
   be equal within noise.
8. Regularisation and solver: the system is small (few thousand unknowns after change 1). Use dense normal equations /
   Cholesky as in sci_repeater_4d.py to get the resolution matrix and covariance; LSQR gives neither. Huber
   reweighting (the |res| <= 1 s cut is loose). Choose the epoch damping by injection recovery vs null amplitude
   (as in repeater v2), not by the static-model L-curve.
9. Nulls (replace test 2):
   a. Static-earth synthetic (required): real events, epochs, stations and pick classes; times through a static model
      = Furlong + random 2-5 km heterogeneity + a static fault-zone Vp/Vs anomaly, scaled so the synthetic residual rms
      after the static inversion matches the real one; add location error; no temporal change. Invert 100-200
      realisations. The spread of apparent block (and max-over-cells) change is the floor.
   b. Real-data time split of E1: 2014-18 (322 events) vs 2019-21 (127). Includes the network change, no M6 on the fault.
   c. Random labels within E1 only for the E2 comparison (73 % of E2 events have an E1 event within 2 km); do not
      attempt it for E3-E5.
   For cell maps use the max statistic over cells from (a), not a per-cell 95th percentile.
10. Injection (replace test 5): put the -3 % (and -1, -5 %) Vp/Vs change into synthetic picks, then RELOCATE (rerun
    hdd_run.py on the synthetic picks, ~35 s) and only then invert. Report recovered fraction per block; the detection
    limit X is the injected size recovered above the floor of 9a. Skipping relocation overstates sensitivity.
11. Resolution tests on blocks, not only checkerboards: spike in the slip-patch block per epoch pair, with the
    leakage into dt0, station terms and neighbouring blocks listed. Keep one checkerboard for the static model.
12. In-situ Vp/Vs (Lin & Shearer 2007) as a required independent check, not the primary product: it is the only
    method that sees Vp/Vs AT the sources without the location trade-off, but (i) before/after clusters exist only at
    the Fortuna site (76 events in E1, ~26 later) and the interseismic cluster (E1 vs E2); the slip patch had no
    seismicity before the M6.4; (ii) with catalogue picks expect roughly +-0.03-0.05 per cluster-epoch. Use demeaned
    differential P and S times per station, robust total least squares (noise in both axes; ordinary least squares
    biases the slope low and the bias changes with pick quality), bootstrap over events, same stations in both epochs.
    If waveform cross-correlation times can be made for these clusters, use them here; that is where precision pays.
13. Reference model: the Furlong release has its own S model (sc/sm files) and load_model('s') in the ray code reads
    it; decide between that and Vp/1.78 and say so. Relocations were made in the 1-D model, rays are 3-D: expect
    position-dependent static residuals; check them (change 7) rather than assume dt0 removes them.
14. Ray code reuse (sci_repeater_4d_rays.py): hypocentre dict -> events, trace only rays that have picks; station
    position per code from pick_table (slat, slon, selev, borehole depth); bookkeeping cells are 10 x 10 x 5 km in the TM
    frame with z clipped at 0 — change to <= 1 km cells in fault coordinates (or store polylines) so blocks can be
    redrawn; check that the Furlong model covers stations to 100 km (the code extends by nearest edge). Keep the
    T_ray vs T_eik check. Grid to 100 km stations is ~15 M nodes x ~300 solves: nearer 1 h on 8 cores than 10 min.
15. Pick-practice checks: repeat the block estimates for M >= 2 only, without HN channels, and for E3 without the
    first 2 days (200 events inside the mainshock coda/early aftershock rate).
16. Reporting: block estimate, 9a floor, 9b split value, dx-ladder range and injection recovery side by side;
    state the limit as "no change above X %" when inside the floor. Do not show a masked change map alone.

## Things that would make a result spurious (watch list)
- A slip-patch "change" in E3 that is absent when stations are restricted to those with E1 data, or when station terms
  are per epoch.
- A change that scales with the dx prior, or that appears in P-only (null-space) runs.
- Sign and size similar to the E1 2014-18 vs 2019-21 split.
- Change maps that follow the event density of the epoch (strongest where the epoch's own sources are).
- A step that tracks the HN share or pick-class mix rather than the date.
