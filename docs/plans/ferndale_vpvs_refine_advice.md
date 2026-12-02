# Advice: refining and plotting the time-dependent Vp/Vs analysis, 2022 M6.4 Ferndale fault — 2026-12-01

Framing (user): not a proof of "no change". Find change where the data resolve it; report estimate, noise floor and
detection limit side by side, per block and per time bin.

## Short answer

The catalogue-pick analysis is close to its limit (slip patch +-1.8-2.9 % 1-sigma, i.e. a 2-sigma detection limit of ~4-6 %).
The large gain is already on disk: 1160 of the 1162 hypoDD events have waveforms at 56 stations
(data/sci/repeaters_2008_2026/arrays/*.npy, 100 Hz, origin -10..+60 s). Cross-correlation P and S differential times
between neighbouring events turn 30-150 ms picks into ~1-2 ms measurements. Expected detection limit after that:
roughly 0.3-1 % Vp/Vs in the slip patch (to be fixed by injection), 5-10 times better than now.

## What I checked (scratch only; no project file changed)

Existing cross-correlation products
- pairs_cc.parquet (7.07 M rows): only a long-window CC and a 10-ms lag per pair x station. Not a P or S differential
  time. Useful for pair selection only: 35,341 pairs have both events in the Ferndale set; 3209 have CC >= 0.7 at
  >= 5 stations.
- repeater_delays/direct.parquet: ms-level P and S delays, but only for repeater pairs. In the Ferndale set: 632 pairs,
  345 events, 106 clusters; 26 pairs (7 clusters) straddle the M6.4, 70 pairs (9 clusters) the M7.0, 18 pairs
  (8 clusters) the Petrolia doublet.
- So direct P and S differential times for ordinary neighbours in the box do NOT exist yet, but all inputs do.

Pilot measurement (6 stations: KCT, B046, KMPB, B932, B045, B047; all 6908 hypoDD pairs within 1 km; P on Z 2-10 Hz,
1.3 s window; S on horizontals 1-8 Hz, 2 s window; lag search +-0.8 s; a few minutes on one core)
- 35,149 station-pair measurements. Both CC_P and CC_S >= 0.7: 43 % (74 % at < 0.2 km separation, 25 % at 0.8-1 km).
  5445 of 6908 pairs pass at >= 1 station, 1727 at >= 4 of the 6.
- Precision from triplet closure (lag_ij + lag_jk - lag_ik, 69,403 triplets): P 1.1 ms, S 1.3 ms, S-P 1.9 ms per
  measurement (4 % of closures > 20 ms = cycle skips). Closure is a lower bound: it does not see errors that are a
  fixed property of an event at a station.
- Pairs that straddle the M6.4 and pass: 313 (123 events before, 78 after; median separation 0.54 km; 81 pairs at
  >= 4 of 6 stations). Sources before: 25 interseismic box, 13 deep west, 9 deep east, 76 elsewhere (y -9..-1 km,
  depth 19-26 km), 2 in the slip patch. 41 of the 123 have a picked S ray with > 0.2 s in the patch.
  Only 13 station-pair rows have the later event in Dec 2022: the first 11 days after the M6.4 stay weakly sampled.
- Pairs that straddle the M7.0: 394 (145 before, 47 after); 64 of the earlier events are inside the slip patch.
- In-situ Vp/Vs slope (Lin & Shearer), demeaned by the station MEDIAN per pair: correlation of dtS with dtP 0.84-0.91,
  slope 1.5-1.6 (catalogue picks gave 3.9-4.8, correlation 0.4-0.7). With mean-demeaning the slope collapses to
  0.5-1.4: a few cycle skips dominate. So the method now behaves physically, but the absolute value is still biased
  low with 6 stations and a simple fit. Not a result; a go-ahead for step 3 with its tests.

## Prioritised refinement plan

### 1. Cross-correlation differential P and S times, all 56 stations (new script; the core step)
- Data: arrays/*.npy + meta.npz (band, location code per event x station), tt3d.npz (predicted P, S), reloc.csv.
  Pairs: all hypoDD pairs within 1.5 km (no magnitude rule; pairs_cc has |dM| <= 0.5). Reuse the fine-lag code of
  scripts/sci_repeater_delays.py (zero-padded FFT + parabola, sigma formula, response-era ids, same band + location).
- Measure per pair x station: P (Z; 2-8 and 4-12 Hz), S (each horizontal and both; 1-4 and 2-8 Hz), CC, second-peak
  ratio (cycle-skip flag), edge flag. Search +-1 s around the predicted time (catalogue origin errors; B046 clock
  drifted by seconds in 2020, so pre-align per station, not per pair).
- Gain: pick error 30-150 ms -> 1-2 ms (closure), 5-20 ms once waveform dissimilarity at 0.5-1 km is included.
  Station count per event no longer limited by analyst S picks (10k S picks vs ~25 usable stations per pair).
- Cost: ~1-1.5 M measurements; ~10-15 min on 8 processes, < 1 GB per process.
- Tests: triplet closure per station and band; N vs E and band-to-band agreement; reproduce direct.parquet delays
  for the 632 repeater pairs to ~2 ms; pass rate vs separation and vs year (network change).
- Missing: strong-motion (HN) codes are not in the arrays (1586, 15821, 1023 carry many patch-crossing picks), and
  2 events of 2026. Optional later download, per window (NCEDC returns one window per channel).

### 2. Repeater pairs that straddle the events (data exist; cheapest first number)
- direct.parquet, 2-8 Hz, CC >= 0.9: S-P delay per station for the 26 / 70 / 18 straddling pairs, after the per-pair
  source-shift fit (residual MAD ~2 ms, NOTES 2026-11-28). Regress on S time in the slip patch from the fd4d rays.
- Sensitivity: 2 ms on a ray with 0.8 s in the patch = 0.25 % per station-pair. Few sources (7-9 clusters), so it is
  a sharp test on a few paths, not a block average. First check how many of these clusters have rays in the patch.
- Cost: seconds, plus rays for unpicked station-event combinations (step 4).

### 3. In-situ Vp/Vs per cluster per time bin (Lin & Shearer, with step-1 times)
- Where: slip-patch aftershock clusters (M6.4+0-30 d, 30 d-M7.0, after M7.0: recovery and any M7.0 step);
  interseismic box (2014-18, 2019-21, doublet-M6.4); Fortuna 2014 (static value only). No value in the slip patch
  before the M6.4 (2 events).
- Method: median-demeaned dtP, dtS per pair over common stations; error-scaled robust fit with measured P and S
  errors; bootstrap over events; same stations, same separation and CC distribution in the bins being compared.
- Expected: +-0.01-0.03 in Vp/Vs (0.5-1.5 %) per cluster-bin with 56 stations. Pilot with 6 stations: +-0.05-0.2.
- Required tests: synthetic recovery test (true 1.78 + measured noise + cycle skips must return 1.78); slope the
  same for 0-0.3 / 0.3-0.6 / 0.6-1 km and for CC 0.7 / 0.8 / 0.9; until those pass, report differences between bins only.
- Cost: minutes.

### 4. Pair time-lapse of S-P through the slip patch (replaces the catalogue crossing-ray test)
- Rays: extend scripts/sci_fd4d_rays.py to all event x 56-station combinations (P only is enough with Vp/Vs 1.78;
  apply code-review fix 12). ~65k rays, ~1 h on 12 processes.
- Per pair with >= 5 stations: fit the relative position dx (3 unknowns) to the S-P lags only,
  d(S-P)_k = (gS - gP)_k . dx. S-P at one station is free of origin time and station clock. Residual e_k.
- Regression: e_k = [X_k(patch) c(t_j) - c(t_i)] + same for a control volume + station x response-era terms, with
  c(t) the Vp/Vs change per time bin (bins: 2014-18, 2019-21, doublet-M6.4, M6.4+0-30 d, +30-180 d, 180 d-M7.0,
  M7.0+0-90 d, later). X = S time in the block. Dense normal equations as in scripts/sci_repeater_4d.py.
- Control volume: mirror of the slip patch south of the fault (same x and depth, y -8..-4 km). A change that shows
  in both is not the rupture zone.
- Expected: 1 % over 0.6-1.2 s in the patch = 6-12 ms, against ~3-8 ms per row. ~300 straddling pairs x several
  crossing stations -> formal ~0.1 %; realistic floor 0.2-0.5 % because the 3-D model gradients are imperfect
  (S-P residual varies 5-40 ms per km of source position; at 0.5 km separation that is 2-20 ms per row).
- Tests: random-date null tests inside 2014-21 and inside 2023-24; 2014-18 vs 2019-21; pairs within one period with
  the same separation distribution; injection of -0.3 / -1 / -3 % x X into the later event's S lags BEFORE the dx fit
  (reports how much dx absorbs); separation bins and CC thresholds; station jackknife; per-period station terms;
  P-only run as the null-space check; leakage of a 0-5 km near-station change into the patch block
  (the repeater 4-D found shallow-to-deep leakage).
- Limits to state: sources of straddling pairs lie south of and below the patch, so the patch is seen obliquely;
  first days after the M6.4 are thin; a narrow fault-zone change is averaged (2 % in a 400 m zone = ~0.2 % of the
  4 km block; S Fresnel width at 5 Hz is ~4 km).
- M7.0: 64 earlier events sit inside the patch, so the M7.0 step is a source-side measurement. A change common to
  all stations trades partly with depth; show the estimate with dz free and dz fixed.

### 5. hypoDD with the cross-correlation times (dt.cc)
- Purpose: relative positions inside clusters from ~0.3 km to ~50 m, so the position term of step 4 and the pair
  selection improve. 35 s per run; repeat the 28-run check set (~2 min).
- Does not link periods that are separated in space; say so.

### 6. Catalogue-pick analysis: keep as the long, coarse baseline (seconds, existing files)
- Add the control volume and a sliding-window version (e.g. 150 events, step 50) of the slip-patch regression in
  scripts/sci_fd4d_spcheck.py so that the plot has a time axis rather than 5 epochs.
- Gain small (~1.2x). Static 3-D inversion and injection-through-relocation (plan v2 steps B, C) drop to low
  priority: they cannot beat +-2 % with these picks.

Order: 6 (for the first figure) -> 1 -> 2 and 3 -> rays -> 4 -> 5. Total new computing ~2-3 h wall on 8-12 processes.
Plan and code of steps 1, 3, 4 go through the usual review before production runs.

## Plot design

Message of the main figure: "How much Vp/Vs changed in the 2022 slip patch through time, next to how much the data
could have seen." One figure, time axis shared, period colours as in the hypoDD figures (green / purple / orange / gold).

- (a) Map, fault coordinates, true scale: slip contours (Shelly et al. 2024), block outlines (slip patch, control
  volume, interseismic box), stations coloured by median S time in the patch, sources coloured by period.
  Shows which paths carry the measurement. NOW (rays_cells.parquet, spcheck_pairs.parquet).
- (b) Along-fault section, true scale: S-ray time per 0.75 km cell that is sampled BOTH before and after the M6.4
  (minimum of the two), slip contours on top. Shows where a before/after comparison exists at all. NOW.
- (c) Main panel, time series 2014-2026: Vp/Vs change in the slip patch, % on the left axis, ms of S-P per 1 s in
  the patch on the right (1 % = 10 ms). Points with 1-sigma bars per time bin; grey band = floor from the random-date
  null test and the 2014-18 vs 2019-21 split; dashed lines = detection limit from injection; one thin line = a
  recovered -1 % injection as a scale; vertical lines at the 2014 M6.8, Petrolia doublet, M6.4, M7.0.
  Open symbols = catalogue picks (NOW: spcheck_results.csv, 5 epochs, E1b-E1a as the band; sliding windows after
  step 6). Filled symbols = cross-correlation pairs (step 4). Diamonds = repeater pairs (step 2).
  Thin strip below: number of events / pairs per bin.
- (d) Same axes, smaller: control volume (step 4, 6) and the source blocks (interseismic box, deep west, deep east;
  NOW in ms from spcheck_results.csv, position-controlled rows only).
- (e) In-situ Vp/Vs per cluster vs time (step 3): slip-patch aftershock clusters, interseismic box, Fortuna; bars from
  the event bootstrap; left axis change relative to the first bin of each cluster.
- (f) Detection limit per block and bin as bars: catalogue picks vs cross-correlation (after steps 3-4).

First draft now: (a), (b), (c) with open symbols, (d) in ms. Label it "catalogue picks; 2-sigma limit ~4-6 %".
Supporting figure after step 1: pass rate and closure precision vs separation and year; dtS vs dtP cloud per cluster.
Show drafts to the user before anything goes on a page.
