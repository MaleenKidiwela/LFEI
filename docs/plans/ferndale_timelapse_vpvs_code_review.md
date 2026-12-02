# Code review: Ferndale time-lapse Vp/Vs (plan v2 + sci_fd4d_rays.py, sci_fd4d_spcheck.py, sci_fd4d_insitu.py) — 2026-12-01

## Verdict: GO-with-fixes

| item | verdict |
|---|---|
| plan v2 | faithful to the review, 6 small omissions (fix 13) |
| sci_fd4d_rays.py (finished, 0.75 km) | GO — outputs usable as they are |
| 0.75 km eikonal grid | acceptable (grid effect on epoch differences ~1-3 ms per station) |
| sci_fd4d_spcheck.py | does NOT run (crash, fix 1); after that, needs fixes 2-7 before any number is quoted |
| sci_fd4d_insitu.py (running) | NO-GO: output is noise-biased (Vp/Vs 3.9-4.8); stop the job, do not report insitu_vpvs.csv (fixes 8-11) |

All checks below were run in the scratch directory on the finished ray outputs; no project file was changed.

## What I checked and found

### Rays (data/sci/ferndale_4d, grid 233 x 301 x 65 at 0.75 km, 38,164 rays, 111 stations)
- No duplicate (event, code, phase) in pick table or outputs; every pick has a ray; no NaN times or gradients.
- Origin time: hypoDD yr..sc is used (correct). hypoDD minus catalogue origin time: median 0.00 s, sd 0.12 s, range -0.73..+0.56 s.
  Note spcheck/insitu assign epochs from the catalogue `time` column — fine for epochs (sub-second differences).
- Fault-coordinate bookkeeping is right: 32,514 of 38,164 rays have a cell exactly at floor(x, y, depth) of the hypocentre from xy();
  the rest start within one step of a cell face (expected ~15 %). lat/lon order in tm2fault is correct.
- Furlong model covers all stations and events (x -173..183, y -278..240 km; 3 x 3 x 0.5 km spacing); no edge clipping in use.
- With Vs = Vp/1.78, T_S = 1.78 T_P to 1e-8 ms (10,277 pairs). So the model S-P is exactly 0.78 T_P; the S solves and S rays are
  duplicates of P for this model (only needed for --vs furlong).
- Ray-integrated minus eikonal time: median +3 ms, 5/95 % -78 / +65 ms, 1/99 % -117 / +121 ms (~1 % of the travel time).
  Harmless for step A (uses T_eik and block times to 1 %), but matters for the inversion rows (fix 12).
- Location gradient |grad T| at the hypocentre: P 0.12-0.22, S 0.22-0.40 s/km — sensible.
- Catalogue residuals vs 3-D model: P median -0.228 s (MAD 0.105), S -0.287 s (MAD 0.216). The model predicts later arrivals than
  observed by 0.2-0.3 s (origin times come from the 1-D relocation). S-P residual median by epoch: E1a -108, E1b -56, E2 -99,
  E3a -37, E3b -74, E5 -16 ms — these differences are source position, not time (see below).

### Grid spacing (question c)
Using the two test runs (stations with 2,021 P rays; S-P model = 0.78 T_P):

| comparison | S-P model difference rms | after removing the station mean | epoch-median difference per station (same block) |
|---|---|---|---|
| 1 km - 0.5 km | 7.5 ms | 4.7 ms | up to 3.7 ms |
| 0.75 km - 0.5 km | 5.2 ms | 3.1 ms | up to 2.8 ms (mean over 2 stations 0.1-0.6 ms) |

The station-mean part cancels in any same-station epoch difference. What remains is ~1-3 ms per station and not coherent between the
two stations, so it averages down further over 10-25 stations. Against 20-50 ms signals and ~10 ms formal errors the 0.75 km grid is
acceptable. Caveat: only 2 stations had test runs. The position-dependent error that matters is not the grid, it is the static model:
inside the deep band the S-P residual changes by 5-40 ms per km of source position (per station), and epoch centroids differ by
1-12 km (fix 3). A 0.5 km rerun would not change any conclusion; do not spend the CPU.

### Step A (spcheck), run in scratch with the crash patched (NBOOT 200, 8 s)
Events per block and epoch (E1a / E1b / E2 / E3a / E3b / E5):
slip_patch 2 / 0 / 0 / 136 / 74 / 16; interseismic_box 24 / 16 / 43 / 0 / 6 / 0; fortuna_box 81 / 1 / 1 / 2 / 2 / 0;
deep_band 58 / 27 / 48 / 2 / 25 / 9; none 157 / 83 / 32 / 124 / 120 / 73.

| block | comparison | station-bands | d(S-P) ms | sd ms |
|---|---|---|---|---|
| interseismic_box | E1b - E1a (null) | 7 | -11 | 8 |
| interseismic_box | E2 - E1 | 11 | -11 | 6 |
| deep_band | E1b - E1a (null) | 10 | -16 | 10 |
| deep_band | E2 - E1 | 15 | -10 | 10 |
| deep_band | E3b - E1 | 12 | -11 | 9 |
| deep_band | E5 - E1 | 5 | -32 | 17 |
| all sources | E3a - E1 | 25 | -57 | 11 |
| all sources | E3b - E1 | 27 | -47 | 11 |
| slip_patch, fortuna_box | any | 0 | — | — |

Reading: every block value equals the E1b - E1a null (-11 to -16 ms), i.e. nothing above the real-data floor so far. The "all sources"
rows (-47 to -57 ms) are source place, not time (E3 sources sit in the slip patch, which has 2 events in E1) and must not be shown as
a change. The slip-patch row — the pre-declared target — is empty by construction.

### Step D (in-situ), reproduced in scratch
Slope vs pair separation and vs assumed S/P noise variance ratio (lam) for the same points:

| box, epoch | script (lam=1) | lam=4 | lam=9 | pairs 0-1 km | 1-2 km | 2-4 km |
|---|---|---|---|---|---|---|
| slip_patch E3a | 3.88 | 2.03 | 1.20 | 8.65 | 3.24 | 2.04 |
| slip_patch E3b | 3.90 | 2.32 | 1.56 | 11.33 | 3.17 | 2.11 |
| interseismic E1 | 2.73 | 1.93 | 1.52 | 5.38 | 2.03 | 1.94 |
| interseismic E2 | 2.56 | 2.11 | 1.86 | 5.52 | 2.20 | 1.83 |
| fortuna E1a | 3.25 | 1.98 | 1.52 | 7.20 | 2.49 | 1.77 |

Correlation of dtS with dtP is only 0.4-0.7; ordinary least squares gives 0.8-1.5, the inverse regression 2.4-4.7. The slope rises
as pairs get closer (less signal) and swings from 3.9 to 1.2 with the assumed noise ratio: the result is set by pick noise, not by
Vp/Vs. Catalogue S picks (0.2-0.3 s) are larger than the differential signal at <= 2 km (~0.1 s). My earlier estimate
(+-0.03-0.05 per cluster-epoch with catalogue picks) was too optimistic; with these picks the method does not work here.

## Fixes (numbered)

### sci_fd4d_spcheck.py
1. CRASH: `exec` of the poster script defines the global `O` (origin of the fault frame, used inside xy()); line 18 overwrites it with
   `O = pd.read_parquet(...)`, so xy() fails with KeyError: 0 at line 23. Rename the table (e.g. OB), or exec into a separate dict as
   sci_fd4d_rays.py does (`g = {}; exec(..., g); xy = g['xy']`). Same hazard for any other name from the poster script
   (U, V, C0, O, EPI, KX, KY, T0, T1, R0): use the separate dict in both spcheck and insitu.
2. The slip-patch test cannot be a source-block test (2 events before the M6.4). Add the crossing-ray form: sources OUTSIDE the slip
   patch, S time inside the patch (tS_slip_patch) above a threshold vs rays from the same source block and station that miss it
   (difference of differences, E3a/E3b - E1). Available: 81-195 S rays per epoch with > 0.2 s in the patch (E1a 81, E1b 86, E2 106,
   E3a 102, E3b 195, E5 86), but only 2 station-bands with >= 15 in both E1 and E3 — fit it as one regression
   r = station-band term + source-block term + epoch x tS_in_patch, not per-station medians. Expect a wide bound; say so.
   Fortuna box: no later events, drop the row or mark "no data".
3. Source position inside a block is not controlled. Measured: r changes 5-40 ms per km of source position in the deep band
   (per station: x up to 11, y up to 23, z up to 47 ms/km), and epoch centroids differ (deep band x median E1 -3.5 km vs E2 +9.1 km,
   y -7.6 vs -9.0; interseismic box E1a (9.1, -4.4, 18.3) vs E1b (7.7, -5.6, 19.0) vs E2 (6.8, -6.1, 18.7)). Either match events
   (each epoch event paired with E1 events within ~1.5 km, same station) or fit r = station-band term + linear (x, y, z) trend per
   station + epoch step, and report the step. Report the unmatched value beside it. Shrink the deep band or split it at x = 3 km.
4. Do not print the "all" rows as epoch changes (place, not time). Keep them only as a labelled diagnostic, or replace by the
   matched-event version of fix 3.
5. Uncertainty and combination:
   - NMIN = 5 is too small: bootstrap sd of a median of 5 is itself unreliable, and inverse-variance weights built from such sds
     favour stations whose sd came out small by chance (e.g. deep_band E5-E1: n2 = 5-8 everywhere; the -32 +- 17 ms is not usable).
     Use NMIN >= 15 per epoch (>= 10 for labelled low-power rows) and weights from n1, n2 and a pooled per-pick scatter
     (sd ~ 1.25 * s_pool * sqrt(1/n1 + 1/n2)), not from each station's own bootstrap.
   - The same events feed all stations, so per-station changes are correlated (a mislocated event shifts S-P at many stations).
     1/sqrt(sum w) and the chi-square inflation ignore that. Get the error of the combined value from one joint bootstrap:
     resample events (per epoch) once, recompute every station change and the combined mean, repeat.
   - Give the E1b - E1a value in the same table row format as the floor, and add E2 - E1b (E1a -> E1b already drifts -11..-16 ms).
6. Missing from the plan/review for step A: magnitude matching (or M >= 2 run), run without HN, E1 without 2014, E3a without the
   first 2 days. All are cheap here (seconds). Also add station-phase-band rule: pair band is taken from the S channel only;
   6.4 % of pairs have P and S on different bands — drop them or make the band the (P band, S band) pair.
7. Smaller: (a) `J.r.abs() < 1.0` is applied around 0 while the median r is -0.02..-0.11 s — cut around the station-band median;
   (b) `S_time_in_block_s` is the median over all pairs of the block, all epochs and stations — use the same pairs and weights
   that enter dSP, and state that the conversion assumes the change is confined to the block at fixed Vp;
   (c) channel map lacks nothing in the data (HH, EH, HN, BH only), fine; (d) docstring: say sd is 1-sigma, NBOOT, seed.

### sci_fd4d_insitu.py
8. Stop the running job (PID 1000343); its numbers (3.875 [2.86, 6.58], 3.898, 4.825 [-0.20, 12.83]) are noise-biased and must not
   go into NOTES.md as Vp/Vs. Equal-error total least squares is wrong when S pick noise is several times P noise and both exceed
   the signal; no weighting repairs it (slope 3.9 -> 1.2 for an assumed noise variance ratio 1 -> 9).
9. Step D needs waveform cross-correlation differential times (P on Z, S on horizontals) for the clusters; hypoDD used catalogue
   times only (nccp = nccs = 0 in reloc.csv). Until then mark step D "not possible with catalogue picks" in the plan. If attempted
   with cc times: error-scaled fit with the measured P and S errors, a required test that the slope does not depend on pair
   separation (0-1 / 1-2 km), same stations in both epochs (review item 12, not implemented), and a synthetic recovery test
   (true 1.78 + the real pick noise must return 1.78).
10. Time-unit bug: pandas 3.1.1 parses pick_time as datetime64[us]; `.astype('int64') / 1e9` therefore gives seconds / 1000.
    Slopes are unit-free, but the outlier cuts `|dp| < 1.0`, `|ds| < 1.5` (meant in seconds) never act. Use
    `(t - t.min()).dt.total_seconds()`.
11. Bootstrap and fit details: (a) resampling events with replacement creates (i, i) self-pairs: all-zero points that shrink the
    MAD scale and cause the divide-by-zero warning — skip i == j; (b) the bootstrap rebuilds all pairs through pandas .loc each
    time (hours on one core) — build pair points once and bootstrap with event multiplicities; (c) demean after the outlier cut,
    not before (one bad pick shifts all stations of the pair); (d) remove the dead `C = np.cov(...) * 0` line;
    (e) `if len(ids) < 5` rows are silently skipped in the log — print them.

### sci_fd4d_rays.py (no rerun needed)
12. For the inversion (steps B, C): scale each ray's cell times so that they sum to T_eik (ray-integrated time is off by up to
    +-120 ms, ~1 %), or the rows are inconsistent with the residuals. A `--vs furlong` run must use a different `--out`
    (it would overwrite the ratio run); with Vs = Vp/1.78 the S solves can be skipped (T_S = 1.78 T_P exactly). Docstring still
    names the old plan and a 0.5 km grid; record "0.75 km, grid effect on epoch differences <= 3 ms per station" in NOTES.md.
    Station depth uses elevation only (borehole sensor depth of the PB B0xx stations, ~0.1-0.2 km, is ignored: a constant per
    station, absorbed by station terms — state it).

### plan v2
13. Omissions against the review: (a) step C still lists "d ln Vp from P" as an unknown — epoch-mean Vp is not constrained once
    dt0 is free; state it and keep the P-only run only as the null-space check; (b) block spike resolution tests with leakage into
    dt0, station terms and neighbouring blocks (review 11) are missing — only a checkerboard is listed; (c) epoch damping chosen
    by injection recovery vs null amplitude (review 8) is missing; (d) static-earth synthetic must include a static fault-zone
    Vp/Vs anomaly and the max-over-cells statistic for any cell map (review 9a); (e) in-situ: same stations in both epochs and
    cc times (review 12) — now replaced by fix 9; (f) step A must be rewritten for the slip patch as crossing rays (fix 2) and
    with source-position control (fix 3), since the block has no pre-M6.4 sources.

## Order of work
Fix 1 -> 3, 4, 5 (then the interseismic and deep-band rows can be shown to the user with the E1b - E1a floor) -> 2 (slip patch) -> 6, 7.
Stop the in-situ job now (8). Rays: keep, apply 12 when building the inversion.
