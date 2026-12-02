# Code + results review: scripts/sci_fd_static3d.py, scripts/fig_fd_static3d.py (static 3-D Vp and Vp/Vs, Ferndale) — 2026-12-01

Reviewed: both scripts, data/sci/ferndale_static3d/ (main, lam50/, grid_base/), logs/fd_static3d*.log, the draft figure,
scripts/sci_fd4d_rays.py (gradients, t_obs), scripts/sci_fd_ccdt.py (reference of dt.cc). Own checks in the scratch dir
(c1.py tables, c2.py block contrasts over all stored variants and the jackknife, c3.py re-built system: main solution
reproduced exactly, max |d r| vs model.csv = 0.0, chi2 72264.4; 11 extra solves, 24 extra synthetic recoveries).
No project file changed.

## Verdict: GO-with-fixes (code correct; headline needs re-wording)

The inversion code is correct: no error found in the data rows, the reference times, the gradient correction, the cell
mapping, the solver or the jackknife. The numbers in the headline are reproduced. What must change is the wording:
1. The east-west step is real in sign but its size is set by how free the hypocentres are (0.8-3.5 %), it is carried by
   the catalogue S-P picks and not by the cc times, and inside the fault band it is not established.
2. The slip box is not an anomaly: its value equals the source-region mean. "-1.7 %" is relative to the starting 1.78.
3. Per-cell extremes (1.65, 1.86) are single cells with jackknife sd 3 %; do not quote them as the range.
4. The synthetic tests contain no location errors and only Gaussian noise; the quoted "noise 0.5 %" is too low
   (real residuals with random signs per station: 0.7-0.8 % per plane cell, up to 1.1 % in the slip box).
5. Re-run after fix H3 of the cc review (the cc selection will change slightly).

## The 14 points asked

(1) Data rows: correct. Gu = -(DT Kc) for all rays, Gr = +(DT diag(isS) Kc). catP: -tP u. S ray: tS (r - u). S-P row:
    tS r - (tS - tP) u = tP (1.78 r - 0.78 u), checked TS/TP = 1.7800 for all 17802 common event-station rays.
    ccP: -(K_i - K_j) u; ccS: (K_i - K_j)(r - u). Origin column is 1 for catP, cancels (and is eliminated) for S-P,
    +1/-1 for cc. Location columns use the gradient of the ray's own phase. Station term only on catalogue rows.
(2) Origin reference: correct. dt.cc is tt_i - tt_j relative to the reloc.csv 'time' (catalogue) origins; catalogue
    rows are moved to the same reference by dto. Re-checked: cc minus catalogue-pick difference MAD 26.9 ms P / 50.9 ms S
    with the catalogue origin, 69.9 / 82.7 ms with the hypoDD origin, 154 / 199 ms with the opposite sign of dt.
    One origin term per event for both data types is therefore right.
(3) Gradient correction: correct. sci_fd4d_rays.py takes central differences of the reciprocal travel-time field at the
    hypocentre in TM east, north, depth (s/km); shift = cc position - ray start in the same axes; T0 = T_eik + g.shift.
    The kernel stays on the ray from the old position (shift median 0.20 km): negligible.
(4) Rescaling to the eikonal time: fine (ratio median 1.0003, 1-99 % 0.988-1.012). param_key: the three key ranges do
    not collide (coarse < 1e9 <= fine < 2e9 <= plane); 0.04 % of ray time in unsolved cells.
(5) Same-era join: correct (era known for 100 % of rows, 89.4 % same era, merge keeps the row count, era >= 0 required).
    Catalogue station terms are per code x kind x band, not per era: acceptable for a static model.
(6) Outlier cuts and Huber: correct. Note final robust sigma is 36 ms (catP) against rms 118 ms, and 5.6 ms against
    20 ms for ccP: heavy tails. This is why Gaussian synthetic noise at the robust sigma understates the errors (fix 4).
(7) FCC 0.435: reasonable (effective number of cc rows = number of unique event-station-phase times). But the result
    depends on it: cc weight x0.5 / x1 / x2 gives slip box -1.96 / -1.67 / -1.31 %, east-minus-west +2.2 / +1.8 / +1.2 %
    (fault band only: +1.6 / +1.0 / +0.1 %). Catalogue and cc data pull in different directions; report this range.
(8) Smoothing across cell-size interfaces: design weakness, small effect. Pairs are counted once regardless of the shared
    face area, so a plane cell is tied to the cells beside it by 1 to 8 pairs depending only on how the 3-km and 5 x 4-km
    edges fall (sum of squared weights across the fault 1.0 to 5.6; in the plane 11.1). With weights proportional to
    sqrt(shared face area) (same total): plane cells change by 0.32 % rms (corr 0.99), fault-minus-beside 0.12 -> 0.23 %,
    slip box -1.62 %. Fix 6.
(9) Smoothing 20 vs 50: the trade-off curve has no usable corner. The maximum-curvature point is 20 in the main log
    (0.0232 vs 0.0208) and 50 in the lam50 log (0.0215 vs 0.0206); it follows the smoothing used while the weights were
    set. The docstring ("maximum curvature 50") and summary.json ("lam_corner 20") disagree. Choose by resolution and
    error, and say so. Block values hardly differ (slip box -1.67 / -1.61 %, east-minus-west 1.82 / 1.81 %); 20 is fine
    for blocks, but single cells at 20 carry 1.1 % jackknife sd.
(10) Location prior 0.3 km: defensible as the main case. chi2: 112487 (0) -> 74022 (0.2) -> 72264 (0.3) -> 70707 (0.5)
    -> 69754 (1.0): the data require ~0.2-0.3 km of movement and gain little beyond. Fixed locations (0 km) are rejected
    by the data and should not bound the reported range; use 0.2-1.0 km. The fitted shifts are not random: events east of
    x 18 km above 22 km depth move 0.40 km deeper on average (sd 0.26), the western ones 0.13 km shallower, deep-east
    0.26 km east and 0.25 km deeper. This regional shift is what trades with the east-west Vp/Vs step (see below).
(11) Jackknife by subtracting the station's rows from the normal matrix: correct, and reusing the main weights is fine.
    It measures station dependence only, not the location or data-type dependence.
(12) 6-km band tests: valid for a 6-km-wide zone that coincides with the cell. Added: a 2-km-wide zone (|y| < 1 km, +5 %)
    is recovered as +1.95 % inside-minus-beside; a zone on one side (0 < y < 3) +2.1 %. See reportable statement 5.
(13) Station terms vs cells: weak for the source region. Station-term prior 0.05 / 0.1 / 0.3 / 1.0 s: slip box
    -1.59 / -1.62 / -1.67 / -1.69 %, east-minus-west 2.02 / 1.93 / 1.82 / 1.78 %, source-region mean -1.10 / -1.25 /
    -1.46 / -1.53 %. A uniform -1.5 % Vp/Vs (synthetic) is recovered as -1.47 % in the slip box and -1.34..-1.41 % in the
    mean, so the level is measured, not set by damping (damping 0 / 3 / 10 / 30: slip box -1.71 / -1.71 / -1.67 / -1.47).
    Station terms (sd 0.15 s P, 0.20 s S-P) absorb the shallow structure: do not interpret coarse or shallow cells.
(14) Figure: see fixes 9-11.

## Additional findings

A. East-west step (x ~17-20 km). East (x 20..45) minus west (x -10..16), |y| <= 7, z 14-22 km, % Vp/Vs:
   main +1.82 (jackknife sd 0.69; without KCT +1.33); lam50 +1.81; base grid +1.90;
   location prior 0 / 0.2 / 0.3 / 0.5 / 1.0 / 2.0 km: +3.5 / +2.1 / +1.8 / +1.4 / +0.8 / +0.2;
   catalogue only +2.7; cc only +0.5 (base grid +1.1).
   Fault band only (|y| <= 3): main +1.0 (jackknife 0.8), ladder +3.2 .. -0.1 (2 km: -0.8), cc only -0.2, cc weight x2 +0.1.
   Synthetic recovery: a 2 % step is recovered as 1.98 % with no location shift; a Vp step leaks -0.1 % into Vp/Vs.
   A synthetic 0.5 km depth error of all eastern events produces only +0.09 % step (other coherent or random location
   errors <= 0.15 %). So a simple location error does not create the step in this linear system, and a broad step would
   not be absorbed by the location terms. Yet the real data give a step that shrinks as locations are freed: the real
   S-P residual pattern in the east is fitted about as well by moving the events ~0.4 km deeper as by higher Vp/Vs.
   Result: sign stable (east higher) for location priors <= 1 km and both grids; size 1-2 %; not shown by the cc data
   alone; not established inside the fault band. The position of the step coincides with the change of event population
   (aftershock clusters vs the Fortuna-side events), so it cannot be located better than x ~15-22 km.
B. Slip box. -1.67 % (1.751), jackknife 0.8 %. Other runs: location prior 0.2-1.0 km -1.8 .. -1.0; cc only -1.0;
   catalogue only -2.2; without KCT -1.0; lam50 -1.6; base grid -1.6. Real residuals with random sign per station
   (3 draws): +1.1, -0.1, +0.2 %. The source-region mean is -1.46 % (1.756) and slip-minus-beside is +0.6 +- 0.5 %:
   the slip box has the regional value. Furlong et al. (2024) give 1.783 for the box and 1.777 for the same cells.
C. Deep west (x -15..3, y -12..-3, z 22-28 km): -3.0 % (1.728), jackknife 0.5 %; ladder 0.2-1.0 km -3.0 .. -2.2;
   cc only -2.2; catalogue only -3.3; lam50 and base similar; spike recovery 0.58; real-residual sign draws within
   +-0.9 %. Negative in every run and in both data types: the most robust feature. The deep-minus-shallow contrast over
   the whole band (-2.1 %) is not robust (cc only -0.1, lam50 -1.3, 3 x regularisation -1.2): keep the statement to the
   deep-west block.
D. Per-cell range. Lowest and highest plane cells (R >= 0.3): 1.652 (x 5-8, z 8-11; jackknife 3.0 %), 1.653 (x 26-29,
   z 26-29), 1.857 (x 26-29, z 20-23; jackknife 2.8 %). The 1.86-over-1.65 pair under the Fortuna cluster is a vertical
   alternation below a tight cluster: not interpretable.
E. In-plane cell size. The 3 x 3 km and 6 x 6 km in-plane checkerboards are aligned with the cell edges, so they test
   the data, not the parameterisation. Supported wording: in-plane structure of >= 6 km is recovered at 0.58-0.66 of its
   amplitude (Vp/Vs), 3-km structure at 0.47-0.56 with 86-93 % correct sign when it coincides with the cells. Keep the
   3-km cells; interpret features of >= 6 km (two cells) only.
F. Inside vs beside the fault: +0.12 %, jackknife 0.25; other runs -0.12 .. +0.44 (1/3 regularisation), face-area
   smoothing +0.23; real-residual sign draws within +-0.2. Total about +0.1 +- 0.35 %.
G. Not done although announced in the docstring: the comparison with the in-situ Vp/Vs only lists file names. The in-situ
   verdicts say absolute_value_usable = false for every block, so there is no independent check of the level; say that.
H. "P only -> Vp/Vs = 0" holds by construction (no S rows, damping only). It is not a test; drop it from the test list
   or describe it as a code check.
I. Minor: the P pick enters the catP row and the S-P row of the same station (anti-correlated error in u and r, ignored);
   `chi2=o['chi2'] if False else S['chi2']` is dead code; slip_patch and slip_zone give identical numbers (both lie in
   the one plane cell across) — keep one.

## Fixes

1. (must, wording) East-west step: report sign and the 1-2 % range with its dependence on the location prior and on the
   data type (finding A); no claim for the fault band alone; no claim of a position better than x ~15-22 km.
2. (must, wording) Slip box: give 1.75 with the full range (statement 2 below) and say it equals the regional mean.
   Do not present "-1.7 %" as an anomaly of the slip patch.
3. (must, wording) Replace "plane band 1.65-1.86 per cell" by the 5-95 % range of cells with jackknife sd < 2 %, and
   mark or mask the single-cell extremes (finding D).
4. (must, tests) Add to the synthetic set and to summary.json: (a) location errors in the synthetic data (regional
   0.5 km depth shifts east / deep / slip box, and random 0.3/0.3/0.6 km) — result here: <= 0.15 % in every block;
   (b) real final residuals with random sign per station (>= 20 draws) as the error estimate per block, replacing the
   Gaussian "noise 0.5 %"; (c) the east-west step recovery; (d) a 2-km-wide fault zone.
5. (must) Re-run after fix H3 of plans/ferndale_ccdt_code_review.md and state the dt.cc version (date, rows) in
   summary.json; confirm the block values move by less than the jackknife sd.
6. (should) Smoothing pair weight proportional to sqrt(shared face area) / centroid distance (point 8), renormalised;
   re-check fault-minus-beside.
7. (should) Store in variants.csv: cc weight x0.5 and x2, station-term prior 0.05 and 1 s, location prior 2 km, and the
   east/west blocks of finding A (add them to BLOCKS and CONTRASTS) so the ranges below are produced by the script.
8. (should, text) Docstring/summary: the trade-off curve has no defined corner between 20 and 50; smoothing chosen by
   recovery and error. Remove "maximum curvature 50". Report fixed locations (prior 0) as rejected by the data
   (chi2 +56 %), not as one end of the range.
9. (should, figure) Panel (e): bars must be the jackknife sd of the plotted mean (from jackknife.npz), not the mean of
   the cell sds; plot the beside bands at their own 5-km cells (now 3-km bins re-sample the same cells, so neighbouring
   points are not independent). Add a second set of points or a band for location prior 1.0 km and for cc only:
   that carries the message of finding A.
10. (should, figure) Mask or hatch cells with jackknife sd > 2 % in addition to R < 0.3. State the colour centre in the
    colour-bar label (1.76 = median of resolved cells; reference 1.78 marked on the bar).
11. (minor, figure) Panels (a) and (b) sit at the right with an empty left half (set_anchor('W') has no effect with the
    colour bar); title too long for the width. Events are drawn at the cc positions without the fitted shifts: say so.
12. (minor) Items G, H, I.

## Reportable statements (after fixes 1-5; numbers from the present run)

1. Source region (x -15..50, y -15..11, z 8-32 km, resolved cells): mean Vp/Vs 1.756 (range over runs 1.753-1.763),
   about 1 % below the 1.78 used for the locations and below Furlong et al. 2024 (1.777 in the same cells). A uniform
   offset of this size is recovered in a synthetic recovery test. No independent in-situ value is available.
2. 2022 slip box (x 0-16, |y| <= 2, z 14-22 km): Vp/Vs 1.75 (-1.7 % from 1.78); station jackknife 0.8 %; -1.0 to -2.2 %
   over location priors 0.2-1 km, cc-only and catalogue-only data and without station KCT. Same as the regional mean;
   slip box minus the bands beside it +0.6 +- 0.5 %: no slip-patch anomaly resolved (a 5 % anomaly would be recovered
   at 3.6 %).
3. Deep west (z 22-28 km, south-west of the rupture): Vp/Vs 1.73 (-3.0 %, jackknife 0.5 %; -2.2 to -3.3 % over all
   runs, both data types). Robust as "lower Vp/Vs at depth in the west by 2-3 % relative to 1.78, about 1.5 % below the
   regional mean".
4. East vs west: Vp/Vs is higher east of x ~15-22 km than west of it at 14-22 km depth by 1-2 % (main 1.8 %, jackknife
   0.7 %). The sign holds for location priors up to 1 km and both grids; the size falls from 2.1 to 0.8 % as the
   hypocentres are freed from 0.2 to 1 km (the eastern events then move ~0.4 km deeper), the cc times alone give
   0.5 %, and inside the fault band alone the step is not established (+1.0 +- 0.8 %, -0.1 to +1.4 % over priors
   0.2-1 km). Wording: "indication of 1-2 % higher Vp/Vs in the east; not separable from a ~0.4 km depth bias of the
   eastern events with the present data".
5. Fault zone vs the bands beside it (x -10..45, z 12-28 km): +0.1 +- 0.35 % (jackknife 0.25 %, other runs -0.1 to
   +0.4 %): no contrast resolved. Recovery: a 5 % contrast in a 6-km-wide zone returns 3.4 %, in a 2-km-wide zone
   1.95 %. Limits (2 sigma): a 6-km-wide zone differing by more than ~1 %, or a 2-km-wide zone by more than ~2 %, is
   excluded; a zone narrower than ~1 km is not constrained (below ~4 % it would not be seen).
6. Resolution: in-plane features >= 6 km; single plane cells have jackknife sd ~1.1 % (median), up to 3 %; real-residual
   error per plane cell 0.7-0.8 %. Single-cell values, including the 1.65 and 1.86 extremes and the alternation below
   the Fortuna cluster, are not reportable.
7. Not reportable: a deep-vs-shallow contrast over the whole band, the exact position of the east-west step, shallow
   and coarse cells, the trade-off-curve "corner".

# Re-review — 2026-12-01 (fixes 1-12 applied; re-run on the v2 cc product, variants cc_v1/, cc_hn_v2/, lam50/, grid_base/)

## Verdict: GO

All twelve fixes are in and correct. Checked in the code: area-weighted smoothing (pair count over the three axes = shared
face area, renormalised to the old total); cc weight and station-term prior variants (solve(ccw, sig_st)); location-error
synthetics (G_dx times the true shift, no anomaly); sign-flip errors (final real residuals times a random sign per station
code, recovered with the main weights); east-west step, 2-km zone and one-sided zone; cc version and the
gradient-correction check written to summary.json (rays traced from the cc positions minus T_eik + g.shift: robust sd
0.25 ms, 1-99 % -0.9..+3.7 ms, so fine); in-situ flags copied (none usable); P-only relabelled as a code check; plane-cell
5-95 % range only for cells with jackknife sd < 2 %. The numbers quoted by the author match summary.json and variants.csv.
Figure: honest. Grey now also covers jackknife sd > 2 %; the colour centre (1.75) and the starting value 1.78 are on the
bar; panel (e) bars are the jackknife sd of each plotted mean, with the beside bands on their own 5-km cells; panel (f)
shows the dependence of the east-west difference on the location prior and the data type, which is the point.

## Last fixes (wording; no re-run needed)

L1. The sign-flip errors (0.2-0.5 % per block) are smaller than the station jackknife in every block (0.3-0.9 %). They
    measure only the scatter left after the fit. Quote max(jackknife, sign-flip), i.e. the jackknife, as the error, and the
    sign-flip value as a second number. Do not quote the 0.2-0.6 % as "the" block error.
L2. The thin-zone tests over-recover their band mean. A 5 % zone 2 km wide is +1.5 % as a 6-km band mean but comes back
    as +2.5 % (one-sided zone: true 2.3, recovered 2.6). So write "recovered contrast 2.5 % for a 5 % zone 2 km wide"
    (0.5 per unit of zone amplitude), not "50 % recovery". Limit with the full spread of fault-minus-beside
    (-0.02 .. +0.52 % over lam50, HN, grids and regularisation; jackknife 0.33): a zone 6 km wide differing by more
    than ~1 %, or 2 km wide by more than ~1.5-2 %, would have been seen.
L3. HN variant (64 stations): slip box -2.08 % against -1.61 %, slip-minus-beside +0.06 against +0.69 %. Put it in the
    ranges: slip box -0.9 % (cc only) to -2.2 % (catalogue only; HN -2.1); slip-minus-beside +0.1 to +0.7 % (cc weight x2
    +1.2). Either way there is no resolved slip-patch contrast. lam50 moves beside_north by 1.5 jackknife sd: the north
    band is smoothing-dependent, so the inside-minus-beside number is better quoted as a range than as +0.2.
L4. East-west: the 2 km location prior (now in the ladder) removes the whole-band difference (+0.03 %), and cc only
    gives +0.3 %. Keep "indication", and give the ladder in the sentence: +2.0 / +1.7 / +1.3 / +0.7 / 0.0 % for location
    priors 0.2 / 0.3 / 0.5 / 1 / 2 km. Fault band alone +0.7 +- 0.9 %: not established.
L5. Deep west: -3.1 %, jackknife 0.5; -2.4 to -3.4 % over location priors 0.2-1 km and both data types (cc only -2.3);
    still -1.3 % with a 2 km prior. It remains the most robust feature; say "lower in every run".
L6. Minor, figure: in panel (a) the "1.78" marker label overlaps the plot at x ~47 km; move it into the colour-bar
    tick labels.

## Reportable statements (final numbers, main run v2 cc; ranges over all variants unless stated)

1. Source region: mean Vp/Vs 1.755 (1.750-1.766 over runs, grids and station sets), ~1.5 % below the 1.78 used for
   locations and below Furlong et al. 2024 (1.777, same cells); no independent in-situ check of the level.
2. Slip box (x 0-16, |y| <= 2, z 14-22 km): 1.75 (-1.6 %, jackknife 0.85 %; -0.9 to -2.2 %). Same as the regional mean;
   slip box minus the bands beside it +0.1 to +0.7 % (jackknife 0.5): no slip-patch anomaly resolved.
3. Deep west (z 22-28 km): 1.73 (-3.1 %, jackknife 0.5 %; -2.3 to -3.4 % for location priors 0.2-1 km and either data
   type alone). Lower in every run.
4. East vs west at 14-22 km depth: indication of 1-2 % higher Vp/Vs east of x ~15-22 km (main +1.7 +- 0.7 %); the
   size falls to 0 as the hypocentres are freed (2 km prior) and the cc times alone give +0.3 %; inside the fault band
   alone not established (+0.7 +- 0.9 %).
5. Fault zone vs beside: +0.2 % (range -0.0 to +0.5, jackknife 0.33): no contrast resolved; limits as in L2.
6. Plane cells: 5-95 % range 1.68-1.80 (101 of 122 resolved cells with jackknife sd < 2 %); in-plane features of 6 km
   or more only; single cells not reportable.

# East-end review — 2026-12-01 (scripts/sci_fd_eastend.py; data/sci/ferndale_static3d/eastend/; logs/fd_eastend.log)

## Verdict: GO-with-fixes (code correct; wording E1-E7)

Checked, as the author asked:
- **IRLS weights:** the main run is reproduced exactly (max |d r| = 0, chi2 73259.6). All configurations reuse the
  main-run weights, which is right for comparing them.
- **Rigid-cluster penalty:** correct. It adds W^2 (I - J/n) to each dx component of the cluster events; this projector
  penalises only deviations from the cluster-mean shift, and the common shift keeps the prior sd s.
  W = 1/0.02 km^-1, so the relative positions are held to sd 0.02 km (20 m), not "0.02 km^2" as the docstring says (E1).
  fixedF adds 0.01^-2 - s^-2 on the diagonal: correct.
- **Sign of the reference shift:** correct. Moving the reference position by s raises the prediction by g.s, so
  d -> d - G_dx s.
- **Jackknife with drop_code:** correct. The rows are removed from both A and b, through `use`.
- **Sign-flip:** uses each configuration's own residuals and factor. Correct.
- **Recovery:** each configuration's own factor; synthetic data on the 1-km lattice. Correct.
- **Local test (part L):**
  - The same 13 stations are used for both clusters (>= 8 rows in each), and the separation medians match
    (0.41 / 0.40 km).
  - The bootstrap difference uses independent draws, which is valid because the two clusters share no events.
  - The synthetic bias of the comparison is +0.006 +- 0.05.
  - "Matched separation bins" in the docstring means the same separation range, not matched bins (minor).

## Findings

A. **The contrast changes through the slip box, not through Fortuna.**
   - The Fortuna block stays at -0.1 to -0.3 % (Vp/Vs about 1.775) in every free or rigidF configuration
     (catalogue only +0.0, cc only -0.5).
   - The slip box goes from -1.8 % to -0.5 % as the location prior goes from 0.2 to 2 km.
   - So the ladder dependence of F-minus-slip is the same slip-box/location trade-off found before. It is not a
     Fortuna effect.
B. **The depth-bias checks (deepE/deepF +-0.4 km) cannot show a trade-off.** A uniform shift of the reference
   positions of a cluster is absorbed by its location terms. The synthetic loc_* recoveries are 0.00-0.05 % for
   exactly that reason. "< 0.05 %" says only that a uniform 0.4 km cluster depth error does not alias into the block.
   It does not explain the ladder (E5).
C. **rigidFS is rejected by the data.** It costs +7000 chi2: the 238 slip-box events spread over 16 km are not a rigid
   body at 20 m (hypoDD relative errors grow with separation). Its values (+0.84 .. +2.00) must not set either end of
   the range (E2). rigidF costs only +300 chi2 for a tight cluster (robust size 0.2 x 0.65 x 0.2 km), so it is
   acceptable.
D. **Significance.**
   - Main contrast +1.35 % with jackknife sd 1.10, i.e. 1.2 sd.
   - Leaving out any one station moves it between +0.76 (without KCT) and +1.83 (without JCC).
   - "Positive in all 29 runs" is not independent evidence: the runs share the same data (E4).
E. **The recovery correction depends on the anomaly size.**
   - Recovery is 0.69 for +2 % confined to the Fortuna box, 0.97 for a +2 % patch over x 24-34 km, and 0.70 for -2 %
     in the slip box.
   - So "corrected ~+2.0 +- 1.6 %" assumes a box-sized anomaly. Give the raw value and the recovery range instead (E3).
F. **Block straddling.**
   - The Fortuna block (x 26-31, z 16-20) is a volume mean of 4 plane cells: x 26-29 and 29-32 by z 14-17 and 17-20,
     about 6 x 6 km of model. The large x 26-29, z 20-23 cell (1.86) is outside it.
   - The neighbour blocks touch cells that are smoothed together with the Fortuna cells, so F-minus-along is damped:
     recovery 1.17 against 1.37 for F-minus-slip.
   - West neighbour (x 20-25): equal to Fortuna.
   - East neighbour (x 33-38): -3.3 % (cc only -4.6, catalogue only -1.1). This drives F-minus-along (E6).
G. **Local test, Lin & Shearer slope (Fortuna minus slip box).**
   - Main +0.064 +- 0.091 (+3.7 +- 5 %); 95 % range -0.04 .. +0.27.
   - Variants -0.02 (cc >= 0.85) .. +0.22 (N component); E component +0.04; all stations +0.01.
   - Within the slip box, west minus east is already -0.18, the same size as the contrast tested.
   - Result: no difference resolved. It is consistent with 0 and with the +1-2 % from the tomography (E7).

## Fixes

E1. Docstring: rigid relative positions are held to sd 0.02 km (variance 4e-4 km^2).
E2. Mark rigidFS as rejected (+7000 chi2) and leave it out of the reported range. Range over free and rigidF, location
    prior 0.2-2 km, and the data types: +0.2 .. +2.3 % (prior 0.2-1 km only: +0.6 .. +1.7 %).
E3. Do not quote the recovery-corrected value as a result. Give the raw value with "recovery 0.7 for a box-sized
    anomaly, 1.0 for a 10-km eastern patch".
E4. Headline the 1.2 sd, not "positive in all runs".
E5. Describe the depth-bias checks as "a uniform 0.4 km depth error of the eastern or Fortuna events changes the
    contrast by < 0.05 %". State that the dependence on the location prior comes from the slip-box value (finding A).
E6. Neighbour statement: "equal to the block west along strike; the block east (x 33-38 km) is lower by 1-4.6 %
    depending on the data type". The east neighbour is not a resolved feature.
E7. Local statement as in G, including the within-slip-box spread (west vs east -0.18).

## Reportable statement

Vp/Vs at the Fortuna 2014 swarm patch (x 26-31 km, 16-20 km depth; about 1.775, stable within 0.3 % across all
location treatments) is higher than in the 2022 slip box (1.75) by +1.35 +- 1.1 % (station jackknife; 1.2 sd). The
difference is +0.2 to +2.3 % depending on how freely the hypocentres move and on the data type (cc times only +0.5 %,
catalogue picks only +2.3 %). The variation comes from the slip-box value, which trades with the event locations. A
uniform 0.4 km depth error of the eastern events does not produce it. The relative cc estimate at the same 13 stations
(Lin & Shearer slope) gives +0.06 +- 0.09 (+4 +- 5 %), with a spread of 0.2 between variants. A difference between the
Fortuna patch and the slip box is therefore not resolved: the data allow 0 to about +3 % (2 sd). Along strike, the
Fortuna patch equals the block 3-6 km to the west. The lower value east of it (x 33-38 km) depends on the data type.
