# Code review: scripts/sci_fd_stress.py (2026-12-01)

**Verdict: GO-with-fixes.** The physics core is right (mesh, slip conversion, cutde calls, receiver resolution, auxiliary plane).
One bug stops the run at the first sample (fix 1), two bias the on-plane fractions and shift curves (fixes 2-3), and the off-fault
null is not drawn from the same region as the events (fix 4). None needs a redesign.

Checks were run in the scratchpad only (`.../scratchpad/crev/c1.py`, `c2.py`: module imported, no stress grids computed).
The full script was not run by me.

## Checked and correct

- **Geometry / mesh.** Segments from lat/lon, ordered W to E (x of ends: -16.4..12.2, 9.0..18.6, 15.4..34.5 km), depth rows
  ascending, top edge 12.98 km (constrained) and 3.38 km (unconstrained). The slip array indexing (row = depth, column = continuous
  along-strike cell) is consistent in `raw`, `lin` and `gauss`. The `e2e` shift accumulates correctly over segments 2 and 3.
- **Slip sign.** `slips_cutde` is the prototype recipe; the trial log gives NNW side -0.276 m, SSE side +0.305 m = left-lateral.
- **Taper.** The mesh stops at the model edge, where `lin`/`gauss` slip is about half the edge-cell value, not zero. With these
  two models it does not matter: the largest slip on any mesh edge is 0.03 m (top row, constrained, gauss) against a 0.71 m peak.
- **Moment rescale.** 1.020 (gauss) and 1.011 (lin) for the constrained model, 1.028 and 1.012 for the unconstrained one.
- **cutde.** `strain_free` shapes, metres, z up, C-contiguous, component order and the 3x3 fill are right. The trial run has
  OMP_NUM_THREADS=1.
- **resolve().** Aki-Richards normal and slip vector in (E,N,U); array receivers give the same numbers as one-at-a-time calls
  (difference 0.0).
- **aux_plane().** 2000 random mechanisms: applying it twice returns the input, and the shear stress is identical on the two
  planes (0 failures).
- **Mechanism-shuffle null.** The max-of-two-planes rule is applied to the shuffled sample exactly as to the data.
- **DS1 / DS2 parsing.** Column counts and times are right (DS1 7786 events after the M6.4, 582 with M >= 1.5; DS2 2918 rows).

## Fixes

1. **Crash in `events()` (blocks the run).** `reloc.csv` already has a column `z` (metres, relative), so
   `R.rename(columns={'depth': 'z'})` makes two `z` columns. `project()` then fails with
   `ValueError: Per-column arrays must each be 1-dimensional` at the first sample (`ours_aft`), i.e. after the first on-plane grid
   is computed. The trial run stopped there with exactly this error (logs/fd_stress.log) and saved nothing. Fix: `R = R.drop(columns=['x', 'y', 'z']).rename(columns={'depth': 'z'})`.

2. **Events off the grid are counted as dtau <= 0.** `tau_at` returns NaN outside each segment's grid (s in -6..L+6, z in 8..32),
   and `(tau > 0)` turns NaN into False before `nanmean`. So `frac_pos`, the block CI and every shift value are biased low, while
   `median_tau` (nanmedian) drops the same events. Sizes with the duplicate-z bug patched: unshifted 1.5-3 % of used events
   (on-plane events run to x = 47-49 km, the grid ends at x = 40.5); along-strike shift +6 km 5-10 %; depth shift +6 km 12 % of
   the background and 23 % without Fortuna. Fix: make the grid cover all shifts (s from -12 to L+12, z from 2 to 38) and compute
   fractions on finite values only (`np.mean(t[np.isfinite(t)] > 0)`); also restrict on-plane events to the model's along-strike
   range plus a stated margin, and report the number dropped.

3. **Along-strike shift leaves the fault at the junctions.** `tau_at(ds=...)` moves an event along its own segment's plane,
   past the segment end, instead of onto the next segment. There the grid is the straight extension of the segment, resolved on
   that segment's strike, and its +-0.5 km sample lines cross the neighbouring segment's plane (12 deg kink: crossing ~2.4 km past
   the junction), where cutde values are noisy. Fix: shift the event positions (east, north) along strike and call `project()`
   again, so each shifted event gets its nearest segment; apply the junction exclusion to the shifted positions as well.

4. **Off-fault samples and the uniform null cover different regions.** Events: 3 < |d| <= 15 km from the nearest *model* plane,
   depth 8-32 km, no along-strike limit. Null: 3-15 km from the *fitted trace* (az 72.3), x -15..50, depth 12-30. Of the null
   points 6.8 % lie within 3 km of a model plane (closest 0.01 km, where the stress is very large and noisy) and 5 % lie beyond
   15 km; 3 % of the Shelly off-fault events lie outside x -15..50. Fix: draw the null points, run them through `project()`,
   and apply one identical mask (d, x, depth) to events, background and null.

5. **Junction exclusion does not cover the overlaps.** The junction is taken as the W end of segments 2 and 3 (x = 9.0, 15.4),
   but the doubled-slip overlap runs 3.2 km east of each (9.0-12.2 and 15.4-18.6). With +-3 km, the strips 12.0-12.4 and
   18.4-18.6 stay in the sample (3 of our aftershocks, 43 of Shelly's). Fix: exclude from 3 km west of the overlap to 3 km east of
   it (x 6.0-15.2 and 12.4-21.6, i.e. one zone 6.0-21.6 for the as-distributed geometry), and print how many events remain per
   sample. For `e2e` the +-3 km rule is fine.

6. **Review item 6a is not computed.** The docstring promises "potency profile vs aftershock counts per 1 km of x", but only the
   cell slips are written (`potency_x`); there are no aftershock counts and no inside / edge / outside classes (>= 50 % of peak
   along-strike potency, edge band, outside). This is the primary descriptive result, so compute it here for every sample and
   both models and put it in `results.json`.

7. **Mainshock in the aftershock samples.** `t >= T64` keeps the M6.4 itself in `ours_aft`, `ours_aft30`, `shelly_aft` and
   `shelly_aft_M15` (one event each). Use `t > T64 + 5 s`, as already done for DS2.

8. **Flagged relocations are used.** `reloc.csv` flags 28 events `moved>3km` and 12 `few-links`; none are removed. Either drop
   them or state that they are kept.

9. **Results are written only at the end.** A failure in any variant loses everything (as fix 1 would now). Write
   `results.json` after each variant.

10. **Small things.**
    - `null_shuffle_p95` holds the mean of the shuffles, not the 95th percentile; rename it `null_shuffle_mean`.
    - `map18`: grid points within ~0.5 km of a model plane are unreliable; mask them (use `project()` on the grid).
    - Set `OMP_NUM_THREADS=1` inside the script before the imports, so a run without the variable does not start 8 x N threads.
    - `stress()` fails on an empty point list; guard for a sample with no off-fault events.
    - The shuffle null keeps the mechanism population, so if most mechanisms are alike it cannot separate data from null; say so
      next to the number. Events are clustered, so the shuffle 95th percentile is too narrow; treat it as a guide only.

## Do the tests match review items 6-9?

- **6a** (where aftershocks sit relative to slip, along strike): **no**, see fix 6.
- **6b** (shift curve in depth and along strike, +-6 km): **yes in design**, wrong in numbers until fixes 2 and 3.
- **6c** (off-fault events on fault-parallel and own-mechanism receivers): **yes**, after fix 4. Shelly's cluster labels (`cl`)
  are not used to show the off-fault clusters separately; optional.
- **7** (fair comparison): block resampling along strike in 5 km blocks: yes. No binomial p-values, no +0.1 MPa threshold: yes.
  Background shown with and without Fortuna: yes, but still counted per event and not matched in depth to the aftershocks
  (only `z_median` is reported); acceptable as context if said so. On-plane null: the rigid shifts stand in for it, as the review
  allowed. Uniform volume used only off-fault: yes.
- **8** (mechanisms): DS2 is present and read; both planes and the max rule with the same rule in the null: yes. DS2's own
  locations are used, so no time matching is needed.
- **9** (Shelly DS1 as second sample): yes, all events and M >= 1.5.

## Re-review (2026-12-01, after fixes 1-10)

**Verdict: GO-with-fixes.** All ten fixes are in and work; nothing new is broken. The production run can finish as it is. The
remaining fixes are about the shift curve and how results are reported; all can be done from the saved grids without
recomputing any stress for the h 0.4 variants.

Checks were run in the scratchpad (`.../scratchpad/rerev/r1.py`, `r2.py`): the module was imported, the event statistics were
rebuilt from the saved `onplane_grid_Depth_gauss_h0.4.npz`, and the off-fault null was recomputed on one core. The full script
was not run by me. Run outputs read: `Depth_gauss_h0.4` (complete) and `Depth_gauss_e2e_h0.4` (complete); later variants were
still running.

### Fixes confirmed

- **1, 7, 8 `events()`.** No duplicate `z`; 38 flagged relocations dropped (1162 -> 1124); mainshock gone (our first aftershock
  10:39:02, Shelly 7785 = 7786 - 1, M >= 1.5 581 = 582 - 1). No NaN in any sample.
- **2 `tau_at` / `frac_pos`.** Grids now s -12..L+12, z 2..38, no NaN in them; 0 used events fall off the grid, unshifted or
  shifted. `frac_pos` uses finite values only. On-plane events limited to s -3..L+3 (drops 7 of ours, 97 of Shelly's).
- **3 shift loop.** Events are moved in (east, north) and re-projected; up to 19 of 241 (ours) and 453 of 4471 (Shelly) change
  segment at +6 km, so the re-projection is doing its job.
- **4 off-fault mask.** One mask (3 < |d| <= 15, depth 12-30, x -15..50) for events, background and null. Null recomputed
  independently: 4477 points, dCFS > 0 0.2412, identical to `results.json`. The null box (y +-16) covers the mask on both sides.
- **5 `excl_zones`.** As distributed: 6.01-15.18 and 12.38-21.56; e2e: 9.18-15.18 and 18.74-24.74 (+-3 km of each junction).
- **6 profile and classes**, **9 per-variant `results.json`**, **10 small things**: present. Map: 214 of 7701 points masked.
- **Reproduction.** Every `frac_pos` and every shift value I recomputed from the saved grid equals `results.json` to 3 decimals.
- Only one run is active (PID 1002522 and its 10 pool workers).

### Numbers look sound

- On-plane, depth-constrained model: dtau > 0 for 0.16 of our aftershocks (median -1.95 MPa) and 0.05 of Shelly's; e2e gives
  0.16 and 0.02. Stress range on the planes -14 to +2.9 MPa, reasonable for 0.7 m peak slip.
- Depth shift is a clean curve on a constant sample (241 events at every shift to +-3 km): 0.85 / 0.66 / 0.16 / 0.22 / 0.66 for
  -6 / -3 / 0 / +3 / +6 km. Used events sit at 18.3 km median depth, inside the slip (cell rows 14.6-30.6 km).
- Off-fault: events 0.18 (ours), 0.09 (Shelly M >= 1.5), background 0.07, uniform volume 0.24. Events and background are both
  below the null, so there is no preference for positive dCFS on fault-parallel receivers.

### Remaining fixes

1. **Along-strike shift: the sample shrinks and is over-masked.** The full on-plane mask is re-applied to shifted positions, so
   events are dropped for |d| > 3 (the shift is along az 72.3, segments strike 66/78), for s outside -3..L+3 and, with depth
   shifts, for depth outside 8-32, in addition to the junction rule. At +6 km only 116 of 241 (ours) and 1544 of 4471 (Shelly)
   remain, almost all lost to the junction zone, and the number is not stored. With the junction rule alone:

   | sample | shift | script | junction rule only |
   |---|---|---|---|
   | ours_aft | +3 / +6 km | 0.188 (n 207) / 0.397 (n 116) | 0.217 (n 217) / 0.438 (n 130) |
   | ours_aft30 | +3 / +6 km | 0.253 (n 99) / 0.455 (n 55) | 0.302 (n 106) / 0.530 (n 66) |
   | shelly_aft | +3 / +6 km | 0.139 (n 3907) / 0.513 (n 1544) | 0.164 (n 4030) / 0.556 (n 1722) |

   Negative shifts and depth shifts to +-3 km are unchanged. Fix: for shifted positions apply only the junction rule (the grid
   covers everything else), store `n` beside every shift value, and say in the text that the +x side of the along-strike curve
   rests on about half the events.

2. **Along-strike classes depend on the doubled overlap.** The potency peak (1.0 at x 9.5-11.5) is the segment 1 / segment 2
   overlap counted twice; next to it the profile is 0.66. The ">= 50 % of peak" class is therefore set by the overlap and is
   not one interval (x 3.5-11.5 and 15.5-17.5, with 0.35-0.48 between). The e2e variants have no profile at all. Fix: also give
   the classes with the overlap counted once (or from the e2e geometry) and report both.

3. **Say what the junction exclusion removes.** The zones join to x 6.0-21.6, which is the highest-slip part of the model:
   137 of 385 on-plane events of ours and 2436 of 7004 of Shelly's are excluded, and segment 2 contributes no event. The
   on-plane fraction for the as-distributed geometry describes the two flanks only. The e2e variant keeps 346 and 6613 events
   and gives the same answer, so quote both together. Note that e2e moves the slip of segments 2 and 3 by 3.2 and 6.4 km east
   relative to the events; it is a sensitivity case only.

4. **Off-fault null is not matched to where the events are.** 79 of 92 of our off-fault aftershocks (241 of 267 background)
   lie on the SSE side; the null is symmetric and varies strongly along strike (0.12 at x -15..0, 0.36 at x 0..15, 0.16 at
   x 15..35, 0.37 at x 35..50) and with depth (0.25 / 0.13 / 0.35 for 12-18 / 18-24 / 24-30 km). A null matched to each event's
   side, x (10 km) and depth (6 km) gives 0.23 (ours), 0.20 (Shelly M >= 1.5), 0.20 (background) instead of 0.24. The conclusion
   does not change; report the matched value or state the mismatch.

5. **Small.**
   - Save the on-plane grids for the h 0.8 variants too, so their event statistics can be redone without cutde.
   - Log prints the shift fractions unrounded.
   - An empty sample writes `NaN` into `results.json` (not strict JSON).
   - Map mask: use distance to the finite segment (< 0.5 km) so points just past a segment tip are masked as well.
   - Own-mechanism result (max 0.70 against shuffle mean 0.65, 95th 0.68, n 94) is marginal; with clustered events the 95th
     percentile is too narrow, as the stored note says. Do not present it as a detection.
