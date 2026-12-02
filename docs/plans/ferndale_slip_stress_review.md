# Review: ferndale_slip_stress_plan.md (2026-12-01)

**Verdict: GO-with-changes.** The physics and tool are fine. Three things must change before the production run: the fault geometry
read from the FSP (item 1), the smoothing/taper and rake handling (items 2-3), and the pre-declared test (item 6), which a quick
prototype shows is decided by a depth registration finer than the slip model resolves.

Prototype used for the numbers below (scratchpad only, nothing in the project touched):
`/tmp/claude-39217/-home-seismic-LFE/8752e436-595d-48cf-ae65-861bb19eda8d/scratchpad/rev/t3.py` (mesh, cutde calls, sign conventions)
and `.../rev/t4.py` (events). 0.8 km mesh, bilinear slip, mu 58 GPa, receivers = local segment strike, dip 90, rake 0.
It is a rough preview, not a result.

## Concrete changes

1. **Geometry: build it from the FSP lat/lon, and deal with the overlapping segments.**
   - The FSP `X,Y` columns are wrong (X is not scaled by cos(lat): cell spacing 4.06 km at azimuth 71 instead of 3.2 km at 66).
     Use lat/lon (they give 3.2 km at 66/78/66 and put the hypocentre at the centre of cell (6,2) as the header says).
     `fig_hdd_slip_overlay.py` already uses lat/lon, so the overlay is fine.
   - Depth rows: cell centres 14.58, 17.78, ... so the top edge is 12.98 km (the Coulomb .inp says 12.977-16.177), not the header
     `Htop = 13.51`. In the depth-constrained model row 1 (12.98-16.18 km) has 0.01 m; all slip is in rows 2-3 (16.2-22.6 km),
     0.01 -> 0.77 m in one row. The plan's "slip below 13.5 km" should read "below ~16 km".
   - The three segments are NOT end to end as the plan assumes (28.8 + 9.6 + 19.2 = 57.6 km). In lat/lon, in the .param boundaries
     and in the authors' Coulomb .inp, segment 2 starts ~3.2 km before the end of segment 1, and segment 3 ~3.2 km before the end
     of segment 2 (total extent ~51 km). The peak-slip cells (0.6-0.77 m) sit exactly in the first overlap, so slip is doubled
     there (prototype: -11 MPa in that column vs -3 to -4 MPa next to it). Decide and state: primary = geometry as distributed;
     exclude events within ~3 km of the two junctions from the tests (or show them separately); check = segments placed end to end.
   - Epicentre origin for our x axis (40.525, -124.423) differs from the model hypocentre (40.5117, -124.4044); project everything
     through lat/lon, never through model X.

2. **Smoothing and taper.**
   - Do not taper to zero at the edges of each segment: slip is at its maximum at the segment 1/2 junction. Interpolate on one
     continuous along-strike coordinate across the junctions; taper only at the outer ends and the bottom.
   - The top edge of the depth-constrained model is imposed by the inversion constraint. The positive lobe above it (+1 to +2 MPa at
     13-15 km in the prototype) is an artefact of that constraint; do not interpret it, and say so in the figure.
   - Bilinear slip has slope breaks on the 3.2 km cell-centre lines, which give stress spikes there. Use a smooth interpolant
     (cubic spline or Gaussian, sigma ~1.6 km) as primary; keep bilinear and raw cells as checks (raw vs bilinear at 0.5 km:
     92 % sign agreement, 1.6 MPa rms difference). Check the moment after interpolation (bilinear: 7.51e18 vs 7.59e18 N m).
   - Mesh: 0.4 vs 0.8 km changes the stress at 0.5 km off the plane by 0.2 MPa rms (10 %). 0.4 km for the figures, 0.8 km is enough
     for the many repeat runs.

3. **Rake.** Rakes run 330-360 and 0-30 and many sit on the inversion bounds (330 or 30). Interpolate the two slip components
   (slip cos(rake), slip sin(rake)), never the rake angle (the mean of 350 and 10 would be 180). Because rake is pinned at the bounds
   over most of the slip, the dip-slip part is poorly constrained: run a pure strike-slip version (rake 0 everywhere) as a check.

4. **cutde usage (verified here).**
   - Import: `sys.path.append(pylib)` (append, not insert). The env numpy is also 2.4.6 and with append the env copy is the one
     loaded (checked: `numpy.__file__` in envs/lfe); with `-I` nothing else leaks in. Backend is `cpp` (no GPU).
   - `from cutde.halfspace import strain_free, disp_free, strain_to_stress`.
     `strain_free(obs_pts (N,3), tris (M,3,3), slips (M,3), nu)` -> `(N,6)` summed over all triangles (do not use `strain`, which
     pairs obs i with triangle i). Metres in, slip in metres, z up (depth = -z), all z <= 0. Arrays C-contiguous float64.
     Order `(xx, yy, zz, xy, xz, yz)`; `strain_to_stress(strain, mu, nu)` -> Pa, tension positive.
   - Slip components are (strike-slip, dip-slip, tensile) in the triangle's own frame: n = (v1-v0)x(v2-v0), s = z x n, d = n x s,
     and slip = motion of the +n side relative to the -n side. Tested: strike-slip +1 is left-lateral for either vertex order;
     the dip-slip sign flips with vertex order (it is ambiguous on vertical planes). Safe recipe: write the Aki-Richards slip vector
     u = cos(rake) strike_hat + sin(rake) up (motion of the side to the right of strike, i.e. SSE for strike 66), flip its sign if
     n points to the other side, then project on (s, d, n). Check with `disp_free` 0.3 km either side of the peak: prototype gives
     NNW side -0.31 m along strike (left-lateral) and SSE side down 0.08 m (rake 330).
   - Receiver: n = (cos(strike), -sin(strike), 0) in (E,N,U) for dip 90, slip vector sv from strike/rake; dtau = sv.S.n,
     dsigma_n = n.S.n (positive = unclamping), dCFS = dtau + mu' dsigma_n. Matches the plan's sign.
   - Speed: 4 microseconds per obs-triangle pair at OMP_NUM_THREADS=1 (0.4 km mesh = 13,800 triangles: ~1 min per 1000 points).
     My first prototype took >10 min by evaluating too many grids; budget the grids.

5. **On-plane evaluation.** Exactly on the plane cutde returns finite but noisy values (rms 4.4 MPa different from the 0.5 km
   value, 80 % sign agreement), so the plan's 0.5 km offset with both sides averaged is right (the two sides differ by ~1 MPa rms;
   0.25 and 1 km agree with 0.5 km in sign at 91 % and 96 %). Two notes:
   - Evaluate each event at its along-strike/depth position projected onto the model plane, not at its 3-D position: the events
     scatter -1.3 to +1.0 km about the model plane (median +0.16 km), which is location plus model-plane error, not information.
   - On the plane dsigma_n comes only from the kinks/overlaps (0.5 MPa rms vs 2 MPa for dtau), so the mu' 0.0/0.4/0.8 check says
     almost nothing on-plane (prototype: 0.17 vs 0.18). Report dtau as the on-plane quantity; keep mu' for the off-fault maps.

6. **Pre-declared test: change it.** With the plan as written the prototype gives, for on-plane events (within 3 km):
   depth-constrained: aftershocks in dtau > 0 = 17 % (N 385, median -2.9 MPa); background 2014-2021 = 35 % (N 161), or 64 % without
   the 2014 Fortuna swarm (N 88). Unconstrained: aftershocks 49 % (median 0.0 MPa), background 95 %.
   So the declared answer would be "aftershocks avoid the stress increase". This is the well-known outcome for on-fault aftershocks
   inside a smooth slip model (the model can only show a stress drop where it has slip; the real stress is rough at scales below the
   3.2 km cells). And it is not robust: moving the events 3 km up relative to the slip gives 69-75 %, 3 km down 20-34 %
   (depth-constrained). Slip is two rows (6.4 km) thick, and the aftershocks (median 18.1 km, 10-90 %: 16.1-22.3 km) sit inside
   those two rows. The sign at the aftershocks is set by a depth registration that neither the slip model (constraint imposed,
   one-cell resolution) nor the absolute hypoDD depths can fix.
   Replace with statements the data can support:
   - (a) Primary, descriptive: where the aftershocks sit relative to the slip (inside >= 50 % of peak / on the edge band / outside),
     along strike only, for each model. Along-strike is the better resolved direction.
   - (b) The shift curve as the main figure: fraction in dtau > 0 versus rigid shift of the slip model in depth and along strike
     (+-6 km). State plainly that the result depends on the depth registration.
   - (c) Off-fault events (|y| > 3 km, and Shelly's off-fault clusters) on fault-parallel and own-mechanism receivers: this is where
     dCFS is a real prediction and the test is meaningful.
   Say in the notes that the on-plane fraction was pre-declared, previewed, and found uninformative, rather than quietly dropping it.

7. **Comparison samples (fairness).**
   - Background 2014-2021: 161 on-plane events of which 73 are one swarm (Fortuna 2014, one place, at the east end), and the rest
     are deeper (median 23.9 km vs 18.1 km). It is not the same population; the fraction swings 35 % -> 64 % on one cluster.
     Use it as context, count clusters not events (or resample whole clusters), and match the depth range.
   - Uniform points in the volume |y| <= 7 km, 12-30 km is not a fair comparison for events confined to a plane: most of that
     volume is off the plane. For on-plane events draw points on the plane only, with the aftershocks' own along-strike and depth
     distributions drawn independently (or use the rigid shifts in (b)); for off-plane events use the volume.
   - Aftershocks are strongly clustered, so no binomial p-values on event counts. Use block resampling along strike (5 km blocks).
   - The +0.1 MPa threshold adds nothing (17 % vs 16 %); drop it or justify it.
   - Location uncertainty: the 28 runs and +-1 km jitter test relative scatter only (median ex/ez ~50 m). The uncertainty that
     matters is the registration between the slip model and the seismicity: several km in depth, ~3 km along strike. The shift
     test in (b) covers it; make it the uncertainty statement.

8. **Receiver mechanisms.** `DS2-MTJ_2022_mechanisms.csv` is not in data/faults/ffm/shelly2024/ (only DS1 is); download it first.
   Taking the larger dCFS of the two nodal planes biases the fraction positive; apply the same rule to the comparison sample
   (same mechanisms reassigned to other events). Matching by origin time +-2 s: also require < 5 km distance.

9. **Use Shelly's DS1 as a second aftershock sample.** 7,809 events (583 M >= 1.5) to 2023-01-20, by the same authors, so it is
   registered to the slip model at least as well as ours. Our catalogue: 491 aftershocks to the M7.0 (385 on-plane; 225 in 30 d).
   If the two catalogues disagree about depth relative to the slip, that is itself the registration uncertainty.

10. **Shear modulus.** 58 GPa is right for 16-23.5 km and the file's own subfault moments use the layered values
    (47 GPa above 16 km, 58, 67.5 below 23.5 km). The half-space with 58 GPa is within ~15-20 % in amplitude at the slip depths and
    does not change signs. State "amplitudes +-20 %". nu 0.25 vs 0.26 from Vp/Vs: no change needed. Half-space vs layered at
    16-23 km depth: fine. Mw: the subfault moments sum to 7.69e18 N m = Mw 6.52 with the standard formula (header prints 6.56).

11. **Missing physics to state as caveats (not to compute now).**
    - Afterslip: Shelly et al. model 2 months of postseismic slip (`ps_slip_dist_outfile.txt`, not downloaded), and our own notes
      (2026-12-01) have new repeating families along x 0-31 km after the M6.4. Aftershocks driven by afterslip need not follow
      coseismic dCFS. Compare first-30-d vs later along-strike distributions; preview: 16 % vs 17 %, no difference.
    - Slip roughness below 3.2 km and the unknown pre-stress: negative model dCFS at an aftershock does not show the real stress
      fell there.
    - The M6.4 was preceded by the 2021 Petrolia doublet and its own foreshocks; only the M6.4 static change is modelled.
    - The model plane is vertical and planar by assumption; Shelly et al. describe a structure in the slab plus interface
      aftershocks above it. Interface (thrust) receivers are a different receiver class; if included, use slab-interface
      geometry, not strike 72 / dip 90.
    - Dynamic stresses are not addressed.

12. **Third model (USGS NEIC FFM).** Check its geometry the same way (lat/lon vs X/Y, top depth, single plane?) before treating
    it as an independent model; it is the parent of the Shelly unconstrained model (same code, similar data), so "range over three
    models" is narrower than the real uncertainty.

13. **Figures.** One message each. Figure 1: on-plane dtau with slip contours and aftershocks, depth-constrained and unconstrained
    side by side, junction zones and the imposed top edge marked as not interpretable. Add the shift curve (6b) as a panel, since
    that is what tells the reader how far to trust the sign. Clip the colour scale at +-3 MPa (junction values reach -11 MPa).
