# Review: scripts/sci_fd_south_fractures.py (+ fig_fd_south_fractures.py), 2026-12-01

**Verdict: GO-with-fixes.** I found no code bug that changes a number. The conventions are right: strike/dip, Riedel set, P/T,
rake projection and dCFS. The fixes are about what the numbers can support: the C1 deepening, the post-M6.4 quiet, the
progression away from the fault, and the C2/C3 planes. Small checks only (scratchpad); the script was not re-run.

## Checked and correct (checklist items 1-3, 5-7)
- **Strike/dip.** `sd_from_normal` inverts the Aki-Richards normal used in `FS.resolve`. An independent PCA in lat/lon/depth gives
  153/90, 154/67 and 224/89 for C1, C2 and C4, the same as `planes.csv`. The bootstrap with `ref` keeps the strike/dip spread
  continuous.
- **Riedel set for left-lateral slip on az 72.3.** sigma1 at 27.3, R 57.3, P 87.3, R' 357.3, T 27.3, conjugate 13.3 (mu 0.6): all
  correct. The isotropic random-plane baseline is the right comparison.
- **P/T.** P = n - u, T = n + u, with the AR normal and slip vector (checked: rake 0 on a vertical N-S plane gives P trend 315,
  as it should for left-lateral). Coulomb-optimal LL = P + 29.5, RL = P - 29.5: correct.
- **Slip vector projected on the cluster plane.** `rake_on` uses the same up-dip vector as `slipvec`. The sign flip when the
  nodal-plane normal opposes the cluster normal is right. No event has both an NCSN and a DS2 mechanism (0 duplicates). DS2 adds
  only one mechanism (unclustered).
- **DBSCAN / ARI.** The implementation is correct. The eps choice after seeing the data is disclosed, with a sensitivity grid,
  re-run ARI (min 0.59, median 1.00) and the eps 0.6 merged level.
- **Bootstraps.** Events, re-runs and combined; the planar-vs-cigar null and the synthetic recovery test are sound.
- **dCFS.** Frame (E, N, Up; tension +), receiver = cluster plane, rakes 0/180/mechanism; centre of the +-0.5 km cube is index 13.
  Correct.
- **Leave-one-cluster-out P axis.** 3.7-8.6 deg (all: 5.4). The regional stress estimate is not driven by any one cluster.

## Fixes
1. **C1 deepening (item 9): mostly a step in 2022, partly location drift.**
   - **The step.** C1 depths are 18.8 km (2015), 18.9-19.15 (2018-21) and 19.2-19.5 (2022-24). Spearman of depth alone vs time is
     0.76.
   - **Drift in C1's own repeaters.** Family 4815 (four events) deepens 19.31 -> 19.42 km from 2022-03 to 2024-01. Family 4878
     deepens 19.39 -> 19.46 in 4 months. Family 2551 changes 18.82 -> 18.87 from 2015 to 2020.
   - **Drift in the whole catalogue.** Across the relocated catalogue, 16 families spanning more than 1 yr drift by a median
     +0.011 km/yr (IQR -0.001..+0.025). Over 2015-24 that is about 0.1 km in the same sense as C1. Only 2 families straddle 2022.
   - **Wording.** Up to ~0.1 km of the 0.42 km could be time-dependent location bias. Describe it as "the 2022-24 events lie
     0.3-0.4 km deeper than the 2015-21 events, on new repeating families", not as steady downward growth.
   - **Code.** Put the C1-specific repeater numbers in `results.json`.
2. **Post-M6.4 quiet (item 8).**
   - **C2, C3 and C4 carry no information.** They are swarms that had already ended: C2 in 2016 (one event in 2021), C3 within one
     week in 2017, C4 in 2022-09. Zero events afterwards is expected without any stress change.
   - **Only C1 and the whole zone test anything.** C1: 0.46x (p 0.07 events, 0.12 episodes). Zone against the 2014-21
     pre-Petrolia rate: 0.48x, p 0.45 (episodes).
   - **Figure, panel (h).** The zero-event clusters are drawn at arbitrary rates of 0.1-0.3. Draw them as upper limits at a stated
     level, or drop C2-C4 from the panel.
3. **"Activity moves away from the fault" (item 6).** With k = 4 clusters, the smallest two-sided exact p is 0.083, so the
   cluster-level test (p 0.33) could never be significant. The event-level p of 0 is anti-conservative. Say instead: "the
   2021-22 swarm lies ~2 km SW of and ~2 km farther from the fault than the 2015-16 swarm". Do not call it migration.
4. **Planes worth reporting.**
   - **C1 and C4 only.** Their 95 % cones are 11 and 7 deg, and recovery stays within 19 deg even with 100 m relative error.
   - **C2 is conditional.** Recovery is 83 deg at 100 m error, so the plane holds only if the relative errors really are ~10 m.
     The re-run scatter is a lower bound.
   - **C3 is unresolved** (n 7, cone 40 deg, recovery 86 deg). Remove it from the planes and dCFS statements.
5. **Regional-stress match (item 3).** The strongest support is the slip sense, not the angle: all 4 C1 mechanisms are
   right-lateral on the C1 plane (RL-optimal plane, 2 deg off), and all 7 C4 mechanisms are left-lateral on C4 (LL-optimal, 9 deg).
   - **Caveat.** C4's mechanisms are a median 41 deg from its plane, and C2's 40 deg, so the projected rake is an average over
     planes that differ from the cluster plane.
   - **Assumptions to state.** "Optimal" assumes sigma1 = mean P axis, a vertical sigma2 (median P plunge 17 deg) and mu 0.6.
   - **Riedel frame.** The zone P axis is 67 deg from the M6.4 strike, so the 45-deg Riedel frame does not match the local
     stress. This is consistent with the weak Riedel matches.
6. **dCFS wording (item 7).** The sign depends on the slip sense: left-lateral slip on C1-C3 gives +0.9 to +2.0 MPa. Say "negative
   for the slip sense of the cluster's own mechanisms". The unconstrained model gives -0.0 to -0.23 MPa (C3 about 0). Minor: the
   orientation spread uses upward normals, so on near-vertical planes the dip-slip part of the mechanism rake flips sign for
   half the samples. The effect is small for rakes near 0/180.
7. **Small.**
   - The docstring says "4th-nearest neighbour"; the code uses the 3rd neighbour (k = MS includes the point itself).
   - The `nsta >= 25` filter is described but not applied in the code. All matched mechanisms have nsta >= 25, so say so.
   - The figure title says "4-6 km south"; the text says 4-8 km.
   - `.round(2)` on datetime columns raises a warning.
   - The figure carries 8 panels plus a text block. Pick the one message first.

## Reportable statements (neutral)
- Of 123 relocated events in the zone (2014-2026), 90 form 4 sub-clusters at eps 0.4 km (chosen after seeing the data; eps >= 0.5
  joins A and B). Two are planar and resolved: C1 (n 30, strike 154, dip 90, 0.9 x 0.8 km) and C4 (n 30, 224/89, 1.0 x 0.6 km).
- Neither plane is closer to the Riedel set expected from left-lateral slip on the M6.4 than a random plane would be
  (p 0.13-0.28).
- Both lie near the Coulomb-optimal planes of the stress from the zone's own mechanisms (P trend 5 deg). The slip sense matches:
  right-lateral on C1, left-lateral on C4. They are conjugate faults of the regional N-S compression, not fractures organised
  by the M6.4 fault.
- The M6.4 static stress change on these planes, for their mechanism slip sense, is -0.5 MPa (depth-constrained model) and -0.1
  MPa (unconstrained).
- C1 has been active since 2015. Its 2022-24 events lie 0.3-0.4 km deeper than earlier ones, of which up to ~0.1 km may be
  location drift.
- Activity in the zone after the M6.4 is not significantly lower than in 2014-2021 (0.48x, p 0.45).
