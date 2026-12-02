# Plan: static stress change from the 2022 M6.4 Ferndale slip model vs the relocated aftershocks (user 2026-12-01)

User: put the latest published slip distribution behind the relocated seismicity (done: figures/hdd_slip_overlay_y3.png) and compute the
stress change on the fault from that slip, since aftershocks usually locate where the stress increased most.

## Inputs
- Slip: Shelly et al. (2024, Sci. Adv. 10, eadl1226), USGS data release doi:10.5066/P931J78K (data/faults/ffm/shelly2024/, raw, not
  pushed). WASP kinematic models, 3 vertical segments (strike 66 / 78 / 66, lengths 28.8 / 9.6 / 19.2 km), 3.2 x 3.2 km subfaults,
  per-subfault slip + rake. Primary: depth-constrained (slip below 13.5 km; Mw 6.56; peak 0.77 m). Alternative: unconstrained (Mw 6.48;
  peak 0.38 m; slip 4-30 km). USGS NEIC FFM (data/faults/ffm/nc73821036_*) as a third model.
- Seismicity: hypoDD relocations data/sci/ferndale_hypodd/run_main/reloc.csv (catalogue dt only). Aftershocks = 2022-12-20 10:34 to
  2024-12-05 (before the M7.0); also first 30 d and 1 yr. Shelly et al. own relocations + mechanisms (DS1/DS2) for receiver mechanisms.

## Stress computation
- Elastic half-space, triangular dislocations: cutde 26.3.6 (Nikkhoo & Walter 2015 TDE; binary wheel installed into the scratchpad,
  not the shared env). Each 3.2 km subfault = 2 triangles with its slip vector (strike-slip + dip-slip from rake). Shear modulus 58 GPa
  (FSP layer 16-23.5 km: Vs 4.32, rho 3.107), nu 0.25; stress = Hooke(strain).
- Smoothing: uniform-slip rectangles give edge singularities at 3.2 km spacing that are not resolved by the model. Primary: bilinearly
  interpolate slip (and rake) onto a 0.4 km mesh per segment (taper to 0 at the model edges) before computing; report the raw-rectangle
  version as a check. Stress at scales below ~3 km is not interpreted.
- Receivers and quantities:
  (a) On the fault plane (x along, depth): shear stress change in the slip direction (left-lateral, rake ~0) and dCFS = dtau + mu' dsigma_n
      (unclamping positive), evaluated 0.5 km off the plane (both sides averaged) on a 0.5 km grid.
  (b) Off-fault map at the aftershock depth (18 km) and cross-sections: dCFS on fault-parallel left-lateral receivers (strike 72, dip 90,
      rake 0), and on each aftershock's own mechanism (both nodal planes, max) from Shelly DS2 where matched by origin time (+-2 s).
  mu' = 0.4 (0.0 and 0.8 as checks).

## Tests (aftershocks vs stress increase)
1. Fraction of aftershocks in dCFS > 0 (and > +0.1 MPa) for on-plane events (|y| <= 3 km) and off-plane events; compared with
   (i) the pre-M6.4 relocated seismicity 2014-2021 in the same volume (do aftershocks prefer dCFS > 0 more than background did?), and
   (ii) a spatial null: same number of points drawn uniformly in the volume occupied by seismicity (|y| <= 7 km, 12-30 km).
2. Location uncertainty: repeat with the relocations from the 28 robustness runs (median shifts) and with +-1 km jitter.
3. Model dependence: depth-constrained vs unconstrained vs USGS; report the range.
Figures: (1) on-plane dCFS (+ slip contours) with aftershocks; (2) map at 18 km and cross-sections with aftershocks; draft to the user.
Pre-declared: fraction of on-plane aftershocks (M6.4 to M7.0) in dCFS > 0, depth-constrained model, mu' 0.4, vs 2014-2021 background.
Caveat to state: slip models have ~3 km resolution, so where aftershocks sit inside nominal high-slip cells the stress sign there is not
resolved; edges of slip patches vs aftershocks is the robust comparison.
