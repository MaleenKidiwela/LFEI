# Plan: time-dependent Vp and Vp/Vs tomography around the Ferndale fault, 2014-2026 (user 2026-12-01)

User: "launch a time dependent vp/vs tomography on this ... use the same set of earthquakes we did hypodd".

## Data (same event set as the hypoDD relocation)
- Events: the 1162 hypoDD-relocated events (data/sci/ferndale_hypodd/run_main/reloc.csv), hypocentres FIXED at the relocations
  (relative locations are the best we have; absolute shift handled by per-event terms below).
- Picks: data/sci/ferndale_hypodd/run/pick_table.csv (NCEDC manual picks, |res| <= 1 s, weights by class): 34,359 P, 10,341 S at
  163 station codes, <= 150 km (use <= 100 km as in hypoDD; 150 as a check).
- Epochs (boundaries at the major events; user's framing): E1 Jan 2014 - 20 Dec 2021 (interseismic, incl. Fortuna 2014 and the
  2015-16 swarm), E2 doublet - M6.4, E3 M6.4 - 20 Dec 2023 (first year of aftershocks), E4 Dec 2023 - M7.0, E5 after M7.0.
  Event counts per epoch ~420 / 124 / ~380 / ~110 / 98 (E2 and E5 small -> expect poor resolution; reported, not over-read).

## Forward model and rays
- Reference model: Furlong et al. (2024) 3-D Vp (data/velocity/furlong2024) with Vp/Vs 1.78 (the hypoDD value; tested 1.73-1.85).
- Rays: PyKonal eikonal by reciprocity (source at each station), 0.5 km grid, as scripts/sci_repeater_4d_rays.py; for every
  event-station-phase with a pick: travel time and time spent in each cell of an inversion grid.
- Inversion grid (fault coordinates: x along az 72.3, y across, z depth): 5 km (x) x 4 km (y) x 4 km (z) cells over x -15..50,
  y -12..8, z 8..32 km for the source region, plus coarse outer cells (station-side) absorbed as one block per station-azimuth sector
  (they are not interpreted).

## Inversion (linear, per-epoch perturbations)
- Unknowns: static model d ln Vp and d ln(Vp/Vs) per source-region cell (all epochs), PLUS per-epoch perturbations
  d ln Vp_e and d ln(Vp/Vs)_e per cell (E1 = reference, zero by definition, so the result is change relative to 2014-2021);
  per-event origin-time and 3-D location corrections (dt0, dx; keeps the solution from mapping location error into velocity);
  station-phase static terms (one per station code and phase; network changes over time are handled by these being constant
  per code, and NP.1582-type site moves have separate codes).
- S residual = P part (d ln Vp) + d ln(Vp/Vs) part, so the Vp/Vs change is the S-minus-P-weighted signal along the S rays.
- Regularisation: first-difference smoothing in space for the static and epoch terms, damping of epoch terms towards zero
  (L-curve, chosen on the static model and then held), weighted by pick class. Solver: scipy LSQR on the sparse system.
- Epoch terms only reported for cells with enough rays in BOTH E1 and the epoch (>= 30 P and >= 10 S ray segments) and with
  checkerboard/spike recovery >= 0.5 (below).

## Tests (how much of any change is real)
1. Resolution: checkerboard (8-10 km) and spike tests per epoch with the real ray sets + noise per pick class; recovery maps.
2. Random-epoch null: shuffle the epoch labels among events within E1 (2014-2021 only; no big quake) into pseudo-epochs with the
   same event counts and spatial distribution as E2-E5 (matched by sampling events near the real epoch's events), invert, and use the
   spread of the pseudo changes as the noise floor (seismology: random-date null test). Real epoch changes must exceed the 95th pct.
3. Network-change check: rerun with only stations present in every epoch (common codes), and with P only (Vp change alone).
4. Location coupling: rerun with hypocentres from two of the hypoDD robustness runs (Vp/Vs 1.73 and 1.85) -> spread.
5. Synthetic recovery test: inject a -3 % Vp/Vs change (e.g. a fluid-pressure drop) in a 6 km zone around the M6.4 slip patch
   from E3 on, recover through the same system.
Outputs data/sci/ferndale_4d/; figures: static Vp, Vp/Vs maps/sections; per-epoch change maps masked by resolution and null;
draft to the user. Pre-declared numbers: E3 - E1 d ln(Vp/Vs) (%) in the cells containing the M6.4 slip (>= 25 % peak) and in the
interseismic-cluster cells, with null percentiles.

Caveats to state: catalogue picks (30-150 ms) and sparse S (10k) limit resolution to several km and ~1 % change; aftershock
epochs have rays concentrated on the fault, so coverage differs between epochs (handled by tests 2-3, not removed).
Scale: ~163 stations x 2 phases eikonal (~10 min on 8 cores), ray bookkeeping ~45k rays, sparse system ~1e5 rows x ~2e4 unknowns.
