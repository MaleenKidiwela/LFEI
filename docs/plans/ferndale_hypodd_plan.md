# Plan: hypoDD relocation of the Ferndale-fault earthquakes 2014-2026 (user 2026-12-01)

Goal: one consistent double-difference relocation of every catalogue earthquake on/around the 2022 M6.4 Ferndale fault, incl. the 2014
Fortuna swarm, the 2015-16 swarm patch and the M6.4 aftershocks, to sharpen fault geometry (plane, dip, along-strike segments) and the
relative positions of the swarms vs the M6.4 rupture. Efficient first pass: catalogue differential times only (no waveforms).

## Data (already on disk; selection approved by the user from figures/hdd_selection.png)
- Events: data/sci/ferndale_hypodd/selected.csv (scripts/hdd_select.py): ComCat 2014-01-01..2026-11-28, box in fault coordinates
  (trace fitted to the M6.4 aftershocks, az 72.3) x -15..50 km, y -12..+8 km, depth 0-40 km: 1229 events (M 0.9-6.4, nearly all M>=1.5).
  Groups (for plotting only): Fortuna 2014 79, 2015-16 swarm 21, patch other years 94, M6.4 + aftershocks 616, other 419.
- Picks: data/catalogs/ncedc_picks_studybox.csv (NCEDC QuakeML arrivals, 97 % manual): 1197 of the 1229 events have picks; 55,229
  picks (P 44,629, S 10,600) at 503 stations; distances median 49 km. Uncertainties are NCSN quality classes 0.03/0.06/0.15/0.3/0.5 s.
- Stations: coordinates + elevation from data/stations/sta_{ncedc,iris,fed}.txt (match net.sta; epoch at the event time).
- Velocity: Furlong et al. (2024) 1-D starting model data/velocity/furlong2024/vel_p.1d (the same 1-D used elsewhere in the project),
  Vp/Vs 1.78; converted to hypoDD layered model (IMOD 0 with ratio). Depth datum = sea level; stations to ~1 km elevation ignored
  (hypoDD 2.1b has no elevations; effect on relative locations negligible).

## Steps
1. Phase file (hypoDD .pha): weights from the pick class: 0.03 s -> 1.0, 0.06 -> 0.5, 0.15 -> 0.25, 0.3 -> 0.1, 0.5 dropped;
   automatic picks x0.5; drop picks > 150 km. Event IDs = integer NCEDC ids.
2. ph2dt: MINWGHT 0, MAXDIST 150 km, MAXSEP 8 km, MAXNGH 10, MINLNK 8, MINOBS 8, MAXOBS 60.
3. hypoDD 2.1b (compiled from the official source, array sizes raised for ~1200 events/500 stations), LSQR, catalogue data only
   (IDAT 2), P and S (IPHA 3), damping tuned so the condition number is 40-80. Iteration sets: 4 iterations a-priori weights;
   then 4 with residual cutoff 6x MAD and WDCT 10 km; then 4 with residual cutoff 4x and WDCT 6 km. Air-quake removal on.
4. Outputs data/sci/ferndale_hypodd/{hypoDD.reloc, run logs, reloc.csv with group labels}; figure: map + along-strike section +
   cross-fault sections (before vs after) + time-along-strike.

## Checks (how much to trust the result)
- Fraction relocated per group; RMS of dt.ct residuals before/after.
- Bootstrap-free stability: (a) rerun with starting depths perturbed +-3 km (random) -> shift of each event; (b) rerun with a
  +-5 % faster/slower 1-D model; (c) rerun with P only. Report median/90th pct absolute shifts per group (relative geometry metric:
  shift after removing each group's mean).
- Compare with the NCEDC DD catalogue (data/catalogs/ncedc_DD_studybox_2008_2026.txt) for the events it contains (mostly pre-2019):
  median offsets and spread.
- Caveat to report: catalogue-only dt (pick precision ~30-150 ms) -> relative errors ~100s of m; the network changed over time
  (more stations after 2019), which can shift whole time periods relative to each other; check by comparing each group's centroid
  with/without the stations that exist only after 2019.

Next (only if the user wants): waveform cross-correlation dt.cc for the clusters (needs event waveforms).
