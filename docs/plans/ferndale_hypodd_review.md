# Review: plans/ferndale_hypodd_plan.md (2026-12-01)

**Verdict: GO-with-changes.** The design is sound for a catalogue-only first pass. The changes below are small; 1-4 affect the
result, the rest are settings and checks.

## What I checked on the data (read-only)
- Selected events with picks: **1171, not 1197** (58 without picks: 57 nc events, nearly all M < 1.5, and us6000jal4).
- Picks for these events: 55,229; **9,711 (18 %) are beyond 150 km**; 45,518 remain at 162 stations.
- Pick classes (P / S): 0.03 s 14,140 / 45; 0.06 s 14,401 / 7,832; 0.15 s 13,023 / 2,686; 0.3 s 3,048 / 37; 0.5 s 17 / 0.
  Scatter of NCSN location residuals per class (P): 0.12 / 0.19 / 0.30 / 0.40 s, i.e. ratio 1 : 1.6 : 2.5 : 3.4.
- Linking at MAXSEP 8 km: 103,189 pairs, 101,849 with >= 8 common phases (median 19). One cluster of 1165 events, 6 isolated.
  All groups are inside it. 28,920 strong pairs join pre-2019 and post-2019 events.
- Network change: 69 stations before 2019, 152 after, 59 in common. Common stations carry 95 % of pre-2019 picks and 61 % of
  post-2019 picks. 1158 of 1171 events have >= 8 picks at common stations.
- Coverage: median azimuthal gap 190 deg for the M6.4 group (130-150 deg for the other groups). Nearest station median 18.7 km for
  Fortuna 2014, 7.8 km for the aftershocks; 99 % of events have a station within 1.5 x depth.
- P residual vs distance (classes 0.03/0.06): median 0.00 s at 0-20 km, +0.05..+0.12 s at 60-125 km; scatter doubles beyond 100 km.
  S residual median +0.23 s at 0-20 km.
- Stations: no code clashes between networks, all codes <= 5 characters. PB.B047 moved 139 m between epochs; four others changed
  elevation by 31-37 m only. Pick-weighted elevation: median 560 m, 95th percentile 1500 m, max 1890 m.
- NCEDC DD catalogue contains 387 of the selected events: Fortuna 74/79, 2015-16 swarm 18/21, M6.4 group only 69/616.
- hypoDD is not installed on this machine (nothing found under /home/seismic).

## Changes
1. **Station file source.** Add data/stations/sta_iris_wide.txt to the plan. With only sta_{ncedc,iris,fed}.txt, 5,140 picks
   within 150 km (KRMB, KRP, MILL, KOM, LBK, ...) have no coordinates. With it, 24 picks at 5 CE stations are missing; drop those.
   Make the script print the count of picks dropped for missing coordinates.
2. **Velocity model.** vel_p.1d has 50 layers from -4 to 71 km. Start the hypoDD model at 0 km, cut it below ~45 km, and check
   MAXLAY in hypoDD.inc (raise it or merge to ~25-30 layers). Print the model hypoDD actually read.
3. **MAXNGH 10 is too small for the science question.** Neighbours are taken nearest-first, so the 2014 and 2015-16 swarms will
   link mostly to themselves. Use MAXNGH 30-50 (still cheap at 1200 events). After ph2dt, tabulate pair counts between groups
   (Fortuna x aftershocks, 2015-16 swarm x aftershocks, pre-2019 x post-2019) and require a few hundred each.
4. **MAXDIST 100 km** in ph2dt and hypoDD (or 120 km), not 150. Beyond ~100 km the P residuals are biased and noisy (Pn, slab
   structure a 1-D model cannot follow). Keep the 150 km run as a sensitivity check.
5. **Weights.** The classes differ less than the planned weights assume. Use the standard mapping 1.0 / 0.75 / 0.5 / 0.25 for
   0.03 / 0.06 / 0.15 / 0.3 s and drop 0.5 s. Set WTCTP 1.0 and WTCTS 0.5 explicitly. Drop the 35 S picks on Z channels.
6. **Station elevations.** I believe hypoDD 2.x reads an optional elevation column in station.dat; check the source and use it if
   so. If not, ignoring elevation is acceptable for relative positions, but say "to 1.9 km", not "~1 km".
7. **PB.B047** moved 139 m: give the two epochs two station labels. One coordinate per code is fine for all other stations.
8. **Weighting schedule and damping.** 4 + 4 + 4 iterations with WRCT 6 then 4 and WDCT 10 then 6 km is fine. State ISTART 2 and
   OBSCT 8. Tune damping per iteration set (condition number 40-80) and report it. Report how many events are lost as air quakes.
9. **Replace the "+-5 % model" check.** A uniform scaling mostly scales the cloud. Use instead: (a) Vp/Vs 1.73 and 1.85 (the
   +0.23 s near-station S residual suggests a higher Vp/Vs near the source); (b) one different 1-D model, e.g. the NCSN regional
   model. Keep the P-only run.
10. **Add a station jackknife.** LSQR errors are not usable. Drop one station at a time for the ~20 most-used stations and take
    the spread per event and per group centroid. This is the main error estimate, especially for the offshore western end
    (gap 190 deg), where the trade-off is across the coast and in depth. If cheap, also run SVD on the Fortuna and 2015-16 swarms.
11. **Network-change check: make it a full run.** Relocate with the 59 common stations only and compare group centroids and
    plane fits with the all-station run. Any statement on the 2014 / 2015-16 swarms relative to the M6.4 plane should hold in
    both. Double differences already use only stations common to a pair, so I expect a small effect, but it must be shown.
12. **Starting-location check.** Besides depths perturbed by +-3 km, add one run with horizontal starts perturbed by +-1 km and
    one from the cluster centroid (ISTART 1). If the final geometry depends on the start, damping is too high.
13. **Synthetic recovery test** (one run): place events on a thin plane with the planned dip, compute times in the 1-D model
    for the real event-station pick list, add noise per class, start from catalogue-like scatter and relocate. This gives the
    recoverable fault width and dip error directly, which the other checks do not.
14. **NCEDC DD comparison.** It covers the swarms well but only 11 % of the M6.4 group, and it uses waveform data. Use it as the
    reference for swarm shape and for the swarm-to-plane offset on the 69 shared aftershocks; do not expect an aftershock check.
15. **Bookkeeping.** Correct the counts in the plan (1171 events; 45.5k picks within 150 km). Cast eid to int when joining
    (selected.csv reads as text because of us6000jal4). List the 58 events without picks and the 6 unlinked events in the output
    table as "not relocated".

## Not checked
- I did not run ph2dt or hypoDD, so the between-group link counts under MAXNGH (change 3) are an expectation, not a measurement.
- The hypoDD 2.1b details in changes 2 and 6 (MAXLAY, elevation column) are from memory; confirm in the source.
