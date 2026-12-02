# Plan: consolidate "the 2014 Fortuna swarm was early activity on the 2022 Ferndale M6.4 fault" (2026-11-30; user: "try to consolidate this idea")

Facts so far (NOTES 2026-11-30): Fortuna swarm 40.586 N 124.086 W, 17-20 km (slab2 top 17.2 km), 72-75 events M1.3-3.2, 2014-03-02..Aug,
6 burst-type repeat families. 2022-12-20 Ferndale M6.4 (40.525 N 124.423 W): ComCat 60-d aftershocks form an ENE line (~77 deg) at
18-22 km from the epicentre through the USGS slip (>= 25 % at 124.42-124.23 W) past Fortuna to ~123.9 W. Events 12-28 km within 3 km
of the epicentre-Fortuna line vs 6-12 km side strips: ratio 0.6 (2008-13), 5.8 (2014, = swarm), 0.4 (2015-Dec 2022), 15 (after M6.4).
2015-16 swarm (40.50 N 124.30 W, 18 km; families F2702/F2716) beside the main slip; 2021-22 new families near the hypocentre
(existing fig06_ferndale_leadup.py covers the final year).

Risk to guard against: circularity. The line is defined by aftershocks, and aftershocks favour previously active spots, so "the 2014
swarm lies on the aftershock line" partly restates "the 2014 patch reactivated". Each test below says which claim it supports.

## A. Define the fault without the 2014 data (pre-registered)
A1 Line from M6.4 aftershocks only (ComCat, 2022-12-20..2023-02-18, 12-28 km, M >= 1.5), EXCLUDING events within 6 km of Fortuna:
    principal axis (and a robust version: RANSAC / L1 orthogonal regression); report azimuth, length (5-95 % along-strike), width.
A2 Compare with the USGS FFM plane strike (data/faults/ffm/nc73821036_complete_inversion.fsp; scripts/sci_slip_history.read_fsp) and
    the double-couple nodal planes of the M6.4 (ComCat moment tensor; fetch if not local).
A3 Perpendicular distance of the Fortuna swarm centroid from the A1 line, with a bootstrap (resample aftershocks) CI.
## B. Is a swarm on this line by chance? (supports "the swarm was on the future fault")
B1 Deep on-land swarms 2008-2022-12-19 (ZBZ clustering as scripts/sci_shallow_clusters.py, M >= 2.0 primary / 1.5 sens., 12-28 km,
    >= 5 events, merged within 5 km/60 d, region 39.8-41.3 N, coast..123.0 W). Count k on the A1 line (centroid within 3 km, within the
    aftershock along-strike extent). Chance expectation: sum over swarms of P(random location on the line), with random locations
    drawn from the 2008-2022 deep-seismicity density (not uniform area) -> Poisson/binomial p for >= k. Also with uniform area.
B2 Same for the 2015-16 swarm (beside the slip, ~4-5 km off the line?) -> report, not count unless within 3 km.
## C. Did the same patch re-rupture? (supports "patch reactivated", independent of the line)
C1 Waveform similarity between 2014 swarm events and 2022-2023 aftershocks within 5 km of Fortuna: max CC per pair from
    data/sci/repeaters_2008_2026/pairs_cc.parquet (station-wise; lfe env python has pyarrow); compare with CC of random event pairs at
    the same inter-event distance (location-matched null). Report whether any 2022+ event repeats a 2014 waveform (CC >= 0.9 at >= 3
    stations) and the median cross-period CC vs the within-2014 CC.
C2 Relative locations: 2022-23 events in the Fortuna box vs the 2014 swarm (ComCat; DD where available) - same km-scale patch?
## D. Space-time along the fault (the figure)
D1 Along-strike distance (A1 line, origin = M6.4 epicentre) vs time 2008-2026, events within 3 km across-strike and 12-28 km depth:
    ordinary events (M >= 1.5, size by M), repeats (slip_history events.csv allM; and repeaters_2008_2026 fixed_95), the 2014 and
    2015-16 swarms highlighted, M6.4 slip extent (FFM >= 20 % peak) as a bar, 2021 doublet and M6.4 times marked.
D2 Yearly on-line vs side-strip ratio (as above) with Poisson CIs as a small panel.
## E. Mechanisms (optional, only if available)
E1 ComCat focal mechanisms (NCSN FPFIT) for the 2014 swarm and Fortuna-box aftershocks vs the M6.4 nodal planes: is the swarm on a
    plane parallel to the M6.4 fault? (fetch via the public ComCat API, generic user agent; skip if < 3 mechanisms).
## Outputs
scripts/sci_fortuna_ferndale.py -> data/sci/fortuna_ferndale/{line_fit.json, swarms.csv, chance_test.csv, cross_cc.csv, alongstrike.csv},
figures/fortuna_ferndale_spacetime.png (D1+D2 + map inset). Niced, single process. Then NOTES and a short summary for the user.
