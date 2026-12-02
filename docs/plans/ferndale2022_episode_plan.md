# Plan: the 2022 Ferndale M6.4 episode, same treatment as 2014 Fortuna (2026-11-30; user: "can we do the 2022 event?")

Event: 2022-12-20 10:34 UTC Ferndale M6.4 (40.525 N 124.423 W, ~17 km, Gorda slab; USGS FFM strike 254 dip 84). Fault = the ENE
line through the 2014 Fortuna swarm (NOTES 2026-11-30). Known lead-up (fig06_ferndale_leadup.py, NOTES): 2015-16 swarm beside the
main slip; four new repeat families near the hypocentre in 2021-22; 2021-12-20 Petrolia doublet (Mw 6.2 offshore + M5.7) one year
before. Known after: no ambient-noise distance trend at Ferndale (spatial step 1); LFE rate ~0.5x for a month.
Time window: 2021-06-01 .. 2023-06-30 (doublet and M6.4 both inside). Reuse code: sci_fortuna2014_gps.py (offsets, models, nulls,
detection), fig_fortuna2014_combined.py / fig_paper_fortuna2014.py (layout), dl_pnsn_tremor.py (tremor, already 2009-2026).

## A. Seismicity on the fault (2008-2023)
A1 Along-strike distance (FFM strike line from the epicentre, az 74) vs time, events 12-28 km within 3 km across strike (ComCat
   M >= 1.5; repeats from data/sci/slip_history/events.csv allM and repeaters_2008_2026 fixed_95 marked); 2014 swarm, 2015-16 swarm,
   2021-22 families, doublet aftershocks, M6.4 marked. Yearly on-line rate vs side strips (as for 2014).
A1b (user: 'with visible earthquakes moving through that fault') Migration made visible: (i) along-strike distance vs time with
   colour = depth and repeats ringed, zoom panels for 2014, 2015-16, 2021-12..2022-12 and the first 30 d after the M6.4 (log time
   since mainshock); (ii) small-multiple true-scale maps of the fault by time window (before 2014 / 2014 / 2015-16 / 2017-2021 /
   doublet..M6.4 / M6.4 0-1 d / 1-30 d / 30 d-1 yr), events coloured by time within each window; migration speed fitted only where
   a front is visible (along-strike distance vs time, robust line), compared with the same fit on random shuffles of event times.
A2 Did the doublet light up the fault? 60-d on-line rate after 2021-12-20 vs the 2008-2021 distribution.
## B. Tremor (PNSN, < 41.5 N, E of 124 W)
B1 Daily counts 2021-06..2023-06; 28-d count percentile in the 60 d before the M6.4 and around the doublet vs 2010-2026.
## C. GPS (near_resid: trajectory model incl. log + velocity-break terms at Petrolia/Ferndale, CME removed; and CME kept)
C1 Network medians, stations <= 45 km of the fault midpoint vs > 45 km, 15-d, through the window.
C2 Pre-event offset: mean(2022-10-21..2022-12-19) - mean(60 d before), same null machinery (random windows 2009-2021 + 2023-2026
   avoiding quake windows; same-season null), models T / load / fault (FFM plane, full rupture + eastward extension) / broad deep
   slip, and detection thresholds. Also a tremor-defined window if B finds a burst before the M6.4 (fixed before looking at GPS).
C3 Caveat: the trajectory model fits log/velocity terms at the doublet and M6.4, which can absorb slow pre-event motion; repeat C2
   with a model that has NO post-doublet terms fitted after 2022-10-01 (fit through 2022-09-30, extrapolate) to check.
## D. dv/v near the fault
D1 Long-period 0.1-0.2 Hz pairs (and 0.2-0.3 Hz) with midpoints <= 30 km of the fault midpoint vs others, 10-d bins, referenced to
   2021-06..2021-12-15; also IS 0.1-1 Hz pairs (2019+ run) and SC 1-3 Hz stations near vs far.
D2 Pre-event test: near-minus-far change over the 60 d before the M6.4 (vs 60 d before that) against random dates (same as the
   2014 rain-day/near-far tests); coseismic step from the existing spatial products (cite).
## E. Rain/drought: Eureka daily + monthly ranks for WY2022-23 (the M6.4 struck early in a wet winter; check rain days before it).
## F. Figures
fortuna-style: figures/ferndale2022_combined.png (diagnostic) and figures/paper/fig_ferndale2022.{pdf,png} (map with pre-event GPS +
model, fault zoom incl. families, true-scale section, time series rain/GPS E/U/tremor/on-fault seismicity+repeats/dv/v pairs/SC).
## Order
A and B first (cheap), then C, D, then figures. Plan -> Fable review -> code -> Fable code review -> run. Niced, single process.
