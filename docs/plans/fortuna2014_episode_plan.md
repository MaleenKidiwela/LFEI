# Plan: the 2014 Fortuna episode, all observations together (2026-11-30; user: "You took out the gps and all the important parts")

One story, one figure set, every observation kept. Builds on plans/swarm_hydro_trigger_plan.md (+ review) and
plans/fortuna_ferndale_fault_plan.md (+ review); their required changes apply.

Sequence to test (dates 2013-11 .. 2014-09, plus 2022):
 1 GPS: network moves ~1 mm WEST and UP, Dec 2013 - mid Jan 2014 (most westward winter of 17 at P160 and 9 others), partly reverses
   by mid Feb.
 2 Fortuna swarm starts 2014-03-02 at 17-20 km, top of the Gorda slab, on the eastward continuation of the 2022 Ferndale M6.4 fault
   (aftershock line w/o Fortuna passes 1.3-2.5 km from it; FFM strike az 74, dip 84); runs to Aug (peak Jul, M3.2).
 3 2014-03-09: 65 mm rain (largest day of the drought winter). 2014-03-10: M6.8 in the Gorda plate offshore, 90 km W.
 4 dv/v: coastal 0.1-0.2 Hz pairs drop ~0.06-0.1 % from the 10 days before the M6.8; single stations 1-3 Hz drop everywhere.
 5 2022-12-20: M6.4 breaks the fault; the Fortuna end lights up within ~15 min. Waveforms: 2014 and 2022 events do not repeat
   (same structure, different asperities).

## A. GPS transient (the new core): what moved the network in Dec 2013 - Feb 2014?
A1 Per-station E/N/U offsets (mean 2014-01-05..02-05 minus 2013-10-01..11-30) for all ~56 stations within 110 km, with per-station
   random-window sd (same calendar window, other years). Map of vectors with error ellipses. Repeat with residuals BEFORE the
   far-station common-mode removal (statewide drought signal) and report the common-mode itself for the same window.
A2 Three candidate models, fit by least squares to A1 (E, N, U weighted by the random-window sd), compare chi2/AIC:
   (i) hydrological surface load: elastic half-space loading from a land-only water deficit (uniform over land, and scaled by the
       GHCN rain-deficit map from data/sci/dvv_attr station list), 1 free amplitude;
   (ii) slip on the Ferndale/Fortuna fault plane (strike 254, dip 84, along-strike from the M6.4 epicentre to 15 km past Fortuna,
       15-25 km depth; Okada as in sci_dose_response.py), free slip (strike-slip + dip-slip) -> Mw;
   (iii) deep Cascadia slow slip / ETS on the plate interface down-dip (30-40 km, slab2 geometry) -> Mw; check the PNSN tremor
       catalogue (public) and our own LFE rate (data/sci/slip_history/lfe_*) for Dec 2013 - Feb 2014.
   Report which fits, the slip/Mw needed, and the detection threshold (smallest Mw on the fault the network would see at 2 sigma).
A3 Timing: daily network-median E/U (stack of stations within 45 km) with 10-d smoothing vs swarm start; random-date null for an
   excursion that large in any 60-d window (all seasons and same season).
## B. Swarm on the future M6.4 fault (as fortuna_ferndale_fault_review.md)
B1 Line fit on the narrow western aftershocks (west of 124.15 W, 2022-12-20..12-31, before the M5.4, 12-28 km), bootstrap CI,
   extrapolated to Fortuna; FFM strike check.  B2 Fortuna box productivity after the M6.4 vs equal boxes on/off the line and vs the
   2021 M6.2 control.  B3 Waveform result (negative) and DD relative depths.  B4 Mechanisms if >= 3 FPFIT exist.
B5 Chance test (deep on-land swarms 2008-2022 on the line; supporting only, ~10-12 swarms).
## C. Rain, drought and velocity (kept from the earlier checks, reported in the same frame)
C1 Eureka + regional GHCN: water-year deficit to each date; the Feb 2014 rains and 2014-03-09.
C2 dv/v: long-period 0.1-0.2 Hz pairs near vs far from Fortuna (10-d bins) and single stations near vs far (1-3 Hz) - as already
   computed; add the short-period 0.1-1 Hz pairs near Fortuna.
C3 Stress at 18 km from the load change (half-disk, ~1 kPa or less) and from model A2(ii) slip if that fits.
## D. Figures
D1 Timeline (shared time axis 2013-09..2014-12): GPS network E and U (and P160), rain + WY deficit, swarm events, dv/v near vs far,
   M6.8 and swarm start marked.  D2 Map: GPS vectors (Dec-Feb) with the best model, Ferndale aftershock line + western-fit CI fan,
   2014 swarm, M6.8, M6.4 slip.  D3 Along-strike vs time 2008-2026 on the fault.
## Order
A first (decides the story: load or slip), then B, then C/D. Outputs data/sci/fortuna2014/, figures/fortuna2014_*.png.
Exploratory, niced, single process. Plan -> Fable review -> code -> Fable code review -> run.
