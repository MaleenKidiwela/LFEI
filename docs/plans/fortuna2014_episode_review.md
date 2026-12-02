# Review: plans/fortuna2014_episode_plan.md (2026-11-30)

**Verdict: GO-with-changes.** Keeping GPS, rain, dv/v and swarm in one story is right, and part A is the right first step. But as written
A2 will "fit" whichever model soaks up a uniform shift, and my quick checks point to a fourth reading the plan under-weights: a real
deep tremor episode east of the network at exactly the GPS dates.

## Quick checks (read-only; scratch scripts, nothing written to the project)
- A1 as planned on near_resid (55 stations): median dE -0.91, dN -0.03, dU +1.25 mm; 50/55 west, 44/55 up. Other-year sd 0.57 / 0.60 /
  1.5 mm. By distance from Fortuna (0-20, 20-45, 45-80, >80 km): dE -1.19, -0.96, -0.44, -0.80; dU +0.8, +1.1, +1.4, +1.8.
- The removed common mode has the same window offset: dE -0.88, dU -0.36 mm (its other-year sd 1.05 / 3.0). So the total west
  motion is ~1.8 mm and is shared by stations 150-400 km away. It is close to a uniform translation.
- Okada, plan geometry (254/84, 44 km x 15-25 km, mu 30 GPa), at the real stations: left-lateral Mw 5.5 -> max 0.55 mm E, 0.60 N,
  0.34 U; median E +0.05 mm (Mw 6.0: +0.3), only 13 % of stations move west (quadrants). Dip-slip Mw 5.5 -> max 1.7 mm U, median E -0.02.
No slip on this plane gives a network-wide
  ~1 mm west + up. Nominal 2-sigma threshold ~Mw 5.2-5.3 (independent noise); realistic ~5.5.
- PNSN tremor (API, 2010-2016): covers this far south (events to 39.2 N). South of 41.5 N: 28-d count to 2014-01-21 = 3257,
  97th percentile (median lat 40.4, lon -122.8, 31 km; i.e. ~110 km EAST of Fortuna). Weekly peak 24 Dec-20 Jan = the GPS peak.
  Second burst 18 Feb-10 Mar at 40.3-41 N (95th pct), spanning the swarm start and the M6.8. Bigger episode Aug-Sep 2014 (6052).

## REQUIRED changes
1. Add model (0): uniform translation (E, N, U). Fit (i)-(iii) each with and without it, and report results on network-mean-removed
   vectors. Otherwise chi2/AIC only measures who mimics a constant.
2. Do A1/A2 on three series: with CME removed, without, and CME alone; plus a refit with no seasonal terms over 2013-07..2014-07
   (offset + velocity only). The drought anomaly is "the usual winter subsidence did not happen": the seasonal fit creates the up signal.
   State model (i) as a load anomaly relative to the mean seasonal cycle (rain deficit vs climatology).
3. Model (i) has a fixed prediction: horizontal <= ~1/3 of vertical (half-space), pointing away from the unloaded land. Observed
   E/U is ~0.7 (1.4 with CME).
4. Model (ii): state before fitting that it cannot make uniform west (numbers above); its role is an upper bound on slip/Mw on the
   fault.
5. Model (iii): place the patch where the tremor was (40.2-41.2 N, 123.0-122.45 W, 30-45 km), not generically "down-dip". Use
   the Aug-Sep 2014 and other large tremor episodes as a template: same offset map for each; does Dec-Jan look like them?
   This is the strongest test available. Add tremor counts to the D1 timeline.
6. Noise: station errors are spatially correlated (the signal itself is common). Get the threshold by synthetic recovery: add
   model (ii)/(iii) displacements to other-year windows, run the same fit. Drop other-year windows touching the Dec 2021, Dec 2022,
   Dec 2024 quakes (log-term misfit inflates sd). AIC with diagonal weights is not valid; use the other-year fits as the null.
7. Windows were chosen after seeing the data (NOTES used Jan 10-Feb 28; plan uses Jan 5-Feb 5). Fix one, and rely on A3's
   any-60-d random-date null for significance. A3: also stack 45-110 km separately (near minus far is the local test).
8. Wording: the swarm starts 6 weeks after the GPS peak and after its partial reversal; say so, and let the second tremor burst
   (18 Feb-10 Mar) carry the timing link if anything does.

## Optional
- B-D: unchanged from earlier reviews. C3: add stress at Fortuna from a tremor-zone slow slip (Mw ~6, 110 km away: expect << 1 kPa).
  D2: draw vectors mean-removed beside raw; mark the tremor patch.
