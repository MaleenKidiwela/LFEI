# Review: swarm_hydro_trigger_plan.md (2026-11-30)

Verdict: GO-with-changes. Cheap and worth doing, but as written it cannot separate hydrology from slow slip, the Fortuna case leaks into
its own test, and the "trigger" sign is not fixed.

Quick checks run (read-only, rough coast mask, same nearest-neighbour code):
- Deep on-land (12-35 km): 3,012 M>=1.5 events. Mc by maximum curvature is 1.8-1.9 in all three periods (shallow 1.6-1.8), above the 1.5 cut.
- Deep clusters >= 5 events: ~25 (threshold -4.5; 21-33 for -5..-3.5). Fortuna 2014 is split into THREE (starts 03-02, 06-10, 07-16).
  One chain runs 2008-2019 (16 events, M5.4). Several are 1-day bursts of 5-6 events. About 8 are 2021/2022 aftershock clusters.
  After exclusions expect ~10-12 independent deep swarms.
- 17 M>=5.5 events 2008-2026 -> 90-d exclusions cover up to ~22 % of the record.
- Drivers at Fortuna (21 stations <= 60 km): D2 east -0.63 mm = 1.4th percentile; D1 up +0.18 mm = 65th percentile only (89th for all
  56 stations). The up excursion is mostly 15 Jan-7 Feb (+1.65 mm) and is gone by 8 Feb-1 Mar (+0.14), so the [t-60,t) window averages it away.
- GPS driver vs Eureka 30-d rain: r = -0.09 (up), +0.15 (east). Residual monthly climatology < 0.3 mm (seasonal share of D variance 1-3 %).
  D autocorrelation 0.55-0.73 at 30 d, ~0 at 60 d.

## Required changes
1. Take Fortuna 2014 out of all p-values (it defined the hypothesis, the windows and the D2 sign). Report its percentiles separately.
2. Fix one mechanism and sign, or test two-sided. Now D1 = unloading and D3 = reloading both count as "trigger", so any outcome fits.
3. Show the GPS drivers are hydrological before using them. They hardly follow rain (r ~0.1), and west + up network-wide is also the
   signature of deep slow slip in southern Cascadia. Add: (a) tremor/ETS catalogue check for Dec 2013-Jan 2014 and each swarm;
   (b) per-station vector map of the excursion against a surface-load pattern (horizontal <~1/3 of vertical, pointing away from the
   unloaded area) and a slow-slip pattern. Observed east/up ratio ~1 with a weak up signal argues against simple loading.
4. Seasonal question: the removed annual + semiannual terms hold the main hydrological load. Report the removed annual amplitude
   (mm up, per station). If a ~1 mm anomaly triggers, the larger yearly cycle should too: add a day-of-year test (Schuster) of swarm
   starts and of declustered deep on-land event rate. This is the most powerful and simplest test. Also the far-station common mode
   removes statewide drought uplift: D1/D2 are local-minus-regional; say so, and repeat with residuals before common-mode removal.
5. Completeness: primary cut M>=2.0 (Mc 1.8-1.9 + 0.2); M>=1.5 only as sensitivity.
6. Swarm list: merge clusters within ~5 km and ~60 d (Fortuna = one swarm); cap link time or cluster duration (no 11-yr chains);
   require duration >= ~7 d for the "Fortuna-like" class, 1-day bursts separate. The swarm-like rule passes ~3/4 of clusters; report both types.
7. Nulls: draw random dates only from non-excluded time with valid GPS, same exclusion rule as swarms; null (b) from other years only.
   Exclusion by distance to the cluster (150 km) must be applied identically to null dates.
8. Tests: name ONE primary (deep, season-matched null, one GPS + one rain driver, i.e. 2 tests); the rest descriptive. With n ~10-12 the
   detectable mean-percentile shift is ~14 points (0.289/sqrt(n) x 1.65): state this as low power; a null result will not exclude the idea.
9. Stress: (a) on-axis full disk overestimates at Fortuna (5-20 km from the coast, no load offshore): use a half-disk / coastal-edge
   factor (~0.5) or integrate Boussinesq over a land mask. (b) Expected sizes: 2 mm uplift -> ~8 cm water (R 100 km; 16 cm at 50 km,
   4 cm at 200 km) -> sigma_zz ~0.4-1.6 kPa, mean stress ~0.7 p, i.e. <~1 kPa; rain deficit gives an upper bound (most runs off).
   (c) Undrained dp = B x mean stress is right for the elastic part; surface pore-pressure diffusion cannot reach 18 km in 2 months
   unless D >~ 10 m2/s: state it. (d) Resolve normal, shear and Coulomb stress on plausible planes (slab-normal faults, 293/40), not only
   sigma_zz. (e) Compare stressing RATE (~1 kPa in 2 months) with tectonic rate, and note tides (1-4 kPa) do not modulate ordinary
   onshore earthquakes here, so period dependence must carry the argument.

## Optional
- Regress monthly declustered deep on-land rate on lagged drivers (more power than ~11 start dates).
- Use GRACE/GLDAS or streamflow (already used in dvv_attr) as an independent load series.
- 3-D distance in the nearest-neighbour metric for the deep class.
- Leave-one-swarm-out for any p < 0.05.
