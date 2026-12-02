# Plan: do deep on-land swarms follow hydrological load changes? (2026-11-30; user: "That leads up to the swarm" -> "Ok")

Motivation: the 2014 Fortuna swarm (40.586 N 124.086 W, 17-20 km, 75 events Mar-Aug 2014, start 2014-03-02) followed an unusual
regional GPS excursion (Dec 2013-mid Jan 2014: ~1 mm west, up to +2.4 mm up, network-wide out to 120 km; drought winter), which partly
reversed after the Feb 2014 rains (104 mm 02-08..17; 65 mm on 03-09). One case. Two tests, exploratory, existing data only.

## Test 1: swarm starts vs hydrological drivers (2008-2026)
Catalogue: ComCat extended (data/faults/cat_ext/comcat_*.csv, all networks, 2008-01-01..2026-11-23), region 39.8-41.3 N,
124.45-123.0 W, ON LAND (lon > coastline lon at that latitude + 0.02 deg; coast data/maps/coast_ne10m_mtj.csv), type earthquake.
Depth classes: deep 12-35 km (primary, like Fortuna), shallow < 12 km (secondary).
Clusters: Zaliapin & Ben-Zion nearest-neighbour (same code/parameters as scripts/sci_shallow_clusters.py: b 1, d_f 1.6, q 0.5, threshold
from the 2-mode fit) on M >= 1.5 (Mc check per period printed; sensitivity M >= 1.8). Swarm = cluster >= 5 events, 'swarm-like' by the
same rule (>= 30 % of events before the largest, or largest minus 2nd largest < 0.5). Start date = first event.
Exclusions: clusters starting within 90 d after an M >= 5.5 quake within 150 km (aftershock-driven; list from cat_ext), and the
2022-12-20 Ferndale aftershock zone. Report the list of swarms (date, place, depth, n, Mmax) before any statistics.

Drivers (daily series, each evaluated at the start date t; pre-specified sign for "hydrological trigger"):
 D1 GPS up anomaly: network median (stations within 60 km of the swarm, data/sci/gnss/near_resid.csv.gz, seasonal model + CME
    already removed) mean over [t-60, t) minus mean over [t-150, t-60)   (unloading -> positive)
 D2 GPS east anomaly: same for east (2014 sign: negative)
 D3 rain in [t-30, t) (Eureka GHCN USW00024213; also nearest GHCN station with >= 80 % coverage as check)   (reloading -> high)
 D4 water-year rain anomaly to t: cumulative WY rain to date minus the 2008-2026 median for the same day of WY (drought -> negative)
Statistic per driver: mean over swarms of the driver's percentile (relative to that driver's own 2008-2026 distribution). Nulls:
 (a) random start dates uniform in 2008-2026 (same count, 10,000 draws) - tests any association incl. season;
 (b) season-matched: each swarm's date replaced by a random date within +-30 d of the same day-of-year in another year - tests the
     anomaly beyond the seasonal cycle.
p one-sided in the pre-specified direction; 4 drivers x 2 nulls x 2 depth classes = 16 tests -> say so; Fortuna 2014's own percentile
for each driver reported. Power: report n swarms and the smallest mean-percentile shift detectable at p 0.05 (from null spread).

## Test 2: stress at 18 km from the 2013-14 load change
Load = water-equivalent change. Two estimates: (i) rain deficit: WY2014 to 2014-01-31 vs median (Eureka + 2-3 regional GHCN);
(ii) from GPS vertical (+2 mm network uplift ~ unloading; elastic half-space disk load, E 75 GPa, nu 0.25: invert uplift for the load
height for disk radius 50, 100, 200 km). Stresses on axis at 18 km under a uniform disk load (Boussinesq / Love closed form):
sigma_zz, sigma_rr, mean stress, undrained pore pressure B 0.7; report normal and mean stress changes in kPa for radii 50-200 km.
Compare with: tidal stress amplitudes at LFE depth (~1-4 kPa, NOTES), the repeater/earthquake tidal result here (no detectable
modulation, 95 % limit 12-16 %), and published seasonal-load modulation (Johnson et al. 2017, Science; ~kPa).

## Outputs
scripts/sci_swarm_hydro.py -> data/sci/swarm_hydro/{swarms.csv, driver_tests.csv, stress.csv}, figures/swarm_hydro.png
(timeline 2008-2026: swarm starts over GPS up/east anomaly and WY rain anomaly; percentile histograms vs nulls).
Exploratory; niced, single process.
