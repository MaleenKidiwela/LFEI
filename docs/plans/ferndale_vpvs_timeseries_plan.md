# Plan: Vp/Vs time series where repeated sampling exists (user 2026-12-01: "1,2,3")

Why: the slip-patch before/after-M6.4 contrast rests on 7-12 rows at one station (BK.JCC) (plans/ferndale_vpvs_cc_code_review.md).
Time-dependent Vp/Vs is better constrained where earthquakes repeat in the same place over time, so the source-side paths are
re-sampled. User framing: find change where the data resolve it; report estimate, noise floor, detection limit neutrally.

Data: cross-correlation S-P product (data/sci/ferndale_ccdt/sp_pairs.parquet and _s07; reviewed GO, usage rules R4-R6: same_era or
station x era terms, error columns as relative weights), rays to 56 stations (data/sci/ferndale_4d_all56), cc hypoDD positions
(data/sci/ferndale_hypodd/run_cc_main/reloc.csv; reviewed) with run_main as a check. Machinery: scripts/sci_fd_pair_timelapse.py
after its review fixes (per-pair position elimination, bin terms, station x era terms, synthetic recovery with position + gradient
error, station jackknife, noise = max(bootstrap, jackknife), 2.5-97.5 % ranges).

## Regions and time bins (sources inside the region; change measured as a source-side term common to all stations, with
station x time-bin terms as the shallow/near-station check)
1. Aftershock zone (on the M6.4 plane, |y| <= 3 km, x -10..35 km, 14-24 km): bins M6.4 + 0-3 d, 3-10 d, 10-30 d, 30-90 d,
   90-365 d, 1 yr - M7.0, M7.0 + 0-30 d, 30-365 d, > 1 yr. Reference = 30-90 d (dense, away from both mainshocks); also report
   relative to the first bin (healing curve) and the M7.0 step.
2. Interseismic clusters (the swarm patch 4-6 km south of the plane, x 5-10, 17-20 km; and the 2021-22 sub-cluster): bins by
   year 2014-2021, the 2015-16 swarm, 2021-22 swarm (doublet - M6.4), post-M6.4 if any events.
3. Fortuna cluster (x 26-31, |y| <= 2, 16-20 km): 2014 swarm months vs later events (post-M6.4 aftershocks at the Fortuna end).
Merge bins only where links (pairs connecting the two bins at >= 4 stations) are too few; print links, rows, stations and the
largest-station share per bin and per contrast.

## Tests
- Same-region no-quake contrasts (e.g. 2014-18 vs 2019-21 in region 2; 1 yr - M7.0 split in two in region 1) as real-data floors.
- Synthetic recovery test with the real geometry (position error + 20 % gradient error + noise, before the position fit): -0.3 /
  -1 / -3 % steps at the M6.4 / M7.0 / swarm onset, and a logarithmic recovery curve in region 1.
- Station jackknife; same-era only vs all eras with era terms; N / E / NE; cc 0.8 vs 0.7 products; run_cc_main vs run_main positions.
- Source migration check: bins matched in mean position (or position covariates) so a drift of the source cloud is not read as change.
Outputs data/sci/ferndale_vpvs_ts/; figure: per region a time series (% Vp/Vs, 1-sigma and 2-sigma, floor band, event lines, links
per bin strip) + small map/section of the region and its rays. Draft to the user.
Pre-declared: region 1 change from 0-3 d to 1 yr after the M6.4 (healing) and the M7.0 step; region 2 change across the 2021-22
swarm (2019-21 vs doublet-M6.4); region 3 2014 vs post-M6.4.
