# hypoDD relocations of the 2014-2026 Ferndale-area seismicity

1,162 of 1,229 selected ComCat events (2014-01 to 2026-11; along the 2022 M6.4 Ferndale fault, x -15..50 km, y -12..8 km, 0-40 km depth;
selection `scripts/hdd_select.py`), relocated with hypoDD 2.1b (`scripts/hdd_inputs.py`, `scripts/hdd_run.py`; 1-D model, LSQR,
damping for condition number 40-80; checks `scripts/hdd_checks.py`).

- `reloc_run_cc_v2_main.csv`: **reference relocation**: catalogue differential times + waveform cross-correlation differential times
  (56 stations, `scripts/sci_fd_ccdt.py`, IDAT 3).
- `reloc_run_main.csv`: catalogue differential times only.
- `checks_metrics*.csv`: robustness checks (station subsets, damping, starting locations) and the geometry metrics derived from them.

Columns: id (ComCat/NCEDC event id), lat, lon, depth (km), x/y/z (hypoDD local Cartesian, m), ex/ey/ez (hypoDD errors, m; LSQR errors are
known to be too small), yr..sc (origin time), mag (catalogue), nccp/nccs (cross-correlation P/S times used), nctp/ncts (catalogue P/S),
rcc/rct (rms residuals, s), cid (cluster), grp (our group label: M6.4 + aftershocks, Fortuna 2014, 2015-16 swarm, patch, other),
latitude/longitude/depth_cat (catalogue location before relocation), time (UTC), dh_km/dz_km (horizontal/vertical shift from the
catalogue location), flag (quality note).
