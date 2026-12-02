# 3-D velocity models of the Ferndale / Mendocino triple junction region

## `furlong2024_ferndale_region.csv.gz`
Subset of the Furlong et al. (2024, Tectonics) northern-California 3-D Vp and Vs model (USGS data release Benz 2024,
doi:10.5066/P14QGYIY; public domain, please cite both): lat 39.9-41.4 N, lon 125.5-123.0 W, depth <= 40 km (nodes ~3 km apart
horizontally, 0.5 km in depth). Columns: lon, lat, depth_km; x_fault_km, y_fault_km (fault coordinates: x along the 2022 M6.4 Ferndale
fault from its epicentre, + ENE, azimuth 72.3 deg; y across, + NNW; see `scripts/poster_ferndale_fault_slip.py`); Vp, Vs (km/s), VpVs;
cov_P, cov_S (ray-derivative weight sums from the release; < 10 = poorly sampled); dVp_pct, dVs_pct, dVpVs_pct (% difference from the
mean of well-sampled nodes at the same depth within x -40..80, y -40..40 km; as in figures `fd_tomo_faultplane_anom`).

## `ferndale_static3d_vpvs_model.csv`
Our static 3-D Vp and Vp/Vs inversion around the Ferndale fault (`scripts/sci_fd_static3d.py`; catalogue P and S-P times plus waveform
cross-correlation P and S differential times of the hypoDD event set; reviewed 2026-12-01, see `docs/plans/ferndale_static3d_code_review.md`).
One row per block in fault coordinates (x0-x1, y0-y1, z0-z1 km; finer blocks in the band around the fault plane). Main columns:
dlnVp, dlnVpVs (fractional perturbations), VpVs, Vp (km/s), Vp_furlong, VpVs_furlong (starting model), R_Vp, R_VpVs (resolution),
sd_* / jk_sd_* (formal and jackknife errors), n_catP, n_catS, n_cc (data counts); cb_* / pl_* (checkerboard and patch recovery tests)
and v_* (variant runs). Only features >= ~6 km are resolved; single blocks are not reportable.
