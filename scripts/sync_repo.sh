#!/bin/bash
# Copy the reproducible code, docs and small inputs/results from /home/seismic/LFE into the
# GitHub staging clone (/home/seismic/LFEI_repo). Excludes raw data, waveforms, large derived data,
# copyrighted papers, logs and the SPOTL build. Run, review `git status`, then commit/push.
set -euo pipefail
SRC=/home/seismic/LFE
DST=${1:-/home/seismic/LFEI_repo}
mkdir -p "$DST"/{scripts,docs,data/stations,data/locations,data/families,data/relocations,data/patches,results,tools/spotl}
rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "$SRC/scripts/" "$DST/scripts/"
# lab notebook, minus the line naming another user of the shared machine
grep -v 'Machine context: user' "$SRC/NOTES.md" > "$DST/docs/NOTES.md"
cp "$SRC/report/index.html" "$DST/docs/report.html" 2>/dev/null || true
rsync -a "$SRC/data/stations/" "$DST/data/stations/"
rsync -a "$SRC/data/locations/" "$DST/data/locations/"
rsync -a "$SRC/data/families/" "$DST/data/families/"
# data/catalogs holds raw catalogue downloads (NCEDC, ComCat): never pushed (user 2026-11-30)
cp "$SRC/data/relocations/station_split_AB.json" "$DST/data/relocations/"
rsync -a "$SRC/data/patches/" "$DST/data/patches/"
# small result summaries (json) from each science investigation
for d in "$SRC"/data/sci/*/; do
  n=$(basename "$d")
  find "$d" -maxdepth 2 -name '*summary*.json' -size -2048k | while read -r f; do
    mkdir -p "$DST/results/$n"; cp "$f" "$DST/results/$n/"
  done
done
cp "$SRC/tools/spotl/LFE_INSTALL.txt" "$DST/tools/spotl/" 2>/dev/null || true
echo "synced to $DST"; du -sh "$DST" --exclude=.git
# sharpened patch images: tables and figures
mkdir -p "$DST/results/patch_images" "$DST/docs/figures" "$DST/docs/figs"
for v in ovl_incl ovl_excl; do
  mkdir -p "$DST/results/patch_images/$v"
  cp "$SRC/data/sci/patch_images/$v/"{real_summary.csv,real_error_models.json,time_summary.csv,synth_summary.csv} "$DST/results/patch_images/$v/" 2>/dev/null || true
done
cp "$SRC/data/sci/patch_images/population_structure.csv" "$DST/results/patch_images/"
cp "$SRC"/figures/sci_dvv_instrument_check*.png "$SRC"/figures/lfe_spectra.png "$SRC"/figures/sharpened_patches_all_families.png "$SRC"/figures/cloud_density_*.png "$SRC"/figures/sci_patch_images_*.png "$DST/docs/figures/"
# report figures so docs/report.html renders
rsync -a --delete "$SRC/report/figs/" "$DST/docs/figs/"
echo "added patch images + figures"; du -sh "$DST" --exclude=.git
# per-station-channel dv/v curves (all families pooled) and per-channel parameters
mkdir -p "$DST/results/dvv_pool"; rsync -a --delete "$SRC/data/dvv/pool/" "$DST/results/dvv_pool/"
cp "$SRC"/figures/dvv_pool_channels.png "$SRC"/figures/dvv_pool_map.png "$DST/docs/figures/"
# instrument-cleaned per-station dv/v curves
mkdir -p "$DST/results/dvv_pool_clean"; rsync -a --delete "$SRC/data/dvv/pool_clean/" "$DST/results/dvv_pool_clean/"
cp "$SRC"/figures/dvv_pool_channels_clean.png "$SRC"/figures/sci_family_spectra_*.png "$SRC"/figures/sci_dvv_depth2_*.png "$DST/docs/figures/"
cp "$SRC"/figures/sci_dvv_source_receiver_*.png "$DST/docs/figures/"
cp "$SRC"/figures/sci_scan_quakes_*.png "$DST/docs/figures/"
cp "$SRC"/figures/sci_dvv_deep_shallow_*.png "$DST/docs/figures/"
cp "$SRC"/figures/sci_dvv_source_region_*.png "$DST/docs/figures/"
mkdir -p "$DST/results/dvv_source_region"; cp "$SRC"/data/sci/dvv_source_region/{summary.json,timefit_network.csv,timefit_reccorr.csv,family_terms_sph5.csv,family_terms_sph10.csv,family_terms_Q.json,synthetic_recovery.csv,synthetic_waveform_injection.csv,placebo_repeaters_as_sources.csv} "$DST/results/dvv_source_region/" 2>/dev/null || true
mkdir -p "$DST/results/dvv_deep_shallow"; cp "$SRC"/data/sci/dvv_deep_shallow/{summary.json,deep_estimates.csv,station_directS_coda.csv,shallow_from_directS.csv,swin_station_terms.csv,clock_steps.csv,synthetic_recovery.csv} "$SRC"/data/sci/dvv_deep_shallow/tension_*.csv "$SRC"/data/sci/dvv_deep_shallow/rep/{clusters.csv,rep_fit.csv} "$DST/results/dvv_deep_shallow/" 2>/dev/null || true
mkdir -p "$DST/results/scan_quakes"; cp "$SRC"/data/scan_quakes/summary_three_quakes.csv "$SRC"/data/scan_quakes/*_summary.json "$SRC"/data/scan_quakes/*_family_table.csv "$SRC"/data/scan_quakes/*_popeff.json "$DST/results/scan_quakes/" 2>/dev/null || true
mkdir -p "$DST/results/dvv_source_receiver"; cp "$SRC"/data/sci/dvv_source_receiver/summary.json "$SRC"/data/sci/dvv_source_receiver/{family_table_balanced,regressions_balanced,common_bounds,stress_sensitivity_bounds}.csv "$DST/results/dvv_source_receiver/" 2>/dev/null || true
mkdir -p "$DST/data/maps"; cp "$SRC"/data/maps/coast_ne10m_mtj.csv "$DST/data/maps/"; mkdir -p "$DST/docs/patches3d"; cp "$SRC"/report/patches3d/index.html "$DST/docs/patches3d/index.html"
cp "$SRC"/figures/sci_noise_dvv_jewt_*.png "$SRC"/figures/sci_noise_dvv_bands_quakes.png "$DST/docs/figures/"
mkdir -p "$DST/results/noise_dvv_jewt" "$DST/results/noise_dvv_bands_quakes"
cp "$SRC"/data/sci/noise_dvv_jewt/*.csv "$SRC"/data/sci/noise_dvv_jewt/*.json "$DST/results/noise_dvv_jewt/" 2>/dev/null || true
cp "$SRC"/data/sci/noise_dvv_bands_quakes/steps.csv "$SRC"/data/sci/noise_dvv_bands_quakes/daily.csv "$DST/results/noise_dvv_bands_quakes/" 2>/dev/null || true
cp "$SRC"/figures/sci_noise_dvv_bands_ondisk*.png "$DST/docs/figures/"
mkdir -p "$DST/results/noise_dvv_bands_ondisk"; cp "$SRC"/data/sci/noise_dvv_bands_ondisk/steps.csv "$SRC"/data/sci/noise_dvv_bands_ondisk/daily.csv "$DST/results/noise_dvv_bands_ondisk/" 2>/dev/null || true
# 2026-11-25 deep-change tests: small CSV/JSON (<2 MB, top level only) + figures
for n in noise_lp noise_lp/check2022 noise_dvv_sc_full restart_polarity restart_polarity_delay7d rf_lvz rf_timelapse eq_above extras/codaq extras/quakes2 extras/rf_aniso extras/trigger ducellier lfe_phases; do
  [ -d "$SRC/data/sci/$n" ] || continue
  mkdir -p "$DST/results/$n"
  find "$SRC/data/sci/$n" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' \) -size -2048k -exec cp {} "$DST/results/$n/" \;
done
cp "$SRC"/data/sci/depth_summary.csv "$DST/results/"
cp "$SRC"/figures/sci_depth_summary.png "$SRC"/figures/sci_noise_lp_*.png "$SRC"/figures/sci_noise_dvv_sc_full_all.png "$SRC"/figures/sci_noise_dvv_sc_5back_all.png "$SRC"/figures/sci_noise_dvv_sc_5back_m7.png "$SRC"/figures/sci_noise_dvv_sc_10back_all.png "$SRC"/figures/sci_noise_dvv_sc_10back_m7.png "$SRC"/figures/sci_noise_dvv_sc_30back_all.png "$SRC"/figures/sci_noise_dvv_sc_30back_m7.png "$SRC"/figures/sci_restart_polarity*.png \
   "$SRC"/figures/sci_rf_lvz_*.png "$SRC"/figures/sci_eq_above_*.png "$SRC"/figures/sci_lfe_phases_*.png "$SRC"/figures/sci_extras_*.png \
   "$SRC"/figures/sci_ducellier_*.png "$DST/docs/figures/" 2>/dev/null || true
echo "added deep-change tests"; du -sh "$DST" --exclude=.git
# 2026-11-25 joint 3-D inversion + attribution: small CSV/JSON and figures (no pickles)
for n in dvv_3d dvv_attr noise_lp/check2022; do
  [ -d "$SRC/data/sci/$n" ] || continue
  mkdir -p "$DST/results/$n"
  find "$SRC/data/sci/$n" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' -o -name '*.md' \) -size -5120k -exec cp {} "$DST/results/$n/" \;
done
cp "$SRC"/figures/sci_dvv_3d_*.png "$SRC"/figures/sci_dvv_attr_*.png "$DST/docs/figures/" 2>/dev/null || true
# 2026-11-25 stage 3 unified model + viewer, LFE-vs-noise, repeater tides, Ducellier tides
for n in dvv_3d/stage3 lfe_vs_noise repeater_tides; do
  [ -d "$SRC/data/sci/$n" ] || continue; mkdir -p "$DST/results/$n"
  find "$SRC/data/sci/$n" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' -o -name '*.md' \) ! -name '*_smoke*' -size -5120k -exec cp {} "$DST/results/$n/" \;
done
mkdir -p "$DST/docs/dvv_model"; cp "$SRC"/report/dvv_model/* "$DST/docs/dvv_model/"
cp "$SRC"/figures/sci_dvv_3d_s3_*.png "$SRC"/figures/sci_lfe_vs_noise_*.png "$SRC"/figures/sci_ducellier_tides_time.png "$DST/docs/figures/" 2>/dev/null || true
# 2026-11-29/30 manuscript page "Dynamics before large earthquake rupture", slip atlas, publication figures, literature notes
mkdir -p "$DST/docs/dynamics" "$DST/docs/slip_atlas" "$DST/docs/paper_figures"
rsync -a --delete "$SRC/web/dynamics/" "$DST/docs/dynamics/"
rsync -a --delete "$SRC/web/slip_atlas/" "$DST/docs/slip_atlas/"
rsync -a --delete "$SRC/figures/paper/" "$DST/docs/paper_figures/"
cp "$SRC"/papers/lit_creep_repeaters_MTJ_2026-11-29.md "$DST/docs/" 2>/dev/null || true
for n in pre2021_buildup doublet_after radiate m7_locked m7_locked_90 repeater_tides_v2; do
  [ -d "$SRC/data/sci/$n" ] || continue; mkdir -p "$DST/results/$n"
  find "$SRC/data/sci/$n" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' \) -size -2048k -exec cp {} "$DST/results/$n/" \;
done
echo "added dynamics page, atlas, paper figures"; du -sh "$DST" --exclude=.git
# 2026-11-30 .. 12-02: Ferndale 2022 work, LFE lull, repeater coda separation, tomography figures (user: 'push everything but the raw data').
# Never: waveforms (ferndale_hn), picks / hypoDD inputs (phase.pha, dt.ct, dt.cc, selected.csv), catalogue downloads, third-party model
# downloads (data/faults/ffm/shelly2024, data/velocity/furlong2024), rays / parquet / npz, the other agent's ambient-noise files.
mkdir -p "$DST/docs/plans" "$DST/docs/poster"
cp "$SRC"/plans/*.md "$DST/docs/plans/"
find "$SRC/poster" -maxdepth 1 -name '*.png' ! -name 'is_pairs*' ! -name 'sc_stations*' ! -iname '*noise*' -exec cp {} "$DST/docs/poster/" \;
find "$SRC/figures" -maxdepth 1 -name '*.png' -newermt '2026-11-30 12:00' ! -iname '*noise*' -size -8M -exec cp {} "$DST/docs/figures/" \;
for d in "$SRC"/data/sci/*/; do
  n=$(basename "$d")
  case "$n" in *noise*|ferndale_hn|ferndale_hypodd|ferndale_4d*|ferndale_ccdt*|repeaters_2008_2026|*provisional*) continue;; esac
  find "$d" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' \) -size -2048k -newermt '2026-11-30 12:00' \
       ! -iname '*pick*' ! -iname '*catalog*' ! -iname '*comcat*' ! -iname '*ncedc*' ! -iname '*phase*' ! -iname '*smoke*' \
       -exec sh -c 'mkdir -p "$0" && cp "$1" "$0/"' "$DST/results/$n" {} \;
done
# hypoDD relocations (our product), with the catalogue location columns kept (user 2026-12-02)
mkdir -p "$DST/results/ferndale_hypodd"
for r in run_main run_cc_v2_main; do cp "$SRC/data/sci/ferndale_hypodd/$r/reloc.csv" "$DST/results/ferndale_hypodd/reloc_$r.csv"; done
cp "$SRC"/data/sci/ferndale_hypodd/checks_metrics*.csv "$DST/results/ferndale_hypodd/" 2>/dev/null || true
echo "added Ferndale / lull / coda separation work"; du -sh "$DST" --exclude=.git
# dv/v curves (user 2026-12-02): per-family x channel LFE-coda dv/v curves (no per-pair files) and the 27x27 source/receiver series
mkdir -p "$DST/results/dvv_family_curves" "$DST/results/ducellier_srcrcv"
find "$SRC/data/dvv" -maxdepth 1 -name 'fam*.csv' ! -name '*pairs*' -exec cp {} "$DST/results/dvv_family_curves/" \;
for s in "$SRC"/data/sci/ducellier/srcrcv_*/; do mkdir -p "$DST/results/ducellier_srcrcv/$(basename "$s")"; find "$s" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.txt' \) -size -5120k -exec cp {} "$DST/results/ducellier_srcrcv/$(basename "$s")/" \; ; done
echo "added dv/v curves"; du -sh "$DST" --exclude=.git
# repeating-earthquake catalogue 2008-2026 with family labels (user 2026-12-02). Only events that belong to a family in at least one
# variant (non-repeating catalogue rows are not pushed); plus per-family summaries, variant definitions, station quality.
mkdir -p "$DST/results/repeaters_2008_2026"
/home/seismic/anaconda3/envs/lfe/bin/python -I - "$SRC/data/sci/repeaters_2008_2026" "$DST/results/repeaters_2008_2026" <<'PY'
import sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
C = pd.read_csv(f'{src}/clusters.csv'); V = ['fixed_90', 'fixed_95', 'legacy_90', 'legacy_95', 'all56_90', 'all56_95']
R = C[(C[V] >= 0).any(axis=1)].copy(); R.to_csv(f'{dst}/repeaters_catalog.csv', index=False)
for v in V:
    s = R[R[v] >= 0]
    s.groupby(v).agg(n_events=('EventID', 'size'), first=('Time', 'min'), last=('Time', 'max'), lat=('Latitude', 'median'),
                     lon=('Longitude', 'median'), depth_km=('depth', 'median'), mag_median=('Magnitude', 'median')).rename_axis('family') \
     .to_csv(f'{dst}/families_{v}.csv')
print(len(R), 'repeating events written')
PY
cp "$SRC"/data/sci/repeaters_2008_2026/{cluster_variants.csv,cluster_station_quality.csv,station_snr_summary.csv,pairs_by_year_region.csv} "$DST/results/repeaters_2008_2026/"
cat > "$DST/results/repeaters_2008_2026/README.md" <<'MD'
# Repeating-earthquake catalogue, Mendocino triple junction region, 2008-2026

Made by `scripts/sci_repeaters_2008_2026.py` from the NCEDC catalogue and waveforms (catalogue M >= ~1.5 events in the study region).

- `repeaters_catalog.csv`: every event that belongs to a repeating family in at least one variant. Columns: EventID (NCEDC), Time (UTC),
  Latitude, Longitude, depth (km), Magnitude (catalogue values), then the family label for each variant (-1 = not in a family in that variant).
- `families_<variant>.csv`: one row per family: number of events, first and last event time, median position and depth, median magnitude.
- `cluster_variants.csv`: counts per variant. `cluster_station_quality.csv`, `station_snr_summary.csv`: station use and SNR.
  `pairs_by_year_region.csv`: accepted pairs per year and region.

Variants (pair rule; families = connected components of accepted pairs):
- `fixed_90` (used for most analyses) / `fixed_95`: candidate pairs <= 5 km apart with |dM| <= 0.5; cross-correlation at 1-12 Hz over a
  long P-to-after-S window (lag +-1 s); fixed 2008-now station set; a station votes only if both events have the same band and SNR >= 5;
  accepted with CC >= 0.90 (0.95) on >= 2 stations and >= 50 % of eligible stations.
- `all56_90` / `all56_95`: the same with all 56 stations.
- `legacy_90` / `legacy_95`: the earlier 9-station rule without the SNR gate (kept for comparison).
MD
echo "added repeating-earthquake catalogue"
cat > "$DST/results/ferndale_hypodd/README.md" <<'MD'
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
MD
# 3-D velocity models of the Ferndale region (user 2026-12-02)
mkdir -p "$DST/results/velocity_models"
cp "$SRC/data/sci/ferndale_static3d/model.csv" "$DST/results/velocity_models/ferndale_static3d_vpvs_model.csv"
/home/seismic/anaconda3/envs/lfe/bin/python -I - "$SRC" "$DST/results/velocity_models/furlong2024_ferndale_region.csv.gz" <<'PY'
import sys, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
g = {}; s = open(f'{src}/scripts/poster_ferndale_fault_slip.py').read(); sys.argv = sys.argv[:1]; exec(s[:s.index('Ev = pd.read_csv')], g); xy = g['xy']
M = {}
for k in ('pm', 'sm', 'pc', 'sc'):
    D = pd.read_csv(f'{src}/data/velocity/furlong2024/{k}.llzv.gz', sep=r'\s+', header=None, names=['lon', 'lat', 'depth_km', 'v'])
    M[k] = D[D.lon.between(-125.5, -123.0) & D.lat.between(39.9, 41.4) & (D.depth_km <= 40)].reset_index(drop=True)
G = M['pm'][['lon', 'lat', 'depth_km']].copy(); G['x_fault_km'], G['y_fault_km'] = xy(G.lat.values, G.lon.values)
G['Vp'], G['Vs'] = M['pm'].v.values, M['sm'].v.values; G['VpVs'] = G.Vp / G.Vs
G['cov_P'], G['cov_S'] = M['pc'].v.values, M['sc'].v.values
ok = (np.minimum(G.cov_P, G.cov_S) >= 10) & G.x_fault_km.between(-40, 80) & G.y_fault_km.between(-40, 40)
ref = G[ok].groupby('depth_km')[['Vp', 'Vs', 'VpVs']].mean()
for k in ('Vp', 'Vs', 'VpVs'):
    G['d' + k + '_pct'] = 100 * (G[k] / G.depth_km.map(ref[k]) - 1)
G.round({'x_fault_km': 3, 'y_fault_km': 3, 'Vp': 4, 'Vs': 4, 'VpVs': 4, 'cov_P': 1, 'cov_S': 1, 'dVp_pct': 3, 'dVs_pct': 3, 'dVpVs_pct': 3}).to_csv(out, index=False, compression='gzip')
print(len(G), 'Furlong nodes written')
PY
cat > "$DST/results/velocity_models/README.md" <<'MD'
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
MD
cat > "$DST/results/ducellier_srcrcv/README.md" <<'MD'
# LFE-coda dv/v separated into common, source (per LFE family) and receiver (per station) terms

Made by `scripts/sci_ducellier_src_rcv_inversion.py` (drivers `run_shelly_srcrcv*.sh`): coda dv/v measured on stacks of LFEs of each of the
27 Shelly families at each station is inverted as dv/v(family, station, t) = C(t) + S_family(t) + R_station(t) (+ noise).
Folder names give the settings: G = smoothing, bins = time-bin length (days), tau = coda lapse window (s after S), align = stacks aligned
on S, nobreaks = no free steps at quakes, placebo = random-date control, mc200 = 200 Monte-Carlo noise draws.

**Main run: `srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks/`** (60-day bins, coda 3-7 s after S), used for the figures:
- `common.csv`: common term C(t) with formal, jackknife and Monte-Carlo errors (dv/v in %).
- `source_series.csv`, `receiver_series.csv`: one column per LFE family (source/deep side) or station (receiver/shallow side), dv/v in %.
- `source_terms.csv`, `receiver_terms.csv`: per family/station summaries (trend, rms, steps at the 2021 Petrolia, 2022 Ferndale and 2024 M7.0
  quakes with errors, recovery of a synthetic 0.5 % step).
- `*_steps_empirical_null.csv`, `empirical_null_summary.txt`: the same steps at random dates (null distribution) and z-values.
`srcrcv_smoketest`, `srcrcv_test3fam` are test runs. Results and their interpretation: `docs/NOTES.md`; poster figures
`docs/poster/lfe_dvv_separation.png`, `lfe_separation_method.png`.
MD
# GNSS velocity / areal-strain-rate changes after the 2021, 2022, 2024 quakes (table behind figures/gnss_rate_change_2022.png)
mkdir -p "$DST/results/gnss"; cp "$SRC/data/sci/gnss/rate_change_2022.csv" "$DST/results/gnss/" 2>/dev/null || true
# S-wave timing shift investigation (LFE stacks; borehole vs surface): tables behind poster/S_shift_borehole_surface.png
mkdir -p "$DST/results/S_shift"
mkdir -p "$DST/results/S_shift/swave_dvv"
find "$SRC/data/sci/ducellier/timelapse_Sall" -maxdepth 1 -type f -name '*.csv' ! -name 'swave_dvv_*' -size -5120k -exec cp {} "$DST/results/S_shift/" \;
find "$SRC/data/sci/ducellier/timelapse_Sall" -maxdepth 1 -type f -name 'swave_dvv_*.csv' -size -5120k -exec cp {} "$DST/results/S_shift/swave_dvv/" \;
