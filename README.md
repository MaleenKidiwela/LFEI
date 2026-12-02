# Mendocino Project: LFEs, repeating earthquakes and velocity change at the Mendocino triple junction

Code, results tables and documentation for a multi-method study of the southern end of Cascadia (Mendocino triple junction,
northern California), 2008–2026. It has three sections:

1. **dv/v of LFEs.** An 18-year seismic velocity-change (dv/v) record from the coda of the 27 low-frequency-earthquake (LFE)
   families at 22–32 km depth (~40.03–40.09°N), built on the USGS LFE catalogue v2 (Shelly, 2026,
   doi:[10.5066/P1ZVHNGV](https://doi.org/10.5066/P1ZVHNGV)), and its **separation into a common term, one term per LFE family
   (source side, deep) and one term per station (receiver side, shallow)**; the **S-wave timing-shift investigation** (borehole vs
   surface stations); plus the LFE work it rests on (locations, patch images, tides, triggering, activity changes).
2. **dv/v in Mendocino.** Region-wide velocity change from repeating earthquakes: a 2008–2026 repeating-earthquake catalogue,
   coda dv/v of repeat pairs (steps at every large quake, continuous curves), direct-wave delays and repeater slip histories.
3. **Work on the Ferndale fault.** The 2022 Mw 6.4 Ferndale sequence: hypoDD relocation of 2014–2026 seismicity on and around the
   fault (incl. the 2014 Fortuna swarm and the 2015–16 swarms), repeating families, slip and stress, Vp/Vs change over time and
   static 3-D Vp/Vs, repeater-coda dv/v near the fault, the regional tomography on the fault plane, the **PGV investigation**
   (measured shaking at the near-fault stations for the 2014, 2016 and 2022 periods), and **geodesy**: changes in GNSS velocity
   (arrows) and areal strain rate (triangles) after the 2021, 2022 and 2024 quakes, and the coseismic surface areal strain of the
   2022 M6.4 from the Shelly et al. (2024) slip models, checked against GNSS.

The lab notebook with every result, test, null test and correction is [`docs/NOTES.md`](docs/NOTES.md) (dated entries; later
entries supersede earlier ones). Analysis plans and the independent reviews of each plan and code are in [`docs/plans/`](docs/plans/).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | all analysis and figure code (Python 3.11; shell drivers) |
| `environment.yml` | conda environment (`conda env create -f environment.yml`) |
| `docs/NOTES.md` | lab notebook: methods, results, null tests, corrections |
| `docs/plans/` | analysis plans, plan reviews and code reviews |
| `docs/report.html`, `docs/figs/` | LFE summary report and its figures |
| `docs/figures/` | analysis figures (Ferndale: `fd_*`, `hdd_*`, `sci_fd_*`; LFE dv/v: `sci_dvv_*`, `lull_*`; repeaters, tides, …) |
| `docs/poster/` | poster figures (Ferndale relocation and slip history, LFE dv/v separation, …) |
| `docs/paper_figures/`, `docs/dynamics/`, `docs/slip_atlas/` | publication figures, the manuscript page "Dynamics before large earthquake rupture", repeater slip atlas (open `index.html`) |
| `docs/dvv_model/` | interactive dv/v model viewer (`index.html`) |
| `docs/patches3d/` | 3-D viewer of the LFE patch images |
| `data/stations/`, `data/locations/`, `data/families/`, `data/relocations/`, `data/patches/`, `data/maps/` | small inputs: channel inventories, LFE family locations (ours and Shelly's), split-station halves, patch tensors and sharpened patch images, coastline |
| `results/<analysis>/` | small result tables (CSV/JSON) from each analysis, named as the `data/sci/<analysis>/` folder of the script that made them |
| `results/dvv_family_curves/` | LFE-coda dv/v curve for every family × channel (`fam<FF>_<NET.STA.LOC.CHA>[_variant].csv`) |
| `results/dvv_pool/`, `results/dvv_pool_clean/` | LFE-coda dv/v per station channel, all families pooled; `_clean` = instrument problems removed, channels split at sensor reinstalls (use these) |
| `results/repeaters_2008_2026/` | **repeating-earthquake catalogue 2008–2026** with family labels for each variant (`repeaters_catalog.csv`), one table of families per variant (`families_fixed_90.csv` etc.), variant definitions (see its README) |
| `results/ducellier_srcrcv/` | **LFE dv/v separation**: 27 × 27 inversion of LFE-coda dv/v into a common term, one term per LFE family (source side) and one per station (receiver side); main run `srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks/` (`common.csv`, `source_series.csv`, `receiver_series.csv`, step tables and random-date nulls; see its README). Earlier joint separation: `results/dvv_source_receiver/`. Poster figures: `docs/poster/lfe_dvv_separation.png`, `lfe_separation_method.png` |
| `results/S_shift/` | **S-wave timing shifts** of the LFE stacks (S-window cross-correlation of 60-day stacks with the all-time stack): `diffs.csv` (station-group differences per family and bin, drift-corrected `lag_dc`), `drift.csv` (station timing drifts), 2016 tests, S−P short-period tables, per-station S-window dv/v series in `swave_dvv/`; poster `docs/poster/S_shift_borehole_surface.png` (`scripts/poster_S_shift.py`, `sci_Stiming_shortperiod.py`) |
| `results/ferndale_hypodd/` | hypoDD relocations of the Ferndale-area catalogue: `reloc_run_main.csv` (catalogue differential times), `reloc_run_cc_v2_main.csv` (catalogue + waveform cross-correlation; reference), with the catalogue locations alongside, plus check metrics |
| `results/pgv_2014/`, `pgv_2016/`, `pgv_2022/` | **PGV investigation**: measured peak ground velocity (`pgv_measured.csv`; larger horizontal, response removed; upper/lower bounds for low SNR / clipping) at the stations near the Fortuna swarm and Ferndale fault for every local/regional event and large teleseism (`scripts/sci_pgv_2014.py --ep`); figures `docs/figures/pgv_timeseries_*.png`, `fortuna2014_pgv_vs_dvv.png` |
| `results/gnss/` | GNSS: `rate_change_2022.csv` = change of each station's east/north velocity (mm/yr) and each triangle's areal strain rate (nstrain/yr) after the 2021 M6.2, 2022 M6.4 and 2024 M7.0, vs 2009–2021, with random-window 1σ (figure `docs/figures/gnss_rate_change_2022.png`); earlier GNSS summaries `q*_summary.json` |
| `results/ferndale_stress/coseismic_areal_2022.csv` | coseismic surface areal strain of the 2022 M6.4 at the dv/v stations and GNSS triangles from both Shelly et al. (2024) slip models, with the GNSS check (figure `docs/figures/coseismic_areal_2022.png`) |
| `results/velocity_models/` | 3-D velocity volumes of the Ferndale region: subset of the Furlong et al. (2024) Vp/Vs model with fault coordinates and anomalies, and our static 3-D Vp, Vp/Vs inversion around the fault (see its README) |
| `results/ferndale_*` | Ferndale results: stress (`_stress`), Vp/Vs time-lapse (`_vpvs_cc`, `_vpvs_ts`, `_vpvs_rep`), static 3-D Vp/Vs (`_static3d`), southern clusters (`_south`), repeater coda source/station separation (`_coda_srcrcv`) |
| `tools/spotl/LFE_INSTALL.txt` | how SPOTL (ocean-tide loading) was built |

## Not included

Raw data are never pushed: waveforms (broadband, borehole, strong motion), phase picks and hypoDD inputs (`phase.pha`, `dt.ct`,
`dt.cc`), catalogue downloads, station-list downloads, third-party models (velocity models, slip models, slab models), large
intermediate data (HDF5 waveform sets, ray tables, parquet/npz measurement tables; tens of GB), logs and papers. Download routes
are below. The ambient-noise dv/v work in this project belongs to a separate effort and is only partly mirrored here.

## External data needed to reproduce

- LFE catalogue: Shelly (2026), USGS data release, doi:10.5066/P1ZVHNGV.
- Earthquake catalogues and picks: NCEDC (double-difference catalogue, phase picks) and USGS ComCat.
- Waveforms: NCEDC (NC, BK, NP strong motion) and EarthScope/IRIS (PB boreholes, strainmeters) FDSN services. EarthScope access
  uses a token read at runtime from `~/.earthscope/token` (never stored in code).
- 3-D velocity model: Furlong et al. (2024, Tectonics); data release Benz (2024), doi:10.5066/P14QGYIY.
- 2022 Ferndale slip models: Shelly et al. (2024, Science Advances) supplementary finite-fault models.
- Software: hypoDD 2.1b (Waldhauser; github.com/fwaldhauser/HypoDD, with larger array limits), PyKonal (eikonal ray tracing),
  cutde (triangular dislocations), SPOTL 3.3.0.2 (Agnew) with OSU usawest + TPXO7.2.
- GNSS: Nevada Geodetic Laboratory daily tenv3 series. Rain: NOAA GHCN daily (Eureka).
- Slab models (figures): McCrory et al. (2012), Slab2 (Hayes et al., 2018), Bloch et al. (2023).

## Pipelines

**1. dv/v of LFEs** (see the script docstrings for arguments):
1. Waveforms and datasets: `download_windows.py`, `build_all_families.py`.
2. Templates and absolute locations: `templates.py`, `traveltimes_3d.py`, `locate_family.py`.
3. Relative relocation and patch images: `relocate_relative.py`, `run_split_reloc.sh`, `patch_tensors.py`, `sci_patch_images.py`.
4. LFE-coda dv/v: `dvv_family.py` (stacks of 50 isolated LFEs, stretching about S), `dvv_cwire.py` (inversion with breaks at
   quakes), `dvv_cwire_pool.py` / `dvv_cwire_pool_clean.py` (per station channel); source/receiver separation in
   `sci_dvv_source_receiver.py` and the 27 × 27 scripts; lull tests `sci_lull_*.py`.
5. Science analyses `sci_*.py` (tides, triggering, quake response, interaction, geodesy, source and path).

**2. dv/v in Mendocino (repeating earthquakes)**: `sci_repeaters_2008_2026.py` (catalogue; families `fixed_90`: pairs ≤ 5 km apart, |ΔM| ≤ 0.5,
1–12 Hz cross-correlation ≥ 0.90 on ≥ 2 and ≥ 50 % of eligible stations, families = connected components; `fixed_95` the same at
0.95), slip histories (`poster_ferndale_fault_slip.py` and the slip-history scripts), delays and 4-D tests (`sci_repeater_delays.py`,
`sci_repeater_4d*.py`), coda dv/v (`sci_repeater_coda_joint.py`, `sci_steps_allquakes.py`), tides (`sci_repeater_tides_v2.py`).

**3. Ferndale fault**:
1. Relocation: `hdd_select.py` → `hdd_inputs.py` → `sci_fd_ccdt.py` (waveform cross-correlation differential times, incl.
   strong motion via `sci_fd_hn.py`) → `hdd_run.py` (hypoDD) → `hdd_checks.py`.
2. Slip and stress: `sci_fd_stress.py`, `sci_fd_stress_post.py` (Shelly et al. 2024 slip, cutde, ΔCFS).
3. Vp/Vs over time: `sci_fd4d_rays.py` (PyKonal rays in the Furlong model), `sci_fd_pair_timelapse.py`, `sci_fd_vpvs_timeseries.py`,
   repeater S−P tests `sci_fd_vpvs_rep.py`, `sci_fd_vpvs_timesplit.py`, `sci_fd_vpvs_afterslip.py`, `sci_fd_vpvs_straddle.py`.
4. Static Vp/Vs: `sci_fd_static3d.py`, `sci_fd_eastend.py`.
5. Repeater coda source/station separation: `sci_fd_coda_srcrcv.py`, `sci_fd_coda_srcrcv_longterm.py`.
6. PGV: `sci_pgv_2014.py --ep 2014|2016|2022` (event selection, waveforms, measured PGV), `fig_fortuna2014_pgv.py`, `fig_fortuna2014_pgv_vs_dvv.py`.
7. Geodesy: `sci_gnss.py` (download, common-mode removal), `sci_gnss_areal_strain.py` (triangle areal strain), `fig_gnss_rate_change_2022.py`
   (velocity and areal-strain-rate change after the 2021/2022/2024 quakes, random-window null), `sci_coseismic_areal_2022.py`
   (coseismic areal strain from the Shelly slip models with cutde, compared with GNSS triangles), `fig_areal_strain_2014.py`.
8. Figures: `fig_fd_*.py`, `fig_hdd_*.py`, `poster_ferndale_*.py`; tomography sections `fig_fd_tomo_sections.py`,
   `fig_fd_tomo_faultplane.py`, `fig_hdd_time_windows_tomo.py`.

Most scripts take stage or option arguments; paths are relative to the project root.

## Main results

Details, uncertainties, null tests and corrections are in `docs/NOTES.md`. Only results that passed an independent review are listed.

**1. dv/v of LFEs**
- Of 13 M ≥ 5.5 quakes within 200 km since 2008, only the 2024 Mw 7.0 silenced all 27 families (7–25 days); it is the only one that
  lowered pore pressure at the LFEs.
- Tides strongly modulate LFEs; right-lateral slip on the 293°/40° plane; μ′ ≈ 0.09, aσ ≈ 0.6 kPa.
- Patches are resolved (~560 × 350 m, elongated along strike) with no shape change across the M7.0.
- LFE-coda dv/v: robust annual cycle; quake drops; a lasting decrease since 2021 in the shallow crust under the stations.
- LFE dv/v separation (common / per-family / per-station): the quake drops and the decline sit in the common and station (shallow)
  terms; the per-family (deep, source-side) terms show no common change at any quake or with the 2016–19 activity lull; at the M7.0 a
  few families step (5 of 25 beyond 2σ of their random-date nulls, ~1 expected), with mixed signs.
- S-wave timing: at the 2022 M6.4 the S arrival at the borehole (PB) stations moved earlier relative to the catalogue by 3.3 ± 0.5 ms
  while the surface groups stayed flat; the M7.0 and 2021 steps are not robust across station groups. S timing alone cannot say
  whether the borehole paths changed or the catalogue times moved with an equal surface change.

**2. dv/v in Mendocino**
- Repeater coda (2–4 Hz, 652 families): a region-wide slowdown at the 2024 Mw 7.0 of −0.042 ± 0.014 % (outside all 119 random-date
  null steps), recovering over about a year; no robust step at the other large quakes since 2010.

**3. Ferndale fault**
- hypoDD (cross-correlation, 1,162 events): the aftershocks define a vertical plane (dip 87–90°, strike ~72°) only ~0.6 km thick;
  the 2014 Fortuna swarm lies on the same plane at the ENE end of the 2022 slip; the 2015–16 and other "interseismic clusters" lie
  ~4 km south of it; seismicity stops at ~27 km.
- Repeaters: no repeating earthquakes on the rupture plane 2008–2022; after the M6.4 new families appear along the whole rupture
  (afterslip). The Fortuna patch repeated in 2014 bursts and again from the M6.4 on.
- Stress: the aftershocks do not preferentially occupy areas of Coulomb stress increase; the on-plane pattern depends on how the slip
  model is registered in depth.
- Velocity change: repeater S−P times shorten by 1.5 ± 0.5 ms per decade of time after the M6.4 (2.8σ): a velocity drop at the
  quake that recovers over years, following time since the M6.4 rather than local afterslip. No Vp/Vs step across the M6.4 along rays
  through the rupture (+0.07 ± 0.25 %); repeater coda shows no extra slowing near the on-fault families at the M7.0
  (+0.011 ± 0.009 %).
- Static Vp/Vs: source region 1.755; the slip area equals its surroundings; a robust low Vp/Vs (1.73, −3 %) at 22–28 km in the west.
- Southern clusters: two resolved planes conjugate to the regional N–S compression; active since ~2015.

First looks, not yet independently reviewed:
- PGV: the 2014 M6.8 shook the Fortuna-area stations at 0.5–2.3 cm/s and the 2015 M5.7 up to 3 cm/s; the swarm quakes themselves
  < ~0.1 cm/s. At the M6.8 all stations slowed (−0.01 to −0.15 %) with no dependence on their PGV (single windows, no null test yet).
- GNSS: from Dec 2022 to Dec 2024 all 13 stations near Ferndale moved faster west than in 2009–2021 (−1.1 to −2.5 mm/yr, largest
  nearest the M6.4, fading by ~60–110 km); after the M7.0, north-east motion and strong areal contraction in the triangles around
  P159–P161 (up to −243 nstrain/yr). Long-lived postseismic motion or reduced interface coupling; not yet separated.
- Coseismic areal strain of the M6.4: a four-lobed pattern (±1000–3000 nstrain within ~10 km of the fault). GNSS triangles without P161
  roughly follow it; the three triangles with P161 do not (Shelly et al.'s unexplained P161 offset). Station-level values depend on the
  slip model except near KCT.

## Licence

MIT (see `LICENSE`).
