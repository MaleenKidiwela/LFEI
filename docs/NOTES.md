# LFE Lab Notebook

## Project overview
- Goal: using Shelly's USGS LFE catalog for the southern edge of Cascadia near the Mendocino triple junction (27 families, ~40.03-40.09N, -123.53 to -123.71, 22-29 km depth), start with the most active family (then the other 26 if it works):
  1. Download waveforms of every repeat at every nearby station.
  2. Histogram of repeats through time.
  3. Locate the family with the most up-to-date 3D velocity model.
  4. Relative (HypoDD-style) relocation of each event within the family through time.
  5. REDPy/CWIRE-style coda-wave dv/v through time per station.
- A Fable agent is used for methods advice when needed.
- Project root: /home/seismic/LFE. Python env: conda `lfe` at /home/seismic/anaconda3/envs/lfe (do not use base; its h5py is broken).

## Current status / next steps
- Status (2026-11-22 22:45): all 27 family pipelines and the seven science investigations are complete. Report v9 published (same URL, https://claude.ai/artifact/Vrvac77ndqzBi6v1hDdVcU) with a "What we learned" synthesis at the top:
  - New: only the M7 lowered pore pressure at the LFE fault (undrained dp) and only it silenced the system; frictional state unchanged (tidal sensitivity, sizes, no healing; moment repaid in 60-90 d; sigma_eff >~6 kPa, rough); resolved small patches ~560x350 m along strike in Shelly's plane; inter-family coupling (~9x at 10 min, stronger along strike) and inward sweeps at 80-100 km/d, unchanged by the M7; an annual LFE-rate cycle of 5-7% peaking Aug-Sep, in phase with dv/v; the 18-yr LFE-coda dv/v record (annual cycle, shaking-scaled coseismic drops, non-healing decline since 2021).
  - Confirms: M7 cessation (Shelly & Materna 2026); NNE-dipping ~45 deg plane; strong linear tidal modulation (Shelly et al. 2026).
  - Not supported: healing; source migration at the M7/since 2020 and inter-family migration >1 m/yr; a deep velocity change (only the early-coda 60-d transient remains, 2.5 sigma, confounded); in-patch fronts (overlap pull ~50 m), tidal location shifts, a propagating restart; remote triggering (needs a waveform check; SUPERSEDED 2026-11-23: waveform check supports it, tentative).
- Round 4 done (2026-11-23): GNSS, patch images, SPOTL tides + poroelastic test, source spectra, SWS, dv/v instrument check. Inter-family spectral ratios DONE 2026-11-23 (scripts/sci_family_spectra.py). DV/V decline depth test DONE 2026-11-23 (top few hundred metres best supported; km-scale disfavoured, not excluded). Matched-filter scan around Petrolia/Ferndale/M7 DONE 2026-11-23 ~17:00 (data/scan_quakes/; only the M7 is a robust multi-day cessation; Petrolia/Ferndale 1-2 d dips are partly detection loss and within LFE burstiness; Ferndale 30-d halving = storm/aftershock detection loss; see "Findings: quake matched-filter scans"). (source-receiver dv/v separation DONE 2026-11-23: family source terms null, deep common term bounded only). Deep vs shallow dv/v separation DONE 2026-11-23: deep crust unchanged to ~+/-0.02%, changes are receiver-side upper crust. [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] Source-region dv/v from S-P times DONE 2026-11-24: within 10 km of the LFEs within ~+/-0.3% (95%), no Vp/Vs change. Full-record SC noise dv/v for 26 other stations DONE 2026-11-25 (data/sci/noise_dvv_sc_full/). On-disk band noise dv/v for ~38 stations DONE 2026-11-24 (data/sci/noise_dvv_bands_ondisk/). JEWT ambient-noise dv/v (full record, 2-day M7 stacks) and multi-station band noise dv/v around the three quakes DONE 2026-11-24. Report v30 published; GitHub synced (commit 9891578; superseded below: report v39, commit d1ff4b7). Running (2026-11-25/26): Ducellier & Creager main-band LFE Phase 2 scan (restarted 2026-11-25 17:06 with 12 workers; ETA ~06:30 Nov 26, supersedes earlier ETAs; log logs/sci_ducellier_scan.log); main-band LFEs and tremor are NOT coupled to the Shelly families (Phase 1 comparison done). Long-period inter-station noise dv/v DONE 2026-11-25 (no deep change; see its own section). Full-record SC noise dv/v (27 stations, 5 bands) DONE 2026-11-25. Running: Ducellier Phase 2 scan. Depth summary built (21 observables); report v39 published; GitHub synced (commit d1ff4b7). Joint 3-D / multi-dataset dv/v inversion DONE 2026-11-25 16:30 (see its PRODUCTION RESULTS section: no deep change detected; travel-time 2-sigma detectability ~0.2-1% depending on target; -0.1% deep change not testable; shallow-only model fits all data). Attribution (sci_dvv_attr_*) production DONE 2026-11-25 ~16:50 (see its section; report v43, GitHub 100de3e). Ducellier Phase 2 scan running (ETA ~Nov 26 evening). Stage 3 unified dv/v model DONE 2026-11-25 ~19:10 (see its PRODUCTION RESULTS section; viewer https://claude.ai/artifact/8HoEvd1EbyHGZ7r6xkit15; report v45, GitHub d46d1ba).
- Blocked on user: the Science supplement (tidal-stress method) -> papers/ (Lu, Ide & Ren 2026 GRL received and read 2026-11-23 10:20) (Shelly et al. 2026 Science main text received and read 2026-11-23) (Shelly & Materna 2026 GRL received and read 2026-11-23; strike 293/dip 40 confirmed by it). (SPOTL install and heavy compute were authorised 2026-11-23.)
- Open items: waveform check of remote-triggering detections; full texts of Shelly & Materna and Lu et al. if the user provides PDFs; a tidal-stress model (pygtide/SPOTL not installed) for Coulomb-phase interpretation; a three-way station split for patch breathing; the early-coda transient vs source-location test.
- Resolved: injection under-recovery (~70%) explained (lapse/frequency-dependent recovery: late coda and 4-8 Hz recover only 33-47% vs 70-78% for early coda and 2-4 Hz); optional: correct step amplitudes by band-specific recovery factors.
- Plan (2026-11-23 ~07:50): the user authorised everything ("do what you have to progress", "ok on everything"), including installing SPOTL and the heavy template-matching compute. The machine is shared with another account (~45 cores busy); the user is fine with us using it. Six investigations launched (each will be logged when reviewed):
  1. Shear-wave splitting through time (scripts/sci_sws.py, data/sci/sws/).
  2. Source spectra / corner frequency through time and across the quakes (scripts/sci_source_spectra.py, data/sci/source_spectra/).
  3. GNSS: slow slip vs LFE activity, M7 postseismic at LFE depth, velocity changes after 2021 (scripts/sci_gnss.py, data/sci/gnss/).
  4. Sharper patch images: AxB-consistent subset, deconvolution, synthetic recovery tests (scripts/sci_patch_images.py, data/sci/patch_images/).
  5. SPOTL ocean-tide loading at LFE depth, then refit tidal slip sense, mu' and a*sigma. SPOTL is installed in tools/spotl (scripts/sci_tidal_ocean_spotl.py, data/sci/tidal_spotl/).
  6. Our own matched-filter scan, all families, around Petrolia and Ferndale (and the M7): real rate change vs detection loss (data/scan_quakes/).
- Planned sequence: (1) alignment QC, (2) master stack + 1D/3D location vs Shelly, (3) sub-stack relocation on fixed station subset, (4) dv/v null tests, (5) scale to 27 families.

---

# Log (all entries 2026-11-21)

## Data
- 2026-11-21 Disk: /home 1.6T, 344G free (shared). Group drives /data/wsd01-04, /data/whd01-02 are nearly full and belong to other users.
- 2026-11-21 v1 catalog: Shelly (2025) doi 10.5066/P1TCKK7G, ScienceBase 68278bb3d4be02693eeab6f4.
  - 61,441 detections, 27 families, 2018-01-01 to 2024-11-30; threshold 9xMAD, meancc>=0.12.
  - Location: data/shelly2025_MTJ_v1/ (CSV + FGDC XML), MD5 verified.
  - CSV header starts with '%'. `nchan` = number of channels with data (non-zero CC), NOT stations that detected the event. ID suffix s/ss/zs = stacking iterations; use `idnum` (1-27).
- 2026-11-21 v2 catalog: Shelly (2026) doi 10.5066/P1ZVHNGV, ScienceBase 6a5543551ba49b1af2fad2f4.
  - 217,710 detections, 2008-01-01 to 2026-06-30; extra stacking iteration, more stations in templates (previously location-only), 8xMAD, meancc>=0.11.
  - Location: data/shelly2026_MTJ_v2/, MD5 verified. Column names differ (hr, min, sec, cc/thr, NSta).
  - Neither catalog nor paper lists stations per detection.
- 2026-11-21 Papers: Shelly et al. 2025 GRL e2025GL116116; Shelly & Materna 2026 GRL e2026GL126322 (LFE cessation 7-25 days after Dec 5 2024 Mw7.0 Mendocino; uses v2; stations from NC, BK, PB via NCEDC and EarthScope).
  - Fig 1 labels BK.GHOP, BK.BLAS, BK.PRDS, BK.JEWT, BK.SPRL, NC.KCPC.
  - Shelly locates families with a 1D model (Yoon & Shelly 2024) + hypoDD with nearby seismicity.

## Stations
- 2026-11-21 Federated FDSN station search within ~100 km: 119 real stations (synthetic SY.* excluded). Only temporary network was 1Z (2 nodes, <1 day, Jul 2022, ~90 km) - irrelevant. 8 PB boreholes (sensor depth 139-592 m). Files in data/stations/.
- 2026-11-21 NCEDC station service needs full ISO timestamps (YYYY-MM-DDTHH:MM:SS); IRIS fedcatalog needs net=*.
- 2026-11-21 Paper restricts to NC/BK/PB. Re-queried 2008-2026 channel epochs and modeled daily channel count vs radius against v2 daily max nchan: 60-65 km best; at 65 km predicted count never below observed.
  - Candidate list: data/stations/candidate_channels_65km_2008_2026.csv (48 stations, 353 channel epochs).
  - Exact Shelly station list not recoverable from counts; a superset is fine since we measure per-station detection ourselves.
- 2026-11-21 v2 nchan steps (mostly +/-3 = one 3-component station) match station dates (e.g., BK.BRIC start 2019-02-28). 2008 is sparse (median nchan 18 vs 40 later); channels rise 40 to 64 from 2017 to 2025.

## Catalog merge & v1/v2 comparison
- 2026-11-21 Per-family constant time offset v1-v2 from -1.08 s (fam 27) to +1.13 s (fam 9), IQR ~0.01 s (template start shifts when stations are added). Saved: data/merged/family_time_offsets_v1_minus_v2.csv.
- 2026-11-21 ~17% of v1 events assigned to a different neighbouring family in v2; ~18% of v1 have no v2 counterpart (weak, median cc/thr 1.18 vs 1.45). v1-only events look real: 75% within 5 min of a v2 detection (random: 5%).
- 2026-11-21 Merged catalog: data/merged/LFEcat_MTJ_merged_v1v2.csv, 228,990 events (both 49,862; v2_only 167,848; v1_only 11,280; 299 v1-only dropped as <4 s duplicates; 10,298 reassigned flagged). Script: scripts/merge_v1_v2.py.
- 2026-11-21 Over 2018-01..2024-11 v2 has 82,562 vs v1 61,441 (+34%), but 2024 v2 < v1 (12,649 vs 13,299); families 3 and 14 slightly fewer in v2.
- 2026-11-21 v2 activity: some family active on 97% of days; families active 20-61% of days; bursts of 1-4 events; longest quiet gaps of most families fall in 2008 (station sparsity); family 12's longest gap starts 2024-12-03 (M7 cessation).

## Waveform download
- 2026-11-21 Sources: local PNWstore (ROVER index /data/wsd01/PNWstore_sqlite/{year}.sqlite; files on pnwstore1 via /auto/pnwstore1-wdXX/...) has PB boreholes 2008-2022 only, no NC/BK, index ends 2023. NCEDC serves NC, BK and PB anonymously; EarthScope also anonymous for public PB.
- 2026-11-21 An EarthScope token exists at ~/.earthscope/token; it is not needed (all data used is anonymous).
- 2026-11-21 Env `lfe`: obspy 1.5.2, h5py 3.16, numpy 2.4.6, pandas 3.1.1, scipy, matplotlib, pyarrow, pykonal 0.4.1, pyproj 3.7.2.
- 2026-11-21 Pilot week 2022-10-01..07: PB from PNWstore and NC/BK from NCEDC work. Genuine gaps: BK.HALS and BK.PRDS no data at NCEDC that week; PB.B933 seismometer offline (strain only); NC.KCO EHZ missing. Family-27 pilot stacks: PB boreholes SNR 3-8 with 72 events.
- 2026-11-21 Window design: -15 s to +45 s around catalog time (P/S to 65 km + coda for dv/v); one instrument per station per day (HH>BH>EH>SH>EP>DP); overlapping windows merged; raw miniSEED per day/station + _log.json.
- 2026-11-21 Family chosen: 23 (most active in merged catalog, 26,121; in v2 24,718 vs family 27 24,968 - essentially tied). Kept 23 since download was already running; can also do 27.
- 2026-11-21 Full family-23 download running (started ~21:24 PST, 4 workers, ~2 s/day effective, ~2 h, 3848 days, ~7,750 windows) -> data/waveforms/fam23_raw/, log logs/download_fam23.log.
- 2026-11-21 scripts/availability_and_histogram.py -> data/waveforms/fam23_availability.parquet and figures/fam23_repeats_through_time.png (v2 only by default; date-axis bug in heatmap fixed).
- 2026-11-21 ISSUE: download rate dropped to ~5 s/day effective with 4 workers as channel count grew (~460 days in ~40 min). FIX: restarted with 8 workers (script resumes, skipping days with _log.json). Part-1 log saved as logs/download_fam23_part1.log.
- 2026-11-21 Note: `pkill -f` with a pattern matching the shell's own command line killed the calling shell (exit 144); harmless, but use pgrep/kill PID instead.
- 2026-11-21 Download resumed (8 workers) at ~2010-08.
- 2026-11-21 16 workers gave no speedup (~23 days/min vs ~20 with 8): NCEDC per-request latency (~6-15 s per window request) is the bottleneck. Reverted to 8 workers to be polite. ~2,900 days remaining at ~22:05 PST, so ~2-2.5 h. Earlier logs appended to logs/download_fam23_part1.log.
- 2026-11-21 Gotcha: `pkill -f`/`pgrep -f` patterns also match the calling bash shell's own command line (killed the shell, exit 144). Use `ps -eo pid,cmd | grep "[s]cripts/download_windows"` (bracket trick) to get PIDs.
- 2026-11-21 Download progress: ~1,790/3,848 days at 22:38 PST (~25 days/min, ETA ~midnight); waveforms 5.9 GB so far; /home 334 GB free.
- 2026-11-22 Download COMPLETE ~00:18 PST: all 3,848 family-23 day dirs, 0 errors; raw event miniSEED 3.7 GB (data/waveforms/fam23_raw). Full pipeline (`run_family.sh 23`) started 00:18 (log logs/run_family23_full.log).
- 2026-11-22 Continuous download for silent-period scan started 00:18: 2024-11-10 to 2025-01-10, 2,356 station-days -> data/continuous (log logs/download_continuous.log). Disk: /home 326 GB free; project 14 GB, expected ~40-45 GB total.
- 2026-11-22 Continuous download DONE 00:34 PST (16 min): 2,032 station-days with data, 324 with none (stations not operating), 0 errors; 62 days (2024-11-10..2025-01-10), 33 GB in data/continuous. NCEDC serves day-long requests much faster than many short windows.
- 2026-11-22 Silent-period scan started (~00:40): scan_matched_filter.py over 2024-11-10..2025-01-10 with era templates, 12 procs -> data/scan/, log logs/scan_fam23_silent.log.
- 2026-11-22 Combined download of all other families (v2 catalog only, family 23 excluded): windows -15..+45 s, windows <300 s apart merged (--gap 300: 40,303 windows vs 59,878 unmerged, ~2,000 h of data, ~40 GB expected), 8 workers -> data/waveforms/allfam_raw/YYYY/YYYY-MM-DD/, log logs/download_allfam.log (+ _part1). Rate ~14 days/min -> ~7-10 h for 6,570 days.
- 2026-11-22 Fix: download_windows.py PNWstore reader read each day file once per window; now reads once and slices all windows (byte-identical output verified on 2008-10-06; 23 s vs 50 s for that day). Added --gap and --exclude-family. Restart is safe (days with _log.json skipped).
- 2026-11-22 Combined all-family (non-23) v2 download finished 09:12 PST: 6,568 days, 31 GB in data/waveforms/allfam_raw. Tail (Aug 2025-Jun 2026) sped up with 2 extra processes (chunk9: 2025-12-01..2026-03-14, chunk10: 2026-03-15..2026-06-30).
- 2026-11-22 Issue: 2 days (2019-09-05, 2019-09-08) failed with obspy "Can not merge traces ... differing sampling rates (100.0, 99.99999237)" for PB.B933/B934 EH*. Fix: download_windows.py now snaps sampling rates within 1e-4 relative of an integer to the integer before merge; both days re-downloaded OK (51/54 channels).
- 2026-11-22 Families 27 and 8 started at 09:12 via run_all_families.sh (NPAR=2, PROCS=12); order: 27 8 19 6 22 18 21 20 1 24 14 25 12 15 7 17 2 10 13 16 26 5 4 3 9 11.

## Velocity model & travel times
- 2026-11-21 Model: Furlong et al. 2024 Tectonics; data release Benz 2024 doi 10.5066/P14QGYIY (ScienceBase 65d78013d34ec3e1801d7ec8). P and S models + ray coverage (pm/sm/pc/sc.llzv.gz) in data/velocity/furlong2024/.
  - Regular grid in transverse Mercator (lon_0 -122.7, lat_0 40.4, km): 3 x 3 x 0.5 km, 120x174x150 nodes, z -3.75..70.75 km. Starting model vel_p.1d with Vs = Vp/1.78.
- 2026-11-21 At family 23: Vp 7.27 km/s at 27 km (fast; consistent with captured Pioneer fragment); P ray coverage >1000 km/cell; S coverage weak (20-35 km/cell), Vp/Vs ~1.76-1.78 ~ starting value, so the S model is essentially Vp/1.78 (caveat).
- 2026-11-21 scripts/traveltimes_3d.py: PyKonal point-source eikonal, 0.5 km grid, +/-80 km, z -2..45 km; station z = -elev + sensor depth; saves sub-volume +/-15 km, z 12-42 km around family in data/velocity/tt_3d/{NET.STA}.npz + grid.json. 3D run done for all 48 stations in 5.4 min (16 procs).
- 2026-11-21 1D baseline (Furlong vel_p.1d) to follow; Yoon & Shelly 1D not available locally.
- 2026-11-21 1D baseline travel times done (Furlong starting model vel_p.1d, Vs=Vp/1.78), same grid/script -> data/velocity/tt_1d/ (48 stations). Logs: logs/tt_3d.log, logs/tt_1d.log.
- 2026-11-21 Sanity check, travel times from Shelly's family-23 centroid (27 km), 3D / 1D:
  - BK.JEWT: P 5.19/4.97 s, S 9.24/8.85 s
  - NC.KMR: P 6.31/6.06 s, S 11.22/10.79 s
  - BK.BRIC: P 7.09/6.93 s, S 12.57/12.33 s
  - PB.B934: P 6.38/6.42 s, S 11.30/11.44 s
  - PB.B046 (64 km): P 11.98/12.07 s, S 21.20/21.49 s
  - 3D-1D differences up to ~0.4 s in S, so model choice matters at the ~1 km level. S-P (3D) is 4.0 s at JEWT to 9.2 s at B046.
## Findings: master stacks (test subset 2008 to mid-2010, ~2,000 events/channel, family 23)
- 2026-11-21 Master stacks SNR 25-100 at most channels; clear S on all stations, P visible on several verticals (NC.KMR, NC.KIP, NC.KCR, PB.B049, PB.B046). Figure: figures/fam23_master_stacks_test.png.
- 2026-11-21 Observed S arrivals are systematically later than 3D-predicted from Shelly's centroid when anchored as "catalog time = first-station S - 1 s": ~1.5 s late at nearest stations, growing to ~3 s at ~60 km. Moveout is larger than predicted (location and/or velocity difference; origin time is a free parameter in the location anyway). To be resolved by location.
- 2026-11-21 Problem channels: NC.KPP..SHZ and NC.KCPB..HHN/HHE dominated by monochromatic noise (KPP's anomalously high median CC 0.32 comes from this); NC.KBS..SHZ stack SNR 2 (likely dead/problem in 2008-2010). Exclude/flag these.
- 2026-11-21 Preliminary location (test-subset 2008 to mid-2010 templates; to be redone with full dataset, which adds BK broadbands and newer NC 3-component stations):
  - 3D (Furlong): 40.055N, -123.544W, 25.5 km; 1.05 km from Shelly centroid, dz -1.5 km; bootstrap sd ~0.95/0.66 km horizontal, 1.6 km depth; 10 S + 9 P picks; L1 misfit 0.14 s; origin ~ catalog time - 8.46 s.
  - 1D baseline: 40.041N, -123.561W, 27.0 km; 1.44 km from Shelly; sd ~0.85/1.14 km, 1.8 km depth; L1 0.13 s.
  - Both pass the <=2 km agreement criterion. Depth poorly resolved (misfit valley elongated in depth).
  - Vp/Vs scan (S travel times scaled by f=1.00-1.12): prefers f=1.00 (3D) and 1.02 (1D), weakly constrained with only 10 S picks.
- 2026-11-21 Relative relocation (test subset 2008 to mid-2010):
  - Bins (15 x 150 events): centroid stable to +/-~35 m, bootstrap sd 30-50 m.
  - Events: 644 of 2,282 (28%) pass (>=6 sta, CC>=0.5, gap<180 deg); median sd ~0.4 km horizontal, ~0.8 km depth; IQR of offsets +/-~250 m (consistent with Fable estimate 200-500 m).
  - CAVEAT: CC>=0.5 vs master selects events near the master, so true spread is under-estimated (selection bias).
- 2026-11-21 Yearly lag QC (integer-sample version): all lags 0 at 0.02 s resolution for 2008-2010; no gross timing problems. Re-run with sub-sample lags on full data.
- 2026-11-21 dv/v test (100-event bins, only 8 bins in subset):
  - Best channels PB.B047, PB.B049, PB.B933, PB.B935 (master SNR>=15); coda only 3-5 s after S (weak LFE coda; caveat).
  - Bin-to-bin dv/v scatter 0.02-0.04% (coda) vs 0.24-0.6% on the pre-event-noise control; synthetic -0.10% recovered as -0.098 to -0.102%.
- 2026-11-21 Isolation counts (family 23, v2, all-family catalog): +/-5 s 21,951; +/-10 s 11,944; +/-15 s 7,939 (32%); +/-20 s 5,987; +/-30 s 4,091; about 40 bins of 200 at +/-15 s.
- 2026-11-21 Validation with earthquakes (scripts/validate_location_eq.py): 31 NCSN events M>=1.5, 2012-2026, inside the location sub-volume (data/validation/ncsn_events_box.txt); NCSN picks fetched as QuakeML with arrivals (cached data/validation/quakeml/); relocated with our grids (L1, free origin; P sigma 0.05 s, S sigma 0.10 s).
  - 3D: 26 events off grid edge; horizontal offset vs NCSN median 1.75 km; depth systematically DEEPER than NCSN by median +2.54 km (IQR 2.24-3.68); origin -0.35 s; L1 0.085 s.
  - 1D (Furlong vel_p.1d): 24 events; dh median 0.91 km; dz median +3.80 km (IQR 3.47-5.35); L1 0.111 s.
  - Interpretation: 3D fits earthquake picks better (lower L1), so 3D is primary. Both models put events deeper than NCSN (NCSN uses a 1D model + its own station corrections); absolute depth is the least certain quantity and this cannot show which is biased.
  - Station residuals (candidate statics; data/validation/station_residuals_{3d,1d}.csv): 3D P medians mostly within +/-0.13 s (largest BK.HAYF +0.22, BK.GHOP +0.13, PB.B047 +0.11); S up to ~+0.3 s (BK.BRIC, BK.GHOP, NC.KTJ, PB.B047), PB.B934 S -0.18.
- 2026-11-21 Location with statics (test subset; locate_family.py gained --statics, subtracting median earthquake residuals with >=5 picks):
  - 3D + statics: 40.055N, -123.556W, 28.0 km; 0.14 km from Shelly centroid, dz +1.0 km; sd 0.87/0.77 km horizontal, 2.0 km depth; s_scale 1.02; L1 0.17 s.
  - 1D + statics: 40.046N, -123.555W, 27.5 km; 0.87 km from Shelly; sd 1.5/1.6 km horizontal, 3.0 km depth.
## Findings: end-to-end PARTIAL run, family 23 (download at ~mid-2014; 22:18-22:28 PST)
All stages ran without error. Preliminary; to be superseded by the full run.
- 2026-11-21 Histogram figures/fam23_repeats_through_time.png: 24,718 v2 repeats, 2008-02..2026-06; typically 80-180/month; 2008 low (network); 2018-2021 ~50-100/month; late-2021-2022 150-220/month; dips Jan 2023 and Dec 2024.
- 2026-11-21 Activity around mainshocks (v2):
  - M7.0 Mendocino 2024-12-05: last LFE 16 h before, next 10.3 days after; ~11-day gap is the longest in 2009-2026 (99th pct gap 2.9 d); sporadic singles until full resumption ~23 days after (19 LFEs on 2024-12-28); 63 LFEs in 30 d after vs 115 before. Consistent with Shelly & Materna 2026 (eastern families off longest, ~25 d).
  - M6.4 Ferndale 2022-12-20: first LFE 3.5 d after (within normal); 30-d count 67 vs 119 before (suppressed ~1 month).
  - M6.1 Petrolia 2021-12-20: first LFE 3.4 d after, but none ~2 d before either; 149 vs 188; no clear shutdown.
- 2026-11-21 Location (partial, 3D + statics): 40.050N, -123.555W, depth 31.0 km; 0.37 km horizontal from Shelly; sd 0.73/0.65 km horizontal, 1.5 km depth; 10 S + 13 P. Depth unstable across subsets (25.5-31 km); depth is the weak direction.
- 2026-11-21 Relocation bins (59 x 150 events, 2008-2014): centroid stable within +/-~30 m (sd ~20 m); possible ~30 m shallower depth 2012-2013 (marginal).
- 2026-11-21 Relocation events: 3,489 of 8,801 (40%) relocated; median sd ~0.42 km horizontal, ~0.75 km depth; best 1,569 (sd<0.5 km horizontal, <1 km depth) form an elongated ~1 km WNW-ESE cloud aligned with Shelly et al. 2026 fault strike 293 deg, independent of any assumed geometry. figures/fam23_relocations_3d.png.
- 2026-11-21 dv/v (40 bins defined; 15 with data through 2014; 200 isolated events each): 17 channels pass (master SNR>=15), mostly PB boreholes + NC.KMR, NC.KMPB; coda 3-10 s (longest at PB boreholes); bin scatter 0.012-0.06% vs noise-window control 0.34-0.63%; synthetic -0.10% recovered as -0.099..-0.100% on all channels.
- 2026-11-21 Station detections (partial data, 2008 to mid-2014): events have data at median 21 stations but are individually detected (1% FAR) at a median of only 1 station. Best stations detect 16-19% of repeats (NC.KMR 17.5 km, PB.B049, PB.B047, NC.KMPB, PB.B935); most others 2-8%. Individual LFEs are mostly below single-station detectability; Shelly's network-summed CC detects them; stacks are required for location/relocation/dv/v.
- 2026-11-21 Fixed-station (core set) bin relocation: 51 of 59 bins; spread +/-30 m E, +/-19 m N, +/-22 m depth; same small 2012-2013 shallowing (~-14 to -28 m) as the all-station run, so no evidence of network-change artifacts through 2014.
- 2026-11-21 dv/v sub-bands and split halves (partial data 2008 to mid-2014): 4-8 Hz much noisier (coda CC ~0.6, scatter ~0.25%) than 2-8 Hz; LFE energy is mostly below ~5 Hz. Split halves: all-pairs inversion becomes unstable with half-size bins (std up to ~0.1%) while the vs-reference series stays robust (~0.02%).
- 2026-11-21 Network-average dv/v (17 channels: NC.KMPB.HHE, NC.KMR.HHZ, PB.B045, B046, B047, B049, B932, B933, B935 components): within +/-0.018% over 2008-2014, per-bin errors 0.004-0.01%; direct-S dt within +/-5 ms (no clock problems). Preliminary (partial data).
## Findings: silent-period tooling tests (family 23)
- 2026-11-21 Continuous test day 2022-10-03 (data/continuous_test/, 394 MB for 25 stations/day, so ~24 GB for 60 days): scan with partial-run templates recovered 9 of 28 catalog family-23 LFEs; 9 of 10 positive detections were family-23 catalog events (90% precision); 0 matches to other families. Recall limited by templates lacking 2022 stations (partial run); full-run/era templates should improve.
- 2026-11-21 silent_period.py dry run with fake mainshock 2012-01-01 (partial data): group mean relative amplitudes 1.12/1.05/1.03 +/- 0.03, so ~3% precision (a >=10% healing signal would be clear). (3) only 2 P vs 41 S shifts pass quality, so Vp/Vs may be S-only/P-bound. (5) SH/SV and P/S per station with bootstrap errors.
## Findings: full family-23 dataset (2026-11-22)
- 2026-11-22 Histogram (figures/fam23_repeats_through_time.png): 24,718 events, 48 stations; median 21 stations/event; 100% of events have >=5 stations. Stations/event ~13 (2008), ~21 (2010-2019), ~35-38 (2025). Coverage dips in 2015 (NC outages) and late 2020-2021 (retirement of NC KKP/KBS/KPP/KCS before replacements). BK.JEWT (1 km) only from Aug 2023.
- 2026-11-22 Templates: 123 channels; 100 with master SNR >=20; best NC.KMPB.HHE 291, PB.B047.EH2 237, PB.B935.EH2 232, NC.KMR.HHE 226, NC.KMPB.HHZ 208, PB.B049.EH1 206, PB.B933.EH1 205. SNR<5 (effectively unusable): NC.KCO.EHZ, NC.KBS.SHZ, NC.KTJ.01.EHZ, BK.BJES.00.HHN, NC.KPP.EHZ, NC.KCR.02.EHZ, BK.BRIC.00.HHE, NC.KKP.EHZ, NC.KCS.EHZ, NC.KSM.02.EHZ.
- 2026-11-22 Yearly timing QC (sub-sample): 925 yearly stacks with CC>=0.5; only 4 with |lag|>=30 ms: NC.KCO.EHZ 2022 (-0.30 s, at lag limit; low-SNR channel), NC.KPP.SHZ 2008 (+34 ms; hum), PB.B045.EH1 2009 (-0.148 s) and 2010 (-0.145 s). No clock problems network-wide.
- 2026-11-22 Era-matched templates for silent-period scan: `templates.py --tmin 2024-09-01 --tmax 2024-12-05T18:44` -> data/templates/fam23_templates_era2024.h5: 89 channels, 77 with SNR>=10, ~435 events each; best BK.GHOP.HHN 62, NC.KMPB.HHE 44, BK.GHOP.HHE 42, BK.RVIT.HHN 40, NC.KLR.01.EHZ 39, NC.KMR.HHE 37.
- 2026-11-22 FINAL family-23 location (full data, 3D Furlong + earthquake statics): 40.050N, -123.561W, depth 30.5 km; 0.59 km horizontal from Shelly centroid; dz +3.5 km; 28 S + 28 P picks; bootstrap sd 0.66/0.49 km horizontal, 1.14 km depth; s_scale 1.02; L1 misfit 0.225 s; origin = catalog time - 8.88 s.
  - Depth likely biased deep by ~2.5 km given the earthquake validation (our 3D locations deeper than NCSN by median 2.5 km), so ~28 km; depth uncertainty is model-dependent (2-3 km).
- 2026-11-22 PIPELINE: `run_family.sh 23` completed 01:10:58 PST (all stages).
- 2026-11-22 Station detections (full): data at median 20 stations/event, individually detected (1% FAR) at median 1. Best: BK.GHOP 22% (41 km), NC.KMR 20%, BK.HALS 19%, PB.B049 18%, PB.B047 18%, NC.KMPB 18%, BK.JEWT 15% (1 km).
- 2026-11-22 Relative relocation (full): 164 bins x 150 events (2008-2026); 14,355 of 24,718 events relocated (58%); 8,636 with sd<0.5 km horizontal and <1 km depth.
  - Bin centroid std 25 m E, 15 m N, 23 m Z (median sd 17/12/21 m).
  - Fixed-station (CORE 15 stations) run: 163 bins, correlation with all-station track r = 0.88 (E), 0.87 (N), 0.84 (Z), so centroid wander is mostly real, not a network artifact.
  - Period means (all/core): 2008-2019 N +10/+10 m, Z -4/-4; 2020-2022 N +16/+13, Z -17/-10; 2023-2026 N -1/+3, Z -18/-29 m: slow ~15-25 m shallowing since ~2020 (~2% of patch; likely centroid shifting up-dip).
  - Centroid changes at mainshocks (4 bins after - 4 before), core stations: Petrolia dE +14+/-15, dN -3+/-14, dZ +17+/-21 m; Ferndale -8+/-16, +0+/-10, -1+/-19; M7 -18+/-24, +5+/-9, -19+/-16. No significant jump at any mainshock (the all-station M7 dN -13+/-6 m did not survive the fixed-station test).
  - Event cloud: 2008-2016 events form a tight ~1 km WNW-ESE patch; later events more diffuse (likely changing station geometry).
- 2026-11-22 dv/v coarse (200 isolated +/-15 s events/bin, 40 bins, 28 channels): within +/-0.02%; apparent -0.038% drop across M7 (Sep 2024 +0.020+/-0.009 to Feb 2025 -0.018+/-0.008), but consecutive non-earthquake bins swing similarly and look seasonal.
- 2026-11-22 dv/v fine bins: dvv_family.py --iso 5 --nbin 150 (21,951 isolated events, 147 bins) + odd/even; scripts/dvv_fit.py: network average over fixed channel list (mean coda CC>=0.7, noise >=5x coda scatter) with split-half errors from the SAME channels; WLSQ fit offset + trend + annual + steps; bootstrap.
  - RESULT (14 channels, 145 bins 2008-11..2026-06, median err 0.015%, reduced chi2 1.4): annual amplitude 0.0076% (cos term 3.3 sigma), fastest ~day 215 (early Aug), slowest ~early Feb (wet-season groundwater signature); trend -0.001%/yr (1.9 sigma).
  - Steps: Petrolia +0.0099+/-0.0064% (1.6 sigma), Ferndale +0.0013+/-0.006% (0.2 sigma), M7 -0.0066+/-0.0054% (1.2 sigma). NO significant coseismic dv/v at any mainshock; 2-sigma bound <~0.015-0.02%. Coarse-bin fit also null.
  - Figures: figures/fam23_dvv_fit_iso5_n150.png, figures/fam23_dvv_network.png.
- 2026-11-22 dv/v post-M7 transient check (fine bins):
  - Visual: 4-5 fine bins right after the M7 (Jan-Mar 2025) at about -0.025 to -0.04%, below the step fit and below the same season in other years, recovering by mid-2025.
  - Transient test (deseasoned model + exponential-recovery term per mainshock, tau grid 20-365 d or permanent step; null = trend+annual, chi2 202.9 for 145 bins, reduced chi2 ~1.4): M7 best tau 60 d, amplitude -0.061 +/- 0.022% (-2.8 sigma), delta chi2 = 11 vs null (tau chosen from grid, so look-elsewhere inflates significance). Petrolia best = permanent step +0.0097 +/- 0.0043% (+2.2 sigma, delta chi2 7.0; sign unexpected); Ferndale step +0.0056 +/- 0.0041% (1.4 sigma).
  - Empirical test: deseasoned residual of the 3 bins within 100 d after M7 (2025-01-03..03-06) = -0.0226%; same calendar window in 16 other years: mean -0.0002%, sd 0.0139%, min -0.0312% (2012); z = -1.6, 1 of 16 years lower.
  - VERDICT: possible transient post-M7 velocity drop of a few hundredths of a percent recovering over ~2 months; 2-3 sigma model-dependent, within interannual variability empirically, so suggestive, not established. Best test: the other 26 families (same stations, independent sources; a real medium change must appear in all simultaneously).
- 2026-11-22 Silent period (ideas 1, 3, 5): silent_period.py on full data + CONTROL (fake split 2024-08-19, late 2024-10-20; tag _control).
  - (1) Matched-filter amplitudes: pre 1.161+/-0.038, restart 0.997+/-0.023, late 0.929+/-0.021 (ratio 0.86; control ratio 1.00). First 25 restart events 1.20x pre (95% CI 0.96-1.44) vs control first 25 0.81x (0.66-0.97), so +/-20% swings occur by chance; first 50: 1.08 (0.93-1.25); first 100: 0.96. Shape-independent check (group-mean S energy minus noise energy, 2-8 Hz horizontals): restart/pre 1.12 (CI 0.98-1.37), late 0.89 (0.76-1.07); control 1.14 (0.59-1.36); the 14% matched-filter decrease is NOT confirmed (likely slight waveform-shape change or noise). CONCLUSION: no robust amplitude change; no healing signal, no robust decrease.
  - (3) 101 of 168 shifts pass (S 88, P 13); d(tS-tP) restart vs pre at 6 stations: GHOP +12.9, SPRL +10.8, USAL +12.7, KMR +10.5, HUNT -4.1, B049 -5.0 ms; mean +6.3+/-3.5 ms vs control -2.6+/-2.6 ms (~2 sigma). No significant Vp/Vs change (bound ~0.3%); if anything opposite sign to the pore-pressure-drop prediction.
  - (5) SH/SV and P/S: real M7 3 of 25 stations |z|>2 (SH/SV), 3 of 20 (P/S); control 4 of 26 and 4 of 21, consistent with natural variability. No rake/mechanism change. Large changes at BK.BRIC (SH/SV 3.64 to 1.55; HHE flagged low quality), BK.BJES, BK.HALS likely instrument issues.
- 2026-11-22 Idea 6 (reverse motion) scan results (era templates, 73 channels; output data/scan/fam23_scan_all.csv):
  - Pre-M7 (Nov 10-Dec 5, 25.8 d): 103 catalog f23 events, 95 scan positives (65 catalog f23, 3 other fam, 27 new), recall 63%; 41 negatives (10 at f23 events = misclassified, 5 at other fam, 26 isolated). False-reversal fraction among catalog-matched 0.133; isolated reversed ~1.0/day ~ new positives (27), i.e. symmetric noise false alarms at the 8xMAD threshold.
  - Silence (Dec 5-28, 22.2 d): 26 catalog (from Dec 16), 26 positives (14 catalog, 2 other, 10 new), recall 54%; 19 negatives (1 at f23 event, 18 isolated ~0.8/day, all cc/thr 1.00-1.08, |meancc| 0.09-0.12), same as noise rate.
  - Dec 5-16 (before first catalog LFE): only 4 positives, all at threshold, so the family is truly quiet, not just below catalog threshold. Restart bursts Dec 23 strong (up to 2.5x threshold).
  - Clusters of reversed candidates on Dec 21 (5) and Dec 27 (3) being checked (per-channel coherence + NCSN earthquakes; scripts/check_reversed.py, running).
  - Post (Dec 28-Jan 10): 72 catalog, 51 positives, recall 49%, 32 negatives (19 at f23 events, 13 isolated).
- 2026-11-22 Idea 6 verdict (scripts/check_reversed.py -> data/scan/fam23_coherence_check.csv): per-channel CC at each detection (era templates, +/-0.1 s lag).
  - Group means (frac channels with detection's sign / median |CC| / frac |CC|>0.2): real catalog LFEs (ref, n=25) 0.78 / 0.34 / 0.66; pre-M7 isolated reversed = noise ref (n=26) 0.69 / 0.26 / 0.50; pre-M7 new positives (n=27) 0.63 / 0.24 / 0.41; SILENCE isolated reversed (n=18) 0.65 / 0.22 / 0.40; silence new positives (n=10) 0.64 / 0.25 / 0.43. No silence candidate reaches real-LFE coherence (max 0.73 / 0.28).
  - NCSN catalog: 3,653 events within 1.4 deg in Nov 10-Jan 10 (M7 aftershocks); several candidates follow M1.1-3.5 earthquakes by 37-114 s (incl. Dec 21 and Dec 27 clusters).
  - VERDICT: NO evidence of reverse (left-lateral) slip during the post-M7 silence. Reversed detections occur at the noise rate (0.8/d vs 1.0/d pre-M7) with noise-like coherence; clusters coincide with aftershock activity; new positive detections before Dec 16 are also noise-like, so the family is genuinely silent (not just sub-threshold) until 2024-12-16.
  - Note: frac_same_sign >0.5 even for noise because max-over-lag selection biases sign.
- 2026-11-22 Fixed-station relocation of INDIVIDUAL events (family 23), user request:
  - Run: `scripts/relocate_relative.py --mode events --stations <15 core: PB.B045,B046,B047,B049,B932,B933,B934,B935, NC.KMR,KMPB,KBN,KFP,KIP,KCR,KSM> --minsta 5 --tag _core` -> data/relocations/fam23_events_3d_core.csv (4 min). Log logs/fam23_reloc_events_core.log.
  - 8,652 events relocated, 3,830 well constrained (sd<0.5 km horizontal, <1 km depth), vs all-station run 14,355 / 8,636.
  - Agreement with all-station run (3,555 events well constrained in both): r = 0.88 E, 0.83 N, 0.86 Z. 3,949 of 8,495 common events have identical solutions (their CC>=0.5 observations come only from core stations anyway).
  - Yearly medians agree within a few tens of m 2008-2024; core run drifts ~-50 m north after the M7 (2025-26) while the all-station run does not.
  - Quake step test (median after - before, well-constrained events, vs null of the same statistic at weekly random dates 2009-2025): core run gave apparent Ferndale E +98 m (+/-1 yr, p=0.03) and M7 N -55 m (+/-1 yr, p=0.01); all-station run: nothing (all p>=0.29).
  - Availability around quakes (the 'fixed' network is not fixed in practice): Ferndale: KMPB 97%->36%, B047 46%->99%, KSM 0->28%; M7: KBN 60%->100%, KCR 98->68%, KSM 85->52%, KMR 98->83%. With ~8 stations/event, dropping one station shifts event solutions.
  - Test: reran with only stations up on both sides of each quake: M7 set (11 sta: 8 PB + KMPB, KFP, KIP; tag _m7set, 1,401 relocated) and Ferndale set (9 sta: B046, B049, B932, B934, B935, KMR, KFP, KIP, KCR; tag _fernset, 3,106 relocated). M7 +/-1 yr: N -3 m (p=0.89), E -60 (p=0.43), Z -89 (p=0.20); Ferndale +/-1 yr: E +43 (p=0.70), N -49 (p=0.33), Z -100 (p=0.15). Apparent steps vanish, so they were station-availability artefacts.
  - VERDICT: individual-event fixed-station relocation confirms the bin result: no resolvable source shift at any of the three quakes. Individual-event precision ~50-150 m (null sd of 1-yr medians 25-70 m), so the bin stacks (+5+/-9 m at M7) remain the tightest constraint.
- 2026-11-22 Quakes considered: ComCat lists 13 M>=5.5 within 200 km of the family cluster (40.06, -123.625), 2008-2026 (data/catalogs/comcat_M5.5_200km_2008_2026.csv). The pipeline uses only 3: 2021-12-20 Petrolia (labelled M6.1; ComCat says Mw6.2), 2022-12-20 M6.4 Ferndale, 2024-12-05 M7.0.
- 2026-11-22 Catalog-only response of all 27 families to all 13 quakes (scripts/quake_response_catalog.py -> data/reports/quake_response_catalog.csv): all-family 30-d count vs preceding-year rate, with a 3000-random-date null.
  - M7: ratio 0.45 (p<0.001); 24/27 families have a top-10 gap since 2009 spanning it; the all-family gap spanning it is 3.63 d (random-date max 4.34 d, 99th percentile 1.7 d).
  - 2022 M6.4 Ferndale: 0.52 (p=0.001), but no long gaps (all-family gap 0.27 d).
  - 2010 M6.5 Eureka (112 km): 0.63 (p=0.015).
  - 2014 M6.8 (154 km): 0.81, and 6 families with a top-10 gap.
  - 2021 Petrolia: 1.32 (p=0.07 for an increase).
  - All the others: 0.73-1.12.
  - Caveat: post-quake rate decreases could be detection loss from aftershock noise raising the matched-filter threshold. Shelly's catalog can't tell these apart; our own reverse/normal scan is only done around the M7.
- 2026-11-22 Fable review of CWIRE 1.0.0 source (file:line refs verified in cwire/inversion.py):
  - CWIRE pairs: all pairs within a family, body-wave CC>0.7, events more than 1800 s apart.
  - Alignment and coda: aligned on P (lag from a window at P-0.25 s); coda window from S+0.25 s, 14 s long; 0.5-15 Hz.
  - Pair measurement: stretch with a free lag (objective 1 - max-over-lag CC); +/-2% coarse search, then 0.04% steps, then a spline minimum; kept only if CC improves.
  - Inversion: pairs with post-stretch CC>0.65, unweighted; evenly spaced control points (default 0.5 h), event times linearly interpolated between control points; 1st- and 2nd-difference regularization 0.5/0.5*lambda, lambda grid 5000..0.5.
  - CORRECTION to the earlier note (max curvature): lambda is chosen as the point farthest from the chord in linear (roughness, chi2) space, NOT maximum curvature.
  - The "mean" row actually uses values 0..n-1 (sum j*m_j = 0), so the absolute level is arbitrary; no breaks at earthquakes; StdErr = residual scatter per segment; one inversion per station/channel, with all families pooled.
  - KEY ISSUE with OUR method: stretch_cc has no free shift and stretches about origin time. A timing error delta maps to dv/v ~ delta/t_lapse; 5 ms at about 15 s ~ 0.03%, the size of the family-23 transient. Catalog-time jitter from network changes could do this.
  - Recommendation (hybrid): stacks of 50 isolated LFEs (25 in the 6 months after each quake), stamped with the mean member time; align on direct S, then stretch relative to S; upsample to 200 Hz; pairs within ~2 yr plus each stack vs reference; CWIRE design matrix with 30-d control points (10 d after quakes), 1st+2nd-difference rows with breaks at the quakes, lambda by leave-channels-out CV; joint inversion over channels and also over all 27 families (pairs only within a family).
  - Test steps/transient by fitting the parametric model directly to the pair data, not to the smoothed curve. Errors: block bootstrap over stacks/bursts, odd/even split, channel/family jackknife. Optional cross-check by calling cwire.velocity.measure_velocity and cwire.inversion.invertvelocity as a library (pass n_proc explicitly, numpy<2).
- 2026-11-22 ~15:00 Family-23 CWIRE-style dv/v validation:
  - Injection of -0.05% after the M7 recovered -0.035% (~70%), transient unchanged, so steps are underestimated by ~30%.
  - Odd/even halves: annual cycle reproduces (0.031%/0.028%, day 252/239); M7 step reproduces (-0.040+/-0.014 / -0.037+/-0.017); the 60-d transient does NOT (-0.077+/-0.040 / -0.045+/-0.050 vs -0.153 with all events).
  - Station subsets: PB borehole: no quake steps (M7 -0.002+/-0.017); annual 0.022%; transient -0.079+/-0.043. BK surface: steps Petrolia -0.080+/-0.027, Ferndale -0.088+/-0.029, M7 -0.106+/-0.025; annual 0.065%. NC: 4 channels. Interpretation: the quake steps and most of the annual cycle are near-surface (receiver side).
  - Noise-window control: no channel passes QC (as expected); the run crashed on empty input; this needs a guard.
  - User pushback: results were being framed too negatively. The signals are real: an 18-yr annual cycle at 5.9 sigma, coseismic drops with recovery, depth information from borehole vs surface. Possible larger annual amplitude after 2022 is still to test.
- 2026-11-22 ~15:00 M7 relocation with the availability-matched station set (M7SET) vs core, depth step (negative = shallower): fam23 -21+/-17 vs -28+/-15; fam8 -8+/-9 vs -13+/-7; fam1 -22+/-3 vs -20+/-7 (only 2-3 bins per side). fam27 and fam24: M7SET relocated 0 bins (cause to investigate). The shallowing is NOT removed by availability matching; <=2 sigma each; to be combined across families.

- 2026-11-22 ~16:20 All 27 family pipelines complete (family 22 last, 16:10). CWIRE-style dv/v measured for all families via scripts/run_dvv_cwire_all.sh. Small families: 9 has only 1 channel passing; 11 has 8; 4 has 17; mark as "not measurable" per family.
- 2026-11-22 Pooled CWIRE-style dv/v (scripts/dvv_cwire_pool.py): CWIRE layout, one curve per station-channel pooling all families (pairs within family, a per-family reference offset, lambda by leave-families-out CV, block bootstrap over family-stacks). 27 families, 77 channels, 1.91M rows. Outputs data/dvv/pool/, figures/dvv_pool_map.png, figures/dvv_pool_channels.png.
  - Results (inverse-variance means over channels; errors inflated by sqrt(chi2r)):
    - Surface BK/NC, 36 ch: Petrolia -0.033+/-0.008, Ferndale -0.037+/-0.007, M7 -0.065+/-0.011 (5.8 sigma), 60-d M7 transient -0.110+/-0.017 (6.6 sigma), annual median 0.042%, peak ~day 250.
    - Borehole PB, 22 ch: Petrolia -0.011+/-0.005, Ferndale -0.018+/-0.007, M7 -0.016+/-0.005 (3.3 sigma), transient -0.056+/-0.021 (2.7 sigma), annual 0.018%, peak ~day 258.
  - CORRECTION to the earlier family-23-only conclusions: with all families pooled, the borehole channels DO show significant (smaller) drops and a post-M7 transient. The changes are depth-dependent (surface ~3-4x borehole), not purely near-surface. The post-M7 transient IS significant in the pooled data (it was not robust in family-23 odd/even halves alone).
  - Largest M7 drops: BK.BRIC -0.17 (7 sigma), BK.SPRL -0.15, BK.BJES -0.12, NC.KMPB -0.09. Stations SPRL/USAL/HALS have identical Petrolia and Ferndale steps (their data start after 2021, so collinear); ignore those.
- 2026-11-22 Source-size test (Shelly & Materna hypothesis): error-corrected relocation spread is ~0 (patches unresolved below ~0.1-0.2 km), so there is no size measure from relocations. M7 gap vs apparent size/lon/depth/n: no correlation (p>0.2, n=21). Gap length also depends on background rate; a waveform-based size proxy (duration/corner frequency) is TODO.
- 2026-11-22 ~16:50 Per-family report published as a private artifact: https://claude.ai/artifact/Vrvac77ndqzBi6v1hDdVcU (built by scripts/build_report_html.py into report/index.html plus report/figs/*.jpg, 58 figures, 7.3 MB). To update, rerun the script and republish the same file path.
- 2026-11-22 family_report.py has a new cwire() section: all / PB / BKNC channels; "measurable" needs >=5 channels. All 27 reports regenerated; only failure is family 9's old binned dv/v (empty). summarize_families.py now includes the CWIRE combined tests, the 13-quake activity table and the pooled per-station table; the M7 figure uses the CWIRE transient.
- 2026-11-22 Cross-family combined (inverse-variance over 26 families; CAVEAT: families share stations, so errors are not independent and sigma is overstated):
  - CWIRE all channels: Petrolia -0.013+/-0.004, Ferndale -0.037+/-0.004, M7 -0.041+/-0.004, 60-d transient -0.129+/-0.017.
  - Borehole: Ferndale -0.019+/-0.005, M7 -0.015+/-0.005, transient -0.047+/-0.022. Surface: M7 -0.048+/-0.005, transient -0.129+/-0.020.
  - Relocation: M7 dz -6.8+/-3.0 m over 18 families; depth trend since 2020 -2.6+/-0.8 m/yr (chi2r 3.5).
  - Old binned dv/v method: trend -0.0008%/yr (6.6 sigma), absent in CWIRE (likely drift of the old reference-based method).
- 2026-11-22 Silent-period summaries (medians over families): silence window 26.5 d (to 10th event); reversed detections 0.53/d in silence vs 0.85/d before (noise floor); scan recovers 68% of pre-M7 catalog events. Restart amplitude (first 25 after silence / pre) median 1.08 for M7 vs 0.74 for the control. Possible healing hint, not yet examined.
- 2026-11-22 ~17:15 First AxB split-station relocation result (scripts/run_split_reloc.sh, station_split_AB.json; azimuth-interleaved halves of 16 stations; events good in both halves: fam23 669, fam27 187, fam8 1045):
  - Real spread is detected mainly E-W / along Shelly strike 293 deg: true std along-strike 211 m (fam23), 197 m (fam27, near null 141), 160 m (fam8); shuffled-null std 95/141/78 m.
  - Normal-to-plane spread ~0 for fams 27 and 8 (planar, consistent with Shelly's plane); 151 m for fam23.
  - Error per half: ~200 m horizontal, 450-670 m vertical.
  - Implication: the patches ARE resolved, ~0.5-0.7 km long (+/-2 sigma) along strike and thin across. This revises the earlier "unresolved" statement (error-corrected spread ~0 below ~0.1-0.2 km), which was based on formal errors.
- 2026-11-22 ~17:40 Burst cascades (scripts/burst_cascades.py; Fable idea 1; catalog only):
  - Method: family bursts = events with gaps <=2 h, onset = first event; network episodes = onsets clustered with gaps <=6 h, keeping episodes with >=6 families; per episode, a robust fit of onset time to family E/N position gives a slowness vector, speed and azimuth; null = permute family positions within the episode (200x).
  - Outputs: data/cascades/episodes.csv, figures/burst_cascades.png.
  - Results: 78,113 family bursts; 4,117 episodes; 1,296 (31%) show significant spatial ordering (p<0.05; 5% expected), so bursts do propagate across the array. Median apparent speed 34 km/day (IQR 17-113).
  - Direction: no preference (45% eastward / 55% westward; 49/51 N/S). The apparent N-S axial concentration (R2=0.31) is a geometry artefact: the array is 15.5 km E-W x 5.5 km N-S, and the N-S slowness is noisier (median |s| 0.46 vs 0.24 h/km).
  - Episodes most often start at the array ends (fam 8 west 13%, fam 27 east 13%, fam 23 11%), but those are also the most active families; needs normalising by burst rate.
  - Speeds 2 yr before/after quakes: M7 46->52, Petrolia 44->34, Ferndale 33->49 km/day; no clear change.
  - TODO: rate-normalised leader statistics; lag vs r and r^2 (front vs diffusion); depth-level lead/lag; Fable's +/-30 d time-shuffle null.
- 2026-11-22 ~17:40 Split-station AxB relocations extended to all 27 families: station_split_AB.json now covers all of them (stations with >=5 bin observations, interleaved by azimuth). Three parallel chains of scripts/run_split_reloc.sh are running (logs/run_split_reloc_{1,15,13}.log); the first batch (6, 19) is still running.
- 2026-11-22 ~18:00 Cascade follow-up checks (scripts/burst_cascades_checks.py -> data/cascades/checks.json):
  - (d) Time-shuffle null (each family's onsets shifted by a random +/-30 d, which preserves rates; 3 realisations): 3.5%, 4.1%, 4.5% of episodes significant vs 30.8% real. Propagation is robust and not an artefact of the rate structure.
  - (a) Leader statistics normalised by participation (expected leads if the leader were random among each episode's participants): edge families lead 2-3x their share (fam 8 2.9, 27 2.8, 23 2.3, 26 2.2, 11 2.2); central families rarely lead (0.2-0.5: 1, 24, 25, 15, 17, 20). Correlation of leader ratio with |E position| r=+0.81; with signed E r=-0.16. Episodes start at BOTH ends of the 15.5 km array and sweep inward, i.e. slip fronts likely enter the LFE array from outside on either side.
  - (b) Onset lag vs distance from the leader (significant episodes, lags <6 h): median lag rises from ~0.5-0.6 h at 0-4 km to ~4.7-4.9 h at 14-18 km (~0.3 h/km). A linear front fits better than diffusion (RSS 43.1k vs 51.9k); LSQ front speed ~97 km/day (~80 km/day from the binned medians); the diffusion fit would give D ~260 km^2/day.
  - (c) Depth levels (<28 km vs >=28 km families): no lead/lag (median deep-shallow onset +0.05 h; 51% positive; n=1220).
- 2026-11-22 ~18:30 AxB split-station relocations done for all 27 families (scripts/run_split_reloc.sh; data/relocations/fam{F}_events_3d_half{A,B}.csv). New scripts/patch_tensors.py -> data/patches/patch_tensors.csv, data/patches/memory.csv, figures/patch_tensors.png.
  1. True patch geometry (AxB covariance; resolved = largest eigenvalue > 95th percentile of the shuffled-pairing null):
     - 11 of 27 families resolved: 1, 6, 8, 12, 15, 16, 18, 20, 21, 23, 24. Families 12, 16 and 21 only barely; the rest have too few events good in both halves (57-200) for a tight null.
     - Resolved patches: 5-95% length L1 median 563 m (range ~425-823 m; fam 23 699 m, fam 20 823 m), width L2 median 347 m.
     - Long-axis azimuth: axial mean 88 deg (~E-W), R=0.50; ~25 deg off Shelly's strike of 293/113 deg.
     - Plane normals/dips are unstable family to family (smallest axis ~0), so per-family planes cannot test Shelly's 40 deg dip yet.
     - Error per half: ~190-260 m horizontal, ~450-670 m vertical.
  2. M7 cessation vs patch size (Shelly & Materna hypothesis), n=11 resolved, Spearman: gap vs L1 r=-0.26 (p=0.43); rate-normalised gap vs L1 r=+0.05 (p=0.89); t10 vs L1 r=-0.22 (p=0.52); gap vs area r=+0.02 (p=0.96). No support for size control, but the size range is narrow and n is small.
  3. Consecutive-event spatial memory, rho_k = <dA_i.dB_{i+k}>/tr(C): all gaps, k=1: +0.04+/-0.04 (no avoidance/stress shadow detected); k=2 -0.06+/-0.04 and k=3 -0.08+/-0.04 (weak, <2 sigma). By gap at k=1: <1 min +0.155+/-0.059 (2.6 sigma; events within a minute re-occur at the same spot, i.e. a burst sub-region); >1 d -0.03+/-0.06.
  4. M7 restart location (first 20 relocated events after the M7 vs long-term centroid, Shelly frame, 24 families): along strike -4+/-11 m (12/24 positive); down-dip +26+/-11 m (2.4 sigma; 15/24 positive, sign-test p=0.31). Weak hint that restarts were slightly down-dip. Caveats: SNR-position bias (restart amplitudes ~1.08x) and post-M7 network changes.
- 2026-11-22 ~18:45 Report republished as version 3 at the same URL (https://claude.ai/artifact/Vrvac77ndqzBi6v1hDdVcU). Adds a "Patch physics (in progress)" section built by scripts/build_report_html.py from data/patches/patch_tensors.csv and data/cascades/checks.json: finding cards (patch size, Shelly & Materna size test, spatial memory, M7 restart location, burst cascades), figures patch_tensors.png and burst_cascades.png, and a per-family patch table.
- 2026-11-22 ~19:00 Pooled fault-plane geometry (ad-hoc analysis in the session; inputs data/locations/fam*_3d.json, data/families/shelly_family_locations.csv, AxB relocations of the 11 resolved families):
  - Plane through the 27 family centroids (z = a + bE + cN; 500 bootstraps over families): ours (3D): dip 45 deg (68% 38-52) toward 28 deg, residual 1.53 km; Shelly's locations: dip 46 deg (68% 44-49) toward 24 deg, residual 0.66 km. Both match Shelly's NE-dipping zone (strike 293, dip 40 NE, dip direction 23).
  - Pooled within-patch AxB covariance (sum over resolved families): eigen std 151/112/71 m vs shuffled null 49/5/0 m; long axis azimuth 102 deg, plunge 6 deg (bootstrap over families 68%: 74-110); plane normal gives strike 286, dip 58 NNE (68% dip 28-73). Consistent with Shelly's fault at the patch scale; per-family azimuths scatter (median 88 deg) but the pooled estimate is near strike.
  - Report republished (version 4) with the revised patch-size card and a new "Fault geometry" card.
- 2026-11-22 ~19:20 Patch "breathing" (Fable idea 6; scripts/patch_breathing.py): tr(C_true) from AxB in windows, using each window's own centroid; ratio to each family's long-term value, pooled over the 11 resolved families; event-bootstrap errors; env SDH sets the sd cut. Outputs data/patches/breathing_sd{SDH}.csv, figures/patch_breathing_sd{SDH}.png. The first run, saved before the SDH option existed, is data/patches/breathing.csv and figures/patch_breathing.png.
  - sd<0.5 km (4,451 events): M2 tidal phase no modulation (chi2 11.0/7 dof, p=0.14); season none (p=0.52); M7: 1 yr after/before = 1.66+/-0.23 vs 0.96+/-0.27 (2 sigma apparent expansion); 0-30 d windows have too few events.
  - sd<1.0 km (8,416 events): much noisier because large-error events dominate the variance. The M7 post value drops to 0.04+/-0.72, so the apparent expansion is NOT robust. Tide p=0.97; season p=0.07.
  - Conclusion: INCONCLUSIVE. The AnB sample with good locations is too small to detect patch-size changes. Would need more events in both halves (e.g. three-way splits, error-weighted estimators, or relocating with more stations per half). No claim made.
- 2026-11-22 ~20:15 Cascades II done (scripts/sci_cascades2.py; outputs data/sci/cascades2/: summary*.json, episodes_{thin,all,top15}.csv, network_pairs_thin_*.csv, restart_M7.csv, remote_quakes.csv, ...; figures figures/sci_cascades2_{episodes_by_year,network,restart_remote}.png).
  - CORRECTION (verified): v2 catalog counts per year are flat at ~9-16k (2009-2025). The "5-8x detection rise since 2019" stated in briefs was wrong: it applies to GOOD RELOCATED events (more stations), not to catalog detections. The thin catalog (meancc >=0.13, from 2009) is a constant-completeness set; propagating fraction is flat there at ~0.5-0.6. The full-catalog rise to 0.55 after 2022 is a station artefact.
  - Results (thin catalog; 2,618 episodes; 55% propagate; median speed 91 km/d, IQR 32-301): M7 1 yr before/after: speed 112->57 km/d (placebo p=0.08); west-led 0.50->0.51; propagating 0.59->0.56; families per episode 12.0->12.7; duration 2.7->4.1 h (p=0.013 in thin only, continuing a 2022-26 trend). Petrolia: episode rate 144->181/yr (p=0.007). 33 tests, ~1.6 false positives expected. Per-family recurrence/CV changes are within the placebo spread.
  - Interaction network (null: circular shifts by k x 12.42 h; lags <15 s excluded): median gain 8.8 (10 min), 6.4 (1 h), 2.3 (6 h); 76-87% of pairs z>3. Coupling decays with distance (Spearman -0.72 to -0.83, Mantel p<0.001; -0.27+/-0.05 log2/km at 10 min). Coupling is STRONGER ALONG STRIKE than across at 10 min (-0.16+/-0.04 vs -0.47+/-0.10 per km, p=0.011). Leading correlates with distance from the array centre (rho=0.59; leaders 26, 8, 19, 23, 6). No change after the M7 (gain 2.80->2.78, p=0.85).
  - M7 restart: 23/27 families silent beyond the 99th percentile of normal waits; first restarts fam 11 at 3.3 d, 8 7.6, 23 10.3, 26 10.5, 19 15.4; bulk on 23-24 Dec (17.6-18.7 d); 27 at 25 d, 9 at 26 d. NOT a front (p=0.13 vs random reference times; 0.23 vs 47 other network-wide quiet gaps). Post hoc: ESE families were delayed more relative to their usual wait (12-30x) than WNW (6-12x), rho=-0.62, placebo p=0.02 (suggestive). The 24 Dec restart cascade was slow (19 km/d, slower than 89%) and long (14.5 h).
  - Remote triggering (793 M>=6.5 >300 km, PGV-ranked, controls matched in tide phase and time of day): full catalog 1.48x within 1 h (p=0.0005; top-30 PGV 4.6x, p=0.002; increases with PGV rho=0.10, p=0.006). Thin catalog NOT significant (1.25x, p=0.09). The excess is single weak detections during surface waves; possible false detections, NEEDS a waveform check. Turkey 2023: 0 vs 11 expected.
  - Fronts of 80-100 km/d are ~10x ETS fronts, comparable to/slower than rapid tremor reversals (Houston et al. 2011).
- 2026-11-22 ~20:20 Centroid kinematics done (scripts/sci_centroid_kinematics.py, ~2 min; outputs data/sci/centroids/: summary.json, common_mode_track.csv, leave_one_station_out.csv, placebo_*.csv, dvv_predicted_shift.csv, station_delay_change_M7*.csv, ...; figures figures/sci_centroid_{commonmode,nulltests,spatial}.png).
  - Method: 25 families (11 and 21 have empty core bins), 1,329 core bins. Joint fit of per-family offset + shared common-mode track on 60-d cells (edges at the quakes; bins enter by event fraction per cell); jackknife over families; leave-one-out common mode for differential tracks.
  1. Common-mode M7 step dz = -10.7 +/- 4.0 m (local estimator -13.4 +/- 6.6). Placebo (400 random dates): 97th percentile of |step| (p~0.03), but only the 92nd percentile of |z|. Leave-one-station-out: -5.3 m (without KMPB) to -17.6 m (without B934/B935); station-jackknife SE ~11 m. Reweighted to the pre-2020 mean_cc histogram: -3.5 +/- 3.2 m. Steps at Petrolia/Ferndale and dx/dy steps are null. VERDICT: the M7 shallowing is mostly common-mode and NOT robust.
  2. Trend since 2020: common mode -2.7 m/yr; pooled -3.3 +/- 0.85 m/yr; placebo SD 1.3-1.5 m/yr (94-98th percentile, ~2 sigma); similar negative trends appear in windows centred on 2010-12. CC-reweighted -2.0 +/- 1.0 m/yr; dropping B934 gives +0.3 m/yr. VERDICT: not robust. Within-family mean_cc vs dz correlation r~-0.01 for bins.
  3. Velocity-change mapping (origin time free): path-averaged dv/v gives -2.8 m (half-space) to -3.7 m (3D) of apparent shallowing per -0.01%; a change confined to the top 1-3 km gives <2 m even at -0.065%. The observed -10.7 m would need a path-averaged dv/v ~ -0.03%. LFE direct-phase delay change vs travel time at the M7 gives an apparent dv/v of -0.020 +/- 0.008% (traded off with true depth). Largest coherent single-station change: PB.B933 P +13.5 +/- 3.3 ms (13 families). This links the common-mode "shallowing" to a path-averaged velocity decrease; relayed to the dv/v-depth investigation.
  4. Spatial gradient: the differential M7 dz step increases with depth, +18 +/- 7 m/km (p=0.014), but only 6 families and ~45 tests, so not significant after correction.
  5. Differential migration 2008-2026: per-family rates RMS ~1 m/yr vs SE 0.7-0.9; chi2 38-49/24 dof (modest excess); no gradient with along-strike, down-dip, depth or E (p>0.1); along-strike gradient 0.004 +/- 0.036 m/yr/km. cm/yr relative migration EXCLUDED; mm/yr unresolvable. Outliers: fam 27 (+3.3 +/- 0.7 m/yr dz; likely geometry); fam 1 +1.1 +/- 0.4 along strike.
  - Caveat: common mode before mid-2009 sits ~+40 m deeper (network start-up).
  - Supersedes the earlier "marginal shallowing" hints (post-2020 depth trend, M7 dz) in this file: they are not robust.
- 2026-11-22 ~20:40 TIDES done (scripts/sci_tides.py, ~5 min; outputs data/sci/tides/: tidal_whole_period.csv, tidal_by_year.csv, tidal_quake_changes.csv, tidal_equalcount_windows.csv, seasonal_annual_fit.csv, seasonal_monthly.csv, summary.json, ...; figures figures/sci_tides_{amplitude_through_time,phase_and_quakes,seasonal}.png). Units = first event of each burst (gap >1 h), meancc >=0.137; 43,772 units; null = random whole-solar-day block shifts; astronomical phases (pygtide not installed).
  1. Tidal modulation, 2008-26: M2 a=0.280+/-0.014 (null 95% 0.035; 20/27 families significant); O1 0.237+/-0.019; N2 0.058+/-0.014. N2/M2=0.21 (equilibrium 0.19), K1/O1=1.37 (1.41), i.e. a linear response. M2 peak at astronomical phase 259 deg. S2 contaminated by the detection cycle.
  2. Through time: constant (30 equal-count windows: chi2 31/29, p=0.37; trend +0.0015+/-0.0027/yr).
  3. At the quakes: no significant change. M7 1 yr after/before ratio 0.85 [0.47-1.44]; first post-restart window a=0.18 (low but z=-1.2; later windows 0.31-0.44). A >~55% drop is EXCLUDED; a 20-40% drop cannot be excluded. Petrolia -0.075+/-0.076; Ferndale +0.081+/-0.066. The effective-stress prediction (Shelly & Materna) is not supported at the detectable level.
  4. Fortnightly MSf: none (a=0.018+/-0.022).
  5. SEASONAL LFE RATE (new):
     - Agent: annual amplitude 7.2+/-0.9%, max day 253+/-9; null p<2e-4; phase consistent over 17 yr (Rayleigh p=5e-6); 21/27 families significant; robust to subsets.
     - IN PHASE with dv/v fastest (~day 250), not opposite, so "faster = higher effective stress = fewer LFEs" is not supported; a common hydrological driver (e.g. late-summer unloading) is a speculative explanation.
     - The noise/threshold proxy cycle (1.1%, day 263) cannot produce it. Tidal sensitivity fast vs slow dv/v half-year: ratio 0.93 [0.78-1.15].
     - Coordinator's independent check (monthly counts of burst-first meancc>=0.137 events, normalised per year, 2009-2025, M7 silence excluded): amplitude 4.6%, peak day 236; per-year phase R=0.52 (n=17), Rayleigh p~0.01; Jul-Nov elevated (1.02-1.09), Feb/Jun/Dec low (0.92-0.95). Confirms the sign and phase; the simpler estimate gives a smaller amplitude and weaker significance than the agent's.
- 2026-11-22 Report v5 published, with the Relocation card updated (M7 shallowing = common-mode, not source motion).
- 2026-11-22 ~21:00 DOSE-RESPONSE done (scripts/sci_dose_response.py; `--validate` runs the Okada checks, rerun: all_pass true). Okada 1992 DC3D ported to numpy; validated against the 2-D screw dislocation (8e-7), the slip jump (1e-5), the traction-free surface (3e-7) and equilibrium (5e-5). Outputs data/sci/dose_response/ (per_quake_drivers_responses.csv, per_family_drivers_all_variants.csv, m7_per_family_stress_vs_gap.csv, summary.json, usgs_raw/); figures figures/sci_dose_response_{drivers,cfs_mu_sweep,m7_families}.png.
  - Setup: receiver 293/40 right-lateral; 12 dates (the two 2021-12-20 events merged). Sources: USGS finite faults for the M7 and Ferndale, rescaled to 30 GPa; Wells & Coppersmith rectangles otherwise. Ensemble: nodal planes, depth +/-5 km, receiver dip/strike, B 0.5-0.9. PGV from BSSA14.
  - Results (family medians, kPa, B=0.7): M7: d(tau) +2.2, d(sigma_n) -1.2 (clamp), dCFS +1.7, dp -2.3 (-0.8 to -3.0), d(sigma_n') -3.5, PGV 2.7 cm/s. Ferndale: d(tau) +2.6, d(sigma_n) -1.4, dCFS +2.1, dp +1.2, d(sigma_n') -0.2, PGV 2.1. Petrolia: d(tau) +0.5, dp -0.2. 2014 M6.8: dp +0.65.
  - dCFS/d(tau) and clamping alone do NOT separate the M7 (Ferndale is higher or equal).
  - The UNDRAINED PORE-PRESSURE DROP (mean-stress dilatation) uniquely separates the M7 in 100% of variants; its least negative dp (-0.8) is below every other quake's most negative (-0.24). Physical reason: the LFEs sit in the dilatational quadrant SE of the eastern tip of the right-lateral M7 rupture, whereas Ferndale and the Gorda-slab quakes compress them.
  - Undrained Coulomb makes the M7 most negative only for mu >~0.61 (B 0.7) or 0.52 (B 0.9), i.e. pore pressure must matter beyond a low-friction Coulomb term.
  - PGV ranks the rate drops better (suppressed dates rank 1, 2, 4) but has no clean threshold. No rank correlation significant across 12 dates (best d(sigma_n') vs number of long gaps rho=-0.54, p=0.074); Petrolia (dp<0 but rate up) breaks monotonicity; one positive case.
  - Within the M7 across families: null (|rho| <=0.17); modelled stress range < model uncertainty and collinear with longitude.
  - Caveats: factor ~2 in absolute stress; uniform rectangles for most sources.
  - COORDINATOR INFERENCE (rough, model-dependent): combining with the tides result (a >~55% drop in tidal sensitivity after the M7 is excluded) and d(alpha)/alpha ~ -d(sigma_eff)/sigma_eff (rate-state, a*sigma), an effective-normal-stress increase of ~3.5 kPa implies sigma_eff >~6 kPa. Lower bound only; the factor-2 stress uncertainty applies. Agrees with Shelly & Materna that the M7 is the only quake with a pore-pressure drop at the LFEs, and adds that dCFS and clamping alone cannot discriminate.
- 2026-11-22 ~21:20 MOMENTS done (scripts/sci_moments.py; stages extract, combine, analyse, extras, healing_exc, rate, export; outputs data/sci/moments/: summary.json, budget_*.csv, healing_*.csv, completeness_*.csv, channel_year_gain_check.csv, distributions_*.csv, slip_by_family.csv, event_amplitudes.csv.gz, raw/ 234 MB; figures figures/sci_moments_{cumulative,healing,completeness_distributions}.png).
  - Amplitude method: matched-filter projection of the S window onto each channel's stack (single-event RMS SNR ~1 was unusable); 15 long-running stations; inverse-variance robust combination. Median event SNR 6.7. PB-only vs NC-only r=0.59. Gain screening removed 7.5% of half-year channel blocks (e.g. PB.B933 2016.5-2021, PB.B046 2018.5-2021); 2008 excluded. Assumes moment proportional to amplitude (constant duration, fixed path).
  - Completeness T from the noisiest epoch (median 1.86x the family median; ~15% of events retained; stable above T).
  - M7 moment budget (above T): deficit 16.3 d of pre-M7 rate. Catch-up fraction at restart+90 d 1.04 [-0.10, 2.37]; offset +0.6% [-17, +21] vs -15% if no catch-up. First-30 d moment rate 1.48x [1.15, 1.93] (null [0.88, 1.23], p<0.003). At 365 d undecidable. CAVEAT: Petrolia (no silence) also 1.32x (p<0.003), so the catch-up may be a triggered response. Ferndale: no lasting deficit.
  - HEALING: NOT supported. The all-event slope +0.108/decade is a detection artefact. Above T (exceedance test, recovers ~70-75% of an injected trend): delta = -0.022 [-0.053, +0.011]/decade; with all-event quiet definitions -0.065 [-0.11, -0.02], opposite sign. Upper bound <~+0.015 log10/decade (<=3.5%/decade). M7 hold residual +0.11 [-0.23, +0.50] (consistent). First 25 restart events: 1.14x (all) -> 1.03x above T (null). The earlier 1.08x "healing hint" is RETRACTED as a threshold artefact.
  - Amplitude distributions: exponential weakly preferred in 60-75% of families. Characteristic amplitude change: M7 1.02 [0.96, 1.09] (null); Ferndale 1.09 [0.99, 1.20]; Petrolia 0.86 [0.78, 0.95] (marginal decrease).
  - Slip rate (median LFE assumed Mw 1.5, mu 30 GPa, area pi*L1/2*L2/2): median 2.0 cm/yr (3.0 for resolved patches; range 0.6-15); x/divide 5.6 per +/-0.5 Mw, i.e. "comparable to plate rates of a few cm/yr".
- 2026-11-22 REPORT v6 published (same URL): Restart card revised (no healing); new cards "Moment budget", "Why only the M7" (dose-response) and "Tides and seasons", the last including the rough sigma_eff >~6 kPa inference.
- 2026-11-22 ~21:45 dv/v DEPTH done (scripts/sci_dvv_depth.py, sci_dvv_depth_measure.py (reproduces the dvv_cwire pairs exactly), sci_dvv_depth_pgv.py, sci_dvv_depth_kernel.py; outputs data/sci/dvv_depth/: summary.json, station_steps_pgv.csv, station_regressions.csv, pgv_by_station.csv, lapse_band_*.csv, injection_recovery.csv, kernel_*.csv, fam{23,8,27}_pairs*.parquet; figures figures/sci_dvv_depth_{pgv,lapse_band,kernel}.png).
  1. Coseismic steps are NEAR-RECEIVER DAMAGE. Measured PGV (NCEDC HN accelerometers at all 14 surface stations for the M7; PB borehole PGV from BA08 x the measured site ratio). M7 step vs log PGV: surface -0.123+/-0.047 %/decade (p=0.03; jackknife -0.107 to -0.152); all 22 stations -0.060+/-0.020 (p=0.04), with ~0 change at 1 cm/s. Ferndale -0.029+/-0.016 (p=0.04). Petrolia null. GMPE PGV without site term, distance, and modelled deep/source sensitivity all fail (p=0.24-0.6); the site-amplification term alone predicts the drop (-0.19+/-0.08/decade). Boreholes fall on the same PGV trend.
  2. Lapse/frequency splits (families 23, 8, 27): injection recovery is uneven: early 78%, late 33-47%, 2-4 Hz 70%, 4-8 Hz 40-47%. This largely EXPLAINS the earlier ~70% overall injection recovery (late coda and high frequency under-recover). Recovery-corrected M7 step: no early/late or band difference. The 60-d TRANSIENT (surface) is early-coda dominated: early -0.177+/-0.035 vs late -0.017+/-0.029; corrected difference -0.19+/-0.08 (2.5 sigma). It does NOT scale with PGV (p=0.46); borehole ~ surface. This is the only candidate for a deep/source-side signal, but it is confounded by apparent dv/v from source-location changes (falls off as 1/lapse, strongest early).
  3. Kernels (Monte Carlo radiative transfer, 28 km source): depth below 15 km sensitivity 0.6-0.8 (uniform) or 0.35-0.6 (strong shallow scattering); within 10 km of the source 0.05-0.12. S-alignment cancels the last body-wave pass, so surface/borehole contrasts need near-receiver trapped/scattered energy. Borehole -0.016% purely from depth would need -0.02 to -0.04% everywhere below 15 km, or -0.14 to -0.6% within 10 km of the LFEs.
  4. Direct-wave cross-check: refit of the per-station S delays gives -0.012+/-0.011%; without NC.KMPB (PGV 43 cm/s) +0.010+/-0.010; PB only +0.010+/-0.012. The -0.02% hinges on one high-shaking station, so the path-averaged -0.03% needed for the "shallowing" is not supported. The centroid M7 shallowing is likely station/near-surface artefact plus noise.
  - CONCLUSION: steps = near-receiver damage; deep component <~-0.016% and undetected; the early-coda post-M7 transient (2.5 sigma) is the only lead, confounded.
- 2026-11-22 REPORT v7 published (same URL): dv/v card rewritten to say the quake drops come from shaking damage under the stations, and that the transient is the only candidate deep/source-side signal.
- 2026-11-22 ~22:10 LONG-TERM dv/v (the user pointed out long-term trends). Yearly means of the pooled per-station curves (data/dvv/pool/*_curve.csv; a full-year mean removes the seasonal cycle; each channel demeaned 2009-2025; medians over channels):
  - PB boreholes (22 ch): 2009-2021 flat at +0.005 to +0.012%, then 2022 -0.007, 2023 -0.026, 2024 -0.034, 2025 -0.054.
  - Surface stations with long records (6 ch): 2009-2021 +0.009 to +0.038, then 2022 -0.036, 2023 -0.060, 2024 -0.059, 2025 -0.136.
  - 2009-2021 per-channel linear trend: PB +0.0005+/-0.0008 %/yr; surface -0.0013+/-0.0012 (no trend).
  - So: stable for 13 years, then a staircase/progressive DECREASE since late 2021 that has not recovered: ~-0.06% borehole and ~-0.15% surface by 2025. This includes a decline between Ferndale and the M7 (PB 2023->2024 -0.008).
  - CORRECTION: the earlier statement "trend ~ 0" came from a single linear trend over 2008-2026, which is mis-specified for this shape.
  - Artefact check: PB data come from the PNWstore archive through 2022 and from NCEDC from 2023. Compared 10 min on 2022-12-10 from both sources for PB.B046 EH2 and PB.B049 EHZ: samples IDENTICAL (maxdiff 0, corr 1.0), same 100 Hz rate; only the trim start differs by one sample. So the data-source switch cannot create the decline. (B933 is not on NCEDC for 2022.)
  - Open: is the post-2021 decline cumulative non-healing coseismic damage, or an independent slow process? Fit models of steps + log-recovery + post-2021 ramp per station; relate to PGV.
- 2026-11-22 ~22:10 PATCH DYNAMICS done (scripts/sci_patch_dynamics.py; data/sci/patch_dynamics/summary.json, summary_sd1.0.json, task1-4 CSVs; figures figures/sci_patch_dynamics_{burstfront,D2_tide,corehalo}*.png):
  1. Burst-front direction: the raw link to the network sweep (+82+/-35 m along the local sweep, p=0.004) is explained by OVERLAP PULL: events with other-family LFEs within +/-10 s to the east are located 54+/-7 m further east (p<0.001); edge families' overlaps lie toward the interior, so locations converge. The within-family sign flip (the key test) is null: +9+/-45 m (p=0.85). Without overlapping events: 46+/-42 m (p=0.26). NO evidence of in-patch fronts. NEW methodological finding: overlapping LFEs bias single-event relocations by ~50 m toward the overlapping family.
  2. Core vs halo: usual cut null; looser cut isolated - in-burst +71+/-27 m along strike (p=0.006; +104+/-44 m without overlaps), driven by families 8 and 20. TENTATIVE.
  3. M2 tidal centroid shift: null (<~10 m).
  4. D^2(tau): flat from 1 d to 10 yr; no diffusive growth; the patch is fully sampled within minutes at 100-200 m precision.
- 2026-11-22 ~22:30 Long-term dv/v scripts and model:
  - scripts/dvv_longterm.py: yearly medians -> data/dvv/pool/longterm_yearly.csv, figures/dvv_longterm.png.
  - scripts/dvv_longterm_model.py -> data/dvv/pool/longterm_model.csv, figures/dvv_longterm_model.png. Model per channel (35 channels spanning 2020-2025): offset + annual + steps at the 3 quakes + log-recovery R*log(1+dt/10 d) after each + optional post-2021-06 ramp.
  - Results (inverse-variance means): PB (22 ch): steps Petrolia -0.011+/-0.004, Ferndale -0.009+/-0.006, M7 -0.024+/-0.006; recovery terms NEGATIVE (Petrolia -0.0047+/-0.0018, i.e. continued decline rather than healing; Ferndale -0.0007; M7 -0.0015); ramp +0.0045+/-0.003 (ramp model preferred in 12/22 by AIC, but collinear with the recovery terms). Surface (13 ch): steps Petrolia -0.024+/-0.010, Ferndale -0.026+/-0.004, M7 -0.039+/-0.016; recovery terms also negative (-0.001 to -0.006); ramp +0.010+/-0.004.
  - Total decline 2019/20 to 2025: median -0.057% PB, -0.105% surface; it SCALES WITH THE SUMMED MEASURED PGV of the 3 quakes (Spearman -0.51, p=0.013, n=23). The residual ramp does not (p=0.74).
  - Interpretation: the long-term decline since 2021 is cumulative near-station shaking damage that has NOT healed and even continued to grow after Petrolia, not an independent regional process. Unusual compared with typical log-time healing. Caveats: recovery tau0 fixed at 10 d; collinearity between ramp and recovery.
- 2026-11-22 Report v8 published (same URL): new dv/v card "Stable for 13 years, then a decline since 2021 that has not healed", plus the figures dvv_longterm and dvv_longterm_model.
- 2026-11-22 ~23:10 Coordinator cross-check: M7 restart delay vs modelled stress, joining data/sci/dose_response/m7_per_family_stress_vs_gap.csv with data/sci/cascades2/restart_M7.csv (27 families; permutation p-values).
  - Restart delay relative to each family's usual wait (first_after_over_median_wait): vs modelled dp rho=+0.71 (p<0.001); vs d(sigma_n') +0.71; vs d(sigma_n) +0.50 (p=0.008); vs dCFS -0.21 (p=0.30); vs d(tau) -0.23; vs longitude +0.70; along-strike -0.62; depth +0.50; vs PGV -0.68.
  - The SIGN is opposite to a simple dose-response: families with the LARGER modelled pore-pressure drop (more negative dp, western, closer to the M7, more shaking) restarted relatively SOONER. Eastern families stayed silent longer relative to their usual wait.
  - BUT modelled dp is collinear with longitude (rho=0.94; range only -3.4 to -2.1 kPa, within the factor-2 model uncertainty). After regressing out longitude the dp correlation vanishes (rho=0.01, p=0.95).
  - Conclusion: restart timing has a strong E-W gradient (longer relative silence to the ESE, away from the M7) that modelled static stress does not explain. Candidates: diffusive re-pressurisation from the west/updip, a geometry/source-size effect, or rate normalisation (the ratio depends on each family's background rate). Undetermined. Consistent with Shelly & Materna's statement that the variation is not predicted by modelled stress.
- 2026-11-22 ~23:50 RECOVERY MODEL done (scripts/sci_recovery_model.py: fit, declust, analyse; outputs data/sci/recovery_model/: summary.json, per_family_fits.csv, spatial_*.csv, placebo_quiet_gaps_models.csv, profiles*.npz; figures figures/sci_recovery_model_{fits,space,aic}.png).
  1. Rate recovery is an ABRUPT SWITCH-ON at ~18 d (t50 median 18.0 d, range 9-30), not diffusive. QAIC summed vs the rate-state step: box switch on/off -4.7 (tie); half-space erf diffusion +156 (worse in 27/27, because its t^-1/2 tail is not seen); slab diffusion +20 (needs a*sigma <~0.03 kPa); RS driven by diffusion +34 to +44. Same ranking for burst counts. Overdispersion c-hat median 3.1. Count overshoot in 30 d is only 1.11+/-0.07, so the 1.48x moment excess is mostly not in event numbers.
  2. No spatial organisation: t50 vs along-strike/depth/cross-strike/epicentral distance |rho| <=0.18 (p>=0.38); r vs r^2 indistinguishable; quiet-gap placebo p=0.10.
     - CORRECTION to the 23:10 note: the rho~0.7 between normalised delay and longitude is a RATE-NORMALISATION ARTEFACT. Normalised delay correlates with 1/median wait (rho=0.78), while the restart time itself has no along-strike trend.
     - The restart was synchronous (17/27 first events within 1.3 d), which is ordinary for quiet gaps (placebo p=0.69).
  3. A network-scale diffusive front is physically excluded: it would need c ~180-1500 m^2/s, >100x fault-zone values; at c = 1e-3-1 m^2/s the diffusion length in 18 d is only 0.08-2.5 km (patch scale at most).
  4. Rate-state consistency: quiescence t* ~ |Delta|/tau_dot with |Delta| = 3.5 kPa needs tau_dot ~71 kPa/yr (41-93), consistent with zone-scale loading mu*v/W (40-180 kPa/yr for v = 2-3 cm/yr, W = 5-15 km); patch-scale loading is excluded.
     - With the (preliminary) tidal-stress a*sigma = 0.46 kPa [0.42-0.51]: fixing Delta/a*sigma = -7.6 fits as well as free RS (QAIC -26 for 27 fewer parameters), giving common t_a = 2.2 d (1.8-2.7) and tau_dot = 76 kPa/yr. Family 23 alone gives a*sigma = 0.52 kPa [0.08-1.6].
     - So a*sigma ~0.5 kPa; sigma_eff >=6 kPa needs a <=0.08; for a = 0.005-0.02, sigma_eff ~23-92 kPa.
     - Caveat: this holds only if Delta is the pore-pressure/clamping term (-3.5 kPa); the undrained dCFS is ~0.
- 2026-11-23 ~00:10 EARLY-CODA TRANSIENT vs SOURCE LOCATION (families 23, 8, 27). scripts/sci_transient_source.py (--prep, --analyze, --report) + sci_transient_source_*.py helpers; outputs data/sci/transient_source/ (summary.json, task1-4 CSVs, stack_centroids_orig.csv); figures figures/sci_transient_source_{location,prediction}.png. Shelly frame strike 290/dip 45; overlapping events excluded.
  1. No location shift after the M7: first-60-d centroid minus reference is within the placebo spread (35-75 m) for all three families (e.g. fam 23 s -2+/-21, d -14+/-21, n -34+/-26 m). Patch spread unchanged; the per-stack centroid "transient" is consistent with zero.
  2. Empirical apparent dv/v per metre (location-split pre-M7 stacks; true offsets from AxB; measured offsets ~2.7x too large): along strike, surface early coda: fam 8 -0.011+/-0.002% per 10 m; fams 23, 27 ~0.001%; lapse decay ~1/tau for fam 8. Down-dip true spread ~0, so it cannot be calibrated.
  3. Location-matched stacks: transient -0.150+/-0.046% vs -0.140+/-0.044% unmatched (paired difference -0.010+/-0.012; low power).
  4. Predicted from location: +0.008+/-0.009% (along strike only) up to +0.013+/-0.084% (with a 1/tau bound for d and n) vs observed -0.177+/-0.036%, discrepancy 5.0 sigma to 2.1 sigma. Reaching -0.18% would need ~160 m along-strike shift.
  - CONCLUSION: a source-location change does NOT explain the early-coda transient. Remaining untested confound: event quality/SNR mix. A quality split gives +0.03 to +0.22% (higher-CC half faster), and the restart had larger events (moment 1.48x, counts 1.11x). The same agent was asked to test quality-matched stacks (outputs will be data/sci/transient_source/quality_*).
- 2026-11-23 ~00:40 REMOTE-TRIGGERING WAVEFORM CHECK done (scripts/sci_remote_check.py: stages metrics, raw, analyze, fig2; outputs data/sci/remote_check/: summary.json, candidates.csv, controls.csv, catalog_classified.parquet, event_metrics.parquet, raw_spectral_perchan.csv, perchan/; figures figures/sci_remote_check_{metrics,examples}.png).
  - Method: per-channel CC with the template in the S window (2-8 Hz), for all 217,710 catalog events. Event Z = station-mean lag-0 CC / own-noise sd (null from pre-P windows: mean 0, sd 1.05). "Real" = Z >=2.5 (99th percentile of the null) + >50% positive channels + >=0.35 of CC>0.2 channels with |lag| <=0.1 s. This flags 0.85% of noise windows; 90.6% of catalog events pass (73% at cc/thr 1.0-1.1).
  - Top-30-PGV windows (78 events, 13 quakes) vs 390 cc/thr-matched controls: real 82% vs 87% (Fisher p=0.29); median Z 3.5 vs 4.1 (slightly lower); lag consistency, polarity and CC indistinguishable; long-period/2-8 Hz energy +4.7 log10 (surface waves present) but no spurious correlation (noise-window Z ~0; rho(Z, LP)=+0.20). All 191 quakes: 88.6% real vs 89.7% in controls.
  - Excess with real events only: all teleseisms 1.44x (p=0.0015); top-30 PGV 3.2x (p=0.013; 0.5 h 3.9x); Z >=3 only 1.33x (p=0.017) / 2.4x (p=0.058). The thin catalog lost it because the triggered events are weak (median cc/thr 1.17), not false.
  - Per quake real/total: Perryville 15/17, Chignik 21/26, Chiapas 9/11, Tohoku 2/2.
  - Caveats: 13 quakes drive the top-30 result (Chignik + Perryville 43 of 78 events); cross-family detection within 5 s 10% vs 6% (possible double detections); before ~2017 only KCPB/KMPB/KMR HH raw data.
  - VERDICT: dynamic triggering of MTJ LFEs by teleseismic surface waves is supported (tentative). Report v10 updated: moved from "not supported" to "New (tentative)".
- 2026-11-23 ~01:20 EVENT-MIX TEST of the early-coda transient done (scripts/sci_transient_source_quality.py with --prep, --analyze; sci_transient_source_measure.py gained a --prefix option; outputs data/sci/transient_source/quality_task1-3 CSVs and quality_summary.json; figure figures/sci_transient_source_quality.png).
  1. Stacked (isolated) events in the first 60 d after restart vs reference: log amplitude, mean CC and cc/thr shifts all within the placebo spread (|z| <=1.4; amplitude KS p>=0.58). The larger restart events seen by the moments analysis are NOT among the isolated stacked events. Per-stack cc/thr rises +0.30+/-0.08 (likely detection threshold).
  2. Quality-matched stacks (amplitude x mean CC reweighting): surface early -0.173+/-0.034% vs -0.177+/-0.035% unweighted (paired +0.004+/-0.006); borehole paired -0.007+/-0.009.
  3. Predicted transient from the event mix: +0.002 to +0.015%, about 1% of the observed, wrong sign, ~5 sigma apart.
  - CONCLUSION: neither source location nor event mix explains the early-coda post-M7 transient. Remaining candidate: a velocity drop near the sources, ~0.18% in the early coda, recovering over ~60 d; not shaking-scaled. Still tentative (2.5 sigma; 3 families; evidence by elimination).
- 2026-11-23 Report v11 published: transient moved to "New (tentative)"; the dv/v card updated.
- 2026-11-23 Next idea: extend the transient test to all well-measured families and pool, and test whether its spatial pattern (per family) relates to the modelled dp.
- 2026-11-23 ~01:45 TIDAL STRESS MODEL done (scripts/sci_tidal_stress.py, --ol-fine, --figs; outputs data/sci/tidal_stress/: summary.json, network_model_fits.csv, mu_profile_network.csv, decile_rates_network.csv, family_fits.csv, stress_harmonics.csv, strike_scan_rl_shear_network.csv, ocean_load_scale_profile*.csv, tidal_stress_hourly.csv.gz; figures figures/sci_tidal_stress_{model,response,families}.png).
  - Validation: Meeus ephemeris matches worked examples to 0.0006 deg; M2 equilibrium tide 0.1425 m vs textbook 0.1420; 8 constituents within 0.5%; M2 gravity 50.9 uGal (delta=1.16).
  - Body-tide stress on 293/40 (plane stress, constant with depth): M2 amplitude tau(RL) 0.16 kPa, sigma_n 0.41 kPa.
  - Network (43,772 declustered units): LFE rate in phase with right-lateral shear: lag -3.2+/-2.5 deg (-0.3 h; M2 -3, O1 -9, K1 -3 deg), i.e. in phase with stress, not stressing rate. Shear >> normal stress (dlogL 1922 vs 28). Best Coulomb mu' = 0.11+/-0.015 (bootstrap 0.08-0.14); dip 45 deg similar. Left-lateral rejected ~22 sigma IF ocean loading is small; strike scan peaks ~290 deg. a*sigma = 0.46 kPa (0.43-0.50) for shear; 0.42 (0.39-0.46) for Coulomb mu'=0.1. Exponential beats linear. Nulls: day-shift z=21; phase-scramble 0/250. sigma_n signal not phase-specific.
  - Ocean loading (ROUGH): Boussinesq point loads, uniform M2 0.7 m west of an approximate coast (~42 km), Greenwich phase 220+/-30 deg assumed. ~0.32 kPa shear, roughly opposite to the body tide; NOT converged (factor >=2). Data prefer 0.2x the rough load, shifted -20 deg (dlogL +116; then mu' 0.055, a*sigma 0.33 kPa). With a large ocean load, LFEs would track ocean low tide and look left-lateral (worse fits, but not absurd). SPOTL-type modelling is needed.
  - Per family (26): 25/26 positive shear sensitivity; median a*sigma 0.53 kPa (IQR 0.42-0.85), with strong heterogeneity (chi2 999/25). Eastern families (1, 5, 6, 16, 18, 20, 21, 23, 24, 27) and far-west 8 are shear-only (mu' -0.09 to 0.12, lag ~-11 deg). Central/western families are normal-stress sensitive (mu' 0.25-0.75; fam 26 up to 2.5), with lag increasing westward to +90 deg (Spearman 0.65, p<0.001). No depth dependence. Possible explanation: stronger ocean loading toward the coast (west). To test.
  - SYNTHESIS: tidal a*sigma ~0.46 kPa agrees with the M7-recovery rate-state a*sigma ~0.5 kPa (family 23 0.52), giving sigma_eff ~20-90 kPa for a = 0.005-0.02, consistent with >=6 kPa. Factor-2 systematic uncertainty; overdispersion means logL differences are ~8x too large, so use bootstrap ranges.
- 2026-11-23 Report v12 published with a "Tides and the M7 give the same fault friction" item under New.
- 2026-11-23 Next idea: a better ocean-loading model using public NOAA tide-gauge harmonic constants (Crescent City, North Spit/Humboldt, Arena Cove) to fix the M2 load amplitude and phase; test whether the westward lag gradient matches the load gradient.
- 2026-11-23 ~02:30 ALL-FAMILY EARLY-CODA TRANSIENT TEST done (scripts/sci_transient_all{,_fit,_measure,_joint}.py; outputs data/sci/transient_all/: per_family.csv, pooled.csv, spatial_regressions.csv, covariate_correlations.csv, joint_fit.csv, summary.json, fits.pkl, 21 new pair sets; figures figures/sci_transient_all_{families,spatial}.png).
  - 24 families with >=20 channels; 21 new measured (family 23 reproduces bit-identically); keep rule leaves 18 surface / 21 borehole groups. Null: 200 random pre-M7 placebo dates; pooling by inverse placebo variance; station bootstrap and jackknifes.
  - Pooled (corrected %, z vs placebo): surface early all 18: -0.147 (z -2.35, p 0.015); 15 new: -0.123 (z -1.87); 23/8/27 -0.195 (z -1.44); surface late -0.027; surface EARLY-LATE -0.134 (z -1.17, p 0.23); borehole early new +0.032; borehole early-late +0.086 (wrong sign). No family significant after BH correction (min q 0.54).
  - KEY METHOD FINDING: placebo spread is 2-3x the formal/stack-bootstrap SE (e.g. fam 27 0.16 vs 0.057) and does not shrink with more stacks, i.e. temporally correlated, non-stationary noise. Against placebo the original 3-family result is only ~1.4 sigma.
  - Spatial: nothing significant (|z| <=1.3); dp collinear with lon/along-strike/depth/down-dip (|r| 0.78-0.85).
  - Controls: Petrolia surface early -0.102 (z -1.7); Ferndale -0.069 (z -1.2; -0.175, z -2.3 in the joint fit for new families). M7 minus Petrolia -0.045, indistinguishable. Ferndale raised pore pressure yet shows the same-sign drop, which argues against a pore-pressure origin.
  - VERDICT: the early-coda "velocity drop near the LFE sources" is DOWNGRADED to a possible post-shaking/station-side or noise feature.
- 2026-11-23 Report v13 published (transient removed from New; folded into "Tested and not supported", with a note that formal dv/v errors understate real scatter by 2-3x).
- 2026-11-23 ~03:00 OCEAN-LOAD FOLLOW-UP done (scripts/sci_tidal_stress_ocean.py; outputs data/sci/tidal_stress/ocean_*.csv/json; NOAA raw in data/sci/tidal_stress/noaa/; figures figures/sci_tidal_stress_ocean_{load,families}.png).
  - NOAA harmonic constants from 12 gauges (32.9-48.4 N; Toke Point excluded); phase_GMT = Greenwich. Arena Cove M2 0.57 m / 195 deg; North Spit 0.70 m / 215 deg; K1 ~0.4 m / ~230 deg.
  - Load: 8 constituents with nodal corrections; uniform or decaying offshore field; 50-point coastline; Boussinesq point loads; 3-D stress at family depth (families 34-47 km from the coast). M2 load shear on the fault 0.13-0.26 kPa (phase 167-209 deg), NOT converged in cutoff; normal stress not converged (0.42 kPa at 1000 km, still growing); mean stress converges at ~1.06 kPa. The load shear roughly CANCELS the body-tide shear (0.16 kPa).
  - Fits (Poisson dlogL, read ~8x smaller): body only: shear 1922; +normal 2140 (mu' 0.11). Body+load shear alone: 30 at 1000 km; fits only with the left-lateral sign at 150/500 km, so slip sense becomes UNDECIDABLE. Body+load Coulomb: 1465-1813 with mu' at the search edge (1.2). Total mean stress alone: 2071 (beta=+0.35+/-0.02 /kPa; LFE rate up at ocean low tide = decompression). Best joint: body shear + total mean stress, 2185 (body shear 0.95+/-0.19 /kPa, 5 sigma). Undrained Coulomb fits only with the unphysical sign.
  - On this coast, ocean low water and body-tide RL shear are within ~20 deg in phase for M2/O1/K1, so timing cannot discriminate; body shear matches phases more tightly (-3/-9/-3 deg).
  - a*sigma: 0.33-0.46 kPa if shear drives; ~2.9 kPa (1/beta) if mean stress.
  - Family gradient NOT explained by the load (load varies little: shear 0.14-0.19, normal 0.40-0.43 kPa). Lag scatter chi2 413->596 with load; westward lag gradient persists (rho 0.50, p=0.01), so the two-group split looks intrinsic.
  - CORRECTION: the earlier "tides and M7 give the same friction / right-lateral mu'~0.1" claim is DOWNGRADED to tentative. Body-tide shear is required in every model, but slip sense, mu' and a*sigma depend on an unconverged ocean load. Report v14: item reworded ("point to a similar, very low stress sensitivity (tentative)").
  - BLOCKED / needs the user: a converged load needs SPOTL or another global ocean tide model plus spherical-Earth Green's functions, which requires installing software or downloading a tide model. Ask the user before installing.
- 2026-11-23 ~03:30 dv/v PLACEBO CALIBRATION done (scripts/sci_dvv_placebo.py, sci_dvv_placebo_fit.py (+ an off-by-default min-norm fallback in sci_transient_all_fit.py); outputs data/sci/dvv_placebo/: pooled.csv, per_family_group.csv, per_channel.csv, pgv_regression.csv, longterm.csv, summary.json; figure figures/sci_dvv_placebo.png).
  - Refits reproduce the pool exactly. Placebos: steps at 200 random pre-M7 dates; annual: 100 sinusoids with periods 0.7-0.9 and 1.1-1.4 yr; long-term: all pre-2021 4-yr windows.
  - Per family/channel, placebo SE is 1.0-1.5x formal (2.1x for the surface M7 step); pooled it is 1.5-3.5x because noise is shared across families, so formal pooled SEs are NOT usable.
  - Verdicts (effect; z vs placebo):
    - M7 step surface -0.047/-0.049% (z -2.1 family / -3.0 channel): real but modest. Borehole -0.015/-0.018 (z -1.4/-2.3): marginal.
    - Ferndale surface -0.047/-0.023 (z -2.3/-1.6), borehole -0.021/-0.013 (z -2.4/-1.9): marginal. Petrolia: not significant (z -0.7 to -1.6).
    - Annual amplitude: surface 0.045% (z +4.4; coherent pooled +9.7), borehole 0.020% (z +10). ROBUST; all 100 placebo periods smaller; peak day 250-260.
    - Decline 2021->2025: surface -0.107% (z -10.7), borehole -0.057% (z -18). ROBUST; all pre-2021 4-yr changes within +/-0.022%.
    - Decline vs summed PGV rho=-0.51: NOT significant vs placebo (pre-2021 windows give rho -0.56 to +0.05, mean -0.28).
    - M7 step vs PGV slope (surface): -0.115+/-0.045 (perm p=0.02, n=14) but FRAGILE: on the 6 long-record stations -0.098, z -1.8 (p=0.15); 8 stations started 2022-24.
    - Pooled placebo steps have a small negative mean (~-0.009%), likely trend-model mismatch.
  - CORRECTIONS: "coseismic drops = near-station shaking damage" and "decline = cumulative shaking damage" are DOWNGRADED to plausible/open.
- 2026-11-23 Report v15 revises all dv/v statements to the calibrated numbers.
- 2026-11-23 ~04:10 DYNAMIC TRIGGERING THRESHOLD done (scripts/sci_dyn_trigger.py; outputs data/sci/dyn_trigger/: per_quake_pgv_stress_triggering.csv, summary.json, binned_ratio_vs_stress.csv, rate_state_grid.csv, pgv_raw_measurements.csv, wf/ 70 MB LH cache; figures figures/sci_dyn_trigger_{pgv,threshold}.png).
  - Measured PGV for 789/793 teleseisms at BK.JCC (776; STS-2, ~85 km away) or BK.HOPS: LH 1 Hz, 0.01-0.45 Hz, P to P+1.5 h. JCC/HOPS ratio 1.05. Median PGV 22 um/s; sigma_d = mu*PGV/c median 0.19 kPa, max 51 kPa (El Mayor 2010, Tehuantepec 2017). Measured/proxy 1.4x, r 0.86 (Tohoku measured 0.92 mm/s vs proxy 3.5). Fault-resolved peak |tau| ~ 0.56 sigma_d (plane wave, plane stress; factor-2 depth uncertainty).
  - Triggering (real-only onsets 0-1 h; reproduces 527 / top-30 41): <0.5 kPa ratio 0.7-1.4 (n.s.); 0.5-1 kPa 72/27.9 = 2.6x (p 0.002); >5 kPa 43/11.9 = 3.6x (p 0.006). Step fit S0 = 0.63 kPa (1.1x below, 2.6x above; p 0.014); power law exponent 0.48 (p 0.006). Bootstrap S0 68% 0.17-1.4 kPa (95% 0.04-5.6). On-fault shear predictor better (dAIC -12; S0 0.36 kPa). No dependence on Love vs Rayleigh, back-azimuth or tidal shear at arrival; period effect not robust.
  - Scale comparison: S0 ~0.6 kPa ~ body-tide tau (sd 0.17, max 0.49 kPa) ~ a*sigma 0.5 kPa.
  - Local quakes: sigma_d 15-230 kPa (Petrolia 173, Ferndale 183, M7 229), 25-370x S0. They DO trigger in the first hour (11 vs 2.8 expected; 2014 M6.8 4 vs 0.12), about the same as strong teleseisms, so triggering SATURATES. 1-24 h counts slightly low (102 vs 119; aftershock-noise caveat).
  - Silencing does not track dynamic stress (Petrolia 173 kPa -> 1.32x; Ferndale 183 -> 0.52x; M7 229 -> 0.45x, 0 onsets in 24 h).
  - Dieterich with measured tau(t) and a*sigma = 0.5 kPa predicts 1.22x vs 2.42x observed; best grid at its edge (a*sigma 0.05 kPa) conflicts with tides. Interpretation: threshold-and-saturation release of near-failure patches, not exp(d tau/a*sigma). The M7 silencing needs a non-dynamic (static/pore-pressure) cause.
- 2026-11-23 Report v16 updated (triggering item).
- 2026-11-23 ~05:00 DECLINE CAUSE done (scripts/sci_decline.py, sci_decline_famchan.py, sci_decline_monthly.py; outputs data/sci/decline/: summary.json, famsta_*.csv, spatial_*.csv, timing*_monthly_group_median.csv, hydro_*.csv, metadata_*.csv, raw/ with GHCN and NCEDC metadata; figures figures/sci_decline_{family,timing,hydro}.png).
  - CAVEAT FOUND: the pooled per-station curves are regularised (smoothed) except at the quake dates, so steps at quakes look far more significant than at placebo dates (placebo SD 0.0017 vs 0.0135, ~8x too small). Refit on unsmoothed monthly bins: decline PB -0.056% (z -5.8, not -18); surface -0.116% (z -7.4, not -11). Earlier z-values for steps/timing from the pooled curves must be revised down (the dv/v placebo calibration's long-term z used the curves).
  1. Station vs family: no family effect (F_fam 0.64 vs placebo 1.15-2.50; z -2.2). Families in two PB groups correlate rho -0.13 (placebo 0.17+/-0.24). Detectable family SD >=0.06%. Families are within ~15 km, so this mainly tests the source side. Station effect F 11.5 (z +5), driven by KMPB and B045. So the decline is RECEIVER-SIDE, not at the LFE sources.
  2. Surface - borehole -0.060+/-0.018% (z -3.3; ratio 2.1). PB boreholes homogeneous. Surface: KMPB -0.24, BRIC -0.19, RBOW -0.12, RVIT -0.10, KMR -0.05, BJES -0.05, HAYF 0.00. No robust location/distance pattern.
  3. Timing: no change before Petrolia. PB: staircase ~ ramp from mid-2021 (dAIC 1). Surface: steps preferred (dAIC 13-15), dominated by the M7 drop -0.10% (z -4.3); Petrolia/Ferndale level changes n.s. Inter-quake slopes n.s.: "kept declining after each quake" and "declined between Ferndale and the M7" are NOT supported (CORRECTION). PB was already -0.023% in 2022 H2, before the 2023 data-source switch.
  4. Hydrology (Eureka GHCN USW00024213): short-timescale precipitation proxies explain the pre-2021 monthly signal better than a sinusoid (R^2 0.40 vs 0.25), so the ANNUAL CYCLE IS LIKELY HYDROLOGICAL (new). The 2023-25 wet years are not unprecedented (3580 mm vs 3645 in WY2015-17). The pre-2021-calibrated model predicts only -0.01 to -0.03% for 2021->2025; scaling to the full decline predicts pre-2021 swings 2.5-7x too large. So rainfall explains <=~1/3.
  5. Instruments: PB single epoch 2008-now, unchanged; KMR swap 2025-09 and posthole 2026-03 come after the decline; KMPB epochs 2019/2023 without jumps; BK reinstalls May-Jun 2024: only BRIC HHN jumps (-0.09%, one component).
  - VERDICT: the decline is real, receiver/near-surface, quake-tied (2021-24), not source-side, not rainfall, not instruments. Site damage vs regional shallow change is undetermined, and the shaking link is not shown.
- 2026-11-23 Report v17 revised (decline card + synthesis; "keeps decreasing after each quake" removed; annual cycle likely hydrological).
- 2026-11-22 ~22:20 (as dated by coordinator; logged after the 2026-11-23 entries) AMBIENT-NOISE dv/v CHECK OF THE dv/v DECLINE (scripts/sci_noise_dvv.py; data/sci/noise_dvv/, start with noise_dvv_robustness.csv; figures/sci_noise_dvv_{timeseries,steps}.png).
  - Method: 2 h/night (09-11 UTC) 2019-01 to 2026-06, 20 Hz, KMPB/BRIC/B045/HAYF (B045 2019-22 from local archive). One-bit + whitening (1-Hz smoothed whitening for autocorrelations), notching of persistent spectral lines (69% of 1-4 Hz band at KMPB), 3 cross-component + 3 auto pairs, 1-4 and 2-8 Hz, stretching 2-20 s coda vs 2019-Nov 2021 reference; 5-d block bootstrap; ~200 placebo dates pre-2021 + same-date-other-years.
  - Long-term (mean 2025 - mean 2021, %; noise 1-4 / 2-8 Hz vs LFE coda): KMPB -0.27/-0.33 vs -0.24; BRIC -0.17/-0.28 vs -0.19; B045 -0.32/-0.58 vs -0.13; HAYF -0.01/+0.04 vs 0.00. Placebo-year differences 2019->20, 2020->21 within +/-0.07%; decline starts 2022.
  - Monthly noise vs LFE dv/v: r 0.61-0.75 (0.52-0.72 deseasoned) at KMPB/BRIC/B045; ~0.2 at HAYF.
  - Steps (30 d; placebo sd ~0.05%): M7 BRIC -0.29/-0.64 (partial recovery 2025), B045 -0.34/-0.75 (not recovered 2026), KMPB -0.08/-0.06 (not significant), HAYF inconsistent (cross vs auto disagree in sign). Ferndale B045 -0.26/-0.43 (z -5/-9, recovered mid-2023), BRIC -0.18, KMPB -0.13/-0.29. Petrolia B045 -0.20 (z -4), BRIC -0.09/-0.25, KMPB -0.13/-0.09. KMPB: gradual decline from 2022, -0.39% at 1-4 Hz by 2026, not a jump at the M7.
  - Annual cycle 0.04-0.13% (largest BRIC), dry-season velocity peak (KMPB late May, BRIC mid-Jul, HAYF Sep, B045 Nov); LFE coda peak Sep-Nov, 0.04-0.07%.
  - Robustness (4 processing variants, 1-4 Hz long-term): BRIC -0.08 to -0.19, B045 -0.23 to -0.39, HAYF -0.02 to +0.02, KMPB -0.11 to -0.95 (no-notch variant unreliable).
  - Caveats: gaps (KMPB none at NCEDC Feb-Oct 2023; B045 patchy Aug 2024-Jan 2025, only ~13 post-M7 days; HAYF missing Feb-May 2025). B045 (217 m borehole) has the LARGEST noise change: 1-8 Hz noise samples the top ~1 km regardless of sensor depth, so the "2x larger at surface" LFE pattern is not reproduced. Same sensor as the LFE coda, so instrument drift not fully excluded; the flat HAYF control and quake-timed steps argue against it.
  - INTERPRETATION: the post-2021 LFE-coda dv/v decline and its station pattern are independently reproduced by ambient noise, which has no LFE source, so the decline is a real shallow-crust velocity change near KMPB/BRIC/B045 (not an LFE-source or relocation artefact), consistent with the receiver-side conclusion. Noise steps at BRIC/B045 for all three quakes are clearer than in LFE coda.
- 2026-11-22 ~22:20 BOREHOLE STRAIN STACK ON LFE EPISODES (scripts/sci_strain_stack.py; data/sci/strain/summary.json; figures/sci_strain_{stacks,null_potency}.png). Analysis finished 19:46; the agent's wait loop never exited because pgrep matched its own command line (fixed by killing the loops).
  - 200 largest thin-catalogue episodes (median 84 LFEs, 21 families, 3.9 h); PBO B045, B933, B934, B935; per window: trend + 5 tides + barometric fit over +/-15 d with core masked; step/ramp over the episode; null from 32,000 random windows (16,874 clean); joint potency inversion with Okada Green's functions (point source 28 km, 293/40 RL; unit gauge coupling, uncalibrated).
  - Result: NULL. Clean stack (132 episodes) potency 5.0e4 m^3 (boot95 -7.3e4 to 1.7e5), p=0.70 vs null; all 200: p=0.76; 1-day ramp variants p=0.29-0.65.
  - Upper bound per average episode: 1.9e5 m^3 (Mw 4.4; 1-d ramp Mw 4.6), ~180x the LFE moment per episode (Mw-equivalent 2.9). Single-episode noise ~Mw 5.0. Loading budget (2.5 cm/yr on 15x5 km released only in episodes) needs ~1.25e4 m^3 per episode, 15x below the bound. Equivalent slip bound: 19 mm (1 km patch), 2.1 mm (3 km), 0.8 mm (5 km).
  - Conclusion: PBO strainmeters cannot detect the aseismic slip that LFE episodes plausibly accompany; they only exclude episodes with >~180x the LFE moment. Not informative on the slow-slip/LFE moment ratio.
  - Additional details: only B045, B933, B934 and B935 have Gladwin strainmeters; B046, B047, B049 and B932 have none. Data source: EarthScope FDSN (public, no token used) for the RS1-4 10-min gauge channels (T0) and the RDO barometer (TS), 2008-2026, cached in data/sci/strain/raw/. NCEDC has no strain data.
  - Null windows: integer-day shifts with M2 phase within 18 deg. The clean subset excludes windows where teleseisms or regional quakes produce more than 0.3 nstrain.
  - Areal strain at B045 (+4.5 nstrain, CI 1.6-7.5) and B933 (+3.9, CI 1.8-6.0) is slightly above the null band: uncorrected p 0.02-0.03, about 0.3 after correcting for 12 tests. It is absent in the 1-day-ramp variant and is not explained by tidal leakage or season. Its pattern does not match right-lateral slip at 28 km and would need Mw 5 or larger, so it is treated as noise.
  - Geometry sensitivity (data/sci/strain/geometry_sensitivity.csv): dip 90, depth 25-31 km, +/-7 km shifts and reverse slip keep the bound within Mw 4.35-4.64.
  - Gladwin in-situ coupling is usually above 1, so the unit-coupling bound is probably conservative by up to about 2x.
  - Script stages: download, analyse, geometry. The script reuses the Okada code in sci_dose_response.py.
- 2026-11-22 RELOCATION COUNTS (all 27 families): catalog 217,710; relocated 113,249 (52%); good (sd_h<0.5 km, sd_z<1 km) 68,333 (31%); core 52,878 (24%). Best 63-67% (fams 1, 6, 8, 20, 24); worst 16-22% (fams 4, 9, 11); no core events in fams 11, 21.
- 2026-11-22 ~23:00 FAULT-PLANE DENSITY MAPS PER FAMILY (scripts/plot_cloud_density.py; outputs figures/cloud_density_fault_plane.png, figures/cloud_density_m7.png, data/patches/cloud_density_summary.csv).
  - Method: well-constrained events (sd_h<0.5, sd_z<1 km) rotated into a 293/40 NE frame (+ along strike = WNW, + down-dip = deeper), Gaussian KDE with Scott bandwidth (~55-115 m). Overlays: the true-patch 1-sigma ellipse from the AxB split, and the typical location error (split-half error / sqrt 2).
  - Every family is a single compact peak; no multi-asperity or ring structure is visible at this resolution. Raw std is 215-315 m along strike and 230-455 m down-dip, versus true 100-210 m, so the raw density is the true patch blurred by location error. The diagonal elongation of several raw clouds (8, 12, 19, 21) follows the error ellipse, not the AxB patch orientation.
  - Before vs after the M7 (50% and 90% contours): shape and size are unchanged in all families. Centroid shifts are mostly <2 sigma. The largest: fam 2 down-dip -67+/-22 m, fam 23 -23+/-7, fam 20 -40+/-14, fam 19 along-strike +23+/-8, fam 4 along-strike +75+/-31. Down-dip shifts are mostly negative (shallower), matching the known common-mode network-change artefact, so no family-specific change is claimed.
  - Added to the report (v19).
- 2026-11-23 ~08:10 GNSS SEARCH FOR ASEISMIC SLIP AT THE LFEs (scripts/sci_gnss.py; stages download, prep, q1, q2, q3, figs, summary; outputs data/sci/gnss/: summary.json, q1-q3_summary.json; figures figures/sci_gnss_{map,q1_rate_peaks,q2_postseismic,q3_velocity}.png). Verdict: NO robust detection; bounds Mw ~5.1-5.6.
  - Data: NGL IGS20 daily tenv3 plus steps.txt (public, no token). 56 stations within 110 km (P164 at 8.8 km; 8 within 30 km). Common mode: 100 far stations (150-400 km, at least 200 km from the M7). Per-station trajectory model (offsets, seasonal terms, log terms and velocity breaks at the three quakes), then removal of the far-station daily median. Near-station noise 1.0/1.06/3.3 mm (E/N/U).
  - Patch: RL slip on strike 293 / dip 40, 16 x 15.6 km, 22-32 km depth (Okada imported from sci_dose_response.py). Scale: Mw 4.9 moves P164 ~0.1 mm; Mw 5.6 ~1 mm.
  - Q1, multi-week LFE-rate peaks: 20 largest 15-d peaks (2.0-2.8x, ~410 extra LFEs each, mostly Aug-Oct). Stacked potency -0.2 +/- 1.0 e6 m^3 (placebo p 0.80; season-matched 0.97). 95% bound Mw 5.1 for the average peak; single peak ~Mw 5.5. Continuous regression of the patch projection on the cumulative excess LFE count (2009-2026): k = 86 +/- 108 m^3 per LFE (circular-shift p 0.38). 95% bound <300 m^3 per LFE, ~40x the seismic potency of an LFE (7.5 m^3 at Mw 1.5; factor ~5.6 uncertainty from the magnitude). Bound is 340 without the post-M7 year. So aseismic/seismic ratio on the patch < ~40 if slip tracks LFE activity.
  - Q2, M7 postseismic: clearly present regionally (above placebo from days 7-10; P159 ~14 E / 11 N mm, P157 ~-6 E / 14 N mm at 300-365 d). Stations within 30 km moved ~1 mm N by days 5-25 and ~2 mm N by 1-1.5 yr. No feature at the restart (~18 d) or at 60-90 d. Inversion: M7 afterslip components + translation + LFE patch; errors from 106 placebo dates. LFE patch at 60-90 d: -1.3/+0.5 e6 m^3 (z -0.25/+0.15). At 10-18 d: z ~-2 (p 0.047), but this fails: 20 epochs tested, wrong sign for RL, and 33-38% of shifted patches give larger values. The best fake patches lie 50-60 km N (leftover regional postseismic signal). The patch estimate depends on the model and is meaningful only with an afterslip term. 95% bound Mw 5.5-5.6 (3-90 d), Mw 5.7 (1-1.7 yr), about 1.3 yr of plate-rate loading on the patch. The LFE deficit at day 25 (~660 LFEs ~ 5e3 m^3) is ~1500x below the bound.
  - Q3, velocity change after 2021: patch slip-rate change -27 to +62 mm/yr, all |z| <=1.7, with the sign flipping between variants. 95% limits 35-200 mm/yr (1.4-8x plate rate); with a gradient term 16-175. Stations within 30 km moved ~+1-2 mm/yr further N after Ferndale and the M7 (z 2-5), but this is regional and not LFE-specific. Rolling 2-yr patch velocity before 2021 scatters +/-8.6 mm/yr; it does not track the 2-yr LFE rate (r -0.35, p 0.28). Windows spanning the M7 reach -40 mm/yr (postseismic leakage). So no detectable loading change below ~plate rate.
  - Caveats: fixed patch geometry (a larger patch gives similar bounds); simple afterslip model (chi2/dof 1.5-2.5); residual near-network common mode; P156 (ends Apr 2026) and P315 anomalous (handled by robust weights); counts used as a moment proxy.
- 2026-11-23 ~08:10 The user asked to do items 1-5 first, so the matched-filter scan around Petrolia/Ferndale (item 6) was STOPPED ~08:00. Its download driver (scratchpad dl.sh) and downloads were killed. Partial continuous data for the 2021-11-10.. window (a few days) remains in data/continuous/. data/scan_quakes/ is empty. Resume later if wanted.
- 2026-11-23 ~11:30 PATCH IMAGING BY DECONVOLUTION (scripts/sci_patch_images.py; stages synth, real, selbias, time, combine, plot; env OVL=incl|excl; outputs data/sci/patch_images/ovl_incl/ and ovl_excl/, plus population_structure.csv; figures figures/sci_patch_images_{resolution,synthetic_fam23/8/24,families_B_full,families_A_het,kurtosis,time_m7,time_earlylate}.png (+ _excl)).
  - Best method, B_full: Richardson-Lucy/EM deconvolution of the all-station locations. Per-event kernel = sqrt(lambda_i) * Lf * u. lambda_i comes from the formal sd, with the exponent fitted by ML to D = (A-B)/2. Lf comes from the AxB moment identity (cov(G) - C_true). u is the empirical whitened D error shape. Iteration count is chosen by 2-fold burst-grouped cross-validation. Cross-checks: A_het (midpoint of halves), A_emp (purely empirical kernel), consistency subset, raw KDE, AxB excess kurtosis. Run with overlap events included and excluded (other family within +/-10 s; removes 5-65% of events).
  - Methods finding: real location errors are NOT Gaussian. They have a sharper core and heavier tails: 34-54% within r^2 < 0.5 vs 22% for a Gaussian, and 2.5-6% beyond r^2 > 9 vs 1.1%. Gaussian kernels give false sharpness; empirical-shape kernels fix it.
  - Synthetic recovery: B_full is best (fidelity 0.79-0.93 vs 0.33-0.67 raw; 0% false two-peaks under a Gaussian truth). Two blobs: resolved 100% at 200 m separation, 60-80% at 150 m; raw density needs ~300 m. Ring and streak are recovered. Core+halo cannot be told from a Gaussian. Resolution limit ~110 m sd along strike, 85-90 m down dip.
  - ARTEFACT: a uniform disc returns edge "horns" (dip ~0.35). So a dip of 0.2-0.5 means a flat-topped or bounded patch; only a dip > ~0.6 means separate sub-patches.
  - Consistency selection is BIASED: it inflates AxB covariance, and the subset's own D underestimates error by ~2x. So consistency-selected images cannot be calibrated.
  - Real families:
    - Fam 23: a thin band along strike, FWHM ~550 m x <=125 m (aspect ~4), with 2-3 low-contrast lobes ~200-250 m apart. p_dip 0.05 in both variants; model-free AxB kurtosis -1.8 +/- 0.45 (null -1.1 to 0.5) => flat-topped/bounded along strike. The strongest case for a non-Gaussian patch.
    - Fam 8: two lobes ~230-260 m apart along strike (dip 0.5, p 0.05, bootstrap two-peak rate 0.88 vs null 0.25-0.30). Ambiguous: two sub-patches or a flat-topped elongated patch.
    - Fams 18, 20: flat-topped and elongated along strike. Fams 17, 24: significant only in the excl run.
    - Fams 19, 21: diagonal elongation follows the error ellipse (likely under-deconvolved), so not trusted.
    - Population: patches are flatter than Gaussian (p_dip <= 0.05 in 5/22 incl and 7/21 excl; binomial p 0.004 and <1e-4). The fully model-free A_emp does not confirm this (low power).
    - No ring and no clear multi-asperity structure (dip > 0.6) is robust in both variants.
  - Time changes (each period deconvolved with its own kernel; null = 40 random contiguous blocks): pre vs post M7: p <= 0.05 in 1/22 (incl) and 2/17 (excl) => chance level. Early vs late: 2/22 and 2/21 => chance level. Raw shape differences early/late (10/22) track network improvement (formal sd falls 10-35%), not the source. Centroid shifts |z| > 2 in ~3/44 tests (chance); largest: fam 8, -17 m along strike after the M7 (z -2.7). Down-dip AxB spread of fams 13 and 24 is larger after the M7 (p 0.005-0.015): tentative, possibly the network change. Watch item: fam 23 is marginal for both splits (p 0.05-0.07) but keeps its band shape.
  - Caveats: assumes the full-solution error has the same normalised shape as D (untestable). Common errors (velocity model, overlap pull) count as truth. The null has no burst clustering. p floor 0.05 (20 simulations). Fams 4, 9, 11 skipped; fam 2 incl only.
  - Interpretation: LFE patches are elongated along strike and flat-topped or bounded (uniform slip-zone-like), not Gaussian, and show no resolvable sub-asperities above ~150-200 m. Patch shape does not change at the M7 or over 2008-2026 beyond chance.
- 2026-11-23 ~12:00 SPOTL OCEAN LOADING AT DEPTH + TIDAL REFIT + POROELASTIC TEST. This SUPERSEDES the earlier "ocean load makes slip sense and mu' undecidable" note (2026-11-23 ~03:00).
  - Scripts: scripts/sci_tidal_ocean_spotl.py (stages tests, stress, strainobs, validate, stress2, farcorr, fe, stress4, fit, fit2, poro, dipscan, post, figs), sci_tidal_spotl_lib.py, sci_tidal_spotl_fe.py, sci_tidal_spotl_ocpts.f.
  - Outputs: data/sci/tidal_spotl/ (stress_phasors_final.pkl, convergence_final.csv, fe_validation.csv, validation_*.csv, network_config_fits.csv, per_constituent_*.csv, ocean_scale_profile.csv, family_fits.csv, fit_summary.json, poro_surface_network.csv, poro_joint_tide_m7.csv, poro_summary.json, dip_rake_scan.csv, post_summary.json). Figures: figures/sci_tidal_spotl_{validation,stress,fits,families,poro,dip_rake}.png.
  - SPOTL 3.3.0.2 is installed in tools/spotl (user space, gfortran 8.5; notes in tools/spotl/LFE_INSTALL.txt). Examples ex1-6 pass.
  1. Validation: NOAA gauges (11): usawest (1/30 deg) + TPXO7.2 is best (M2 RMS misfit 1.8 cm, 1.0 cm at the 3 nearest gauges); global models 4-6 cm. PBO strainmeters: adding the SPOTL load cuts the calibration residual from 0.36 to 0.21 (B045 0.19->0.04, B934 0.48->0.17, B935 0.23->0.17, B933 0.55->0.47). All ocean models are indistinguishable. B045 areal strain is anti-phased under unit coupling, and gauge 2 is dead.
  2. Stress at depth: the earlier homogeneous half-space never converged; the layered Earth is 2-5x stiffer at 50-500 km. Final model: layered FE point load (Furlong 1-D) within 2 deg, SPOTL/Farrell plus a depth correction beyond. Converged for RL >=1.5 deg (sigma_n and mean within 2-4%, tau within ~10%). Local modulus 54.6 GPa at 29 km. M2 at the network centroid (kPa), ocean / body / total: tau(RL) 0.076 / 0.29 / 0.216; sigma_n 0.235 / 0.78 / 0.548; mean 0.60 / 1.02 / 0.66. The ocean load is roughly opposite in phase to the body tide.
  3. LFE-rate refit (43,772 units): RIGHT-LATERAL slip holds decisively: dlogL RL 2015 vs LL 27; bootstrap 0/48 prefer LL; robust to all 9 ocean models and all layering variants.
     - mu' = 0.092 +/- 0.013 (bootstrap 0.070-0.116). a*sigma = 0.63 kPa (0.58-0.71) with the local rigidity; the earlier 0.46 corresponds to mu = 30 GPa, so a*sigma scales with the assumed rigidity.
     - LFEs lead total tau by 13 +/- 2.5 deg (3 deg with body tide only). Best strike 280-290. Day-shift null z = 19.8; phase-scramble p = 0.004.
     - UNEXPECTED: body tide alone fits better than body + ocean (dlogL 2139 vs 2017; ocean-scale profile best at 0; 0/48 bootstraps prefer the ocean; ~9-23 after overdispersion phi ~7.9). Either the ocean load at depth is overestimated, the body tide is underestimated, or this is an LFE property. Must be addressed in the paper.
     - Per constituent: a*sigma M2 0.72, N2 0.57, K1 0.22, O1 0.23 kPa. The diurnals need ~3x more sensitivity than M2 (~2x with body only). mu': M2 0.10, N2 0.28, K1 -0.06, O1 -0.09. S2 is not identifiable (absorbed by the time-of-day term).
     - Per family (26): all RL and all positive shear sensitivity. Median a*sigma 0.71 kPa (IQR 0.60-1.32), median mu' 0.25. The westward gradient in lag and mu' remains (lag vs lon rho -0.59, p 0.002; mu' vs lon rho -0.68). 11/26 fit better with body tide only.
  4. POROELASTIC TEST (Shelly & Materna form: CFS = tau + mu(sigma_n - B*mean), tension positive; sign checks pass; dose-response reproduced):
     - Tides: best B = 0, mu = 0.1. A ridge runs over B 0-0.5, mu 0.1-0.25. B = 1, mu = 0.6 (S&M) gives a rate ANTI-correlated with CFS and is rejected (dlogL 2015, ~254 after phi). Rejected in 24/26 families, and also with body tide only (best B 0.3, mu 0.2).
     - M7: CFS < 0 needs mu >=0.48 at B = 1 (0.29-0.51 across families), 0.62 at B 0.7, 0.76 at B 0.5, 1.78 at B 0.
     - JOINT: NO single static (B, mu) explains both the tides and the M7 cessation. The best tidal point within the M7-allowed region (B 0.6, mu 0.7) is dlogL -569 (-72 after phi) from the tidal best and predicts only a 0.83 rate ratio vs the observed 0.45. The tidal-best parameters predict +2.0 kPa dCFS at the M7, i.e. a ~25x rate INCREASE.
     - Interpretation: tidal sensitivity implies weak coupling to normal/mean stress (mu ~0.1, B small), agreeing with Lu, Ide & Ren's tidal mu ~0.1. The M7 cessation needs strong poroelastic clamping (S&M). => The M7 silencing is NOT explained by the same static undrained poroelastic Coulomb response that governs the tides. A non-static or timescale-dependent mechanism is needed: e.g. drained vs undrained behaviour at different periods, permeability or fluid changes (Lu et al.), a nonlinear/threshold response to large steps vs small oscillations, or a dynamic-stress effect. KEY PAPER RESULT.
  5. Shelly et al. dip x rake test (their slope metric, strike 293): body only and converged total both give the maximum at dip 35, rake 180 (RL), with 40/180 close. The LL peak is negligible (0.05 vs 1.55 /kPa). A secondary LL peak appears only when the ocean load is too strong relative to the body tide (e.g. homogeneous half-space loading to 5 deg); that is likely the origin of their LL peak, unconfirmed without their supplement. The ML metric prefers a steeper fault (dip 55, rake 190-200; +377, ~48 after phi), at the grid edge. The slope metric is biased toward low-shear-amplitude orientations. Possibly consistent with Lu et al.'s steep moment tensor (76 deg) (coordinator's query, unverified).
  6. Caveats: 1-D layering (no 3-D slab); plane-stress body tide constant with depth; far-field sigma_zz/sigma_xz neglected; undrained instantaneous poroelasticity assumed; logL ~8x inflated (use bootstrap ranges); strainmeter calibration uncertain.
- 2026-11-23 ~13:00 SHARPENED PATCH FIGURE + SLAB COMPARISON.
  - New figure: figures/sharpened_patches_all_families.png (script scripts/plot_sharpened_patches.py), also in report v22. Panels: (a) map, (b) fault-plane view, (c) central-cluster zoom, (d) dip-direction (N23E) cross-section. It shows the B_full deconvolved images placed at the 3D locations, with the plate interface overlaid.
  - Slab models downloaded (public USGS data) into data/slab/: McCrory et al. 2012 (USGS DS633, DS633_Data.zip, modeled slab grid) and Slab2 Cascadia (Hayes et al. 2018, cas_slab2_dep_02.24.18.xyz from ScienceBase item 5aa312cde4b0b1c392ea3ef5).
  - Interface depth beneath the LFEs: McCrory ~28-31 km, deepening SOUTHWARD at the slab's southern edge (data end at ~39.76N); Slab2 ~25-30 km, deepening eastward. The two models differ by ~2-3 km and in contour orientation here.
  - LFE depth minus McCrory interface depth: ours median -0.4 km (59% above the interface); ours with the ~2.5 km depth-bias correction median -2.9 km (96% above); Shelly locations median -2.3 km (100% above, range -8.3 to -1.6). Versus Slab2: Shelly median -0.6 km (100% above).
  - => The LFEs lie just ABOVE the modelled plate interface (~0.5-3 km), i.e. in the overriding plate / accreted material at the slab's southern edge, not on the megathrust. Consistent with Shelly et al. 2026 (Pioneer Fragment, strike-slip edge fault) and Lu & Ide (edge/transform rather than megathrust). Caveat: slab models are poorly constrained at the edge, and our absolute depths have a ~2.5 km bias.
- 2026-11-23 ~13:30 CORRECTION to the ~13:00 "LFEs lie above the interface" statement (newest slab model added).
  - Added the newest slab model: Bloch, Bostock & Audet 2023, G3, "A Cascadia slab model from receiver functions" (doi 10.1029/2023GC011088). Data: GFZ doi 10.5880/FIDGEO.2023.033, saved in data/slab/bloch2023/ (data.zip with NetCDF4 grids t/c/m depth, masked and unmasked, plus control_points). Read with h5py.
  - It has receiver-function control stations right at the LFEs: XQ.ME38 (40.10N, -123.50) t 21.3 / m 30.0 km (quality A); XQ.ME39 t 18.2 / m 31.9; TA.O01C t 17.8 / m 28.3; NC.KMR t 17.1 / m 31.0. Slab2 is 2018, McCrory 2012, so Bloch 2023 is the newest.
  - Interfaces beneath the families (at Shelly locations): t (top of the low-velocity layer) median 20.1 km (18.8-21.2), c 22.0, m (slab Moho) 29.9 (29.5-30.5).
  - ALL 27 families (Shelly depths) lie between c and m: 3.3-8.0 km below t and 1.5-7.4 km above m. McCrory's interface (~28-31 km) here coincides with Bloch's slab MOHO, not the top.
  - => Interpretation depends on the model. With McCrory/Slab2 the LFEs sit 0.5-3 km above "the interface". With the 2023 receiver-function model they sit INSIDE the low-velocity layered package above the slab Moho. That package is the LVZ that Shelly et al. 2026 interpret as material accreted to the southern edge of the Gorda slab. This fits the LFEs being on a fault within or bounding that accreted unit / Pioneer Fragment.
  - Figure figures/sharpened_patches_all_families.png updated with Bloch t (blue dash-dot) and m (blue solid); report v23.
- 2026-11-23 ~12:30 SOURCE SPECTRA THROUGH TIME (scripts/sci_source_spectra.py; stages extract, extract_mf, analyse, pool, figs; outputs data/sci/source_spectra/: summary.json, pooled_tests.csv, pooled_curves.csv, scaling_classes.csv, scaling_beta_fit.csv, timeseries_network.csv, timeseries_family.csv, longterm_tests.csv, brune_sensitivity.csv, fam/, raw/ = 3.3 GB, deletable; figures figures/sci_source_spectra_{quakes,curves,timeseries,scaling}.png).
  - Method: within-family comparisons on the same channel and instrument epoch. Each event's S window is matched-filter projected onto the channel stack in 6 bands (1.25-13 Hz); the usable band is 2-6.5 Hz. Indices (log10): LO (2-3 Hz, size), MID ((3-4.5) - (2-3)), HFI ((4.5-6.5) - (2-3)), dD (RMS width of the 2-8 Hz S envelope; typical 0.645 s). Brune sensitivity: dHFI 0.31 and dMID 0.16 per unit ln(fc).
  - Controls: clean events only (no other event in -25..+20 s); metadata and noise change-point epochs; amplitude matching; PB-borehole vs surface split (a source change must appear in both); noise-window control; 200 placebo dates (2009-2021); even/odd halves.
  - Results (27 families pooled, amplitude-matched, z vs placebo): M7 step (+/-180 d): MID +0.014 (z 0.7), HFI -0.020 (z -0.9), LO +0.004 (z 0.5), dD +0.024 s (z 1.7). M7 restart (14/30/60 d): all |z| < 1 (dD z <=1.5). Petrolia: |z| < 0.6. Ferndale: |z| <=1.7. 7/142 tests have |z| > 2 (chance level).
  - Bounds (2 sigma): corner frequency within ~+/-18-25% at the quakes => stress drop at fixed moment changed by less than ~1.7-2x, amplitude by less than ~7%. Restart bounds are weaker (only 160-190 clean events; would detect a corner change >~1.6x; envelope width resolved to +/-0.035 s).
  - Fail the station-group test (path/station effects): M7 envelope broadening +0.037 s (z 2.5) on PB only, gone after 60-240 d; Petrolia surface-only HFI +0.15 (z 3.1).
  - Restart events: without amplitude matching, early post-quake events are larger (~+0.14 log10 in the first 14 d after the M7, and after Ferndale too). Noise also rose (z 2.4-2.8) => a detection-threshold selection effect. Amplitude-matched restart events are spectrally ordinary.
  - 18 yr: no source change common to both station groups (post- vs pre-Petrolia MID -0.02 PB vs +0.018 surface; HFI and dD |z| < 1.2). A surface-only HFI dip in 2016.5-2019.5 is a station artefact.
  - Bursts vs isolated (amplitude- and year-matched, permutation null): in-burst S envelopes are narrower by 8 ms (-1.2%, z -4.0; z -3.3 in each group). TENTATIVE: the null does not cover context such as noise or activity. No spectral difference.
  - Moment-duration scaling (size sorted on one station group, measured on the other; amplitude range 2.5-3.4x): duration barely grows (+0.03-0.06 s per decade, 2-4%). The spectral-slope sign flips with the band used to define size => beta (fc ~ M0^-beta) only bracketed, -0.9 to +0.5. Near-constant duration is favoured; self-similar (1/3) is not excluded.
  - NEW: individual LFEs differ in spectral shape by up to ~+/-0.2 log10, reproduced on independent station sets => real event-to-event source (or within-patch location) variability.
  - INTERPRETATION: the M7 changed WHEN the patches slip, not HOW they rupture. No change in source spectra, duration or size at any quake, at restart, or over 18 yr.
  - Caveats: absolute fc not resolved (2-6.5 Hz band; Brune assumed for stress-drop conversion); envelope widths are path-dominated; small restart samples; the 18-yr null uses 27 split points.
  - Disk: /home is ~92% full; raw/ (3.3 GB) can be deleted.
- 2026-11-23 ~14:30 DV/V INSTRUMENT CHECK (scripts/sci_dvv_instrument_check.py; outputs data/sci/dvv_instrument_check/: claims_table.csv, summary.json, decline_per_station.csv, decline_model_per_channel.csv; figures figures/sci_dvv_instrument_check{,_noise}.png).
  - Method: all dv/v claims re-run with the SWS-flagged instrument windows excluded on all components (B045: EH1 only). B933's problem also affects EHZ (reference CC 0.32 inside the window vs 0.62 outside). Variants: V0 original (reproduces the existing bins); V1 windows excluded; V2 = V1 + free offsets at the ends of the B933, BRIC, RVIT and BJES windows and at the KMPB 2023-10-17 maintenance; V3 = V2 + free offsets at the RBOW, HAYF and HALS epochs.
  - Borehole decline -0.056% (z -4.8; V2 model -0.069%, z -8.9): SURVIVES.
  - Surface decline V1 -0.122% (z -8.2); free-offset model -0.080% (z -5.9): SURVIVES, ~20% smaller.
  - Surface/borehole ratio: 2.1x originally -> 1.5x connected, 1.2x with free offsets. WEAKENS: drop "surface ~2x borehole".
  - Largest decliners (free offsets): KMPB -0.27, BRIC -0.15, RVIT -0.12, RBOW -0.12, B045 -0.12. The borehole B045 is as large as most surface stations.
  - Onset: hinge 2021-07 (bootstrap 2020-09 to 2022-02); 2021H2 z +0.3 borehole, -1.0 surface; no significant pre-Petrolia slope. Unchanged.
  - M7 surface step -0.046% (z -2.7); per-channel long-record surface -0.065 to -0.090% (z -3.4 to -4.8). SURVIVES. M7 borehole -0.018% (z -2.1), marginal.
  - Ferndale: surface z -1.6, borehole z -2.0, marginal. Cannot be measured at RVIT, BRIC or BJES, whose instrument problems began with Ferndale (RVIT on the day itself; plausibly shaking-induced). Petrolia: not significant.
  - Annual cycle z 8.6-9.5, peak days 252/262: SURVIVES unchanged.
  - BRIC ambient noise, with a free offset at the 2024-05-21 reinstall: 1-4 Hz decline -0.08 +/- 0.04 (vertical-only +0.06): FAILS. 2-8 Hz decline -0.27 (vertical-only -0.26 +/- 0.05): SURVIVES. M7 step vertical-only 2-8 Hz -0.76 (z -10.9); -0.60 (z -7.0) against a post-reinstall reference: SURVIVES.
  - KMPB noise decline: free offset -0.36 +/- 0.05; vertical-only -0.41: SURVIVES.
  - B045 noise: decline vertical-only -0.36 and M7 vertical 2-8 Hz -0.43 (z -4.1) SURVIVE. The Ferndale step is not on the vertical (WEAKENS).
  - Metadata epochs: none within 120 d of any quake; the closest are the BK reinstalls of 2024-05-21 to 06-20, ~6.5 months before the M7. Jump tests at all epochs since 2008 give |z| < 1.9.
  - With B933 removed, the only P-delay change at the M7 with |z| > 3 is KMR -2.9 +/- 0.7 ms.
- 2026-11-23 ~16:00 INTER-FAMILY SOURCE SPECTRA (scripts/sci_family_spectra.py; stages sc, accum, solve, analyse, figs; --mode u = plain-mean check; outputs data/sci/family_spectra/: family_spectra.csv, family_solutions_all_variants.csv, summary.json, scaling_tests.csv, scaling_robustness.csv, pair_scaling_tests.csv, close_pair_contrasts.csv; stage1/ 202 MB deletable but needed to rerun solve; figures figures/sci_family_spectra_{spectra,validation,scaling}.png).
  - Method: recovered the absolute per-family noise normalisation of the raw power (it differed 0.1-0.19 log10 between families). S-clean events (no other event in -7..+12 s); weights A^2/(A^4+4) give a typical-event spectrum. Per-station, per-year-matched ratios between families; joint robust LSQ with a per-family value plus a travel-time path term; event and station bootstrap. Indices: LO (2-3.1 Hz size), HFI ((4.9-6.1) - LO falloff), slope, and Brune d ln fc.
  - STRUCTURE: pairs < 3 km form clusters: central (1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 15, 16, 17, 18, 20, 22, 24, 25), south (3, 11, 14), west (8, 19, 26), east (23, 27); 21 isolated. Path-cancelled values are relative within clusters.
  1. Families differ a little: HFI chi2 41.8/22 (p 0.007); intrinsic sd 0.025 log10, i.e. ~8% in fc (range ~+/-25-35%); mostly driven by the west cluster (central alone not significant). LO intrinsic sd 0.044, i.e. ~11% in amplitude. Validation: borehole vs surface HFI consistent (r 0.47, chi2 p 0.96); even/odd r 0.54; vertical/horizontal r 0.58; robust to distance cut, path term and locations. LO shows a borehole/surface inconsistency (some path/radiation contamination). Effective Q ~100 from the path term.
  2. Scaling, within clusters, permutation nulls:
     - SHORTER RECURRENCE -> higher corner: rho -0.51 (p 0.022), Brune rho -0.60 (p 0.006); same sign in 13/13 variants, p < 0.05 in 7/13; not a count/SNR artefact. ~16 covariates tested, so SUGGESTIVE only.
     - Patch size: HFI vs deconvolved size rho -0.40 (p 0.10, n 18); slope consistent with fc ~ 1/L after noise correction, but zero not excluded; sign negative in 12/13 variants.
     - Typical amplitude (LO) vs patch size: NO relation (slope +0.06, 95% -0.36..+0.56). Rejects whole-patch rupture at constant stress drop (+2.2) and constant slip (+1.2).
     - Depth, along-strike position, station distance, slip per event: not significant within clusters. In the global solution LO vs depth rho 0.73 is a cluster-level path effect.
  3. Interpretation: the size range between families is too narrow (+/-11%) to separate self-similar from constant-duration scaling (consistent with the within-family bracket beta -0.9..+0.5). Typical LFE moment is NOT set by patch size; duration possibly is (Brune corner for a ~280 m radius = 2.8-4.9 Hz, in band). So stress drop or slip varies with the patch rather than whole-patch constant-stress-drop rupture. Tentative: recurrence/loading rate may control LFE dynamics.
  - Caveats: absolute fc not resolved; per-family differences only 1-2.5 sigma; values relative within clusters; the recurrence link fails strict multiple-testing correction.
- 2026-11-23 ~17:00 DEPTH EXTENT OF THE DV/V DECLINE (scripts/sci_dvv_depth2.py: stages depthreg, noise, noisefit, lfefit, tables, kernels, invert, diagnose, figs; sci_dvv_depth2_measure.py, sci_dvv_depth2_kernels.py; outputs data/sci/dvv_depth2/ (191 MB; start with summary.json); figures figures/sci_dvv_depth2_{sensor_depth,freq_lapse,kernels,posterior,variants}.png).
  - ANSWER: best supported = top few hundred metres; ~km or deeper is disfavoured but not robustly excluded for the decline. Decline z50 ~0.1-0.3 km, z90 ~0.2-0.7 km; M7 step shallower (z50 ~50-150 m). The constraint comes mainly from KMPB ambient noise; without it the depth is unconstrained.
  1. PB sensor depths (IRIS metadata): B933 139 m, B935 152, B047 175, B046 188, B045 218, B932 412, B934 492, B049 592. B933 and B935 are unusable after cleaning. Decline: surface mean -0.113% (6 sites) vs borehole -0.058% (6); difference 0.051 +/- 0.039 (z 1.3). NO depth trend within the boreholes 175-592 m (+0.02 +/- 0.12 %/km): B932 (412 m) and B934 (492 m) decline ~-0.07%, like the shallow sensors. M7: surface -0.050 vs borehole -0.026. Stations 5-11 km apart differ by 2.6-3.5 sigma, so the change varies over <=10 km (argues against a smooth deep regional source).
  2. LFE coda sub-bands (6 families; V2 cleaning; 29 placebos per channel): surface decline is concentrated in the EARLY coda (2-4 Hz early -0.123 vs late -0.039, z -3.8); boreholes show no lapse dependence. No significant frequency dependence. M7 surface 2-4 Hz early -0.086 vs 4-8 Hz +0.023 (z -2.1).
  3. Noise sub-bands (1-2 / 2-4 / 4-8 Hz): KMPB -0.29 / -0.34 / -0.42; BRIC -0.06 / -0.26 / -0.17; B045 -0.26 / -0.52 / -0.19; HAYF ~0. Early coda > late coda at all three (z 3-11).
  4. Injection tests: paired LFE-coda injections are recovered at 0.996-1.001; the old unpaired fits gave 0.10-0.72. Noise: linear interpolation on the 20 Hz grid under-applies the stretch at 4-8 Hz by up to ~50%; band-limited injection recovers 0.96-1.0.
  5. Inversion: own thin-layer Rayleigh/Love solver (validated), Furlong 2024 model plus shallow LVZ variants, body-wave kernels, buried-receiver treatment, nuisance surface-wave fractions.
     - Decline: uniform H 0.25 km (0.16-0.37), z50 0.13, z90 0.23; exponential D 0.28 km (0.12-0.70), z50 0.19, z90 0.65 (0.28-1.6); two-layer bimodal, P(z50 > 1 km) = 0.24.
     - Velocity-model sensitivity: thin LVZ deeper (uniform z50 0.20; exponential z90 1.1); no LVZ broad.
     - M7: uniform z50 0.065 km, z90 0.12. KMPB noise best fit H ~0.2-0.5 km.
     - The cross-station borehole/surface block alone leans deep (P(z50 > 1 km) ~0.8), but this flips shallow if boreholes are allowed to see near-surface reverberations.
  - Interpretation: a near-receiver change in the top few hundred metres of weathered or fractured rock, deeper than a soil layer of tens of metres. Consistent with non-healing shaking damage plus possible near-surface fluid changes. A km-scale regional process is not required.
  - Caveats: relies mainly on one station's noise; B045's 2-4 Hz peak cannot be fit by fundamental modes (higher modes or reverberation?); large misfits (errors inflated 2-29x); 1-D, fundamental-mode-only kernels; only 6 families in the sub-band LFE analysis.
  - OPEN TENSION: boreholes at 412-592 m decline as much as the 175-218 m sensors, which by itself suggests the change extends below ~0.5 km. This conflicts with the shallow inversion, unless borehole sensors see the near-surface change through surface-reflected or reverberated waves.
- 2026-11-23 JOINT SOURCE-RECEIVER SEPARATION OF DV/V [NOT VALID (user, 2026-11-26): S-aligned stretch couples timing into dv/v, lambda=300 over-smooths toward zero, 8-station panel; do NOT cite its "null source terms". Superseded by the 2026-11-26 27x27 joint shift+stretch separation] (scripts/sci_dvv_source_receiver.py + sci_dvv_source_receiver_analyze.py; outputs data/sci/dvv_source_receiver/, summary.json; figures figures/sci_dvv_source_receiver_{curves,family,nulls,common,synth,coherence}.png).
  - Method: model d = R_C(t) + S_F(t) + per family x channel offsets, fitted to 1.83 M instrument-cleaned V2 rows (EXCL windows dropped, free offsets at BREAKS2). Gauge: sum_F S_F = 0 (hard constraint); only family deviations dS_F are identifiable, the common deep term is not. Shared node grid: 61 d, 15 d for 120 d after each quake, breaks at Petrolia/Ferndale/M7. lambda = 300 (sensitivity at 100/1000: RMS change 0.008-0.013% vs bootstrap SD 0.037%). Sparse exact LSQ with CC weights + Huber.
  - Primary panel (balanced): 8 long-record stations (PB B045, B046, B047, B049, B932, B934, KMR, KMPB), 26 channel-segments, 25 families. The 2019+ BK stations are a sensitivity test.
  - Errors: honest SE = max(bootstrap, placebo, label permutation). Bootstrap is calibrated (split-half ratio 0.9-1.1). Placebos understate the noise at the M7 by ~2x. Cochran Q/dof ~0.4-0.9, so the SE is somewhat conservative.
  - Limitation: changes during the silence are not separable from the coseismic step, because there are no LFEs to measure. The model reports a step, a 60-d transient, and their total.
  1. Family-specific source terms are null (Q, 24 dof; Q / p / tau95): M7 step 12.7 / 0.97 / 0.030%; 60-d transient 13.1 / 0.96 / 0.13%; total 9.5 / 0.996 / 0.10%; 4-yr decline 15.0 / 0.92 / 0.062%; Ferndale 21.3 / 0.62 / 0.035%; Petrolia 13.0 / 0.97 / 0.020%.
     - No family has |z| > 1.6. Regressions on silence duration (1st/10th event) and on modelled dp: Holm p = 1. Slope bounds: < 0.0027 %/day, < 0.08 %/kPa. The all-channel variant is also null.
     - Lead: family 27, 60-d transient -0.15 +/- 0.06% (z -2.7). Stable under station deletion but not significant after correction for 25 families (Bonferroni p 0.17-0.24).
     - No spatial pattern (along-strike, depth, distance to M7). The along-strike slope has z_boot 3.6 but permutation p = 0.30, driven by family 27.
  2. The common deep term is bounded only (apparent w_S*S_bar): M7 90-d: common mode -0.039 +/- 0.029% (95% [-0.095, +0.018]); B047 -0.005 +/- 0.020; HAYF +0.018 +/- 0.034. Damage-only bound: a deep drop larger than 0.044% is excluded. Decline: common mode -0.067 +/- 0.028% (95% [-0.12, -0.01]), equally consistent with near-surface decline at every station. Smallest station B046 -0.033 +/- 0.026. Damage-only bound >= -0.074%.
  3. Stress sensitivity: apparent bounds |M7| <~0.03-0.09%, decline <~0.08-0.12%.
     - Local (within 10 km, w_S 0.05-0.12): M7 <=0.25-1.9%, i.e. <=1.1-8 per MPa for |dp| = 2.3 kPa. Deep distributed (w_S 0.35-0.8): <=0.04-0.27%, i.e. <=0.16-1.2 per MPa.
     - Expected for the LFE zone: 0.01-0.1 per MPa (lab 1e-4-3e-2 per MPa; SAFOD 0.24 per MPa at 1 km), i.e. 10-1000x below our bounds.
     - Conclusion: this rules out percent-level local changes (MPa-scale pore-pressure transients or damage) but not kPa-level static stressing.
  4. Synthetics (real design): leakage floor 0.015% (step), 0.06% (transient), 0.03% (decline). Injected family steps recovered with slope 1.10; other-family leakage 0.019% RMS. A common -0.03% step does not leak into dS_F. Synthetic noise is only 0.5-0.7x the real noise. Local bounds scale as w_true/w_assumed; the factor-of-10 uncertainty in w_S dominates.
  5. w_S is not measurable: inter-family coda coherence is at chance (gamma ~0.1), and only 0.2-0.3 even for direct S.
  - Answer to the user's question "can't we see deep changes": the shared deep path is not identifiable from coda stretching alone. Family deviations are null at the ~0.03-0.1% level. Deep changes are bounded but not detected.
  - Caveat: coda windows end at the noise level (fixed windows would be cleaner; not redone).
- 2026-11-23 DEEP VS SHALLOW DV/V SEPARATION [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] (scripts/sci_dvv_deep_shallow{_measure,,_repdl,_rep,_summary,_figs}.py; outputs data/sci/dvv_deep_shallow/: summary.json, deep_estimates.csv, station_directS_coda.csv, shallow_from_directS.csv, tension_*.csv, swin_station_terms.csv, clock_*.csv, synthetic_recovery.csv, rep/; figures figures/sci_dvv_deep_shallow_{deep,directS,lapse,clock,repeaters}.png).
  - Honest SE = max(bootstrap, robust placebo). The robust placebo drops 1 of 15 placebos, the 12.25-yr shift whose fake window falls in the 2008-12 instrument-problem era; keeping it raises the decline SE to ~0.034%. EXCL/BREAKS2 applied everywhere.
  1. Direct-S travel-time inversion (main result).
     - Data: stacks of 100 isolated LFEs (50 in 182 d post-mainshock), 27 families x ~70 channels; S and P delays at 200 Hz with bootstrap errors. A per-stack origin term is removed, so only relative path delays are used (cancels origin time and common clock).
     - Deep layer (z >=1 km, uniform), preferred empirical delay/coda-ratio model [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] with surface and borehole stations separate: M7 -0.002 +/- 0.009% (95% -0.020...+0.016); decline -0.002 +/- 0.009%. Other models: kernel joint model (h 0.1-1 km) -0.005 to -0.017 +/- 0.009%. Station terms free: M7 -0.04 +/- 0.06, decline -0.08 +/- 0.05 (weak). Deep annual amplitude <=~0.005%.
     - The coda common mode from source-receiver (M7 -0.039 +/- 0.029, decline -0.067 +/- 0.028) is therefore NOT deep. Decline excluded at 7 sigma with the robust error, 1.9 sigma with all placebos.
     - Synthetics: deep-only injection recovered x1.24-1.30 (M7), x1.03 (decline). Realistic shallow injections leak <=0.004% into the preferred estimate.
     - Coda is more near-surface-sensitive than the body-wave kernel: S delay per unit coda dv/v is 1.7-2.1 s vs ~8 s predicted. So the kernel model misfits (chi2r 2.4) and the empirical model is preferred.
  2. Shallow layer, from surface-station S delay relative to the borehole mean. Decline: KMPB +7.5 +/- 1.1 ms, RBOW +5.6, KMR +4.9, HAYF +4.6 => about -4 to -6% in the top 100 m (-2 to -3% over 300 m). M7: RBOW +4.3, SPRL +3.6 ms => -2.5 to -3.5% in the top 100 m. These conversions depend on the velocity model (about 3x larger without a low-velocity zone).
  3. Borehole tension: partly resolved, about 2 sigma. Decline: borehole S delay scales with the borehole coda decline. Onset window [S+/-0.4 s], which excludes the surface ghost: 7.5 +/- 3.2 s per unit. A change entirely above the sensors predicts 0 (chi2r 11); a change just below predicts ~8 (chi2r 2.0). So the borehole decline extends below 0.4-0.6 km but not below 1 km. Supporting: borehole late coda (15-25 s) -0.020 +/- 0.008% vs surface -0.006 +/- 0.010%. Only 6 stations; leverage mainly B045 vs B046/B049. M7: borehole ratio 0.1 +/- 1.9, so the M7 change is above the sensors (consistent with depth2 z50 50-150 m).
  4. Timing check: monthly S wander is 1.7-3 ms RMS. Steps: B933 2021-11 (known); KMPB 2016-02 +4.6 ms (new, unexplained); PRDS 2024-06 -3.8 ms (BK reinstall period); B049 2024-12 -3.3 ms (z -3.2); BRIC 2022-11 (in its excluded window). KMR S-P decline +4.2 +/- 2.5 ms (not a clock drift, 1.7 sigma). The first post-M7 month has a ~15 ms PB/NC vs BK offset, so the direct-S 60-d transient is not interpretable.
  5. Ordinary repeating earthquakes: NCSN M >=1.5 2015-2026, NCEDC waveforms at 9 stations. 353 clusters at CC >=0.95: 218 deep (median 19 km), 73 shallow (median 8 km). Coda S+3-20 s, 2-8 Hz, same time model.
     - Network means: deep M7 -0.043 +/- 0.010%, shallow -0.066 +/- 0.008%, difference +0.020 +/- 0.013. Decline: deep -0.025 +/- 0.008, shallow -0.028 +/- 0.006, difference +0.006 +/- 0.008. This independently confirms the M7 drop and the decline. No source-depth dependence in the network mean, so the change is receiver-side.
     - LEAD (coordinator's check of rep/rep_fit.csv): at the two largest-decline stations, deep repeaters show about twice the decline of shallow ones. KMPB -0.112 +/- 0.027 vs -0.054 +/- 0.013 (diff 1.9 sigma); B045 -0.103 +/- 0.021 vs -0.051 +/- 0.011 (2.2 sigma). Others go the other way (B046, B047), and the network mean difference is ~0. Not significant over 9 stations. Could be path or azimuth differences between the cluster sets.
     - 2026-11-25 LEAD CLOSED: per-station deep-minus-shallow decline differences (from data/sci/dvv_deep_shallow/rep/rep_fit.csv, bootstrap SE): KMPB -0.058+/-0.030 (z -1.9), B045 -0.052+/-0.024 (-2.2), B932 +0.034+/-0.012 (+2.9, opposite sign), B046 +1.0, HAYF +0.7, B047 +0.6, KMR -0.7, BRIC -0.5, B049 0.0. Inverse-variance mean +0.006 +/- 0.006% (null). chi2 19.3/9 dof (p 0.02) = heterogeneity with both signs => station/path scatter or understated bootstrap SE (x1.5 SE gives p ~0.5), not a systematic deep decline. M7 deep-minus-shallow: mean +0.020 +/- 0.011%, chi2 14.0/9 (p 0.12), null. Conclusion: no source-depth dependence of the decline or M7 drop; changes are receiver-side/shallow.
     - Errors are cluster-bootstrap only (too few pre-2021 pairs for a placebo). Offshore catalog depths are uncertain.
  6. Fixed lapse windows: decline, surface: 3-8 s -0.100 +/- 0.015%, 8-15 s +0.005, 15-25 s -0.006. Boreholes: -0.053 / -0.024 / -0.020. M7, surface: -0.121 / -0.035 / 0.000. Boreholes: -0.04 to -0.05 at all lapse times. The joint shift+stretch fit was too noisy to use.
  - CONCLUSION: the deep crust (>=1 km down to the LFEs) did not change at the M7 or over the decline [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)], to about +/-0.02% (95%). The changes are in the upper crust at each receiver: the M7 change in the top ~100 m, the decline in the top hundreds of metres, reaching about 0.4-0.8 km at boreholes (2 sigma).
  - The intermediate files rep/wf_raw.npy and rep/wf_1_12.npy (6.3 GB) were deleted; rerunning the load stage regenerates them.
- 2026-11-24 SOURCE-REGION DV/V FROM S-P TIMES (scripts/sci_dvv_source_region{_measure,,_rep,_comp,_figs,_sp}.py; outputs data/sci/dvv_source_region/: summary.json, timefit_network.csv, timefit_reccorr.csv, family_terms_*.csv, synthetic_*.csv, placebo_repeaters_as_sources.csv, comp/, rep/, sp_scan.csv; figures figures/sci_dvv_source_region_{estimates,timeseries,synth,family,spscan}.png).
  - Why S-P: S-P is origin-time- and clock-free. A change in a volume around all sources is otherwise absorbed by the origin term, and it trades off with centroid depth (dz ~ -2*H*eps). This follows Fable's design.
  - Method: 555 epoch stacks, 27 families, ~400 isolated LFEs each. Breaks at Petrolia, Ferndale and the M7, and again 60 d after each. The 0-60 d window is one stack per family with 5-230 events. P and S delays measured per channel; median bootstrap SE: P 9 ms, S 4 ms. Joint fit per family and stack: dt0, dx, dy, dz and eps, with 3D travel-time gradients and kernels. A network time model runs across families. Honest SE = max(bootstrap, placebo); placebos are date shifts of 5.25-12.25 yr, 1.5-2x the bootstrap.
  - Results, 10-km sphere / 5-km sphere, receiver-corrected with the deep_shallow station S terms: M7 step -0.07 +/- 0.14% / -0.16 +/- 0.28; Restart 0-60 d -0.15 +/- 0.11 / -0.29 +/- 0.21; Ferndale -0.06 +/- 0.12 / -0.15 +/- 0.23; Decline +0.04 +/- 0.07 / +0.08 +/- 0.15.
  - 95% bounds (10-km): M7 -0.36 to +0.21; restart -0.37 to +0.07; Ferndale -0.30 to +0.17; decline -0.10 to +0.19. This excludes damage or fluid effects of >=0.3-0.4% in 10 km (>=0.6-0.7% in 5 km), 3-4 orders of magnitude above the poroelastic expectation.
  - Slab model (5 km), which separates S and P (uncorrected): M7: eps_S -0.06 +/- 0.07, eps_P 0.00 +/- 0.19, d ln(Vp/Vs) +0.06 +/- 0.14. Restart: -0.08 / +0.07 / +0.12 +/- 0.12. Ferndale: +0.04 / +0.03 / 0.00. Decline: -0.08 / -0.14 / -0.07 +/- 0.10. So there is no Vp/Vs change: no evidence of the fluid dilatancy/drainage proposed by Lu, Ide & Ren, within ~+/-0.2-0.3% (95%).
  - Per-family terms are homogeneous (Cochran Q p >=0.97).
  - The small negative restart value is near-receiver and compositional: surface stations -0.66 +/- 0.32 vs boreholes -0.01 +/- 0.51 (5-km). Composition-matched stacks roughly halve it: -0.13 +/- 0.07 matched vs -0.23 all.
  - Centroid shifts (corrected, 5-km): M7 dz +0.7 +/- 5.5 m, restart -5.9 +/- 5.8 m. S-only fingerprint: restart dx/dy/dz all < +/-5 m. The raw Ferndale dz of +15 m and the boreholes-only decline dz of -28 m are receiver S-pattern aliasing. So the restart LFEs are at the same place to within ~5-10 m.
  - Synthetics: waveform-level 5-km sphere -0.2% recovered -0.197 to -0.206 (ratio 1.00). Location shifts dz +10/+20 m and dx +30 m leak 0.000 once location is solved (0.128%/10 m if dz is fixed). A slab change seen by the sphere model has kernel ratio 2.6. A restart-only change stays in the restart term.
  - Placebos with repeaters as sources are weak, because single events are 4-60x noisier: 19-km class +0.02 +/- 0.64 corrected; decline +1.25 +/- 0.56 bootstrap only, ~2 sigma.
  - The 19-km repeater receiver correction is too noisy (2-6 ms per station; 15-31 clusters span the M7) and was not used for the primary. The systematic leakage from the receiver correction is -0.04 to -0.05% (10-km).
  - Splitting is not recomputed: the existing SWS bound is ~1-2 ms over the whole path. Source-side S-to-P conversion scan: nothing robust (inconsistent interface heights, peak at the edge of the search). Repeaters deeper than 30 km: none span the M7.
  - Caveats: the sphere design cannot separate eps_S from eps_P, and the slab eps_P is weak. The common-mode receiver S-P change is unconstrained, so the correction is model-dependent. In the 3D model, Vs = Vp/1.78 and take-off angles are shallow (cos i ~0.3).
  - OVERALL CONCLUSION, combining all deep tests: no deep change anywhere. 1 km to the LFEs along the paths: within +/-0.02% (direct S). Within 10 km of the LFEs: within ~+/-0.3% (95%; S-P), for the M7, the restart, Ferndale and the decline. Vp/Vs is unchanged, and restart locations are unchanged to within ~5-10 m. All observed velocity changes are in the top ~0.1-0.8 km under the stations.
- 2026-11-24 A) BK.JEWT AMBIENT-NOISE DV/V, full record 2023-08-23 to 2026-11-23. Station: JEWT sits above the LFE families, 2-8 km horizontally. Script: scripts/sci_noise_dvv_jewt.py (stages local, download, m7local, dvv, power, compare, plot); imports sci_noise_dvv.py unchanged. Outputs: data/sci/noise_dvv_jewt/ (jewt_noise_steps.csv, series, recovery windows, longterm fits, lapse steps, power regression, correlations, m7_62d_* interim). Figures: figures/sci_noise_dvv_jewt_{timeseries,m7,steps,compare,power,m7_62d}.png.
  - Data: 1189 days, only 2 missing. STS-5A, flat 0.05-10 Hz. StationXML epoch break at 2024-02-28 (identical response), given a free offset. Reference: the pre-M7 mean. 196 placebo dates.
  - Bands: the user's 0.1-1 Hz (24 h, 600-s segments, coda 10-60 s, cross-components only, because the 0.1-1 Hz autocorrelation coda is the whitening-taper response), 1-3 Hz (coda 3-30 s) and 3-5 Hz (coda 1-8 s), plus the method bands 1-4 and 2-8 Hz (09-11 UTC).
  - M7 30-day step: autocorrelations (AC) ~0 in every band (1-3 Hz +0.006 +/- 0.030). Cross-components (SC): 1-3 Hz 24 h -0.079 +/- 0.034 (z -2.3); 1-3 Hz 09-11 UTC -0.18 +/- 0.06 (z -3.2, 0/196 placebos as low); 1-4 Hz -0.19 +/- 0.08 (z -2.5); 2-8 Hz SC -0.07 +/- 0.06; 3-5 Hz not resolved; 0.1-1 Hz SC -0.60 +/- 0.24, but NOT velocity: it tracks microseism power (r -0.46), and the annual amplitude falls from 0.13 to 0.03% with power as a regressor. Same calendar date in other years (1-3 Hz SC): 2023 +0.01, 2025 -0.05, so part of the step is the winter low.
  - Lapse dependence: the SC drop is entirely in the early coda (3-10 s: -0.16 to -0.27; 2-8 s: -0.29); the late coda shows nothing. So it is shallow or near-station, or a wavefield change.
  - Recovery (SC, 09-11 1-3 Hz): days 1-10 -0.28 +/- 0.11, days 11-25 -0.20, days 26-60 -0.22, days 61-120 -0.09, days 241-365 ~+0.02. Velocity was at its low during the LFE silence, with no recovery inside the silence; recovery took 2-4 months (fitted tau ~20 d, permanent part -0.07 to -0.10% at 1-3/1-4 Hz SC). AC stays ~0.
  - Other events (M4.8 2023-10, M5.25 2024-12-15, M5.1/M5.6 2026-06): no consistent step.
  - Annual cycle: 1-4 Hz 0.128 +/- 0.014%, peak ~Jul 19 (dry-season maximum, like BRIC); 1-3 Hz 0.037%.
  - Trend: not determined (3.25 years can't separate a permanent M7 offset from a trend). No sign of the post-2021 decline seen at KMPB, BRIC and B045.
  - Comparisons: matches LFE coda at JEWT (HHE -0.10, HHN/HHZ ~0); monthly r with HHE 0.75. At the M7, JEWT is like KMPB and far below BRIC (-0.29/-0.64) and B045 (-0.34/-0.75). SC correlates with the other stations' 2-8 Hz SC (r 0.6-0.8), a regional component (wavefield or hydrology).
  - Caveat: the SC/AC difference could be noise directionality (storms, aftershocks) rather than velocity.
- 2026-11-24 B) JEWT 2-day moving stacks, 62 days around the M7. Script: scripts/sci_noise_dvv_jewt_2day.py (made in the main session). Output: data/sci/noise_dvv_jewt/m7_2day_moving.csv. Figures: figures/sci_noise_dvv_jewt_m7_2day.png (all/AC/SC) and _2day_sc.png (cross-components only, per pair).
  - 1-3 Hz: AC/ALL flat within +/-0.04%; SC drifts to -0.15 to -0.2% during the silence and stays there into January.
  - 3-5 Hz SC: erratic (-1% in days 1-4, +1.5% on Dec 10-11); pre-M7 swings already +/-0.9%. 0.1-1 Hz: swings +/-1%.
- 2026-11-24 C) Multi-station single-station cross-component noise dv/v in the user's bands around the three quakes. Script: scripts/sci_noise_dvv_bands_quakes.py (main session; stages correlate, dvv, plot).
  - Data: data on disk (-35 to +30 d), ~22 stations per quake, whole-day one-bit correlations; bands and coda windows 0.1-1 Hz 8-50 s, 1-3 Hz 3-25 s, 3-5 Hz 2-15 s. Only EN/EZ/NZ pairs with median CC >=0.3 are used. Step = post days 1-15 minus pre days -30 to -1.
  - Outputs: data/sci/noise_dvv_bands_quakes/ (ccf_*.npz, daily_pairs.csv, daily.csv, steps.csv). Figure: figures/sci_noise_dvv_bands_quakes.png.
  - Median steps (Petrolia / Ferndale / M7): 0.1-1 Hz: +0.13 / +0.04 / +0.03 (no drop); 1-3 Hz: -0.11 / -0.15 / -0.15 (9 of 14-22 stations below -2 sigma); 3-5 Hz: -0.10 / -0.15 / -0.10. Largest M7 1-3 Hz drops: BLAS -0.6, B046/B047 -0.39, RBOW -0.38.
  - The drop appears only above 1 Hz, consistent with a shallow change.
  - CAVEAT: all three quakes are in December (winter-rain onset), so part of each step may be seasonal; ~2-month windows can't separate the two. The same-date-other-years check at JEWT suggests a -0.05% winter part.
  - Errors: 5-d block bootstrap and in-window placebos (limited).
- 2026-11-24 JEWT cross-component-only full-record view (scripts/sci_noise_dvv_jewt_sc_full.py -> figures/sci_noise_dvv_jewt_sc_full.png and data/sci/noise_dvv_jewt/jewt_sc_full_summary.csv). Re-plots existing JEWT products (no reprocessing) as cross-component-only (EN, EZ, NZ per pair + combined 5-day/10-day/monthly) over the whole JEWT record 2023-08-23..2026-11 (station installed Aug 2023, so Petrolia 2021 and Ferndale 2022 are not covered), bands 0.1-1, 1-3, 3-5 Hz.
  - Results (combined SC): 1-3 Hz M7 step -0.079% (placebo sd 0.034, z -2.3), drop to ~-0.10% held through ~May 2025, recovery to 0 by ~Oct 2025, seasonal amp 0.032%. Note a similar-size dip in Feb-Apr 2024 (winter, near the 2024-02-28 StationXML epoch change), so the M7 drop is only ~1x the largest non-quake excursion.
  - 3-5 Hz: step -0.097% (placebo sd 0.165, z -0.6, not significant), slow drift to -0.3..-0.5% through 2025. 0.1-1 Hz: -0.60% (z -2.5) but microseism-power dominated, not reliable.
- 2026-11-24 The joint noise+direct-S deep fit agent was stopped at the user's request (not wanted).
- 2026-11-24 JEWT 2-day BACKWARD moving stacks (day d = CCFs of d-1 and d; no future leakage), whole record 2023-08-23..2026-11, cross-component only (EN, EZ, NZ, all three pass pair selection in all bands), ref = mean of all pre-M7 days. Script scripts/sci_noise_dvv_jewt_2day_back.py -> data/sci/noise_dvv_jewt/jewt_2day_back.csv, figures/sci_noise_dvv_jewt_2day_back_{full,m7}.png (trailing 30-day median line; a centred mean was rejected because it smears the M7 drop backwards, and a trailing mean was rejected for spikes from bad days at the Feb 2024 gap).
  - Results: 1-3 Hz level ~+0.03% before -> ~-0.07% by Jan 2025 -> 0 by ~Sep 2025, but the decline begins late Nov 2024 (dip ~Nov 22) and first post-M7 days are aftershock-contaminated, so the sharp step (days 1..15 minus -30..-1) is -0.001% (daily scatter 0.059%).
  - 3-5 Hz step -0.21% vs daily scatter 0.22% (not significant); Dec 5-8 off-scale (aftershocks). Winter dips of similar size in Feb-Apr 2024 and Jan 2026. 0.1-1 Hz unreliable (microseism power).
- 2026-11-24 Running (as of this entry): (1) on-disk band run for all ~38 stations, all 235 on-disk days (W -60..+60), output data/sci/noise_dvv_bands_ondisk/ via env overrides NDVV_OUT/NDVV_W0/NDVV_W1/NDVV_JEWT/NDVV_FIG added to scripts/sci_noise_dvv_bands_quakes.py, plus new 'stations' stage (per-station figures per quake); (2) background agent downloading full-record SC noise dv/v for all 26 other stations (scripts/sci_noise_dvv_sc_full.py, data/sci/noise_dvv_sc_full/).
- 2026-11-24 ON-DISK BAND RUN DONE (all 235 on-disk days, window -60..+60 d, JEWT included): data/sci/noise_dvv_bands_ondisk/{ccf_*.npz (81 station-quake files), daily_pairs.csv, daily.csv, steps.csv}; figures/sci_noise_dvv_bands_ondisk.png and figures/sci_noise_dvv_bands_ondisk_stations_{petrolia,ferndale,m7}.png (new 'stations' stage: per-station daily SC dv/v, 3-day mean).
  - Coverage: Petrolia -40..+50 d (15 stations), Ferndale -30..+50 (14), M7 -31..+36 (23; PB boreholes only to +18 d at M7).
  - Median station step (days 1-15 minus -30..-1), 1-3 / 3-5 Hz: Petrolia -0.11/-0.13% (z<-2 at 8/14, 6/14 stations; none z>+2), Ferndale -0.14/-0.19% (9/13, 6/11), M7 -0.15/-0.12% (9/23, 9/23; 2 positive). Same as the -35..+30 run (old medians -0.11/-0.10, -0.15/-0.15, -0.15/-0.10).
  - Station-median curves show no recovery within +50 d after Petrolia/Ferndale (stay ~-0.1 to -0.2%).
  - Largest M7 drops: B047 1-3 Hz -0.39 (z -15), B046 -0.38, BLAS -0.60, BRIC -0.25 (3-5 Hz -0.75), SPRL 3-5 -0.51, PRDS 3-5 -0.64; null at B045, B935, KMPB, KMR, JEWT. 0.1-1 Hz unusable.
  - Caveat unchanged: all three quakes are in December (seasonal confound).
  - Full-record SC run (scripts/sci_noise_dvv_sc_full.py) still downloading, ~15 h, started 2026-11-24 19:26 PST.
- 2026-11-24 ~23:30 TIME-LAPSE TELESEISMIC RECEIVER FUNCTIONS DONE. Scripts scripts/sci_rf_{catalog,download,compute,static,timelapse,power,model,summary,raysum_prep,model_raysum,rfpy_check}.py, run_sci_rf_all.sh, run_sci_rf_post.sh; waveforms /data/wsd02/maleen_data/MTJ_RF/wf; outputs data/sci/rf_timelapse/ (summary.json, station_table.csv, network_combined.csv, results_all.csv, power_*.csv, power_corr_*.csv, model_raysum.csv, static_picks.csv, qc_all.csv); figures figures/sci_rf_timelapse_overview.png, sci_rf_power_model.png, sci_rf_rfpy_check_KMPB.png, per-station sci_rf_static_*/timelapse_*/power_*. New conda env 'rf' (python 3.10, numpy 1.24) holds PyRaysum 1.0.0 + RfPy 0.1.2 (user-approved; would not build in lfe). Fixed pandas read_json(str) bug in sci_rf_summary.py (io.StringIO).
  - Method: 5,800 USGS M>=5.5 30-95 deg 2008-2026; iterative time-domain RFs a=1,2.5,5,10 + modified Wiener (Audet 2010); QC SNR>=3, fit>=80% (accepted 17-201 RFs per station; 14 stations with enough for time-lapse); matched-geometry (30 deg baz x 2 slowness bins) contrasts: steps at Petrolia/Ferndale/M7, after vs before 2021-12-20, linear trend; quantities direct-P amplitude & polarisation, shallow 0.15-1 s delay/amp, 2.5-4 s delay/amp, stretch; nulls = bootstrap + event-time permutation + placebo; injections 20 ms / 10% / 0.5% stretch recovered (15-24 ms, 10-12%, 0.50-0.54%). Herath & Audet power method: multitaper PSD 1.25-3 Hz of R and T in slab, crust and pre-P noise windows, 1.5-yr windows 95% overlap, baz-reweighted; PyRaysum dipping-layer models from Bloch 2023 grids.
  - Results: phases match slab model (e.g. B047 3.26 vs 3.31 s; B049 slab Moho 4.2 vs 3.8 s). Detection limits (2 sigma): shallow delay ~20-60 ms, amplitude ~6-15% at best stations; expected shallow dv/v signal <1 ms / ~0.2% -> undetectable.
  - 484 station tests: 6.6% |z|>2, 8 with |z|>3 (1.3 expected), but they are artefacts/candidates: B933 long-term drops in ALL windows incl. pre-P noise (-3 to -4 dB) = known instrument break 2021-11-01; RVIT Ferndale shallow delay 150 ms = search-limit value; KMR M7 crust power -1.8 dB (z -3.5) with 25 deg polarisation change = likely sensor/orientation; B049 shallow amp trend +2%/yr (z 4.0) and B932 2.5-4 s amp trend (z 3.4) are isolated candidates.
  - Network combined: M7 polarisation +4.0 deg (z 3.0) and post-2021 stretch +0.54% (z 3.0; trend z 3.6) are not credible: chi2 shows excess scatter and the network combination assumes station independence although stations share the same events (common event-mix/geometry), and a 0.5% stretch would contradict the +/-0.02% deep direct-S bound by 25x.
  - Power method: no robust steps; power-vs-external correlations 46/600 at p<0.05 (7.7% vs 5%), and significant correlations also occur in the pre-P NOISE window (e.g. KMPB noise T vs coda dv/v r=-0.79), so correlations are not diagnostic.
  - PyRaysum: event geometry alone moves slab-window power 0.5-1.7 dB; minimum detectable LVL Vs change (2 sigma, after vs before 2021-12-20) median ~17% (best KMPB 3.3%: dVs -1.1 +/- 1.65%); B047 +13% and B935 -16% (opposite signs, ~2 sigma) consistent with chance; B933 off-scale (instrument break). RfPy check KMPB: stack cc 0.97, constant -4 dB power offset.
  - CONCLUSION: no credible time-lapse change in receiver functions; bounds LVL Vs change to ~+/-3% (KMPB) to tens of % elsewhere; Herath-size changes (Vs tens of % in a 2-km layer) are excluded at the best stations, but much smaller valve-type changes are not.
- 2026-11-25 RESTART POLARITY TEST DONE (scripts/sci_restart_polarity.py; env POST_DELAY_D shifts POST start; outputs data/sci/restart_polarity{,_delay7d}/{per_channel,per_family,placebo_per_family,summary}.csv; figures/sci_restart_polarity{,_delay7d}.png).
  - Method: stored signed template CC ('ccs', S window S-0.5..S+3 s, 2-8 Hz, extremum within +/-3 samples of lag 0) from data/sci/remote_check/perchan. Per family and quake: last 50 events before vs first 20 after; channels with pre mean >=0.10. Flip = post mean < 0 with t <= -2. Null = 300 placebo dates 2009-2024 (>=90 d from the quakes).
  - M7 (post events median 18.6 d after): 11/1740 channels flipped (0.6%; placebo median 0.7%, 44th pct); post/pre 1.00 (73rd pct); pattern r 0.81 (93rd pct); surface 0.96, borehole 0.94. NO polarity or waveform change at restart.
  - Petrolia: 1.1-1.6% flips (83-93rd pct), ratio 0.98 with 7-d delay (51st pct). Null.
  - Ferndale: anomalous even with a 7-d delay (flips 2.2%, 97th pct; ratio 0.85, 1.7th pct; pattern r 0.56, below all placebos). Surface-only: surface post/pre 0.72 (17 flips), PB borehole 1.08 (4 flips). Driven by BRIC, RVIT, RBOW, KMPB, HAYF; monthly ratios show RVIT decorrelated for months (~0.7-0.8) and BRIC degrading to 0.2-0.3 by Apr-Jun 2023 (station problem). Interpretation: near-surface/station decorrelation, NOT a source change (a source change must appear in borehole too).
- 2026-11-25 From the paper re-read: Shelly & Materna 2026 describe a TEMPORARY cessation; the 'permanent' element is the static coseismic stress/strain (dp ~ -2.5 kPa, volumetric strain ~4e-8), predicted dv/v ~0.0004-0.004% (<=0.04% even with shallow-crust sensitivity), 5-50x below our deep bound (-0.002 +/- 0.009%). Not a contradiction with our null.
- 2026-11-25 RF LVZ TOP/BOTTOM TIME-LAPSE DONE (scripts/sci_rf_lvz_synth.py [rf env], scripts/sci_rf_lvz.py [lfe env, --from_pkl]; outputs data/sci/rf_lvz/{stations_lvz,contrasts_lvz,windows_lvz,variability_lvz,sensitivity_lvz,detection_lvz}.csv, summary.json, replicates.pkl, synth_*.npz; figures figures/sci_rf_lvz_{static,timeseries,contrasts,sensitivity}.png).
  - Context: Gosselin et al. 2020-style observable; MTJ LFEs are near-continuous (no ETS cycle) so slip-phase binning does not apply; LFE-activity-state bins were run anyway (null, all within 1.2 sigma) but are not interpreted.
  - Stations: slab Moho (m) positive Ps seen at ~15/26 stations; top-of-LVZ (t) negative Ps mostly absent. Usable pair: PB.B049 (t 2.25 s vs synth 2.15, A -0.044, z 7.8; m 4.23 s vs 3.81; n=139); BK.HAYF weak (n=80, from 2020); BK.RBOW excluded (injection +50 ms recovered as 5 ms). LVL base c not separable (LVL 1.3-2.8 km thick). Multiples only candidates.
  - Physics: LVL Vs change moves t and m together (interference with c), so dT(m-t) is nearly blind (13-30 ms per 0.1 km/s); the sensitive observable is A_t or A_t/A_m (+20-26% per -0.1 km/s).
  - Results (B049+HAYF; shared-event bootstrap/permutation/placebo): post-2021 dT +39+/-37 ms, A_t +21+/-18% (= contrast +0.10+/-0.07 km/s, 1.4 sigma); M7 dT -44+/-82, A_t -20+/-21, ratio +1+/-45 (A_m -23+/-11, Moho conversion, not LVZ); Ferndale dT +114+/-78 (94th pct); Petrolia A_t +135+/-74 (z 3.1) NOT credible (7 vs 7 events, vanishes with +/-0.5 s windows, HAYF sign flips, implies 0.6 km/s); seasonal inconsistent between stations; B049 long-term trends dT +5.7+/-5.6 ms/yr, A_t +0.5+/-3.3 %/yr, chi2 15.1/10 (44th pct); m-t 1.77-2.01 s in all windows. 112 tests: 4 |z|>2, 2 |z|>3 (same Petrolia) = chance.
  - Detection limits (2 sigma): post-2021/seasonal dT 68-77 ms, A_t 30-40% = 0.14-0.16 km/s LVL contrast = 5-6% Vs; quake steps 0.27-0.41 km/s (10-15% Vs). Gosselin 0.05-0.1 km/s is 1.5-3x below the long-term limit; Herath-scale 2-4% Vs undetectable. Injection +50 ms recovered 46/44 ms (B049/HAYF).
  - VERDICT: no credible LVZ change; limits are weak (one good station).
- 2026-11-25 RF POWER-METHOD RERUN DONE with the PyRaysum shift=1.0 fix (scripts/sci_rf_model_raysum.py + sci_rf_summary.py; data/sci/rf_timelapse/model_raysum.csv, summary.json; pre-fix copies *_preshiftfix.*). SUPERSEDES the 2026-11-24 power-method LVL Vs bounds.
  - Corrected Herath power-method LVL Vs (radial): long-term post-2021 2-sigma detection limit KMPB 4.7% (was 3.3%), B935 5.6, B049 8.4, B932 9.9, B047 11.8; median ~18% (was ~17%). M7 step: best USAL 9.5%, KMPB 10.9%, median ~23%.
  - Estimates with |z|>2 (6 of ~100 station x contrast tests, chance level ~5): B047 post-2021 -14.1+/-5.9% (sign flipped vs pre-fix +13.4), B935 post-2021 -6.7+/-2.8 (pre-fix -16.2), BRIC Petrolia -32.8+/-14.3, KMR Ferndale -27.6+/-12.1 and M7 +40+/-19.5 (KMR orientation/sensor issue), B933 post-2021 +54.9+/-10.6 (known instrument break).
  - Verdict unchanged: no credible LVL Vs change; best limit ~5% (2 sigma) at KMPB/B935 long-term, ~10% at the quakes.
- 2026-11-25 LFE-STACK SECONDARY PHASES + ATTENUATION THROUGH TIME DONE (scripts/sci_lfe_phases_{common,extract,atten,timelapse,summary,figs}.py, sci_lfe_phases.py; outputs data/sci/lfe_phases/: summary.json, search_robustness.csv, search_injection.csv, search_scan_*.csv, predicted_delays.csv, geometry.csv, atten_tests.csv, atten_yearly.csv, atten_station_placebo_z.csv, atten_qpqs.json, timelapse_*.csv; stacks/ 1.5 GB + raw/ 0.6 GB needed only for reruns; figures figures/sci_lfe_phases_{scan,sections,atten,timelapse}.png).
  - Search: isolated LFEs (+/-5 s), 1-15 Hz, 947 family-station pairs; Bloch t/m per family; 1D ray tracing (S-P model/picked median 1.03). Predicted SmS-S 0.27-0.95 s (21 deep families, 1.5-3.3 km above m) and 0.71-2.85 s (6 shallow). Hypotheses SmS, PmS, PmP, SmP (below sources), Sp, Ps (top of layer above). Robust rule: z>=3 under all-family AND within-depth-class depth-shuffle nulls, z>=2 in borehole, surface, odd and even families.
  - RESULT: 0/34 hypotheses robust. Three all-family candidates (SmS MF m-3.2 km z 3.1; Sp t+6 km z 3.2-4.9; SmS envelope m+0.1 km z 3.2) drop to <=2.5 within class and fail subsets: shallow vs deep coda-level difference, not height-scaled moveout (explains the earlier inconsistent S-to-P scan).
  - Detection: injected SmS 0.3x S gives z 4.0-4.1 (all stations); boreholes need 0.35-0.5x. A sharp slab Moho should give 0.5-1x S at 2-8 Hz, so a sharp m at these frequencies is disfavoured (or 3D depth variation scatters it).
  - Time-lapse: no phase, so the predicted-SmS window is receiver-dominated S coda (placebo SD 0.136%): Petrolia -0.07% (z -0.5), Ferndale +0.38 (2.8), M7 +0.25 (1.8), restart +0.38 (2.8); coda, not in-layer. Injection +1% delay on a phase of amplitude 1.0 recovered 39-47% => in-layer dv/v 2-sigma limit +/-0.5-0.6% (amp 1.0) / +/-1.9-2.2% (amp 0.3).
  - Attenuation (P-window spectra, dt*, P/S; 317-347 placebos): all network |z|<1.4. 2-sigma limits: dt*_S +/-10 ms (180 d) / +/-14 ms (60 d); dt*_P +/-21/25; d(t*P-t*S) +/-21/29. Long-term (2022-M7 vs 2015-21): dt*_S -0.2 ms (z -0.5), P-S -8.8 ms (z -1.2). Station tests 4.4% |z|>2 (chance). dt*_S +/-10 ms => path-averaged d(1/Qs) <~7e-4 (<~4e-3 if confined to 10 km near the source). Tentative Qp/Qs ~0.56 (0.4-0.9). PB dt*_S drift +5 ms (2008-12) -> 0 after 2015, likely instrumental.
  - VERDICT: no robust secondary phase; no attenuation change at any quake, restart or long-term.
  - Disk: /home 99% full (29 GB free) on 2026-11-25; bulk outputs for new jobs go to /data/wsd02/maleen_data/.
- 2026-11-25 EARTHQUAKES ABOVE THE LFEs AS A SECOND SOURCE DONE [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] (scripts/sci_eq_above_{dl,fm,cluster,measure,lapse,mf,diff,seis,figs}.py; outputs data/sci/eq_above/: summary.json, diff_results{,_Kmean,_shelly}.csv, diff_beta.csv, diff_yearly.csv, lapse_station.csv, vpvs.csv, reloc_events.csv, families.csv, seis_{rates,bvalue,stress,stress_change}.csv, focal_mechanisms.csv, mf/; bulk waveforms /data/wsd02/maleen_data/eq_above/; figures figures/sci_eq_above_{map,lapse,seismicity,mf}.png; logs logs/sci_eq_above_*.log).
  - Families: full NCEDC catalog 2008-2026, 529 events within 30 km at 14-35 km; 26 families (CC>=0.62; 343 events), 44 stations. The 'earthquakes above' are a NW-SE band at 21-23 km from 40.15N -123.86 to the western LFE families (10-25 km W of the core LFEs, same depth as the shallowest families, below Bloch t, i.e. inside the LVL) plus a 17-19 km cluster at 40.03N -123.77. 286 relocated (median residual P 5.6 / S 4.7 ms; depth SE 62 m).
  - Matched filter (PB boreholes, 20 Hz archive, 2015 and 2025 only): 6,071 detections, 4-7x more than G-R allows => mostly false; stack SNR^2 gain <=1.8-2.7x. Full scan not run (cannot change verdict).
  - Earthquakes alone S-P change (network): M7 +1.3+/-1.2 ms, Ferndale +2.1+/-1.4, Petrolia +0.9+/-1.1, ramp -0.5+/-0.5 ms/yr => |dv/v| <~0.04% over the whole path.
  - Joint LFE-minus-earthquake layer dv/v (22 km to family depth; honest SE): [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] M7 +0.001+/-0.008%, restart -0.002+/-0.018, Ferndale +0.007+/-0.006, Petrolia +0.004+/-0.006, decline -0.001+/-0.005; yearly 2010-2026 all within +/-0.008%. The precision comes from inter-family depth leverage (LFE-only with free receiver terms gives the same +/-0.008). Earthquake-contrast-only route: M7 -0.020+/-0.037, restart +0.007+/-0.061, Ferndale +0.004+/-0.023, Petrolia -0.041+/-0.026, decline -0.028+/-0.015 (1.9 sigma, chance among 5). Injections: -0.3% recovered -0.299; common receiver step leaks 0.000; 0.7x receiver leaks 0.001; 50 m deeper eq leaks 0.000.
  - 95% layer limits: inter-family ~+/-0.016% (M7) [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)], +/-0.035% (restart), +/-0.01% (decline); eq-contrast route -0.09..+0.05% (M7), -0.06..0.00% (decline). Consistent with deep -0.002+/-0.009%; 10-20x tighter than near-source S-P (~0.3%). Caveats: near-horizontal take-off (cos i 0.2-0.3) so the 'layer' is a 15-45 km band at 22-31 km toward the stations; straight-ray kernels; Shelly depths widen bounds ~1.3x.
  - In-situ Vp/Vs: absolute 1.2-1.6 (biased, unusable); changes +/-~0.2 (~10%), not useful.
  - Seismicity 15-35 km within 30 km (Mc ~1.7-2.0): Petrolia 30-d rate burst (M2.1-2.7 at 18 km on 2022-01-13, p 0.006-0.03 declustered); M7: one swarm M4.0/3.5/3.4 at 29-31 km on 2024-12-17, 25 km NNW of the LFEs during the LFE silence (p 0.08-0.15), plus M3.0/3.1 at 21-22 km ~12 km away on 2024-12-11/14; Ferndale none; ~126 tests so tentative. b-values uninformative (placebo SD 1.6-3.2). Stress inversion (245 NCSN mechanisms): sigma3 stable E-W (az 86-98, plunge ~20), R ~0.1; sigma1 rotation M7 16 deg (p 0.81), Petrolia 42 (p 0.56): no change.
  - VERDICT: no change in the 22-31 km layer at any quake, restart or long term; earthquake stacks too weak [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] to be primary but give an independent consistent null (~+/-0.07%, 95%).
- 2026-11-25 FOUR EXTRA DEEP-CHANGE TESTS DONE (all data on disk). VERDICT: no change at depth from any of the four.
  1. CODA Q (scripts/sci_extras_codaq{_extract,_extract_coh,,_figs}.py; data/sci/extras/codaq/ summary.json etc.; bulk /data/wsd02/maleen_data/extras/codaq/ 4.3 GB; figures sci_extras_codaq_{timeseries,steps}.png). Incoherent single-LFE energy coda unusable (SNR 0.05-0.5). Coherent coda of linear stacks (even/odd noise removal, E*t^2 from S+3 s, 956 channel-bands, 37 sta, 27 fam; 'Qc' ~25/35 at 2-4/4-8 Hz = decay-rate observable). Injection +10% recovered 1.04-1.10; placebo SD ~3x formal. 60-d steps, % of Qc^-1 (placebo pct): 2010 -13 (12th), 2014 -1 (45th), Petrolia -10 (16th), Ferndale -19 (4th), M7 restart +14 (90th), M7 1-yr +0.7 (59th): none. 2-sigma limits ~20% (60 d), ~7% (M7 1 yr). Long-term: all events Qc^-1 -8% post-2021 (trend -0.51+/-0.12 %/yr), borehole-dominated (-10%, z -4 vs yearly scatter), starts ~2019-20, KMPB/KMR flat; constant-completeness set (meancc>=0.137) shrinks it to -2.6% overall, -4.1% borehole (z -1.7..-1.8) => ~60% event-mix; residual marginal, borehole-only, receiver-side. Split-date placebos overlap (z -4..-10), untrustworthy.
  2. MORE EARTHQUAKES (scripts/sci_extras_quakes2.py; data/sci/extras/quakes2/; figures/sci_extras_quakes2.png). Only other M>=6 within ~160 km: 2010-01-10 M6.5 (112 km; dCFS +1.03 kPa, dp +0.50, PGV 1.45 cm/s) and 2014-03-10 M6.8 (154 km; +1.23, +0.65, 1.21). dp<0 still M7-only. NEW: both followed by a short network-wide rate dip: 7-d ratio 0.27 (0.6th pct) and 0.23 (0.2nd); longest gap 86 h / 78 h (100th pct); 5 / 8 families beyond 99th-pct wait; holds above completeness (0.49/0.43); recovers within 30 d => ~3-day dips need no dp<0; the multi-week 23-family silence remains M7-only. LFE coda dv/v: 2010 surface -0.043% (z -2.0 vs 2009-11 placebos; network start-up) borehole -0.024% (marginal, shallow); 2014 null; 2-sigma limits surface 0.035-0.05%, borehole 0.018-0.026%. S-P eps 2010 +0.015% (39th), 2014 +0.05% (60th), Vp/Vs 49th/75th, limit ~0.13-0.29%. Tidal M2 ratio 0.71 (13th), 0.80 (21st). Amplitudes/spectra null (+/-5%, HFI +/-0.054).
  3. RF ANISOTROPY (scripts/sci_extras_rf_aniso{,_raysum}.py; data/sci/extras/rf_aniso/; figures sci_extras_rf_aniso_{static,contrasts,timeseries}.png). k=0,1,2 joint R+T, a=2.5, 14 stations >=40 events, matched baz sectors, shift=1.0. Static k1/k2 strong (k2 0.13-0.45 of P; needs 3-D/dipping overriding-plate structure). Time-lapse at chance (6.8% |z|>2); only |z|>3 = KMPB shallow-window k2 rotation -19 deg post-2021, mostly after KMPB's 2023-10 instrument epoch. Network quake contrasts |z|<=1.8. 2-sigma: post-2021 k1 10-20%, k2 15-17%, rotation 3-5 deg (~3-8% LVZ anisotropy at B932/KMPB); M7 17-27% amplitude. No change, loose limits.
  4. REMOTE-TRIGGERING SENSITIVITY (scripts/sci_extras_trigger.py; data/sci/extras/trigger/; figures/sci_extras_trigger.png). 705 teleseisms; strong (>=0.63 kPa) obs/exp: pre-2021 2.44 (~105 quakes), Petrolia-M7 7.9 (~11; x3.3 [0.4-13], perm p 0.12, driven by Tonga 2022 and Taiwan 2024), post-M7 0.30 (13; x0.14, perm p 0.08, vanishes with per-quake percentile statistic). Power: complete loss detected only 34-46%; not a usable closeness-to-failure probe.
- 2026-11-25/26 DUCELLIER & CREAGER 2022 MAIN-BAND LFEs vs SHELLY FAMILIES: Phase 1 + comparison done; Phase 2 scan running (~43 h, ETA 2026-11-27 ~03:00 PST; log logs/sci_ducellier_scan.log; output /data/wsd02/maleen_data/ducellier/mf/scan/; resumable).
  - Source: public GitHub ArianeDucellier/catalog (catalog, templates, code) at /data/wsd02/maleen_data/ducellier/gh_catalog/ (untrusted; pickles loaded only with a whitelist unpickler scripts/sci_ducellier_safe_pickle.py; their code never run). 477,715 detections, 66 templates; 34 Plourde subduction families + MF1/MF2/BC3 (Maacama/Bucknell). Quality filter -> 53,780; subduction 39,191 deduplicated in 32 families. Plourde locations 40.09-41.72N, 122.43-123.47W, 27.8-46.8 km; nearest ~64 km E of ours (data/sci/ducellier/families_summary.csv). Templates 20 Hz, 1.5-9 Hz. Continuous 2004-2026 at NCEDC: YBH, JCC, KHBB, KHMB, KSXB, KRP, KBN, KIP, KOM + many L* short-period (SHZ->EHZ after 2011, why their catalog stops Nov 2011); ended: WDC 2016-08, KCS/KKP/KPP/LWH/KTR 2020-11, etc. (availability_probe.csv).
  - COMPARISON (2008-06..2011 catalog overlap; Shelly station jump 13->16 on 2008-04-30 makes the apparent 5.7x rise after that day's M5.4 an artefact): Shelly rate during/before 11 ETS = 1.00 (placebo 0.77-1.24), after/before 0.97; daily rate CC -0.007 (null +/-0.054), hourly -0.005; coincident detections within 60 s 0.69% vs 0.60% chance.
  - PNSN tremor 2009-08..2026-11 (pnsn_tremor_south.csv): 237,959 main-band windows, 226 episodes (~22 d apart; 46 d for larger half). Shelly during/before over 209 episodes = 1.020 (placebo 0.964-1.040, p 0.33), after/before 1.006 => any coupling <~4%. Main-band tremor vs Shelly CC 0.021 (edge of null +/-0.021), no lead/lag; tremor within 30 km of our families vs Shelly 0.18 (= our source); main-band vs near tremor 0.0006: no migration between zones. NOT COUPLED.
  - Tides (astronomical phase, sci_tides method): main-band LFEs 2004-11 M2 0.11 [0.08-0.14] at 312 deg (during ETS 0.16/332; between 0.09/290); main-band tremor 0.034/285; Shelly same years 0.28 [0.24-0.32]/254 (O1 0.23/137); Shelly whole 0.23/260; near tremor 0.32/248. Main band lags ours ~55 deg (~2 h); Shelly tidal sensitivity same in/out of main-band episodes (0.22 vs 0.24). Caveat: main-band amplitude may be underestimated up to 2x (thresholds); K1 contaminated by day-night detection.
  - Quakes: 2024 M7 struck 1 day into a main-band episode that continued; main-band tremor next 60 d at 65th pct; next episode on schedule 47 d later; near-family tremor 30 d before/after 19 -> 0; Shelly 238 -> 117. 2010 M6.5: Shelly silent 85.6 h (p 0.0008), main band not (30-d ratio 2.5, n.s.). 2005 M7.2: main band 3.3 (p 0.18), no silence. 2014, Petrolia, Ferndale: no main-band response. => The M7 silence was specific to the MTJ edge-transform families.
  - Phase 2: detector rebuilt (scripts/sci_ducellier_mf.py; in-memory day processing; keeps detections + 20 Hz windows -10..+70 s; response/resampling vs obspy CC>0.9997). Re-detection: 2008-04-20 recall 0.83 precision 0.95; 2004-05 ETS days (27-station set) recall 0.76-0.94, precision 0.84-0.96 (validate_*.csv). Scan 2,413 days (80 validation days 2004-11; +/-20 d around 2014/Petrolia/Ferndale/M7; 2012-2026 tremor episodes = 94% of tremor; every 14th day), 4 workers, ~64 s/day, ~17 GB. Next: sci_ducellier_validate.py scan; sci_ducellier_timelapse.py scan (S-P and coda dv/v per year, by ETS phase, around quakes; leave-epoch-out reference; label-shuffle placebo); still to code: injection test; tidal sensitivity through time on scan detections. Coda half-stack CC ~0.14 => need hundreds of windows per epoch.
- 2026-11-26 LONG-PERIOD INTER-STATION NOISE DV/V: pipeline built, running, NOT finished. Scripts scripts/sci_noise_lp{,_download,_dvv,_net,_kernels,_figs}.py; finisher scripts/run_noise_lp_finish.sh (waits for correlate, then assemble -> dvv pairs -> net -> figs; log logs/run_noise_lp_finish.log). Raw LH at /data/wsd02/maleen_data/MTJ_LH/raw (ccf/, qc/, pairs/, dvv/ there too); small outputs data/sci/noise_lp/.
  - 41 stations / 39 sites, 734 pairs (3-150 km + JCC-GASB 171 km, the only pair spanning 2010). Pre-2015 thin (JCC, GASB 2008-2020-04 & 2024+, TA.O02D 2010-08..2016; PB LH at NCEDC from 2010-03). KMPB and KCT no LH after ~2020-22. Leap-second days 2012-07-01/2015-07-01/2017-01-01 skipped for JCC/GASB. PB 2-Hz geophones unusable at 0.05-0.1 Hz, usable 0.1-0.3 Hz. Broadband CCF SNR ~20, group velocity ~2.4 km/s.
  - Kernels (Furlong 1D, thin-layer solver, coda kernel): 10-30 km sensitivity fraction Rayleigh/Love 0.56/0.39 (0.05-0.1 Hz, z50 13.5/8.4 km), 0.24/0.16 (0.1-0.2), 0.03/0.03 (0.2-0.3 = shallow control).
  - Method: RAM 128 s on 15-50 s band, 1-h segments, whitening 0.03-0.4 Hz, ZZ/RR/TT/ZR/RZ, stretching on coda; 10/30-d bins; steps with all-season and seasonally matched placebos, MBB; injections; trend+annual+semiannual WLS; depth conversion and two-layer separation.
  - Preliminary 14-pair subset (validation only, do not cite): 0.05-0.1 Hz 30-d step placebo SD ~0.05-0.1%, 90% detection ~0.14-0.4% observed (~0.25-0.7% at 10-30 km); injections recovered 0.99-1.00; bootstrap SD ~half placebo SD. Possible shallow Petrolia signal at 0.2-0.3 Hz Rayleigh (-0.2..-0.3%, 0th pct), not at 0.05-0.1 Hz; to check with full run.
  - Caveat: a station-month failing all 5 download retries gets no marker, so correlate --wait could hang; if so rerun download once or correlate with --start/--end.
- 2026-11-26 Ducellier scan watcher set (coordinator will run sci_ducellier_validate.py scan and sci_ducellier_timelapse.py scan when the scan finishes, ~2026-11-27 03:00 PST).
- 2026-11-25 ~11:40 DEPTH SUMMARY built [SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)] (scripts/sci_depth_summary.py -> data/sci/depth_summary.csv (21 observables: depth range, M7, long-term, 95% limit, verdict) and figures/sci_depth_summary.png (95% limit vs depth sampled; static-strain expectation 0.0004-0.004% shaded)). Report v39 published (same URL): new section "Did anything change at depth? Every observable, 2008-2026" (table, figure, 5 finding cards, 9 figures) inserted before "Newest results"; headline bullet added to "What we learned/New"; the "Tested and not supported" depth item now points to it (scripts/build_report_html.py; backup of the previous builder in the session scratchpad). scripts/sync_repo.sh extended for the deep-change test outputs/figures; GitHub synced, commit d1ff4b7 (secret grep clean; only the token *path* appears, as before).
- 2026-11-25 ~13:10 20 Hz RAW ARCHIVE FINISHED (scripts/archive_mtj_20hz.py): 91,151 station-days in manifest.csv (27 stations incl. BK.JEWT, full records), 84,100 with data, 7,051 nodata; 340 GB (du 317 GiB), all on /data/wsd02/maleen_data/MTJ_20Hz/{NET.STA}/{YYYY}/{NET.STA}.{YYYY}.{DDD}.mseed (int32 STEIM2, 20 Hz, 3 comp); manifest.csv + StationXML/ also copied to /data/wsd03/maleen_MTJ_20Hz/. wsd02 free 238 GB.
  - Missing 9 days (NCEDC failed all retries; same as SC correlation): PB.B045/B046/B047/B049 2025-03-29/30, BK.RVIT 2024-02-09 (rerun of the script retries only these). Known defect: PB.B045 2021-11-10/11 one sample short (early trim bug).
  - (30-day backward SC stacks, running at this entry, finished 13:30: see the Full-record SC section.)
- 2026-11-25 ~17:55 Ducellier follow-ups. (2) Validation of our scan vs the published catalog over 79 overlap days: pooled recall 0.745, precision 0.829 (2011 precision 0.60; data/sci/ducellier/validate_scan.csv). (3) scripts/sci_ducellier_tides_time.py rewritten after Part B review: signed day-block-debiased amplitude (no clipping), per-family (phase-free) and network versions, episode-block bootstrap with copy-self-term correction, off-tide-period null, M2/N2/S2/K1/O1/S1 leakage controls, catalog-vs-scan validation on common days.
  - Partial-scan results (not final): ETS-vs-inter M2 contrast not significant (-0.24 to -0.29, p 0.14-0.29; the earlier p 0.02 came from an invalid permutation null); on 70 common days our scan reproduces the catalog's M2 modulation (0.17 vs 0.14) and phase (313 vs 310 deg). Final run after the scan finishes.
  - Outputs data/sci/ducellier/tides_time{,_contrasts,_validation}.csv, figures/sci_ducellier_tides_time.png.
- 2026-11-25 ~17:55 (4) Viewer for the stage-3 model updated for the real export format + spatial map layer (scratchpad viewer/index.html, coast.js).
- 2026-11-25 ~18:30 SAME-STATION LFE-CODA vs AMBIENT-NOISE STEPS (scripts/sci_lfe_vs_noise_steps.py -> data/sci/lfe_vs_noise/steps.csv; figures/sci_lfe_vs_noise_{steps,series}.png). Identical step definition (mean 30-150 d after minus 150-10 d before; season-matched placebos), LFE from data/dvv/pool_clean (grouped per file; segments are quake breaks).
  - Results: M7 (20 stations): median LFE -0.084%, noise 1-3 Hz -0.121% (r 0.55 across stations), 3-5 Hz -0.180% (r 0.42), 0.1-0.3 Hz -0.068% (r 0.02); Ferndale (13): LFE -0.034, noise 1-3 Hz -0.077 (r 0.58), 0.1-0.3 Hz +0.027; Petrolia (13): LFE -0.020, noise 1-3 Hz -0.041 (r ~0).
  - So noise shows the quake steps at 1-5 Hz at the same stations with similar or larger amplitude and a correlated station pattern; the 0.1-0.3 Hz noise (deeper sensitivity) shows smaller, station-uncorrelated steps.
  - LFE-coda placebo z values -50 to -250 are artefacts of the pooled curves being regularised except at quake dates (known issue 2026-11-23): the 'clear steps' in LFE dv/v are partly a processing effect.
  - Raised by the user ('LFE dv/v shows clear steps but noise doesn't'); this is the explanation for the paper.
- 2026-11-25 ~18:40 LFE-vs-noise comparison repeated with UNSMOOTHED monthly LFE bins (data/sci/decline/monthly_bins.csv, breaks at instrument epochs; scripts/sci_lfe_vs_noise_steps.py monthly -> data/sci/lfe_vs_noise/steps_monthly.csv, figures/sci_lfe_vs_noise_{steps,series}_monthly.png).
  - M7: LFE median -0.096% (median |z| 3.7, 14/22 stations |z|>3) vs noise 1-3 Hz -0.117% (median |z| 6.4, 16/21), r 0.55 across stations; 3-5 Hz -0.180% (r 0.43); 0.1-0.3 Hz -0.066% (r 0.04). Ferndale: LFE -0.060% (|z| 2.3, 6/17) vs noise 1-3 Hz -0.065% (|z| 3.5, 10/16). Petrolia: LFE -0.031% (|z| 0.9, 1/14) vs noise -0.041% (|z| 1.6, 2/15).
  - Conclusion: with identical, unsmoothed treatment, ambient noise shows the quake steps at 1-5 Hz at least as clearly as LFE coda; the apparent 'clear steps only in LFE dv/v' came from the regularised pooled curves. Stage 3 told to use monthly_bins as primary LFE input.
- 2026-11-25 ~18:30 (second entry) Ducellier time-lapse and stage-3 preliminary checks.
  - (1) Ducellier time-lapse test on the partial scan: per-year and ETS-phase stages ran (timeout before quake stage); found stretching estimates quantised at 0.025% (grid step, no refinement) -> fixed in scripts/sci_ducellier_timelapse.py stretch_dvv with parabolic sub-grid refinement (synthetic check: injected 0.03/-0.11/0.47% recovered 0.028/-0.110/0.469%).
  - (2) Post-scan chain scripts/run_ducellier_after_scan.sh started in background (waits for the scan, then validate -> tides_time -> timelapse; logs logs/sci_ducellier_*_final.log, logs/run_ducellier_after_scan.log).
  - (3) Stage-3 preliminary checks: LFE placebo scales 1.8-5.4 with pool_clean (consistent with smoothing issue; LFE switched to monthly_bins); ENV annual '>=1 km' verdicts at ETSL, GHOP, SPRL, B045 being tested as likely microseism-source seasonality in low bands. Stage-3 preliminary depth verdicts (pool_clean LFE): no 'top 0.3 km' verdicts; most 'not resolved' or 'no significant signal'.
- 2026-11-25 ~18:45 REPEATER TIDAL TEST (scripts/sci_repeater_tides.py -> data/sci/repeater_tides/tides.csv; same signed day-block-debiased estimator as the Ducellier tides, off-tide null from 50 periods, day-block bootstrap).
  - Ordinary repeating earthquakes near the MTJ (353 clusters, 1002 events, 2015-2026): M2 modulation -0.02 +/- 0.08 (off-tide 95% null 0.12): none detected; deep (>=15 km, 600 events) -0.04 +/- 0.10; shallow (<15 km, 402) +0.23 +/- 0.12 (null 0.15; marginal, other constituents similar, not significant); all 4150 catalogue events M2 0.03 +/- 0.06 (null 0.09).
  - MTJ LFEs 2015-2026 declustered (48,571): M2 0.20 +/- 0.02 network (null 0.03), 0.32 per family; K1 0.25, O1 0.19: strongly tidally modulated.
  - So: LFEs strongly tidal; repeaters show no detectable tidal dependence, with 95% limit ~+/-12-16% rate modulation (cannot exclude the few-% modulation typical of earthquakes). Astronomical-phase test only (no stress model). Per-cluster (phase-free) estimates too noisy.
- 2026-11-22 FINAL location reminder: 40.050N -123.561W, 30.5 km (likely ~28 km after depth-bias correction), 0.59 km from Shelly.
- 2026-11-22 FINDING (from family_report on family 23): bin trend since 2020 in depth = -2.0 +/- 1.5 m/yr (only ~1.3 sigma); the 'shallowing 15-25 m since 2020' should be called marginal.
- 2026-11-22 dv/v transient re-fit with script for family 23 (tau fixed at 60 d): A = -0.067 +/- 0.022% (-3.1 sigma), BUT only 3 bins fall within 120 d after the M7.

## Findings: quake matched-filter scans, Petrolia / Ferndale / M7 (2026-11-23, item 6)
- Setup: all 27 families, era templates (scripts/scan_quakes_templates.sh: events from ~3 months before each quake, >= last 300), one-pass multi-family scanner scripts/scan_quakes_mf.py (same CC/peaks as scan_matched_filter.py; verified identical on fam23 2024-11-20). Windows: Petrolia 2021-11-10..2022-01-19 (pre 30 d / post 30 d), Ferndale 2022-11-20..2023-01-19, M7 rescanned 2024-11-10..2025-01-04 (pre 25.8 d). Two channel configurations: all channels, and a FIXED channel set (channels with data on >=90% of days both before and after; 48 / 39 / 61 channels; scripts/scan_quakes_chanset.py). Fixed set is primary (BK.RVIT and PB boreholes come and go).
- Rules: daily 8xMAD (standard), hourly 8xMAD, fixed absolute CC-sum thresholds 8/10/12 x b_F (b_F = pre-quake median hourly MAD of family F). Cross-family dedup +-2 s (max meancc). False-alarm control = reversed-polarity detections not within 3 s of a catalog LFE or catalog-matched positive. Aftershock-coda flag: an NCSN quake 15-65 s before a detection.
- Recall of pre-quake catalog events (any family template, daily rule; fixed set / all): Petrolia 0.59/0.65, Ferndale 0.49/0.54, M7 0.74/0.79 (fixed10: 0.38-0.61). Few genuinely new events: non-catalog positives ~ reversed false alarms; coherence check (check_reversed.py style) shows post-quake new positives are noise-like (M7 0.64/0.24, Ferndale 0.68/0.25 frac-same-sign/median|CC|, = reversed FAs) while post-quake catalog-matched ones look real (Ferndale 0.74/0.33). Petrolia coherence groups are indistinguishable (metric not discriminating for 2021 channels).
- THRESHOLD: the MAD-based (adaptive) threshold hardly moves after any quake (hourly MAD median 0.92-1.09 of pre, max 1.22) although 2-8 Hz channel RMS rises 16-35x in the first day and 4-16x over 2 d. Normalised CC is amplitude-blind, so detection loss is not via the threshold but via SNR. Measured directly by INJECTION (scripts/scan_quakes_inject.py: typical catalog LFEs, 30-70th pct strength, raw donor segments added to continuous data, 12 per family per day, 25-26 days per quake incl. pre days; 8,100-8,424 injections per quake).
- Relative detection efficiency (daily rule, typical / strong donors): first 6 h ~0.1-0.2; first 24 h 0.4-0.6; day 1-2 ~0.6-0.9; Petrolia and M7 back to 0.8-1.0 by day 3-10. FERNDALE: efficiency falls again to 0.05-0.35 on days 7 and 15-25 (late-Dec 2022 / Jan 2023 atmospheric-river storms + aftershocks incl. 2023-01-01): mean over 30 d only 0.35-0.48.
- Catalog aftershock contamination: 20 of the 23 Ferndale catalog "LFEs" in the first 24 h follow an NCSN earthquake by 15-65 s (87% vs 13% for random times): mostly aftershock-coda false detections. Clean counts: Ferndale 24 h ~3.5 (ratio 0.08, 3 families), 2 d 27 (0.32, 14 families); Petrolia 24 h ~2 (0.05), 2 d 12 (0.12, 6 families).
- Rate ratios (post/pre; fixed set, fixed 10x CC-sum threshold FA-corrected | catalog | efficiency-corrected scan / clean catalog [p empirical vs pre-quake sliding windows, clustering-aware]):
  - Petrolia: 24 h 0.0 (0 det) | 0.08 | 0-0.8 / 0.1-0.2 [scan 0.14-0.6, cat 0.15-0.3]; 2 d 0.08 | 0.13 | 0.13-0.3 / 0.16-0.3 [0.06-0.18]; 30 d 0.71 | 0.94 | 0.76-1.0 / 0.98-1.3.
  - Ferndale: 24 h 0.0 | 0.53 (clean 0.08) | 0 / 0.1-0.19 [scan 0.07-0.14, cat 0.04-0.14]; 2 d 0.63 | 0.59 (clean 0.32) | 0.3-0.7 / 0.34-0.46 [0.07-0.39]; 30 d 0.35 | 0.54 | 0.86-1.0 (all-ch 1.3-1.5) / 1.1-1.7.
  - M7: 24 h 0 (net <= 0) | 0 | 0 / 0 [0.03-0.11; 0.05]; 2 d 0 | 0 | 0 / 0 [0.00-0.03]; day 2-7: expected 72-133 detections, observed net 0-10 (p 0); 30 d 0.37 | 0.43 | 0.45-0.6 / 0.5-0.7.
- VERDICT: M7 = real cessation (survives a ~40-50% first-day and ~25% day 2-7 efficiency loss with p <~0.03). Petrolia = brief 1-2 d deficit, about half of which is detection loss; residual (~0.2-0.3 of normal over 2 d) is within LFE burstiness (p 0.06-0.2); 30 d unchanged. Ferndale = first-day catalog count dominated by aftershock-coda false detections; genuine LFEs show a 1-2 d deficit similar to Petrolia (marginal, p ~0.04-0.14); the sustained ~50% 30-d "drop" is detection loss (storm + aftershock noise), efficiency-corrected 30-d ratio ~0.9-1.3. => Only the M7 produced a statistically robust, multi-day LFE cessation. Lu, Ide & Ren's "ceased after each of three" is not supported for Petrolia/Ferndale at LFE level; their 30-d Ferndale ratio is likely biased by the same winter-storm noise (their noise check is for the M7 only).
- Caveats: injected "typical" donors sit near the scan threshold; strong-donor (population-matched) efficiencies give the same picture (scripts/scan_quakes_popeff.py). Efficiency correction assumes the catalog loses detections like our daily-rule scan. LFE clustering makes 1-2 d windows weak (pre-quake 24-h windows with zero net detections occur ~10-14% of the time). Fixed-set sensitivity is lower than the catalog's (typical LFE ~7xb_F < 10xb_F). A catalog-only Poisson regression on noise was confounded and is not used (data/scan_quakes/noise_glm.csv). Extension downloads (Petrolia 2022-01-20..02-08, Ferndale 2023-01-20..02-08, ~16 GB in data/continuous) were not scanned.
- Outputs: data/scan_quakes/{petrolia,ferndale,m7}{_fc,}/ (det_/hourly_/chanrms_ per day), *_inj/ (injection runs), inject/*_inject*.pkl, {tag}_summary.json, {tag}_family_table.csv (per family recall/new/rates), {tag}_hourly_threshold.csv, {tag}_detections.csv, {tag}_injection.csv, {tag}_popeff.json, {tag}_coherence.csv, ncsn_{quake}.xml, chanset_{quake}.txt, summary_three_quakes.csv. Figures: figures/sci_scan_quakes_{threshold,rates,ratios}{_fc,}.png. Logs logs/scan_quakes_*.log.

## Long-period inter-station noise dv/v (LH, 2008-2026)
- 2026-11-25 Finished (supersedes the 2026-11-26 "running, NOT finished" entry in Findings, which was logged earlier). Pipeline: scripts/sci_noise_lp{,_download,_dvv,_net,_kernels,_figs}.py; finish chain scripts/run_noise_lp_finish.sh (done 11:08). Outputs data/sci/noise_lp/ (summary.json, steps.csv, depth_limits.csv, joint_depth.csv, trend.csv, network_series_{10,30}d.csv); bulk /data/wsd02/maleen_data/MTJ_LH/. Figures figures/sci_noise_lp_{map,ccf,timeseries,steps,depth}.png. 39 sites; usable BB pairs ~387 per band; 0.05-0.1 Hz restricted to BB-BB. PB LH months skipped (NCEDC hang); PB only affects 0.1-0.3 Hz.
- Kernels (Furlong 1-D): Rayleigh 0.05-0.1 Hz fraction at 10-30 km 0.56 (20-30 km 0.17); 0.1-0.2 Hz 0.24; 0.2-0.3 Hz ~0.03.
- M7 steps (W30, all comps, BB), placebo percentile: 0.2-0.3 Hz -0.041% (0th pct, significant); 0.1-0.2 Hz -0.045% (2.9 pct); 0.05-0.1 Hz -0.059% (13 pct, not significant). Drop decreases into the deep-sensitive band, so it is shallow.
- Joint shallow/deep inversion (W30, all), M7: shallow -0.040 +/- 0.006%, deep -0.07 +/- 0.07% (null). Petrolia deep +0.25 +/- 0.09% formal (inconsistent sign with RR 0.05-0.1 step -0.14%; formal SE understates; not robust).
- Deep limits (step confined to 10-30 km, 95% bound): M7 0.31%, Ferndale 0.34%, Petrolia 0.28%, 2014 0.28%, 2010 0.67% (1 pair). 90% detection ~0.37% at M7.
- Long-term trend 0.05-0.1 Hz BB all: -0.0003 +/- 0.0055 %/yr.
- 2021->2023 level drop check (scripts/sci_noise_lp_2022check.py -> data/sci/noise_lp/check2022/): network series showed -0.10% (0.05-0.1 Hz Rayleigh) but constant-pair subset (57 pairs spanning 2019-21 and 2023-24) gives only -0.046% (95% CI -0.078 to -0.012); causal side -0.11% vs acausal -0.01% (one-sided => noise-source change, not medium); TT -0.004%; KHBB pairs -0.59% (station-specific, likely instrumental); leave-one-station-out -0.073 to -0.037. Even if wholly at 10-30 km: <= ~0.14%. Conclusion: no deep change; network-series dip is mostly composition + source asymmetry.
- 2026-11-25 SC full-record download finished (89,970 station-days, 82,974 ok, 15.4 h); agent ac69b6735538545c7 doing retry pass then dv/v.

## Full-record single-station cross-component noise dv/v, 27 stations, 5 bands (2026-11-25)
- Script scripts/sci_noise_dvv_sc_full.py (download/dvv/powreg/plot); finish chain scripts/run_sc_full_finish.sh. Outputs data/sci/noise_dvv_sc_full/ (sc_2day_back.csv primary, sc_5day/10day/monthly.csv, sc_steps.csv, sc_longterm_fit.csv, sc_power_regression.csv, sc_meta.json, jewt_new_vs_old.csv, subband_*.csv). Figures figures/sci_noise_dvv_sc_full_{STA}.png, _{STA}_10day.png, _all.png. 89,970 station-days, 82,974 with data, 9 failed twice (B045/46/47/49 2025-03-29/30, RVIT 2024-02-09). 4.5 GB day files.
- Bands 0.1-0.3, 0.3-0.6, 0.5-1 (sub-bands of 0.1-1), 1-3, 3-5 Hz. Sub-bands have much weaker microseism-power dependence (JEWT r -0.14/-0.28/-0.13 vs -0.47 for 0.1-1 Hz). Regional power proxy PB.B045 EHZ. JEWT reprocessed agrees with original r>=0.999. Earlier JEWT 2-day script used a whole-record line rule that notched 62% of 1-3 Hz (vs 27%); that 1-3 Hz figure is superseded.
- M7 step (2-day backward, days 1-15 minus -30..-1, placebo z): median over stations 0.1-0.3 Hz -0.066% (0 stations |z|>3), 0.3-0.6 -0.097 (2), 0.5-1 -0.092 (3), 1-3 -0.131 (11), 3-5 -0.166 (1; noisier). 30-d stacks: 0.1-0.3 -0.087 (1), 0.3-0.6 -0.17 (5), 0.5-1 -0.15 (4), 1-3 -0.117 (11), 3-5 -0.19 (3). Full 0.1-1 Hz larger (-0.19 to -0.32) = microseism-power artefact (December storms). Step amplitude and significance increase with frequency, so shallow. BRIC largest (-0.4 at 1-3, -1.0 at 3-5 Hz).
- Long-term 2025 minus 2021 (boreholes, z vs 4-yr null from only ~9 values, so z inflated): 0.1-1 Hz -0.05 to -0.12% (z -4 to -7), 0.3-0.6 -0.03 to -0.12, 0.5-1 -0.03 to -0.15, 1-3 -0.03 to -0.22, 0.1-0.3 Hz -0.07 to +0.06 (mixed sign). B933 has a 2018-2022 instrument anomaly (excluded). Pre-M7 trends at boreholes <=0.01%/yr.
- Interpretation: borehole decline present 0.3-5 Hz, weak/absent at 0.1-0.3 Hz, so upper ~1-2 km at most; consistent with inter-station LP (2021->2023 constant-pair -0.05% at 0.05-0.1 Hz, source-asymmetric) and repeaters (no source-depth dependence).
- 2026-11-25 ~12:45 Added 5-DAY BACKWARD moving stacks (day d = CCFs of days d-4..d). scripts/sci_noise_dvv_sc_full.py: series_2day() now takes nwin (default 2); run_dvv adds s5b (nwin=5) and computes the same step statistic (mean d1..15 - mean d-30..-1, 5-d block MBB, placebo) for it, method '5day_back'; output data/sci/noise_dvv_sc_full/sc_5day_back.csv (sc_5day.csv = non-overlapping 5-d blocks, unchanged meaning). dvv stage rerun (4 workers; 2-day results identical; long-term fit bootstraps consume rng differently, values unchanged to shown precision). New figure script scripts/sci_noise_dvv_sc_5back_figs.py -> figures/sci_noise_dvv_sc_5back_{all,m7,STA}.png (backup of the previous sc_full script in session scratchpad).
  - M7 step median (5-day back) 0.1-0.3 Hz -0.063% (0 stations |z|>3), 0.3-0.6 -0.103 (3), 0.5-1 -0.132 (3), 1-3 -0.116 (12), 3-5 -0.107 (2); median placebo SD 0.115/0.125/0.206/0.036/0.135%. Same pattern as 2-day: clear drop only at 1-3 Hz (network median ~-0.12% at the M7, persisting to Mar 2025), no clear drop at 0.1-0.3 Hz, so shallow.
- 2026-11-25 ~13:00 (1) The user asked to remove clipping: scripts/sci_noise_dvv_sc_full.py plot now uses full min/max y-limits (was 1-99 percentile) and the overview ylim covers all curves; scripts/sci_noise_dvv_sc_5back_figs.py no longer clips (was +/-0.5 offset) and uses full ranges; all SC figures regenerated and old clipped versions replaced (same filenames).
  - (2) 10-DAY BACKWARD stacks added (day d = days d-9..d): s10b in run_dvv, steps method '10day_back', output sc_10day_back.csv; figure script generalized via env NBACK (5 or 10) -> figures/sci_noise_dvv_sc_{5,10}back_{all,m7,STA}.png; chain scripts/run_sc_10back.sh. M7 step medians 10-day: 0.1-0.3 -0.082 (0 stations |z|>3), 0.3-0.6 -0.092 (3), 0.5-1 -0.132 (2), 1-3 -0.101 (13), 3-5 -0.139 (3); placebo SD 0.105/0.104/0.189/0.031/0.128%. Same picture as 2- and 5-day; the 1-3 Hz slide from mid-Nov 2024 predates the M7 (seasonal).
  - (3) Report v40 published (5- and 10-day figures added, unclipped), GitHub commit 2c1c91e.
- 2026-11-25 ~13:30 30-DAY BACKWARD stacks, 1-day step (day d = days d-29..d), computed with running sums (nwin>10 branch in series_2day); output sc_30day_back.csv; figures/sci_noise_dvv_sc_30back_{all,m7,STA}.png (NBACK=30). Step statistic for 30-day = value at d+30 (window fully post) minus d-1 (fully pre), placebo z only (no MBB; method '30day_back').
  - M7 medians: 0.1-0.3 -0.087% (0 stations |z|>3, 1 |z|>2), 0.3-0.6 -0.165 (3; 10), 0.5-1 -0.147 (3; 8), 1-3 -0.121 (13; 19), 3-5 -0.189 (4; 8); placebo SD 0.10/0.09/0.17/0.034/0.13%. Petrolia 1-3 -0.074 (3 |z|>3), Ferndale 1-3 -0.059 (7), 3-5 -0.228 (4); 0.1-0.3 Hz ~0 at both.
  - Caveat: placebos not season-matched and all quakes in December; the 1-3 Hz slide starts mid-Nov before the M7 (seasonal). Report v41, GitHub 6366af2.


## Joint 3-D / multi-dataset dv/v inversion - PRODUCTION RESULTS
- 2026-11-25 16:35 (true clock; the coordinator's earlier log times today of ~16:15/~16:40/~17:30/~18:00 were estimates and are ~1-1.5 h too late). Scripts scripts/sci_dvv_3d_{data,kernels,obs,codafit,G,tt,gls,valid,tension,figs}.py; outputs data/sci/dvv_3d/ (summary.json, tt_results.csv, tt_results_jack.csv, coda_obs_*.csv, lp_tests.csv, lp_yearly.csv, gls_*.csv, inj_results.csv, var_inflation.csv, ak_summary.csv, component_depth*.csv, PLAN.md with rewritten section 5); figures/sci_dvv_3d_{deep,validation,ak,petrolia,shallow,fit}.png; bulk /data/wsd02/maleen_data/dvv_3d/.
- RESULTS (honest SE = max(formal, bootstrap, formal x placebo z-RMS); t with ~4-7 dof):
  1. Deep terms, stage 1, PRIMARY clean subset (take-off cos>=0.2, no lateral exit; 18.8k rows; free receiver terms + origin/location nuisances):
     - Layer contrast 3-D: M7 -0.13+/-0.27, Petrolia -0.05+/-0.40, Ferndale +0.39+/-0.50, D -0.11+/-0.45. 1-D: M7 -0.20+/-0.25, Petrolia -0.56+/-0.32 (p 0.15), D -0.51+/-0.36. Absolute layer (with regional terms) M7 -1.15+/-0.94 (3-D).
     - 20-km box 3-D M7 +0.10+/-0.16, 1-D -0.03+/-0.14. 10-km spheres 3-D M7 -0.05+/-0.19, Ferndale +0.70+/-0.33 (p 0.08). 5-km fault slab 3-D M7 +0.02+/-0.11, D +0.13+/-0.12; 1-D slab M7 +0.02+/-0.10.
     - Regional 1-10 / 10-20 km unconstrained (+/-0.5-2.3%). 2-sigma detectable: layer contrast ~0.5-1%, box/sphere ~0.3-0.5%, slab ~0.2-0.25%; a -0.1% deep change is NOT testable.
     - Look-elsewhere: 360 deep tests, 5 at p<0.05 (18 expected); clean subset 1/232.
  2. Design capability: free receiver/nuisance terms inflate SE 50-100x (layer/box/sphere), 14x slab; clean cross-geometry recovery 0.8-1.1 (all rows 0.38-0.54); layer contrast leakage: -0.1% at 10-20 km -> +0.064-0.069; 57% of a box change appears in the layer term; shallow/clock leakage <=0.01% (stage 1).
  3. Honest direct-S (everything below 1 km, stage-1 style): M7 +0.06+/-0.53%, D +0.24+/-0.34% (earlier +/-0.009% withdrawn).
  4. Petrolia/decline layer lead NOT robust: 1-D vs 3-D clean disagree (-0.56 vs -0.05), S-only flips sign, jackknife z~-1, yearly series = reversal of a pre-2021 drift rather than a step.
  5. LP 0.05-0.1 Hz >=80 km Petrolia/D -0.10 FAILS checks: station-cluster bootstrap z -1.4/-1.3; ZZ -0.22 vs TT +0.05; causal -0.14 vs acausal +0.03 (noise-source); azimuth-dependent; excluded from deep terms.
  6. Shallow-only model fits all data types (deep terms d-chi2 <=6.7 for 3 params). Stage 2 (conditional): coda coupling factor at grid edge (SC 10, LFE 5, repeaters 2.5), so coda needs 2.5-10x the kernels' near-surface sensitivity; deep-coda nuisance u required (d-chi2 21-55); SC chi2/n 2.1 at M7. M7 station terms negative almost everywhere (z<-2: 14/38 at 0-0.1 km, 16 at 0.1-1, 23 at 1-3 km, partly prior/coupling driven).
  7. Attribution components mapped to depth (IVW network mean, 0-0.1/0.1-1/1-3 km): annual amplitude 0.109+/-0.004/0.059+/-0.002/0.012+/-0.004 (mostly top 100 m); M7 initial drop -0.28/-0.20/-0.22; M7 level after 1 yr -0.14/-0.04/-0.07; Petrolia drop -0.14/-0.18/-0.01; Ferndale -0.23/-0.19/+0.04; 2021->2025 total (10 identifiable stations) -0.12/-0.10/-0.09. Caveat: amplitudes scale with the coupling factor; depth split of quake drops not robust given the kernel misfit.

## Attribution of dv/v: production results (2026-11-25 ~16:50)
- Scripts sci_dvv_attr_{download,drivers,lib,fit,figs}.py; outputs data/sci/dvv_attr/{components,model_scores,candidate_tests,model_average,permutation_network,out_of_sample}.csv, afterslip_tau.json, PLAN.md; figures sci_dvv_attr_{examples,selection,bands,decline,drivers,geodesy,oos}.png; bulk /data/wsd02/maleen_data/dvv_attr/.
- 234 series (162 SC, 58 LFE-coda, 9 repeater, 5 LP). Hydrology selected 68/162 SC, 35/58 LFE, 6/9 rep, 3/5 LP (network permutation p 0.005 = floor; conditional on selection); thermal 17 SC (p 0.025); pressure 6; GNSS areal strain 2; microseism not supported (p 0.43); borehole strain never selected.
- Hydrology in 100% of borehole 1-3 Hz series, rare <0.5 Hz; 80% negative (wetter = slower); carries 71-92% of annual amplitude where selected; forms not separable ('hydrology family').
- M7 drop0 medians borehole -0.13 to -0.23%, surface -0.14 to -0.24%; significant at 0.3-3 Hz, 0/24 at 0.1-0.3 Hz. Recovery mostly unconstrained (bounded M7 tau ~50-150 d); GNSS afterslip log tau ~640 d (156-2560). Small-event PGV dose not needed; static strain vs PGV indistinguishable.
- 2021->2025 (identifiable series): boreholes -0.04% (0.1-0.3 Hz), -0.07 to -0.10% (0.3-5 Hz); environment explains 2-10% (<1 Hz), 23% (1-3 Hz), 53% (3-5 Hz); no-trend model preferred in 76%; OOS env-only predicts +0.004% vs -0.06% observed. Eta (GNSS areal strain) inconsistent sign, seasonal only.
- Depth mapping (joint section) used this final components.csv (16:23).
- Depth summary rebuilt: travel-time rows replaced by joint-fit limits (slab +/-0.2-0.25, box +/-0.3-0.5, spheres +/-0.4-0.8, layer contrast +/-0.5-1%, direct-S ~+/-1%); coda-based rows (family source terms, repeater difference) no longer plotted as depth limits (coda cannot resolve depth below ~3 km).
- Report v43 published (new section 'What controls dv/v: one model for quakes, weather and depth'; headline bullet and depth lede rewritten with honest limits); sync_repo.sh extended (dvv_3d, dvv_attr, noise_lp/check2022); GitHub 100de3e.

## Stage 3 unified dv/v model - PRODUCTION RESULTS
- 2026-11-25 ~19:10 Scripts sci_dvv_3d_s3_{amp,inv,map,products}.py; outputs data/sci/dvv_3d/stage3/ (viewer.json 3.1 MB, tau_net.json, placebo_scale.json, amplitudes*.csv, station_terms*.csv, depth_hypotheses*.csv, depth_verdicts*.csv incl. _env_nolowbands, predictions*.csv, series_fit*.csv, cov_info*.json, validation*.csv/json, maps_summary.csv, lp_validation*.csv, kernel_fracs.csv); figures sci_dvv_3d_s3_{stations,maps_k1,maps_kprof,validation}.png; bulk /data/wsd02/maleen_data/dvv_3d/stage3 (222 MB). LFE input = unregularised monthly bins.
- Network tau: Petrolia 40 d, Ferndale 40, M7 120, tau_h 60. Held-out chi2/p 1.32. Placebo factors LFE 0.8-1.8 (was 1.8-5.4 with pool_clean), SC 0.9-2.0, LP 0.1-1.0.
- Network-mean apparent dv/v (1-3 Hz, 0-3 km; kappa=1): Petrolia drop -0.075+/-0.032, 1-yr -0.040+/-0.008; Ferndale -0.055+/-0.025, -0.028+/-0.009; M7 -0.083+/-0.042, -0.025+/-0.017; ENV sin -0.048+/-0.009, cos -0.006+/-0.007; ramp21 +0.013+/-0.009 %/yr; trend -0.001+/-0.004 %/yr. Stations z<-2: M7 drop 9/27, M7 1-yr 8, ENV sin 22.
- Depth verdicts (270 cases): no signal 152, not resolved 109, top 0.3 km 1 (BRIC ENV cos), uniform 1 (PRDS M7 drop), >=1 km 7 (ENV at BLAS/RVIT vanish without low bands, i.e. microseism-source seasonality; GHOP, KMPB flagged).
- Validation: depth resolution weak; deep truths never give false shallow verdicts.
- Maps: all components 'station-specific' (L not bounded); M7 drop/level permutation p 0.03-0.05 with larger drop near the coast/rupture (BRIC, PRDS, B045, B046) than inland: marginal. LP pairs as validation: weak (r 0.23 for M7 level at 0.1-0.2 Hz); Ferndale LP errors look underestimated. ENV fit poor (chi2/n 5.4).
- Viewer published: https://claude.ai/artifact/8HoEvd1EbyHGZ7r6xkit15 (copy in report/dvv_model/; deep bounds added by coordinator from tt_results.csv). Report v45 (unified-model + LFE-vs-noise cards); GitHub d46d1ba.

## Literature check (novelty)
- 2026-11-21 Done before for this region:
  - LFE detection + 27-family catalog (Shelly et al. 2025 GRL; v2 data release Shelly 2026).
  - Family locations with 1D model (Yoon & Shelly 2024) via picks on stacked templates + hypoDD of family centroids with NCSN seismicity (Shelly argued 3D changes little; Furlong 2024 model only overlaid).
  - Fault geometry/kinematics: dipping right-lateral strike-slip, strike 293 deg, dip 40 deg, from P polarities vs nearby earthquakes + tidal sensitivity (Shelly, Thomas, Materna & Skoumal 2026 Science, doi 10.1126/science.aeb2407).
  - Post-M7 cessation + stress modeling (Shelly & Materna 2026 GRL); tremor suppression (Lu, Ide & Ren 2026 GRL).
- 2026-11-21 Not found (web search): 
  - 3D-model location of the families.
  - Relative relocation of individual LFEs within a family through time / centroid tracking across 2021/2022/2024 mainshocks (precedent elsewhere: Chestler & Creager 2017, Sweet et al. 2014 in Cascadia).
  - Per-station detection of each repeat.
  - dv/v from repeating LFE families (no precedent found anywhere; dv/v/CWI precedents are repeating earthquakes: Parkfield Sheng et al. 2021, volcanoes, USGS CWIRE).
  - Ambient-noise dv/v for the Petrolia/Ferndale/M7 earthquakes.
- 2026-11-21 Caveats: web search only, not exhaustive; AGU abstracts/theses/in-progress work (esp. Shelly's group) may exist; SI of 2025/2026 papers not read.
- TODO before write-up: check AGU FM 2025-2026 abstracts; ask about ongoing work.
- 2026-11-22 Literature from Crossref abstracts (full texts paywalled: Wiley/Science return 403 to this machine; the user may provide PDFs):
  - Shelly & Materna 2026 GRL 53(20) doi 10.1029/2026GL126322, "Cessation of Nearby LFE Activity Following the Dec 2024 Mw7.0 Mendocino Earthquake: The Likely Role of Pore Pressure Reductions": all 27 families shut off for ~7-25 d. Modelled shear stress change was slightly encouraging of slip, so it is NOT a shear-stress shadow; cause inferred to be combined clamping normal stress plus reduced pore pressure (not captured by effective-friction simplification), strengthening the fault without fluid outflow. Variable cessation times are not predicted by stress alone and may reflect source dimensions or geometry.
  - Lu, Ide & Ren 2026 GRL doi 10.1029/2026GL123699: a tremor cluster near the MTJ ceased after each of three Mw6+ quakes (2020-2024), although it lies where Coulomb stress was increased (outside the stress shadow); right-lateral high-angle strike-slip mechanism; migration during recovery; fluids suggested.
  - Shelly, Thomas, Materna & Skoumal 2026 Science doi 10.1126/science.aeb2407: LFEs are dipping strike-slip (from tides and P first motions); a captured Farallon slab fragment translating north.
  - Shelly et al. 2025 GRL doi 10.1029/2025GL116116: 27 templates; NE-dipping LFE zone at 22-29 km.
- 2026-11-22 ~17:15 Within-family relocation literature (user recalled; confirmed): Sweet et al. 2014 G3 (patch ~2 km x 0.5 km, dense ~300 m core with ~half the events; locking efficiency in Sweet PhD 2014); Chestler & Creager 2017 JGR + G3 (1-2 km patches, sub-patches, small slipping fraction); Sweet et al. 2019 G3 (elongation parallel to convergence); GJI 216:621 (Parkfield, ~1 km patch).
- 2026-11-23 ~09:00 Shelly & Materna 2026 GRL (doi 10.1029/2026GL126322), READ IN FULL (papers/Shelly_Materna_2026_GRL.pdf; text in papers/Shelly_Materna_2026_GRL.txt):
  - Catalog v2 adds a mean-CC >=0.11 criterion on top of 8x daily MAD; they analyse 2024-2025.
  - Cessation lasted 7-25 d: the westernmost family ~7.5 d, the easternmost ~25 d, most ~20 d. They say the W-E trend is "not clear if robust".
  - Aftershocks are not the cause: seismograms are back to background levels after 1-2 d.
  - Model: NEIC finite fault (and Pollitz 2025), mu = 65 GPa. Receiver 293/40/180 from Shelly et al. 2026 Science. => STRIKE 293 / DIP 40 CONFIRMED.
  - Stresses: shear +2-3 kPa (encouraging), dry normal -1 to -2 kPa (clamping). Pore pressure DROPS because the LFEs are in the dilatational quadrant (undrained, B ~1). Effective clamping exceeds the dry clamping. dCFS -2 to 0 kPa with intrinsic mu = 0.6. They argue intrinsic friction is relatively high (~0.6), unlike Houston 2015 (mu ~0.1).
  - Variations in cessation time are not explained by dCFS. Their suggested causes: geometry (+/-10 deg tests: dip 30 or strike 283 more negative), smaller patches (faster loading), or proximity to failure.
  - Limitation they raise: dynamically triggered slip during the M7 could have created a stress deficit.
  - Versus Lu et al. 2026: Lu used effective friction plus fluid drainage and recharge with E-to-W tremor migration. S&M say LFEs show, if anything, the opposite migration, and that restart is from tectonic loading.
- 2026-11-23 ~09:00 WHAT IS NEW IN OUR WORK relative to S&M (for the paper):
  - (a) 13-quake test of their mechanism: only the M7 produces an undrained pore-pressure drop at the LFEs (-2.3 kPa), and only the M7 silenced them. Petrolia 1.32x and Ferndale 0.52x; dCFS and clamping alone do not single out the M7.
  - (b) Their open question on cessation variation, tested 2026-11-23 (data/patches/m7_cessation_vs_patch.csv). Time to the first post-M7 event vs patch length L1 (rho +0.14, p 0.53), patch area (+0.26, p 0.22), time since the last pre-M7 event (+0.25, p 0.21), 30-d pre-rate (-0.29, p 0.14), longitude (+0.04, p 0.87), depth (+0.17, p 0.43): all NOT significant. Time to the 10th event is controlled by the background rate (rho -0.78 vs 30-d rate, +0.76 vs median wait), which is trivial. std_strike vs tenth p 0.033 is not significant after 16 tests. => Neither patch size nor proximity to failure explains the variation, and there is no W-E trend. This agrees with our earlier "restart synchronous, no spatial organisation" result and disagrees mildly with S&M's suggested W-to-E restart migration.
  - (c) Their dynamic-triggering caveat: we have the remote/local triggering analysis (saturating at ~0.6 kPa; Petrolia 173 kPa dynamic stress raised the rate, while the M7 229 kPa silenced it), plus strain (<Mw 4.4 per episode) and GNSS (<Mw 5.5-5.6 at 3-90 d) bounds on triggered slip, and the moment deficit repaid in 60-90 d.
  - (d) Tidal test of their friction claim: the SPOTL agent was asked to fit the tides with the same poroelastic form (B, intrinsic mu grid), testing whether one model (B ~1, mu ~0.6) explains both the tides and the M7.
  - (e) Not in S&M at all: 18-yr LFE-coda dv/v plus ambient-noise confirmation, resolved patch sizes, inter-family coupling and sweeps, the annual LFE-rate cycle, the remote-triggering threshold, moment repayment, no healing.
- 2026-11-23 Still not read (as of 09:00): Shelly, Thomas, Materna & Skoumal 2026 Science and Lu, Ide & Ren 2026 GRL. Update: the Science paper was uploaded and read at 09:40 (see below); only Lu, Ide & Ren remains.
- 2026-11-23 ~09:40 Shelly, Thomas, Materna & Skoumal 2026 Science (391, 294-299, doi 10.1126/science.aeb2407; "Low-frequency earthquakes track the motion of a captured slab fragment"), uploaded by the user. The user had asked whether it was Lu & Ide; it is NOT. Saved as papers/Shelly_etal_2026_Science.pdf, text in .txt. Main text read; materials & methods and supplement are not included in the PDF.
  - LFE hypocentral plane: strike 293, dip 48 (the earlier visual estimate was 290/45).
  - Composite P first-motion mechanism (polarities from comparison with nearby Garberville-swarm earthquakes): 292/34/177.
  - Tides, all families combined, strike fixed at 293 with dip 35-55 and rake scanned: the maximum modulation slope is at dip 40, rake 180 (right-lateral strike-slip). There is a secondary left-lateral peak at dip 35, which they call implausible. Reverse faulting is inconsistent with the tides. The rate increases systematically with tidal shear (their Fig. 2D: ratio of actual to expected vs shear stress).
  - Interpretation: Pacific-Gorda relative motion. The Pioneer Fragment (a captured Farallon slab fragment) translates north beneath North America, and the LFEs sit on an eastward extension of the Mendocino transform. There is no slab window here; the low-velocity zone is accreted to the Gorda slab.
  - No friction estimate, ocean-loading treatment, per-constituent phase analysis or time dependence appears in the main text. Their tidal stress method is in the supplement, not available to us.
  - => 293/40/180 is their tidal optimum; 293/48 is the hypocentral fit (ours: centroid plane dip ~45 toward 28).
- 2026-11-23 ~09:40 What is new in ours relative to the Science paper's tidal work: phase lag vs stress (in phase, -3 deg), shear vs normal stress, linear vs exponential response, a*sigma ~0.46 kPa, a mu' estimate, time-resolved tidal sensitivity across the M7 (unchanged), per-family fits, and the explicit ocean-loading test (the SPOTL run is in progress). The slip-sense question is the same as theirs; with ocean loading our sense was undecidable, so the SPOTL result will either confirm or challenge their right-lateral conclusion.
- 2026-11-23 Still missing (as of 09:40): Lu, Ide & Ren 2026 GRL (received and read at 10:20, see below) and the Science supplement.
- 2026-11-23 ~10:00 Lu & Ide 2026 GRL, e2025GL120742, "Spatiotemporal characteristics of tectonic tremors in California", uploaded by the user. Saved as papers/Lu_Ide_2026_GRL_tremor_California.pdf (+ .txt). This is NOT the Lu, Ide & Ren 2026 suppression paper (e2026GL123699), which is still missing.
  - Envelope-correlation tremor catalog, 2000-2025, ~83,000 events statewide.
  - Around the MTJ there are three clusters. Cluster I is ~40 km long, trends ~290 deg, sits at 15-35 km depth in an arcuate shape, and matches the 27 LFE families of Shelly et al. (2025). It lies in a ~15 km-wide aseismic low-Vp zone at the margin of the Gorda slab.
  - Cluster I tremor increases over time, likely because station density rose around 2020.
  - After the 2024 M7, tremor abruptly shut down with a sustained reduction. They leave open whether aftershocks obscured the signal. Their candidate physics: triggered tremor followed by stress that needs time to reaccumulate, or disruption of fluid pathways by shaking.
  - Clusters II (Maacama/Bartlett Springs) and III (southern extension of Cascadia tremor) are not our LFEs.
  - No tides, no dv/v, no quake-by-quake comparison, no stress modelling.
  - Relevance: their detection-loss caveat is addressed by S&M (seismograms back to background after 1-2 d) and by our M7 reversed-template scan. Their "triggered then stress deficit" idea is the same caveat S&M raise; our strain and GNSS bounds plus the 60-90 d moment repayment address it. No overlap with our novel items.
- 2026-11-23 ~10:20 Lu, Ide & Ren 2026 GRL e2026GL123699, "Abrupt suppression of tectonic tremors outside the stress shadow of Mendocino earthquakes". Uploaded by the user and read in full. Saved as papers/Lu_Ide_Ren_2026_GRL.pdf (+ .txt).
  - Tremor cluster I (= our LFE zone) is said to have "ceased abruptly following EACH of three Mw 6.0+ earthquakes (2021 Mw 6.2, 2022 Mw 6.4, 2024 Mw 7.0)". Their Fig. 1c-f shows 30-d activity ratios. The detailed analysis is for the M7.
  - Station noise rose after the M7, but they say tremor stayed detectable, so the shutdown is real.
  - Moment tensor from VLF stacks (0.02-0.05 Hz): 284/76/177, steep right-lateral. The bootstrap is poorly constrained.
  - Tides: strike fixed at 285, dip 25-90, rake 160-210, exponential R = C exp(alpha tau). Sensitivity rises as dip decreases (agrees with Shelly 2026), but alpha > 1 even at high dip.
  - Pore-pressure tidal formulation (Houston 2015): tidal sensitivity peaks at INTRINSIC friction ~0.1 (their Table S4). That opposes Shelly & Materna's mu ~0.6. => our SPOTL poroelastic (B, mu) tidal fit adjudicates between them.
  - Coulomb (Coulomb 3.3, mu' = 0.2, receiver 284/76/177): the cluster is in POSITIVE dCFS (also at mu' 0 and 0.4) and in positive dilatation (near a nodal line). Robust across source and receiver models.
  - Recovery lasted ~1 month and migrated E -> W. Their model: coseismic dilatancy, permeability increase and drainage, then fluid recharge. They claim the first report of a tremor decrease after large earthquakes.
- 2026-11-23 CHECK of their "each of three quakes" claim against the LFE catalog (daily counts, 2-d bins):
  - Petrolia: only 4 LFEs in the first 24 h; only 8 of 27 families active in the first 2 d; 26-27 families active within 2-7 d. 30-d count 1374 vs 1459 before (unchanged; our earlier 1.32x used other windows). => A ~1-2 day dip, which could be aftershock detection loss, then normal. NOT a cessation.
  - Ferndale: 23 LFEs in the first 24 h; 20 families active in 0-2 d; all within 2-7 d. 30-d count 695 vs 1295 (~0.5x). => A sustained ~50% rate reduction, NOT a cessation.
  - M7: 0 in 24 h; 0 families in 0-2 d, 1 in 2-7 d, 4 in 7-14 d, 27 in 14-30 d. => true cessation.
  - So the LFE data show graded responses (Petrolia ~none or a brief dip, Ferndale halved in the catalogue [CORRECTED 2026-11-23 by our matched-filter scan: the 30-d halving is detection loss from storms and aftershocks; genuine LFEs show only a marginal 1-2 d deficit], M7 shut off for 7-25 d), not "ceased after each". This is consistent with our dose-response result that only the M7 produces a pore-pressure drop at the LFEs.
  - Whether the Petrolia/Ferndale first-day dips are real or detection loss is exactly what the paused matched-filter scan (item 6) tests. Its priority is now raised: run it after items 1-5.
- 2026-11-23 Where the three papers stand relative to us:
  - Mechanism: S&M say undrained pore-pressure drop with mu 0.6 (M7 only); LIR say drainage and recharge with mu ~0.1 from tides; ours says a pore-pressure drop occurs only for the M7, tested across 13 quakes.
  - Restart: LIR say E->W migration over ~1 month; S&M say "if anything" the opposite direction; ours finds it synchronous, with no along-strike organisation (t50 vs along-strike p >=0.38; first-event time vs longitude rho 0.04, p 0.87).
  - Friction: S&M 0.6 vs LIR 0.1. Our SPOTL poroelastic tidal fit is pending.
- 2026-11-25 LITERATURE CHECK (checked 2026-11-25): no published comparison of the timing of the Shelly (MTJ) LFE families with main-band ETS. Shelly et al. 2025 GRL: families show near-steady creep, 'notably absent ... any families that exhibit large, infrequent bursts associated with episodic slow slip'. Lu & Ide 2026 / Lu, Ide & Ren 2026: tremor Cluster I = Shelly families; no ETS timing comparison. Related: Nuyen & Schmidt 2024 Seismica (along-strike ETS changes near the southern Cascadia slab edge, geodetic). The Ducellier-vs-Shelly comparison (running) is new.

## Ideas backlog (Fable agent + mine)
Novelty checks were one quick web search each (abstract-level); "(memory)" = unverified (not found by search).
- 2026-11-21 Fable top 3 for family 23:
  1. M7 shutdown as natural slide-hold-slide test: do the first ~500 restart LFEs show larger amplitude/stress drop (log-time healing)? Regress amplitude on preceding quiet time over 18 yr; no healing would support pore-pressure control. Log-time healing in ordinary repeaters (Vidale/Marone) (memory).
  2. Direct-phase time-lapse Vp/Vs (tS-tP on bin stacks; inter-family differential S-P vs P; Lin & Shearer-style differential Vp/Vs (memory)) + depth-partitioned dv/v (lapse-time & frequency split, PB borehole vs surface) across 2021/2022/2024 quakes. Reviewers will ask (Parkfield repeaters: coda change mostly shallow).
  3. Rake stability from P/S and SH/SV amplitude ratios of bin stacks vs time/tidal phase + reverse-polarity template scan (negative CC; null from time-reversed templates).
- 2026-11-21 Also:
  - Three-earthquake stress-sign & delay test for all 27 families (catalog only; delay proportional to r^2 would imply diffusion).
  - Fault-zone head waves/scattered phases from bimaterial slab-edge interface.
  - Sub-patch migration within bursts (marginal at 0.4 km); Rubin & Armbruster 2013 migration precedent (memory).
  - Multi-period stress admittance (semidiurnal/fortnightly/annual; drought 2012-16, wet 2017/2023); done for central SAF per EGU26 abstract (https://meetingorganizer.copernicus.org/EGU26/EGU26-21919.html).
  - Pre-mainshock changes (n=3, low power); Shelly 2009 Parkfield pre-mainshock precedent (memory).
- 2026-11-21 Critique of my ideas:
  - Time-varying tidal sensitivity: strongest (decluster bursts, bootstrap).
  - Moment/catch-up: strong (Thomas et al. 2018 "LFE creepmeters" exists, https://horizon.documentation.ird.fr/exl-doc/pleins_textes/divers20-11/010079645.pdf; use fixed station set).
  - Pre-2008 extension: high-impact but risky (median 1-station detection; validate by degrading 2008+ data to the old station set).
  - Dynamic triggering: moderate (check Guilhem 2011 Berkeley dissertation, Tohoku chapter, https://escholarship.org/uc/item/50v9766p.pdf).
  - Strain: stack on burst times (Delbridge et al. 2020 Parkfield, https://www.osti.gov/servlets/purl/1630866; Langbein 2015 calibration caveats, https://pubs.usgs.gov/publication/70156829).
  - Splitting weak-moderate; Hawkes standard; ML detector = enabling only.
- 2026-11-21 Big swing: joint 2008-2026 pore-pressure/effective-stress history of the slab-edge fault from all 27 families x 48 stations (Vp/Vs, dv/v, attenuation, rake, tidal sensitivity, rate, strain-calibrated moment), extended to 1992/1994 if pre-2008 detection works.
- 2026-11-21 My suggestion to user: start with hold-time healing + time-varying tidal sensitivity after the full family-23 run (awaiting user choice).
- 2026-11-22 ~17:15 Fable ranked ideas for the relocation clouds (design rule: never interpret raw clouds; use AxB cross-products, conditional centroids with N>=500, or lag-dependence):
  1. Inter-family burst cascades from the catalog (slowness vector, lag proportional to r vs r^2, shuffle null).
  2. True patch tensor and plane from AxB covariance (test strike 293/dip 40).
  3. AxB displacement structure function D^2(tau) 10 s-10 yr; consecutive-event anti-correlation (stress shadow).
  4. Burst-front direction inside patches vs the leading neighbour family.
  5. M7 cessation vs true patch size (Shelly & Materna), rate-controlled.
  6. "Breathing" patch size vs epoch, M2 tide, season.
  7. Slip budget / locking efficiency from relative moments.
  8. Where patches re-awaken after holds (edge vs core).
  9. Differential centroid kinematics with the 27-family common mode removed.
  10. Tidal centroid shift.
  11. Burst vs isolated core/halo.
  - Skip: correlation dimension, deficit locking maps.
  - Pitfalls: SNR-position bias (corr(dist, mean_cc) -0.2 to -0.3), detection rate x5-8 since 2019, network changes, 150-bin smearing.
- 2026-11-22 ~19:50 Fable methodological review of the five investigations (all relayed to the running agents):
  - tides: drop S2/K1 (detection-cycle aliases); use M2/N2/O1; null = random integer-day shifts; track modulation amplitude in equal-count sliding windows; one unit per episode; amplitude-complete subset.
  - moments: Malmquist bias, so "first events larger after the M7" is the expected artefact; use completeness from the noisiest epoch; null = permute amplitudes among burst-first events within family-year; test catch-up vs permanent offset of cumulative moment; amplitude-distribution shapes before/after.
  - patch dynamics: migration axis aligns with the error ellipse, so test SIGN flip between west-led and east-led episodes; overlap bias late in bursts.
  - centroids: placebo with ~1,000 random dates, giving the M7 step as a percentile; leave-one-station-out; predict the shift from direct-S delays; reweight to a fixed CC distribution (reviewer expects the -2.6 m/yr trend to vanish).
  - cascades: constant-completeness thinning; directed-network null = circular shifts by multiples of 12.42 h; exclude lags <15 s; rank teleseisms by PGV; frame 80-100 km/d as rapid-tremor-reversal-like (Houston et al. 2011); add recurrence/burstiness before/after quakes.
- 2026-11-22 ~19:50 Missing analyses, ranked (Fable):
  1. Where does dv/v live? (launched: scripts/sci_dvv_depth.py, data/sci/dvv_depth/)
  2. Dose-response at the LFE fault for all 13 M>=5.5 quakes: Okada dCFS, d(sigma_n), undrained dp, PGV (launched: scripts/sci_dose_response.py, data/sci/dose_response/).
  3. Joint recovery model (diffusivity from silence/recovery across families).
  4. Episode recurrence/burstiness (folded into cascades II).
  5. Amplitude distributions (folded into moments).
  6. PBO strainmeter stack on the largest episodes before fetching GNSS.
  7. Seasonal forcing, low prior.
  8. Skip the "state index".
- 2026-11-22 ~19:50 Synthesis frame (Fable): "18-yr effective-stress history of a deep strike-slip fault, with the M7 as a natural clamp-and-hold experiment". Most novel: (1) sub-km patch structure + bidirectional inward sweeps; (2) time-resolved tidal sensitivity + healing across the M7; (3) LFE-coda dv/v, scientifically novel only if localised at depth. Restart migration is partly anticipated by Lu et al.; keep the centroid hints out unless they pass the placebo test.

## Methods advice (Fable agent)
Partly verified, rest from memory.
- Velocity: Furlong 2024 primary; Guo et al. 2021 (+2025 update, not public) alternative; run 1D baseline; station statics from nearby seismicity matter more than 1D vs 3D.
- Absolute location:
  - Master stack from top 10-20% CC detections; pick S on horizontals, P on verticals (P marginal); S unc 0.05-0.1 s, P 0.1-0.2 s; EDT likelihood.
  - Expected +/-1-2 km horizontal, +/-2-3 km depth; watch shear-wave splitting and PB borehole horizontal orientations.
  - Validate by locating nearby catalog earthquakes with the same grids.
  - Pass criterion: within ~2 km of Shelly's centroid (40.0534, -123.5561, 27 km).
- Relative relocation: no pairwise HypoDD on 26k low-SNR events.
  - Tier 1: sub-stacks (100-200 events, equal-count bins) vs master.
  - Tier 2: individual event vs template S dt (2-8 Hz, S -0.5..+2.5 s, max lag +/-0.2 s, CC>=0.5 (0.4 boreholes), >=6 stations, gap <180 deg); expect ~5-15% of events relocatable at 200-500 m.
  - GrowClust/hypoDD only on the well-linked subset.
- dv/v: no established LFE-family dv/v precedent; repeater precedents: Poupinet 1984, Schaff & Beroza 2004, Hotovec-Ellis 2022 (Kilauea), USGS CWIRE.
  - Use stacks (~200-event bins, edges at Dec 2021/2022/2024 quakes), all-pairs + CWIRE-style inversion; coda S+3 s to SNR~2; 2-8 Hz (also 2-4, 4-8); stretching or MWCS with free intercept.
  - Separate clock error (constant dt), source shift (azimuth-dependent, no lapse-time slope), velocity change (dt proportional to lapse time).
  - Use isolated detections (no other-family detection within +/-15 s); fixed core station set; never span instrument changes (KBS/KBSB, KCPB/KCPC separate).
  - Expected ~0.05-0.1% resolution; coseismic drops likely <=0.05%.
  - Null tests: pre-event noise window, shuffled bins, synthetic 0.1% stretch injection, odd/even split halves.
- Sequencing: (1) alignment QC (stack S time vs year per station), (2) master stack + 1D/3D location vs Shelly, (3) sub-stack relocation on fixed station subset, (4) dv/v nulls, (5) scale to 27 families.
- 2026-11-23 ~17:45 Source-receiver dv/v separation launched at the user's request ("can't we see deep velocity changes?"). Script scripts/sci_dvv_source_receiver.py, outputs data/sci/dvv_source_receiver/ (done 2026-11-23; see Findings: family source terms null, common deep term bounded only). Fable review (from memory, no literature check; verify citations):
  - Family deviations S_F - mean(S) are identifiable. The common deep term is NOT identifiable (null space; stretching about S cancels the common ballistic leg). Lapse-time and borehole-vs-surface constraints are weak; borehole coda is dominated by free-surface ghosts (KiK-net literature), which may explain why the 412-592 m sensors decline like the 175-218 m ones. HAYF/common-mode gives only an upper bound on w_S * S_bar. Source-side kernel weight w_S is plausibly 1-10%.
  - Detectability: stress sensitivity of velocity at LFE-zone effective stress (~0.1-1 MPa) is ~1e-8 to 1e-7 /Pa. The M7 static 2.3 kPa then gives local dv/v 2e-5 to 2e-4, diluted by w_S => undetectable. Detectable are local changes of ~0.1-1% (MPa-scale pore-pressure transients, damage, or dynamic stresses of 0.1-1 MPa at the LFEs).
  - Ranked recommendations: (1) primary test = family deviations at the M7 and during the silence vs per-family silence duration and modelled stress; (2) independent receiver curves from ordinary repeating earthquakes nearby with matched kernels (the only clean route to the common deep term); (3) measure w_S from inter-family coda coherence vs lapse time; (4) search the stacks for source-side phases (LVZ reverberations, S-to-P conversions; cf. Nowack & Bostock 2013) and track their delay relative to S; (5) fixed time-after-S windows, joint shift+stretch fit, balanced panel of long-record channels; (6) borehole ghost autocorrelation and strainmeters to settle the depth of the decline; (7) HAYF / common-mode bound with w_S; (8) lapse-time kernels and inter-family interferometry as secondary. The post-2021 decline remains receiver-side unless (2) shows otherwise.
  - Items 1, 3, 5 (partly) and 7 were relayed to the running source-receiver agent. Candidates for later: 2, 4, 6.


## Decisions
- 2026-11-21 Use the v2 catalog only (user correction). Analyses filter `source != 'v1_only'` in the merged file (v2 times/families unchanged there).
- 2026-11-21 Start with family 23 (see Waveform download); family 27 optional.
- 2026-11-21 Candidate stations = 65 km superset (48 stations); measure per-station detection ourselves.
- 2026-11-21 Waveform windows -15 s to +45 s; one instrument per station per day.
- 2026-11-21 Primary velocity model: Furlong 2024 3D, with a 1D baseline to follow.
- 2026-11-21 Do not use the base conda env; use `lfe`.
- 2026-11-21 DECISION: use 3D + earthquake statics as the primary family location; report 1D as baseline.
- 2026-11-21 DECISION: station detection defined as CC > per-station 99th percentile of noise-window CC (cc_null; 1% false-alarm rate), thresholds ~0.56-0.72; NC.KPP 0.95 (monochromatic hum correlates with everything, effectively unusable).
- 2026-11-21 DECISION: fixed-station CORE set = PB.B045, B046, B047, B049, B932, B933, B934, B935, NC.KMR, KMPB, KBN, KFP, KIP, KCR, KSM (KSM P only).
- 2026-11-21 DECISION: for dv/v the vs-reference series is primary; the all-pairs inversion is a cross-check (unstable with half-size bins).
- 2026-11-21 USER CHOICE: pursue Fable ideas 1, 3, 5, 6, "only for silent period", interpreted as the post-M7 LFE shutdown (2024-12-05 18:44 UTC to ~2024-12-28; family 23: last LFE 16 h before M7, next 10.3 d after, sporadic until full restart ~23 d after).
  - (1) Healing: restart events (first ~500 from 2024-12-16) vs last ~500 pre-M7; relative amplitude vs master per station (scale factor), envelope duration, spectral ratio.
  - (3) Vp/Vs: pre-M7 vs restart stacks, per-station change in S-P time (pore-pressure drop predicts lower Vp/Vs).
  - (5) Rake stability: P/S and SH/SV amplitude ratios of pre vs restart stacks (horizontals rotated to radial/transverse; PB borehole orientations from metadata).
  - (6) Matched-filter scan of CONTINUOUS data during the silence (2024-12-05..12-28) with the family-23 template, both positive and reversed polarity: did the family stop or just fall below catalog threshold? Any reverse slip? Calibration window = weeks before the M7 (must recover catalog events; reversed polarity sets false-alarm level).
- 2026-11-21 Continuous data plan: ~2024-11-10 to 2025-01-10 (~60 days), candidate stations within 65 km, ~30 GB, from NCEDC; start after the event-window download finishes (avoid loading NCEDC twice). New script scripts/download_continuous.py (one request per station-day; output data/continuous/YYYY-MM-DD/NET.STA.mseed). Clarification: PNWstore is used only for PB in 2008-2022; otherwise NCEDC for all networks, so the 2024-25 window (including PB) comes from NCEDC.
- 2026-11-22 DECISION (lesson): for step tests, a fixed station list is not enough; require stations to be available on both sides of the event (availability-matched set), or use bin stacks.
- 2026-11-22 DECISION (user): run the full workflow on the other 26 families and report per family.
- 2026-11-22 Rationale for combined download: NCEDC per-request latency is the bottleneck; families are active together in tremor episodes, so windows overlap.
- 2026-11-22 All 27 Shelly family locations lie within ~15 km (lon -123.53..-123.71, lat 40.03..40.09, 22-29 km). Travel-time grids recomputed centred on the cluster (40.06N, -123.625, sub-volume +/-20 km, same Furlong 3D model and 1D) into data/velocity/tt_3d and tt_1d; family-23 grids kept in data/velocity/tt_3d_fam23 and tt_1d_fam23 (family-23 results were made with these). Checking family-23 location with the new grids (tag _newgrid).
- 2026-11-22 Family start locations: data/families/shelly_family_locations.csv (from v2 XML); locate_family.py now uses it by default.
- 2026-11-22 dv/v transient test for other families uses tau FIXED at 60 d (value found on family 23), so each family is an independent test without look-elsewhere.
- 2026-11-22 Silence window per family = M7 to the family's 10th v2 event after the M7 (family 23: Dec 5 -> Dec 23, 17.6 d; earlier ad hoc used Dec 28).
- 2026-11-22 Era templates per family: 2024-09-01 to M7, extended back to include >=300 events.
- 2026-11-22 Disk: per-family HDF5 ~0.57 MB/event (family 23 = 14 GB); all families ~110 GB total, so monitor /home free space (288 GB free at start).
- 2026-11-22 Machine shared and heavily loaded by other users (load ~68 on 48 cores): use PROCS=12.
- 2026-11-22 DECISION: the full per-family pipeline stays with the 3 quakes (the dv/v model steps are fixed); the catalog response to all 13 goes into the cross-family report.
- 2026-11-22 10:18 DECISION: to speed up, added a second driver scripts/run_families_smallfirst.sh, which runs smallest families first (NPAR=2, PROCS=6) alongside run_all_families.sh (largest first, NPAR=2, PROCS=12); up to 4 families run at once. run_family_full.sh now takes a lock (mkdir data/locks/famF) and exits if another driver has the family; locks for 27 and 8 were created by hand. It was swapped in atomically via mv so running instances are unaffected. Driver-b logs go to logs/run_family{F}_full_b.log (a skipped family's log under the original driver is just a 'skipping' line).
  - Caveat 1: the original driver runs summarize_families.py when its list ends, which may be before driver b finishes; rerun summarize_families.py at the very end.
  - Caveat 2: the original driver's free-disk HDF5 cleanup (<120 GB) could fire on a family it skipped; disk is currently 260 GB free.
- 2026-11-22 10:35 DECISION: families 27 and 8 keep their own build_dataset runs (already ~70% done); the other families are built with scripts/build_all_families.py via scripts/run_build_all.sh (PROCS=20; families 19 6 22 18 21 20 1 24 14 25 12 15 7 17 2 10 13 16 26 5 4 3 9 11; 147,045 events, 6,438 day dirs; log logs/build_all_families.log).
- 2026-11-22 Coordination: run_family.sh waits while data/locks/allfam_build exists and data/locks/allfam_build.finished doesn't; it then reuses fam{F}.h5 if the .done marker exists, otherwise falls back to build_dataset.py. Swapped in atomically. A marker file is used instead of deleting the lock because a Claude Code safety check blocked an rm inside a bash -c wrapper.
- 2026-11-22 Driver b was stopped and restarted (families 11 and 9 had just begun build_dataset; killed and their locks cleared). It now waits at the build lock after the histogram step.
- 2026-11-22 ~12:30 DECISION: the user expects dv/v as an inverted curve ("i thought we invert for a dv/v curve"). Pair measurements are now saved: dvv_family.py writes data/dvv/fam{F}_{chan}{tag}_pairs.csv (swapped in atomically). Joint all-channel inversion (scripts/dvv_invert.py) gives one curve per family; see Files & scripts.
- 2026-11-22 Families 27 and 8 ran dv/v before the pairs were saved, so they need dv/v reruns later. Family-23 dv/v (_iso5_n150) is being rerun to save pairs; previous outputs are backed up in data/dvv/backup_fam23_iso5_n150/.
- 2026-11-22 The user told me to stop guessing what CWIRE does and to get Fable's advice. Downloaded the actual USGS CWIRE 1.0.0 source (Hotovec-Ellis, CC0; DOI 10.5066/P13BKSJJ; code.usgs.gov/vsc/seis/tools/cwire) to the session scratchpad. From inversion.py: damped LSQ (LSQR) for dv/v at evenly spaced control points; pair times enter the A matrix by linear interpolation; a mean row; 1st- and 2nd-derivative regularization in a 0.5/0.5 ratio; lambda grid 5000..0.5 chosen by L-curve maximum curvature; per-segment std of misfit as the error; one inversion per station/channel; pairs filtered by ccc_vel > inversion_ccc_vel_min. A Fable agent is reviewing CWIRE versus our method; the recommendation is pending.
- 2026-11-22 DECISION pending user go-ahead: implement scripts/dvv_cwire.py following the Fable hybrid recommendation (see Findings) and test on family 23 first.
- 2026-11-22 PLAN: restructure dv/v CWIRE-style as per-station curves pooling all families (verified in CWIRE calculate.py: one inversion per station/channel, all clusters pooled), plus per-family borehole and surface curves.
- 2026-11-22 ~19:30 DECISION: the user asked "Can u do everything on science on investigating and figuring out if there's anything new we can learn". Launched five parallel investigations as subagents; each writes only new files, uses <=4 CPUs, includes null tests, and does not edit NOTES.md (coordinator relays results).
  1. Tidal and seasonal sensitivity through time: does M2/fortnightly tidal modulation of LFE rate change at the quakes (effective-stress / pore-pressure test of Shelly & Materna)? Also the annual LFE-rate phase vs the dv/v phase. Files: scripts/sci_tides.py, data/sci/tides/.
  2. Moments, slip budget, healing: relative S amplitudes on the long-running stations; completeness; cumulative moment deficit and catch-up after the M7/Petrolia/Ferndale; slide-hold-slide healing (first-event amplitude vs log quiet duration over 18 yr, with the M7 hold as one point); rough slip rate. Files: scripts/sci_moments.py, data/sci/moments/.
  3. Within-patch dynamics (AxB): burst-front direction inside patches vs network sweep direction; core vs halo (isolated vs in-burst, mean_cc-matched); tidal centroid shift; D^2(tau) structure function. Files: scripts/sci_patch_dynamics.py, data/sci/patch_dynamics/.
  4. Centroid kinematics with the common mode removed (core bins): separate station/velocity artefacts from differential motion; test the M7 shallowing and the post-2020 trend; dv/v-predicted apparent shift; multi-year differential migration. Files: scripts/sci_centroid_kinematics.py, data/sci/centroids/.
  5. Cascades II: episode statistics through time and around the quakes; directed interaction network; propagation of the M7 restart; remote dynamic triggering by large distant quakes (stack of M>=6.5). Files: scripts/sci_cascades2.py, data/sci/cascades2/.
- 2026-11-22 19:35 DECISION: the user asked to use Fable for advice; a Fable review of all five investigations, plus missing analyses and a synthesis frame, has been launched.
- 2026-11-22 ~19:50 DECISION: two more investigations launched from Fable's ranked missing analyses: scripts/sci_dvv_depth.py (data/sci/dvv_depth/) and scripts/sci_dose_response.py (data/sci/dose_response/).
- 2026-11-22 ~23:00 DECISION (standing instruction): the user said "Always go further"; pursue open items proactively without asking (saved as feedback memory always-go-further).
- 2026-11-22 ~23:00 Round 3 launched (three investigations, new files only):
  - (a) Remote-triggering waveform check: scripts/sci_remote_check.py, data/sci/remote_check/. Template CC, moveout consistency, long-period energy and polarity of detections during teleseismic surface waves vs controls; recompute the excess with real LFEs only.
  - (b) Early-coda post-M7 transient vs source location: scripts/sci_transient_source*.py, data/sci/transient_source/. Did the LFE distribution shift after the restart? Empirical apparent-dv/v per metre from location-selected pre-M7 stacks; location-matched re-measurement of the transient.
  - (c) Body-tide stress on the LFE fault: scripts/sci_tidal_stress.py, data/sci/tidal_stress/. Own lunar/solar ephemeris (no packages available); degree-2 body tide with Love numbers -> stress on 293/40 right-lateral; rate vs d(tau)/d(sigma_n)/dCFS; a*sigma_eff estimate per family; ocean loading optional/rough.
  - Still blocked on the user: PDFs of Shelly & Materna 2026 and Lu et al. 2026.
- 2026-11-22 ~23:15 DECISION: launched a 4th round-3 investigation: the joint recovery / diffusion model (Fable missing-analysis #3). Files: scripts/sci_recovery_model.py, data/sci/recovery_model/.
  - Per-family rate-state (Dieterich) fits to the post-M7 rate (delta/a*sigma, t_a) and a diffusive re-pressurisation model, compared by AIC.
  - Spatial organisation of recovery (r vs r^2 vs none; permutation and quiet-gap placebo); a single hydraulic diffusivity if supported.
  - Consistency of t_a = a*sigma/tau_dot with the slip-rate-based loading and sigma_eff >~6 kPa.
- 2026-11-23 ~00:50 DECISION: launched the dynamic-triggering threshold follow-up (scripts/sci_dyn_trigger.py, data/sci/dyn_trigger/).
  - Measure the actual teleseismic PGV at local broadbands (NCEDC requests, gentle), giving dynamic stress mu*PGV/c.
  - Fit per-quake triggering ratio (real-only bursts) vs dynamic stress; test for a threshold.
  - Test dependence on wave type, back-azimuth vs the strike-slip fault, period and tidal phase.
  - Compare with the tidal amplitude (~1 kPa) and a*sigma ~0.5 kPa.
  - Contrast with local quakes (M7 silenced the LFEs despite dynamic stresses of tens to hundreds of kPa).
- 2026-11-23 ~01:50 DECISION: launched an ocean-loading follow-up on the tidal stress model (scripts/sci_tidal_stress_ocean.py, data/sci/tidal_stress/ocean_*, NOAA raw JSON in data/sci/tidal_stress/noaa/).
  - Fix the offshore tide from NOAA CO-OPS harmonic constants (Crescent City, North Spit, Arena Cove, Port Orford).
  - Better coastline, converged domain, load stress at depth.
  - Refit network and per-family response with body tide + constrained load: shear/normal/Coulomb, mu', a*sigma, lag, slip sense, and whether the westward lag gradient is the load gradient.
- 2026-11-23 ~02:30 DECISION: placebo-calibrate ALL main dv/v claims (coseismic steps per family and per station, step-vs-PGV scaling, annual cycle, post-2021 long-term decline). Asked the same agent; outputs scripts/sci_dvv_placebo*.py, data/sci/dvv_placebo/.
- 2026-11-23 ~03:40 DECISION: launched an investigation into the cause of the robust post-2021 dv/v decline (scripts/sci_decline*.py, data/sci/decline/).
  - Hypotheses: station-side damage / hydrology (NOAA GHCN precipitation at Eureka) / regional postseismic / source-side / instrument artefact.
  - Key test: at the same station, is the decline the same for all families (station-side) or family-dependent (path/source)?
  - Also: spatial pattern; timing (onset before or at Petrolia; steplike vs gradual); hydrology model required to stay flat 2009-2021; instrument epochs.
- 2026-11-23 ~04:20 DECISION: launched the PBO borehole strainmeter stack (Fable missing-analysis #6): scripts/sci_strain_stack.py, data/sci/strain/.
  - Strain at B045-B049 and B932-B935 around the largest LFE network episodes (-2 to +2 d); tides, pressure and trend removed.
  - Stack aligned on episode onset vs matched random times.
  - Detect or bound the aseismic slip/moment per episode and compare with LFE moment.
  - The EarthScope token (exists at ~/.earthscope/token) is only to be read at runtime if needed, never printed or logged.
- 2026-11-23 ~05:10 DECISION: launched an independent ambient-noise dv/v check of the receiver-side decline (scripts/sci_noise_dvv.py, data/sci/noise_dvv/).
  - Stations: KMPB and BRIC (largest decline), HAYF (none), and one PB borehole.
  - Method: single-station cross-component/autocorrelation, 2019-2026, 2 h per night decimated to 20 Hz, 1-4 and 2-8 Hz; stretching vs a 2019-21 reference; block-bootstrap and placebo errors.
  - Question: does noise dv/v confirm a station-specific, quake-related near-surface decline?
- 2026-11-25 ~14:00 DECISION (user request): JOINT 3-D DV/V INVERSION started, jointly inverting ambient-noise and LFE-family dv/v into one volume. Plan: data/sci/dvv_3d/PLAN.md (approved by user). [SUPERSEDED by the ~14:40 review revision: primary is the ~80-100-parameter GLS model; 3-D volume for figures only; 0.1-5 Hz pilot stopped]
  - Data: single-station SC noise 10-day backward (5 bands, 27 sta), long-period inter-station noise (~1,100 pair-band steps), LFE coda per channel (66 M7) + 25 family deviations, repeater coda deep/shallow (18), direct-S delays (22 sta), S-P near-source, LFE-earthquake 22-31 km layer value; quantities M7, Petrolia, Ferndale, 2021->2025 decline.
  - Errors: season-matched placebos (+/-30 d of event date in other years); M7 1-3 Hz step still |z|>3 at 9/24 stations after season correction (Nov-Dec drift -0.014% at 1-3 Hz, -0.04% at 3-5 Hz).
  - Model ~170x175 km, 11 layers 0-35 km, 5 km cells to 10 km depth, 10 km below, ~9,000 params, Gaussian prior 0.3%, 10-20 km correlation; per-dataset error scales, resolution split by dataset, leave-one-out, checkerboards, injection tests (deep -0.1% at 20-31 km around LFEs; shallow single-station; uniform 0-3 km), kernel variants, 2016->2020 null. ~7-8 h.
  - Plus a 2023-2025 pilot of 0.1-5 Hz inter-station CCFs from the 20 Hz archive (full run 351 pairs ~15-20 h only on go-ahead).
  - Scripts scripts/sci_dvv_3d_{data,kernels,...}.py; outputs data/sci/dvv_3d/, figures/sci_dvv_3d_*.png, bulk /data/wsd02/maleen_data/dvv_3d/.
- 2026-11-25 ~14:40 DECISION: independent Fable review of data/sci/dvv_3d/PLAN.md. Verdict: the 9,000-cell Gaussian inversion (0.3% prior) would make the deep null a product of the prior. Changes adopted:
  - Primary = ~80-100-parameter GLS model (per-station shallow terms in 2-3 bins, regional 1-10 km, 10-20 km, 20-31 km layer + near-source volume term, nuisances incl. clocks, common mode, coda site-coupling), flat prior on deep terms, limits only from data + injection; 3-D volume for figures only (depth-dependent prior).
  - Raw LFE S/P delays ingested once (L3/L4/L5 not independent).
  - Deep-source coda kernels S-aligned differential with depth-dependent scattering; coda not to constrain below ~3 km.
  - Common post window/time model across datasets; identical decline definition.
  - Correlated errors from simultaneous placebo dates; whole fit run on placebo dates.
  - Adversarial-kernel shallow-only tests (no inverse crime), deep truths through the real estimators, jackknives, point-spread functions.
  - 0.1-5 Hz inter-station pilot stopped (not worth it for the deep question).
  - Expected defensible claim: no layer-wide 20-31 km change to ~+/-0.02%, no near-source change to ~+/-0.3%, shallow-only models fit all data.
- 2026-11-25 ~16:40 Fable code review of the attribution scripts (sci_dvv_attr_*): NO-GO as is, GO after 6 must-fixes; forwarded to the attribution agent.
  - (M1) Open-Meteo 'best' precipitation inhomogeneous (gauge/reanalysis ratio drops 0.6-0.8 from 2010-12 to 2020-22; ERA5-only re-download).
  - (M2) quake step + opposite-sign transient pairs act as hidden ramps (VIF 100-10^4) => bounded drop0 + recovered fraction, tau <=150 d, separate 'delayed post-quake change'.
  - (M3) SDs from BIC-pruned models understate up to 10x => all 16 subsets, BIC-weighted decline partition, full-model bootstrap SD (the smoke 'B045 decline -0.224 model vs -0.222 observed' is fit closure, not attribution).
  - (M4) decline not identifiable where an instrument offset sits in 2021-25 (BRIC, RVIT, BJES, KMPB, B933) => flagged/excluded.
  - (M5) '5000-d no healing' = argmin of a flat profile => profile-likelihood interval, 'unconstrained'.
  - (M6) PGV dose: BSSA14 off x3-5 vs measured, depth ignored, permanent dose staircase mimics trend => measured PGV, hypocentral distance, local-only, transient-only.
  - Trustworthy already: coseismic drops (B045 1-3 Hz M7 -0.26%, season-matched placebo rms 0.03) and existence of a hydrological/seasonal term.
- 2026-11-25 ~17:30 DECISION: focused Fable re-review of the 3-D/joint dv/v code = conditional GO after R1, R2, R3. Production launched after fixes.
  - R1: placebo calibration via per-shift z-scores (the smoke p-values came from a fallback to formal SE).
  - R2: primary deep estimator = clean subset 'cos02+noexit' in both 1-D and 3-D geometries; all-rows secondary with x2-3 calibration uncertainty.
  - R3: stage-2 deep values conditional only; stage 2 for shallow attribution.
  - Key physics: the travel-time 'layer' term is a contrast (20-31 km vs overlying crust); honest 1 sigma ~0.2% (clean subset, M7), absolute with regional terms ~0.17%; a -0.1% deep change is not testable with travel times.
  - Honest direct-S below 1 km: M7 +0.06+/-0.39%, D +0.24+/-0.27% (replaces +/-0.009%).
  - Open lead to test in production: Petrolia step on the layer term (-0.19% all-rows, not seen in the clean 3-D subset; p~0.03-0.05 before ~30 looks) and LP >=80 km 0.05-0.1 Hz Petrolia -0.10% (z -3.9): possible microseism-source / pair-composition artefacts; tests specified.
- 2026-11-25 ~18:00 DECISION: attribution code revised and re-checked; focused Fable re-check = GO (no must-fix). Production launched.
  - M1 precip: GHCN gauges gap-filled with NASA POWER/MERRA-2 x local ratio, no drift.
  - M2: sign-constrained quake step + transient, tau grid 5-120/150 d, 'delayed post-quake change' category.
  - M3: no pruning, 16-subset BIC averaging, full-model SDs.
  - M4: chg_identifiable flag.
  - M5: profile-likelihood tau intervals.
  - M6: hypocentral distance, measured PGV + site factors, transient-only dose, teleseisms dropped.
  - Reporting should-fixes applied: quake share as dBIC<6 range + identifiable 'QUAKES+ramp21' composite; recovered fraction as upper limit when interval reaches 0 (e.g. smoke M7 '18+/-13% recovered' is indistinguishable from 0); lowest-SSE sign choice; tau cap 120 d; network p conditional on selection; site factor caveat.
- 2026-11-25 17:25 STAGE 3 (unified dv/v model) in progress. Plan data/sci/dvv_3d/stage3/PLAN.md; Fable plan review = conditional GO, NOT as a voxel 3-D volume:
  - (M1) network tau primary / tau-invariant functionals, full component set in every series, full cross-series covariance incl. ENV/trend, whole-block placebo scaling.
  - (M2) per-station terms primary (station columns), maps only with variogram-based correlation + masking, 'apparent dv/v' with kappa=1 and kappa=profile side by side.
  - (M3) depth 0-3 km: 2 params/station (amplitude + e-folding depth or 0-0.3/0.3-3 km), inverted-prior variant, injection of uniform/1-3 km/increasing truths; the d-chi2 comparison of depth hypotheses (top 0.3 km / uniform 0-3 km / 1-3 km) is the depth statement.
  - (M4) TT rows: one target with covariance, steps+ramp not D, own-geometry kernels, 60-d level mapping, no annual rows; deep = bounded by stage 1 only.
  - Coordinator check: per-station 3-bin depth mapping oscillates (69/197 rows alternate sign; 170/197 any sign change). Report v44: depth-split caveat added.
  - Viewer (station-column design) built and tested with mock data: scratchpad viewer/index.html (+coast.js), reads data/sci/dvv_3d/stage3/viewer.json (spec sent to the 3-D agent).
  - Ducellier scan restarted 17:06 with 12 workers (resumable; 639/2413 at 17:23; ETA ~06:30 Nov 26; supersedes earlier ETAs).
- 2026-11-25 ~17:55 (1) Stage-3 code review (Fable): Part A NO-GO until 6 must-fixes: bootstrap out-of-span edge filling (SDs off 0.5-5x); rank-deficient shrunk covariance; uncalibrated placebo scale floored at 1; hypothesis d-chi2 must use penalised objective; no H0/'below 3 km' hypotheses (so '1-3 km' renamed '>=1 km (lower limit)', since a -0.5% deep change mimics it); default prior manufactures decreasing-with-depth (export a/b split only if data-dominated, else 0-3 km amp + 'split prior-dominated'; priors scale 1/kappa). Forwarded to the 3-D agent; spatial maps (data-estimated correlation length, LP path constraints, masking) added as primary product.
- 2026-11-25 ~18:05 Stage-3 fixes 1-6 applied (factor-model covariance with held-out calibration chi2/p 0.96; hypotheses incl. H0 and 'below 3 km', six-run verdict rule; priors in parameter units; a/b split exported only if data-dominated; injections: no false shallow verdict for deep truths -0.3 to -1%; only strong top-0.3-km signals resolve). Production of the station model launched (s3_amp tau/fit x1/x0.5/x2/boot/plac, s3_inv main + tau variants).
  - New map script scripts/sci_dvv_3d_s3_map.py reviewed (Fable): NO-GO for export until (1) explicit network mean (a zero-mean GP painted the network mean as a 'coherent field' in toys), grid-edge optimum fails the gate; (2) non-coherent components export no gridded mean (station symbols + network mean +/- SE + 'no coherent field'); masks at L_lo and distance; date maps only from gate-passing components; (3) primary map = kernel-weighted apparent 0-3 km quantity, bin maps only if supported (r grid extended); (4) LP removed from map fit, used as validation.
  - Forwarded; viewer updated for the new keys (apparent layer, net_mean/net_se/text/omitted).

## Issues & fixes
- 2026-11-21 Issue: NCEDC bulk dataselect silently returns only ONE time window per channel per request (10 windows gave 1 trace). Fix: one bulk request per time window containing all channels (`fetch_fdsn` in scripts/download_windows.py).
- 2026-11-21 Issue: first stack test missed NC/BK traces due to an off-by-one sample at window end. Fix: end the stack window inside the data span.
- 2026-11-21 Issue: date-axis bug in the availability heatmap; fixed in scripts/availability_and_histogram.py.
- 2026-11-21 Issue: base conda env h5py broken (numpy mismatch). Workaround: use env `lfe`.
- 2026-11-21 Issue: download slowed to ~5 s/day with 4 workers; fixed with 8 workers (see Waveform download).
- 2026-11-21 Issue: problem channels NC.KPP..SHZ, NC.KCPB..HHN/HHE (monochromatic noise), NC.KBS..SHZ (SNR 2); exclude/flag.
- 2026-11-21 Issue (location): first-pass S picks on vertical-only SH stations (NC.KFP, NC.KCR) picked P energy (residuals ~ -8 s). Fix: two-pass (locate, then re-pick S with AIC within +/-1.5 s of predicted) and use S only from stations with horizontal components (--allow-vertical-s to override). Visual check: S on vertical-only short-period stations (KCR, KFP, KSM, KCS, KJJ) is not reliably visible.
- 2026-11-21 Caveat (location): the second S pass is guided by the first location (not fully independent); check picks visually.
- 2026-11-21 Issue (location): first pass (before fixes) showed S residuals increasing with distance (-0.6 s near, +2-3 s at 50-65 km) while P residuals were small (+/-0.5 s); suspected too-fast model Vs (S model poorly constrained). Added Vp/Vs scan (see Findings).
- 2026-11-21 BUG (fixed): pandas 3.x (lfe env) parses time strings to datetime64[us], so `.values.astype('int64')/1e9` gives values 1000x too small (made it look like 99.6% of events had a neighbour within 15 s). Fixed in scripts/dvv_family.py (epoch_s helper, unit-safe) and scripts/merge_v1_v2.py (unit-safe). The existing merged catalog was produced under base-env pandas (ns) and is correct; verified the merge reproduces identically under the lfe env. Raw v2 has no gaps <4 s (median gap 16.5 s), as expected from Shelly's 4-s duplicate removal.
- 2026-11-21 Fix: scripts/relocate_relative.py Huber weight divide-by-zero on exact fits; floor scale at 5 ms.
- 2026-11-21 Fix: pandas 3 needs pd.to_datetime(format='mixed') for times written with/without fractional seconds.
- 2026-11-21 Issue: first detection definition (CC>=0.3 AND SNR>=2) gave median 0 stations/event: single-LFE S-window SNR is ~1.0-1.2 (amplitude SNR unusable) and CC~0.3 is the noise floor for max-over-lags on a 3-s 2-8 Hz window. Fix: per-station noise-null threshold (see Decisions). Caveat: the noise window can contain an earlier LFE of the same burst, so thresholds are slightly conservative.
- 2026-11-21 Issue: stations spanning 2008-2026 (PB boreholes from late 2008) all lie W-N of family 23 (azimuthal gap 208 deg with PB + KMR + KMPB; 0 bins passed gap<180 deg). Fix: added long-running NC vertical-only stations NC.KBN (az 120), NC.KFP (166), NC.KIP (167), NC.KCR, NC.KSM (P only), giving gap ~120 deg.
- 2026-11-21 Issue (scanner): near-zero windowed variance at gaps/zero-fill gave |CC|>>1 (ccsum ~1e5) and inflated MAD. Fix: zero CC where var <1e-3 x median, clip to +/-1.
- 2026-11-21 Issue (scanner): opposite-sign side-lobes (~0.14 s, about half period of 3-5 Hz template) of real LFEs produced spurious "reversed" detections. Fix: keep only peaks that are the absolute |ccsum| extremum within +/-1 s. Even then, 3 of ~10 catalog LFEs on 2022-10-03 appeared as reversed (negative lobe stronger) when scanned with 2008-2014 templates against 2022 data (template/instrument mismatch; narrowband signal, half-period shift ~ polarity flip).
- 2026-11-21 DECISION: for the silent-period scan use era-matched templates (events from the months just before the M7) and calibrate the false-reversal rate on pre-M7 catalog events; a reversed detection is only interesting if it has no accompanying positive detection.
- 2026-11-21 Issue (silent_period.py): noise-subtracted RMS amplitudes fail for single LFEs (S SNR ~1, negative energy, log -> -15). Fix: matched-filter projection amplitudes (unbiased by noise). P-wave shifts mostly fail quality (P stacks weak; cycle skips up to +/-0.15 s).
- 2026-11-22 Issue: PB.B045..EH1 2009-2010 shifted by ~half a period (-0.145 s) while EH2 and EHZ of B045 are on time (|lag| <=4 ms) and EH1 is fine from 2011; metadata shows a single EH1 epoch (az 159 deg), so likely an undocumented polarity reversal of EH1 in 2009-2010. Not relevant to 2024 silent-period work; exclude/flip B045.EH1 before 2011 in dv/v / relocation if it matters.
- 2026-11-22 Issue: dvv_summary split-half used channel lists re-selected in each half (half-size bins, so only BK.GHOP passed); bins without errors were dropped (40 of 147) and the Petrolia step was degenerate. Fix: dvv_fit.py uses the main-run channel list for odd/even.
- 2026-11-22 Issue: the 'fixed' core network is not fixed in practice (station availability changes around Ferndale and M7), producing apparent steps in event relocation (Ferndale E +98 m, M7 N -55 m) that vanished with availability-matched station sets (see Findings).
- 2026-11-22 Fix: family_report.py gap ranking now ranks the inter-event gap that CONTAINS the quake (family 23 M7: 11.0-d gap, rank 1 since 2009) rather than quake-to-first-event (10.3 d).
- 2026-11-22 Issue/fix: sampling-rate merge failure on 2019-09-05 and 2019-09-08 (PB.B933/B934 EH*); download_windows.py now snaps near-integer sampling rates (see Waveform download).
- 2026-11-22 Issue: availability_and_histogram.py re-read ~250k mseed headers of the shared allfam_raw archive for every family (~16 min each for families 27 and 8, while the machine was at load ~120 on 48 cores from other users). Fix: header spans now cached in data/waveforms/allfam_raw_spans.parquet (built once in 10 min; written atomically); the step now takes 6 s per family. Delete the cache if the raw archive changes.
- 2026-11-22 Note: families 27 and 8 ran their histogram step before the 2019-09-05/08 re-download, so their availability tables miss those 2 days (negligible). The build step for a large family is ~60 min at the current load.
- 2026-11-22 Issue (bottleneck): build_dataset.py reads and bandpass-filters every day file of the shared allfam_raw archive once per family. Each day file holds all families' windows, so for the 24 remaining families that means 56,572 day-reads instead of 6,438 (8.8x redundant). Processes were CPU-bound (state R, ~55% CPU each under load ~100).
- 2026-11-22 Fix: new scripts/build_all_families.py processes each day once and cuts windows for all requested families. Days are handled in time-ordered blocks of 200 and appended to resizable HDF5 datasets (chunks 64xNPTS, lzf), so memory stays bounded. Output format identical to build_dataset.py; on completion writes a fam{F}.h5.done marker. Validated on Jan-Feb 2015, families 11, 9 and 5: identical event lists, channel sets and event indices, and max abs data difference 0.0 against build_dataset.py.
- 2026-11-22 Issue: noise-window control for CWIRE-style dv/v crashed on empty input (no channel passes QC); needs a guard.
- 2026-11-22 Fix: check_reversed.py now reads 150-s windows around each candidate instead of whole days: 76 s vs ~1.5 h per family, median |CC| difference 0.006. 10 of 106 family-23 candidates came back empty (to check). Reran for 8, 27, 9, 11, 1, 24.
- 2026-11-22 Bug: in run_dvv_cwire_all.sh, $PY was not exported to xargs workers; the stale broken runner instance kept running and clashed on families 13 and 16; killed.
- 2026-11-22 ~18:10 Issue: the user caught that the published report still said "Sources are smaller than our resolution". That is wrong per the AxB split-station test: patches are resolved, ~160-210 m std along strike 293 deg (~0.5-0.7 km long), thin across.
- 2026-11-22 Fix: in scripts/build_report_html.py, the Relocation finding card, the clouds figure caption, and the Methods entry (AxB method; formal errors overstate error and must not be subtracted from raw clouds) were corrected. Rebuilt and republished https://claude.ai/artifact/Vrvac77ndqzBi6v1hDdVcU (same URL).
- 2026-11-22 Lesson: when a conclusion is revised, update every derived product (report, summaries) at the same time.
- 2026-11-22 Correction to the earlier pooled dv/v interpretation ("changes are depth-dependent, surface ~3-4x borehole"): the dv/v-depth investigation attributes the coseismic steps to near-receiver shaking damage (scales with measured PGV), not depth structure.
- 2026-11-22 Correction: "dv/v trend ~ 0" (single linear trend 2008-2026) is mis-specified; yearly means show flat 2009-2021 then a decline since late 2021 (see Findings, long-term dv/v).
- 2026-11-22 Issue (methodological): overlapping LFEs (other-family LFE within +/-10 s) bias single-event relocations by ~50 m toward the overlapping family; exclude overlaps in event-level analyses.
- 2026-11-22 Correction: the rho~0.7 between normalised M7 restart delay and longitude (23:10 cross-check) is a rate-normalisation artefact (see recovery model finding); no E-W restart gradient in the restart time itself.
- 2026-11-23 Issue (method): formal/bootstrap dv/v errors understate the real scatter by 2-3x (placebo spread does not shrink with more stacks; temporally correlated, non-stationary noise). The earlier early-coda post-M7 transient (2.5 sigma by formal errors) is downgraded accordingly; earlier dv/v significances quoted in this file use formal errors and need placebo calibration.
- 2026-11-23 Correction: the 2026-11-23 01:45 claims "right-lateral mu'~0.1", "left-lateral rejected ~22 sigma" and "tides and the M7 give the same fault friction" are tentative: the ocean load is unconverged and slip sense is undecidable with it (see ocean-load follow-up).
- 2026-11-23 Correction (placebo calibration): "coseismic dv/v drops = near-receiver shaking damage" (21:45) and "long-term decline = cumulative shaking damage" (22:30) are downgraded to plausible/open: step-vs-PGV scaling is fragile (6 long-record stations: p=0.15) and decline-vs-PGV is not significant vs placebo. The decline itself (surface -0.107%, borehole -0.057%) and the annual cycle are robust. Pooled formal SEs are unusable (placebo 1.5-3.5x).
- 2026-11-23 Issue (method): the pooled per-station dv/v curves are regularised (smoothed) except at quake dates, so quake steps look ~8x too significant vs placebo; z-values from the pooled curves (steps, timing, long-term decline z -10.7/-18) must be revised down (unsmoothed monthly refit: surface z -7.4, borehole z -5.8).
- 2026-11-23 Correction: "declined between Ferndale and the M7" and "kept declining after each quake" (22:10, 22:30 entries) are NOT supported by the decline-cause analysis (inter-quake slopes n.s.).
- 2026-11-22 Issue (correction): the "5-8x detection rise since 2019" stated in briefs was wrong (applies to good relocated events, not catalog detections; v2 counts are flat at ~9-16k/yr). Briefs given to subagents carried the wrong claim; results using it should be checked.
- 2026-11-22 Issue (provenance): the 293/40 NE right-lateral fault geometry used in all scripts was entered by the main agent from memory of Shelly et al. papers in the first Fable brief; it has NOT been verified against the paper text. Independent checks: centroid plane (ours) dip 45 toward 28 => strike ~298; Shelly catalog locations dip 46 toward 24 => ~294; pooled patch plane ~286; tidal strike scan peak ~290. Conclusions unchanged across 283-298. Plan: label 293 as literature value pending PDF check. Positive along-strike = toward azimuth 293 (WNW); down-dip = toward ~23 (NNE).
- 2026-11-22 Issue: the strain-stack agent's wait loop never exited because pgrep matched its own command line (fixed by killing the loops).
- 2026-11-22 Correction: "the along-strike sign is the same in every script" is wrong. scripts/sci_patch_dynamics.py uses the pooled patch axis at az 102, so its + along-strike points ESE (line 37), the opposite of the other scripts. scripts/sci_transient_source_common.py uses strike 290 / dip 45 (+ WNW). All others use 293 with + WNW. The "west-led/east-led" burst counts in the patch_dynamics summary are labelled with explicit geographic sides, so they are unaffected.
- 2026-11-23 ~09:00 Issue: the user had uploaded Shelly & Materna 2026 GRL (doi 10.1029/2026GL126322) on 2026-11-21 into the session uploads. It was missed and the paper was repeatedly reported as unavailable. It is now at papers/Shelly_Materna_2026_GRL.pdf, with text in papers/Shelly_Materna_2026_GRL.txt. Strike 293 / dip 40 is now confirmed by it (supersedes the provenance issue for the receiver geometry; the Science paper itself is still not read).
- 2026-11-23 Correction: the ~03:00 ocean-load note (slip sense undecidable, mu' and a*sigma unconverged, sigma_eff reading from tides) is SUPERSEDED by the SPOTL layered-Earth refit (~12:00): right-lateral decisive, mu' 0.092+/-0.013, a*sigma 0.63 kPa (rigidity-dependent); tidal a*sigma no longer ~0.46 and the "tides and M7 give the same friction" statement is replaced by: no single static (B, mu) explains both.
- 2026-11-23 Correction: the ~13:00 statement "LFEs lie just above the modelled plate interface, in the overriding plate / accreted material, not on the megathrust" is model-dependent: McCrory's interface coincides with the Bloch 2023 slab Moho, and relative to Bloch's top of the low-velocity layer the LFEs lie 3.3-8.0 km below (inside the layered package above the Moho). See the 13:30 finding.
- 2026-11-23 Issue/fix: the source-spectra analyse stage deadlocked (fork-pool worker for family 6 hung at load; parent waited on imap_unordered with 0% CPU for 2 h). Main agent killed it at ~11:45. The script now runs in-process at --procs 1, otherwise a spawn-context pool with a 1-h per-family limit.
- 2026-11-23 Correction (instrument check): "surface decline ~2x borehole" -> only ~1.2-1.5x once the instrument breaks get free offsets.
- 2026-11-23 Correction (instrument check): "BRIC noise decline -0.17% (1-4 Hz)" -> fails with a reinstall offset; only the 2-8 Hz decline and the M7 drop are robust.
- 2026-11-23 Correction (instrument check): "B933 P +13.5 ms at the M7" (centroids) -> FAILS: driven by one family (22, +219 ms, a cycle skip; +2.3 +/- 3.3 ms without it), and the whole post-M7 window lies inside B933's degraded period.
- 2026-11-23 The report was updated (v30) to reflect the instrument-check corrections.
- 2026-11-23 ~15:30 Issue: the per-station dv/v curve files in data/dvv/pool/ still contained the instrument-problem windows. The instrument check (sci_dvv_instrument_check.py) had corrected only the derived numbers, not the curves.
- 2026-11-23 Fix: new scripts/dvv_cwire_pool_clean.py reruns the same per-channel inversion (dvv_cwire_pool.invert_channel) with the V2 scheme: rows in EXCL windows are dropped; channels are split at BREAKS2 (B933 2021-11-01, BRIC 2024-05-22, RVIT 2024-06-21, BJES 2024-05-23, KMPB 2023-10-17), each instrument segment inverted separately with its own per-family offsets; pairs spanning a break are dropped.
  - 38 unaffected channels copied unchanged; 28 cleaned inversions.
  - Outputs: data/dvv/pool_clean/ ({chan}_curve.csv or {chan}__seg{k}_curve.csv; params_by_channel.csv with column 'cleaned'; steps outside a segment set to NaN). Figure: figures/dvv_pool_channels_clean.png (original grey vs cleaned colour, excluded windows shaded).
  - Cleaned M7 steps: BRIC HHN -0.26 +/- 0.04%, HHZ -0.22 +/- 0.04% (post-reinstall segment); KMPB HHN -0.15 +/- 0.09, HHZ -0.12 +/- 0.07, HHE -0.06 +/- 0.05; KMR -0.03 to -0.05 +/- 0.03; B045 EH1 -0.03 +/- 0.03.
  - Use pool_clean/ for these stations. The report (v31) shows the cleaned figure and notes that its table and map still use the original curves. GitHub results/dvv_pool_clean/.
- 2026-11-23 Correction (WITHDRAWN): the earlier sci_dvv_depth recovery-corrected late-window and 4-8 Hz values were inflated 2-3x (they came from unpaired injection recovery). That correction is withdrawn; paired injections recover 0.996-1.001.
- 2026-11-25 BUG FOUND & FIXED: scripts/sci_rf_model_raysum.py used PyRaysum Control default shift=None, which drops the direct P for the dipping station models (verified by coordinator: BK.BJES max|Z| 0.42 vs 1.85, first arrival 2.36 s vs 0.99 s). Earlier power-method LVL Vs bounds (KMPB +/-3.3% 2 sigma, median ~17-35%) were INVALID; rerun DONE 2026-11-25 (KMPB 4.7%, median ~18%; see the rerun finding). Fixed with shift=1.0; rerun of model_raysum + rf summary started 2026-11-25 (pre-fix copies saved as data/sci/rf_timelapse/model_raysum_preshiftfix.csv and summary_preshiftfix.json; logs logs/sci_rf_raysum_fix.log, logs/sci_rf_summary_fix.log). The agent also says the radial sign flip there is wrong (irrelevant for power). The 2026-11-24 ~23:30 RF finding's PyRaysum LVL Vs bounds (KMPB 3.3%, median ~17%) are affected.
- 2026-11-25 Note: the eq_above agent's stray pkill -f "until grep" was refused for other users' processes; it likely killed the coordinator's download-waiter shell (exit 144); the noise download itself continued. (Same pkill -f / pgrep -f self-match pitfall as logged on 2026-11-21.)
- 2026-11-25 ~16:15 IMPORTANT CORRECTION (independent Fable code review of the joint 3-D dv/v code; NO-GO pending fixes). Affected earlier entries are annotated "SUPERSEDED/WITHDRAWN (see 2026-11-25 code review)": EARTHQUAKES ABOVE (joint layer results), DEEP VS SHALLOW (direct-S deep estimate), DEPTH SUMMARY.
  - scripts/sci_eq_above_diff.py:70-78 layer kernels use straight rays with cos i clipped at 0.05 and K=L*|g| fallback => layer time exceeds total travel time on 259/1296 LFE family-station S rows (verified by coordinator; e.g. HAYF/KMPB/B046 K_S ~40 s vs T_S ~19-20 s). The +/-0.008% (M7) / +/-0.005% (decline) 22-31 km layer precision is an artefact => WITHDRAWN. Honest travel-time numbers with free receiver terms (reviewer, placebo RMS, M7, 20-31 km layer): lay-only 1-D rays 0.124% (1 sigma), with R1_10/R10_20 terms 0.166% => 95% ~+/-0.25-0.35%. Stage-1 free-receiver-term estimate -0.176 +/- 0.132%.
  - The 2026-11-23 direct-S deep estimate (-0.002 +/- 0.009%) came from a joint fit with coda that ties receiver terms to shallow coda assumptions (same issue as review M2) => UNDER RE-CHECK; free-receiver-term version being computed by the 3-D agent.
  - Other review must-fixes for the 3-D code: M2 stage-2 deep estimate pinned by shallow priors (primary deep number = stage-1 free receiver terms + placebo SE); M3 coda forced to zero below 3 km (add fdeep nuisance); M4 SC covariance invalid (factor model). Plus should-fixes (w_final overwrite, chi2r dof, placebo scaling, secular term, box centre, jackknife estimator, kappa handling, LP mapping, codafit placebo labels).
  - Report v42 published with the correction (headline bullet, depth lede, earthquakes-above card, deep-vs-shallow card, depth summary table/figure: LFE-eq row now ~+/-0.25-0.35% 'weak limit', direct-S row 'under re-check'); GitHub synced.
  - Consequence (refined): the source-region S-P bound itself (within 10 km of the LFEs +/-0.3-0.4%, 95%; Vp/Vs +0.06 +/- 0.14%) is NOT affected; it uses its own fit with origin/location terms and placebo errors. Only statements that COMBINE it with the +/-0.02% direct-S bound (e.g. 'combined with direct S: no detectable change anywhere at depth to +/-0.02%') are affected, as is the 'deep crust unchanged to ~+/-0.02%' phrasing in the 2026-11-23 deep-vs-shallow conclusion (and the Current status Round 4 line). The repeater deep-vs-shallow difference (+0.006 +/- 0.006%) is a different quantity and stands.
  - Attribution agent (scripts/sci_dvv_attr_{download,drivers,lib,fit,figs}.py; data/sci/dvv_attr/PLAN.md; bulk /data/wsd02/maleen_data/dvv_attr/) finished code + smoke tests (ComCat 630 events; GHCN 128 stations + ERA5 gap-fill; no continuous groundwater wells -> river streamflow proxy; GNSS loading/strain; borehole areal strain), stopped for code review (running).
- 2026-11-25 ~16:40 Issue: attribution scripts (sci_dvv_attr_*) failed Fable code review (NO-GO as is; six must-fixes M1-M6, see Decisions entry of the same time); their smoke-test numbers (e.g. B045 decline model -0.224 vs observed -0.222) are fit closure, not attribution, and must not be cited.
- 2026-11-25 Note: the coordinator's log times for 2026-11-25 entries marked ~14:00 .. ~18:00 in the later part of the day (e.g. ~16:15 code review, ~16:40 attribution review, ~17:30 re-review, ~18:00 attribution revision) were estimates and are ~1-1.5 h too late; the true clock was 16:35 when the production results were logged. Order of entries is correct; absolute times are approximate.
- 2026-11-25 Correction: the earlier Ducellier tidal contrast with p 0.02 (ETS vs inter M2) came from an invalid permutation null; the rewritten analysis gives a non-significant contrast (p 0.14-0.29, partial scan).
- 2026-11-25 Issue/fix: Ducellier stretching estimates were quantised at 0.025% (grid step, no refinement); fixed with parabolic sub-grid refinement in scripts/sci_ducellier_timelapse.py stretch_dvv.
- 2026-11-21 Caveat: S velocity model essentially Vp/1.78 at family 23 (weak S coverage).

## Files & scripts
- Catalogs: data/shelly2025_MTJ_v1/, data/shelly2026_MTJ_v2/, data/merged/LFEcat_MTJ_merged_v1v2.csv, data/merged/family_time_offsets_v1_minus_v2.csv
- Stations: data/stations/, data/stations/candidate_channels_65km_2008_2026.csv
- Waveforms: data/waveforms/fam23_raw/ (in progress), data/waveforms/fam23_availability.parquet, logs/download_fam23.log
- Velocity: data/velocity/furlong2024/, data/velocity/tt_3d/{NET.STA}.npz + grid.json
- Figures: figures/fam23_repeats_through_time.png
- Scripts: scripts/merge_v1_v2.py, scripts/download_windows.py, scripts/availability_and_histogram.py, scripts/traveltimes_3d.py (--model 3d|1d)
- Travel times: data/velocity/tt_1d/ ; logs: logs/tt_3d.log, logs/tt_1d.log
- Local PNWstore index: /data/wsd01/PNWstore_sqlite/{year}.sqlite (read-only, other users' drive)
- scripts/build_dataset.py: v2 events only; cuts -15..+45 s, demean/detrend, taper, bandpass 1-15 Hz, resample to 50 sps, float32 -> data/waveforms/fam{F}.h5 (/events, /chan/{id}/data + ev index). Response NOT removed (relative measurements; instruments kept separate per channel). Test on first 418 days: 43 channels, 82,405 traces in 48 s (16 procs) -> data/waveforms/fam23_test.h5.
- scripts/templates.py: master stack per channel (2-8 Hz; seed = top 20% by v2 ccsum, RMS-normalised; 2 iterations of CC alignment +/-0.3 s, keep best <=50% with CC>=0.1) + yearly catalog-aligned stacks vs master (lag/CC -> data/templates/fam{F}_yearly_qc.csv, figures/fam{F}_yearly_lag_qc.png).
- scripts/locate_family.py: automatic picks on master stacks (S: summed horizontal envelope peak + AIC onset; P: vertical AIC in window from predicted S-P; sigma from SNR) + L1 grid search with free origin time over tt sub-volume, bootstrap uncertainties. Outputs data/locations/fam{F}_{model}{tag}.json, _picks.csv, _residuals.csv, figures/fam{F}_{model}{tag}_location.png.
- scripts/relocate_relative.py: relative relocation vs master stacks. dt per station-channel by CC in phase windows around master picks (S -0.5..+2.5 s on horizontals, P -0.3..+1.2 s on verticals; max lag +/-0.25 s; parabolic sub-sample), linearised dt_i = grad T_i(x0).dx + dt0 using 3D tt-grid gradients (S scaled by s_scale), weighted LSQ (CC^2/sigma^2) with Huber IRLS + bootstrap. Modes: bins (equal-count consecutive events, default 150) and events (CC>=0.5, >=8 obs, >=6 stations, gap<180 deg).
- scripts/dvv_family.py: coda dv/v from isolated-LFE bin stacks (isolated = no detection of any family within +/-15 s in full v2 catalog); equal-count bins with edges forced at Dec 2021 M6.1, Dec 2022 M6.4, Dec 2024 M7.0; stretching in coda window [S+3 s, where master envelope < 2x noise], lapse time from located origin; all-pairs (<=12 bins apart) CWIRE-style inversion + vs full-period reference; direct-S constant-shift dt as clock/timing control; controls: same on pre-event noise window, synthetic -0.1% stretch injected into second half of bins.
- scripts/templates.py update: yearly QC now uses parabolic sub-sample lags; plot scale +/-0.1 s.
- scripts/validate_location_eq.py: relocates NCSN earthquakes with our grids; outputs in data/validation/ (ncsn_events_box.txt, quakeml/, station_residuals_{3d,1d}.csv). scripts/locate_family.py now has --statics.
- scripts/plot_relocations.py: bin centroid vs time + event map/along-strike view (strike 293 deg).
- scripts/run_family.sh F: runs histogram -> build -> templates/QC -> location 3d & 1d with earthquake statics -> relocation bins & events -> plot -> dv/v; logs in logs/fam{F}_*.log.
- scripts/station_detections.py: per event x station (best component; horizontals for S), max CC with the station's master stack in the S window (-0.5..+2.5 s around master S pick, lag <=0.2 s) and S-window amplitude SNR; cc_null = same CC on a noise-only window (-14.5..-11.5 s). detected := cc > per-station 99th percentile of cc_null. Outputs data/detections/fam{F}_station_detections.parquet, fam{F}_station_summary.csv, figures/fam{F}_station_detections.png. Added to run_family.sh.
- scripts/relocate_relative.py: --stations option (fixed station set). run_family.sh now also runs a fixed-station bin relocation (tag _core).
- scripts/dvv_family.py: added --subset odd|even (alternate isolated events, half bin size, same time bins) for split-half errors; --fmin/--fmax sub-bands. run_family.sh now runs 2-8 Hz (main), 2-4 Hz, 4-8 Hz, odd, even.
- scripts/dvv_summary.py: network-average dv/v per bin = weighted mean (CC^2) of per-channel dv/v vs full-period reference (demeaned per channel) over channels with mean coda CC >=0.7 and noise-control scatter >=5x coda scatter; error = split-half |odd-even|/2 combined with channel standard error; also network-median direct-S dt (clock control). Output data/dvv/fam{F}_network_dvv.csv, figures/fam{F}_dvv_network.png. Added to run_family.sh.
- scripts/download_continuous.py (planned/new): one request per station-day; output data/continuous/YYYY-MM-DD/NET.STA.mseed; PNWstore only for PB 2008-2022, else NCEDC.
- scripts/scan_matched_filter.py: matched-filter scan with family master templates (per-channel 6-s windows: [S-1, S+5] s around master S pick, or [P-0.5, P+3.5] on verticals of 3-C stations); network CC sum indexed in catalog-time convention; detections at +/-8x daily MAD (positive = normal polarity, negative = reversed polarity); peaks >=4 s apart; meancc reported. Outputs data/scan/fam{F}_{day}.csv + daily summary.
- scripts/silent_period.py (Fable ideas 1, 3, 5): groups pre = last 500 v2 events before M7 (2024-12-05 18:44), restart = first 500 after, late = 500 from 2025-03-01 (dates configurable --main/--late-start/--tag). (1) per-event matched-filter amplitude = projection of S window (2-8 Hz) on the station's pre-group stack / pre median; per-event median over >=4 stations; group means with bootstrap; S-window spectral ratios restart/pre, late/pre from group stacks (1-15 Hz). (3) P and S time shifts of restart/late stacks vs pre stack (CC + parabolic, bootstrap sd) -> d(tS-tP); quality cut CC>=0.6 and sd<=20 ms. (5) P/S (Z P RMS / horizontal S RMS) and SH/SV (rotated to radial/transverse using channel azimuths from station metadata and back-azimuth) per group with bootstrap.
- scripts/templates.py: --tmin/--tmax/--out for era-matched templates (no yearly QC in that mode). scripts/scan_matched_filter.py: --templates path.
- scripts/dvv_family.py: gained --iso (isolation window, s); used with --iso 5 --nbin 150.
- scripts/dvv_fit.py: network-average dv/v fit (offset + trend + annual + steps) with split-half errors from the same channels; figures/fam23_dvv_fit_iso5_n150.png.
- scripts/check_reversed.py: checks reversed-polarity scan candidates (per-channel coherence + NCSN earthquakes); output data/scan/fam23_coherence_check.csv.
- scripts/compare_core_events.py: comparison of core vs all-station event relocations + figure figures/fam23_events_core.png; log logs/fam23_compare_core_events.log.
- data/relocations/fam23_events_3d_{core,m7set,fernset}.csv (fixed-station and availability-matched event relocations).
- scripts/run_family_full.sh F: run_family.sh + fine dv/v (iso 5, 150/bin, odd/even) + dvv_fit + dvv_transient + core event relocation + era templates + scan (Nov 10 - Jan 10) + scan_postprocess + check_reversed + silent_period (+control) + family_report. run_family.sh build step now honours PROCS.
- scripts/scan_postprocess.py: concat daily scan files, catfam/catoth flags, silence window json data/scan/fam{F}_silence_window.json. Family 23 old file kept as data/scan/fam23_scan_all_v0.csv.
- scripts/check_reversed.py generalised (per family; NCSN events cached to data/scan/ncsn_events_20241110_20250111.xml); old version kept as scripts/check_reversed_fam23_v0.py.
- scripts/dvv_transient.py -> data/dvv/fam{F}_dvv_transient_iso5_n150.json.
- scripts/family_report.py -> data/reports/fam{F}_summary.json + fam{F}_report.md (tested on family 23).
- data/families/shelly_family_locations.csv; data/velocity/{tt_3d,tt_1d} (cluster-centred), data/velocity/{tt_3d_fam23,tt_1d_fam23}; data/waveforms/allfam_raw/.
- scripts/run_all_families.sh: runs per-family workflow for all families (NPAR=2, PROCS=12); order 27 8 19 6 22 18 21 20 1 24 14 25 12 15 7 17 2 10 13 16 26 5 4 3 9 11.
- scripts/quake_response_catalog.py -> data/reports/quake_response_catalog.csv; data/catalogs/comcat_M5.5_200km_2008_2026.csv.
- scripts/run_families_smallfirst.sh: second driver, smallest families first (NPAR=2, PROCS=6); data/locks/famF per-family locks (created by run_family_full.sh); logs/run_family{F}_full_b.log. scripts/summarize_families.py: rerun at the very end.
- scripts/build_all_families.py: one-pass dataset build for many families (output = build_dataset.py format; fam{F}.h5.done marker). scripts/run_build_all.sh: driver (PROCS=20). Locks: data/locks/allfam_build, data/locks/allfam_build.finished. Log: logs/build_all_families.log.
- scripts/dvv_family.py: now writes data/dvv/fam{F}_{chan}{tag}_pairs.csv.
- scripts/dvv_invert.py: joint all-channel inversion for one dv/v curve per family. Data: pairs plus vs-reference measurements; unknowns are the bin values and a per-channel offset. Weights CC^2/(1-CC^2); pairs with CC<0.5 dropped; Huber IRLS. Optional first-difference smoothing, never applied across the quakes; 'auto' chooses it by leave-channels-out 5-fold CV. Errors: max(LSQ, bootstrap over channels). Outputs network_dvv{tag}_inv(_smooth).csv and dvv_fit{tag}_inv.csv. Added to run_family_full.sh: unsmoothed plus transient on _inv, then smooth auto.
- scripts/run_dvv_cwire_all.sh: CWIRE-style dv/v for all families. scripts/dvv_cwire_pool.py: per-station-channel pooled curves; outputs data/dvv/pool/, figures/dvv_pool_map.png, figures/dvv_pool_channels.png.
- scripts/build_report_html.py -> report/index.html + report/figs/*.jpg (artifact https://claude.ai/artifact/Vrvac77ndqzBi6v1hDdVcU). family_report.py (cwire() section) and summarize_families.py updated.
- scripts/run_split_reloc.sh + station_split_AB.json: AxB split-station relocation (azimuth-interleaved halves of 16 stations).
- scripts/burst_cascades.py -> data/cascades/episodes.csv, figures/burst_cascades.png. Logs: logs/run_split_reloc_{1,15,13}.log.
- scripts/burst_cascades_checks.py -> data/cascades/checks.json (cascade follow-up checks).
- scripts/patch_tensors.py -> data/patches/patch_tensors.csv, data/patches/memory.csv, figures/patch_tensors.png. scripts/run_split_reloc.sh -> data/relocations/fam{F}_events_3d_half{A,B}.csv.
- scripts/fault_geometry.py -> data/patches/fault_geometry.json: reproducible version of the 2026-11-22 ~19:00 pooled fault-geometry analysis (reproduces the same numbers: centroid plane ours dip 45 (38-52) toward 28; Shelly dip 46 toward 24; pooled patch eigen std 151/112/71 m, null ~0/5/49).
- scripts/patch_breathing.py -> data/patches/breathing_sd{SDH}.csv, figures/patch_breathing_sd{SDH}.png (first run: data/patches/breathing.csv, figures/patch_breathing.png).
- Planned/in progress (subagents): scripts/sci_tides.py (data/sci/tides/), scripts/sci_moments.py (data/sci/moments/), scripts/sci_patch_dynamics.py (data/sci/patch_dynamics/), scripts/sci_centroid_kinematics.py (data/sci/centroids/), scripts/sci_cascades2.py (data/sci/cascades2/).
- Launched (subagents): scripts/sci_dvv_depth.py (data/sci/dvv_depth/), scripts/sci_dose_response.py (data/sci/dose_response/).
- scripts/sci_dvv_depth_measure.py, sci_dvv_depth_pgv.py, sci_dvv_depth_kernel.py (helpers of sci_dvv_depth.py; outputs data/sci/dvv_depth/).
- scripts/dvv_longterm.py -> data/dvv/pool/longterm_yearly.csv, figures/dvv_longterm.png. scripts/dvv_longterm_model.py -> data/dvv/pool/longterm_model.csv, figures/dvv_longterm_model.png.
- Round 3 (subagents): scripts/sci_remote_check.py (data/sci/remote_check/), scripts/sci_transient_source*.py (data/sci/transient_source/), scripts/sci_tidal_stress.py (data/sci/tidal_stress/).
- Round 3 (subagent): scripts/sci_recovery_model.py (data/sci/recovery_model/).
- Round 3 follow-up (subagent): scripts/sci_dyn_trigger.py (data/sci/dyn_trigger/).
- scripts/sci_transient_source_quality.py (--prep, --analyze) -> data/sci/transient_source/quality_*; sci_transient_source_measure.py has a --prefix option.
- Round 3 follow-up (subagent): scripts/sci_tidal_stress_ocean.py (data/sci/tidal_stress/ocean_*, NOAA raw JSON in data/sci/tidal_stress/noaa/).
- scripts/sci_transient_all{,_fit,_measure,_joint}.py -> data/sci/transient_all/. Planned: scripts/sci_dvv_placebo*.py -> data/sci/dvv_placebo/.
- scripts/sci_dvv_placebo.py, sci_dvv_placebo_fit.py -> data/sci/dvv_placebo/, figures/sci_dvv_placebo.png.
- Launched (subagent): scripts/sci_decline*.py (data/sci/decline/).
- Launched (subagent): scripts/sci_strain_stack.py (data/sci/strain/).
- scripts/sci_decline.py, sci_decline_famchan.py, sci_decline_monthly.py -> data/sci/decline/.
- Launched (subagent): scripts/sci_noise_dvv.py (data/sci/noise_dvv/).
- scripts/plot_cloud_density.py -> figures/cloud_density_fault_plane.png, figures/cloud_density_m7.png, data/patches/cloud_density_summary.csv.
- Launched 2026-11-23 (subagents): scripts/sci_sws.py (data/sci/sws/), scripts/sci_source_spectra.py (data/sci/source_spectra/), scripts/sci_gnss.py (data/sci/gnss/), scripts/sci_patch_images.py (data/sci/patch_images/), scripts/sci_tidal_ocean_spotl.py (data/sci/tidal_spotl/; SPOTL in tools/spotl), data/scan_quakes/ (matched-filter scan around Petrolia/Ferndale/M7).
- scripts/plot_sharpened_patches.py -> figures/sharpened_patches_all_families.png. data/slab/ (McCrory 2012 DS633; Slab2 Cascadia cas_slab2_dep_02.24.18.xyz).
- data/slab/bloch2023/ (Bloch et al. 2023 slab model: data.zip, NetCDF4 t/c/m grids, control_points).
- 2026-11-23 ~12:10 TIME-LAPSE SHEAR-WAVE SPLITTING (scripts/sci_sws.py: meta, measure, analyze, inject; outputs data/sci/sws/: stations.csv, incidence.csv, reference_splitting.csv, station_tests.csv, network_tests.csv, family_station_steps_*.csv, family_vs_station.csv, injection_test.csv, summary.json, meas/{STA}_{family,pooled,ref}.parquet; figures figures/sci_sws_{reference,timeseries,steps}.png; logs logs/sci_sws_*.log).
  - Method: isolated LFEs (+-5 s), horizontals gain-corrected and rotated with EPOCH azimuths; monthly family stacks (split at quakes), Silver-Chan eigenvalue grid (phi 2 deg, dt 0-0.30 s at 5 ms), window S onset -0.15..+1.0 s, 2-8 and 2-5 Hz; bootstrap over events (B=40) and odd/even halves; 28 stations (8 PB, 20 NC/BK), 27 families. Station pooling = sum of noise-normalised surfaces after RE-CENTRING each family surface on its own reference minimum (so the family mix cannot move the estimate). Observables: ddt (dt along the reference phi), dphi (phi at reference dt), dpol (S polarisation; orientation monitor).
  - Incidence (Furlong 1D, Vs=Vp/1.78): JEWT 3, KMR 21, KZE 23, SPRL 24, BRIC 27, B049/B934 28-29, B933/RVIT/BLAS/HALS 29-31 deg; all others 33-36 deg (edge of the S window in this model; real low-velocity surface layers make it steeper).
  - Absolute splitting is POORLY constrained: per-family phi scatter 20-50 deg at most stations, dt 150-230 ms ~ half the dominant period (cycle-skip ambiguity), phi often ~45 deg from the S polarisation. Most consistent: BRIC 153+-21 deg/174 ms, BLAS 33+-22/231, B932 163+-29, B933 154+-31, B934 158+-44 (NNW, SAF-parallel), B047 54+-27. Borehole (139-592 m) and surface dt are the same (~150-230 ms), so whatever is measured is not concentrated in the top ~0.5 km.
  - Time-lapse precision (monthly, pooled): ddt 1-2 ms, dphi 1-2 deg at good stations (B049, KMR, KMPB, GHOP, JEWT, SPRL, PRDS); B046, B932, HAYF, BJES 5-20. Injection (KMR, B049, 6 big families, at 2016-07): +5 ms recovered as +2.7-2.9 ms (~55%); a 3 deg sensor rotation recovered as -2.96 deg in dphi and dpol with ddt unchanged.
  - INSTRUMENT FINDINGS (SWS is a sensitive horizontal-component QC): B045 EH1 2009-10 (known polarity issue: ddt -50 ms, dphi +30); B933 2017-01..2021-11 (ddt pinned at search edge, dpol +20) and again from 2024-08 (errors x15, dphi +25, FOUR MONTHS BEFORE the M7: the B933 "+13.5 ms P at M7" in the centroid work may be instrumental); B935 from 2024-05 (phi errors 4->20 deg, 7 months before the M7); BK CMG-3T-PH sites: RVIT ddt -42 ms starting exactly at Ferndale until the 2024-06-20 reinstall, BRIC degraded from Dec 2022 (sparse) until the 2024-05-21 reinstall, BJES +40 ms 2023 until the 2024-05-22 reinstall; KMR sensor swap 2025-09 / posthole 2026-03 and pre-2009-09 epochs; KMPB pre-2010-11 epoch. All excluded (free offset across each window). Metadata azimuth epochs that survive (HAYF 2025-05 az 358->0, RBOW 2024-05) show no step (|z|<=2.2).
  - RESULTS (network pooled vs 234-268 common placebo dates; z = step / placebo MAD-SD, p = empirical): ddt steps at Petrolia/Ferndale/M7 all null (2-8 Hz: -0.14/+0.02/-0.09 ms, |z|<=0.6; borehole and surface also null; 2-sigma bound ~0.5-1 ms, ~1-2 ms after injection-recovery correction). dphi steps null for all stations together (+0.03/+0.22/-0.81 deg). Surface-only M7 dphi -0.95 deg (z -3.1, p<0.03) is ONE station: BK.SPRL (weight 0.53; record starts 2023-09); without SPRL -0.43 (2-8 Hz) / -0.03 (2-5 Hz). Surface Ferndale dphi +0.78 (z 4.1 but p 0.07). 2-5 Hz ddt Petrolia -0.89/Ferndale +0.76 ms (p 0.06/0.03) = a KMPB excursion Dec 2021-Dec 2022 (also B935 dphi +4 deg same window); its end coincides with the KMPB maintenance epoch after the Feb-Oct 2023 gap; candidate only.
  - Long-term (median 2025-26 minus 2019-21 vs pre-2021 windows): null at all stations and pooled (|z|<2); the post-2021 dv/v decline has NO SWS counterpart (KMPB ddt +0.5 ms, dphi +1.1 deg; BRIC/RVIT/BJES not testable because of the instrument windows).
  - Annual: 6/19 stations have phi annual amplitude above all placebo periods (0.6-2 deg) but phases are incoherent (R 0.26 vs 0.23 random) and the stations change between bands: NO coherent annual SWS cycle (contrast: dv/v annual cycle robust).
  - Family x station: no family (source-side) effect for any quake (p_family 0.15-0.99); station effects at Ferndale/M7 dphi (p 0.012) come from single stations (BRIC post-reinstall, B933), i.e. receiver/instrument.
  - Half-splits: odd/even half-series correlate only where instrument problems exist (B933 0.79 before exclusion, RVIT 0.78); at clean stations r = -0.3..0.4, consistent with noise-dominated series.
  - VERDICT: no detectable change of fast direction or delay time at Petrolia, Ferndale or the M7, during the post-2021 dv/v decline, or seasonally, at the ~1-2 ms / ~1-2 deg level; nothing differs between borehole and surface. All large apparent SWS changes are instrument epochs (several begin before the M7).
- scripts/sci_dvv_instrument_check.py (data/sci/dvv_instrument_check/)
- scripts/sci_sws.py (data/sci/sws/)
- scripts/sci_source_spectra.py (data/sci/source_spectra/)
- scripts/plot_lfe_spectra.py (figures/lfe_spectra.png: absolute LFE displacement spectra; signal above noise only 2-7 Hz; falloff between Brune fc 4-8 Hz for t* 0.04 s, corner not resolved because it trades off with attenuation)
- scripts/plot_sharpened_patches.py
- scripts/export_sharpened_patches.py (data/patches/sharpened/)
- scripts/sync_repo.sh (GitHub staging to /home/seismic/LFEI_repo; repo MaleenKidiwela/LFEI, public)
- scripts/sci_family_spectra.py (data/sci/family_spectra/)
- scripts/dvv_cwire_pool_clean.py -> data/dvv/pool_clean/, figures/dvv_pool_channels_clean.png.
- scripts/sci_dvv_depth2.py (+ sci_dvv_depth2_measure.py, sci_dvv_depth2_kernels.py; data/sci/dvv_depth2/)
- scripts/sci_dvv_source_receiver.py + sci_dvv_source_receiver_analyze.py (data/sci/dvv_source_receiver/)
- Quake scans (2026-11-23): scripts/scan_quakes_templates.sh (era templates), scan_quakes_mf.py (multi-family scan, hourly MAD, chan RMS, --chanset, --inject), scan_quakes_chanset.py, scan_quakes_inject.py, scan_quakes_analysis.py, scan_quakes_popeff.py, scan_quakes_coherence.py, scan_quakes_summary.py, scan_quakes_figures.py, scan_quakes_noise_glm.py (not used: confounded). Outputs data/scan_quakes/.
- scripts/sci_dvv_deep_shallow{_measure,,_repdl,_rep,_summary,_figs}.py -> data/sci/dvv_deep_shallow/ (summary.json, deep_estimates.csv, ..., rep/), figures/sci_dvv_deep_shallow_{deep,directS,lapse,clock,repeaters}.png.
- scripts/sci_dvv_source_region{_measure,,_rep,_comp,_figs,_sp}.py -> data/sci/dvv_source_region/, figures/sci_dvv_source_region_{estimates,timeseries,synth,family,spscan}.png.
- scripts/sci_noise_dvv_jewt.py (data/sci/noise_dvv_jewt/; figures/sci_noise_dvv_jewt_{timeseries,m7,steps,compare,power,m7_62d}.png)
- scripts/sci_noise_dvv_jewt_2day.py (data/sci/noise_dvv_jewt/m7_2day_moving.csv; figures/sci_noise_dvv_jewt_m7_2day.png, _2day_sc.png)
- scripts/sci_noise_dvv_bands_quakes.py (stages correlate, dvv, plot; data/sci/noise_dvv_bands_quakes/; figures/sci_noise_dvv_bands_quakes.png)
- scripts/sci_noise_dvv_jewt_sc_full.py -> figures/sci_noise_dvv_jewt_sc_full.png, data/sci/noise_dvv_jewt/jewt_sc_full_summary.csv.
- scripts/sci_noise_dvv_jewt_2day_back.py -> data/sci/noise_dvv_jewt/jewt_2day_back.csv, figures/sci_noise_dvv_jewt_2day_back_{full,m7}.png. scripts/sci_noise_dvv_bands_quakes.py now has env overrides NDVV_OUT/NDVV_W0/NDVV_W1/NDVV_JEWT/NDVV_FIG and a 'stations' stage. Running: scripts/sci_noise_dvv_sc_full.py (data/sci/noise_dvv_sc_full/). Done: data/sci/noise_dvv_bands_ondisk/.
- scripts/sci_rf_{catalog,download,compute,static,timelapse,power,model,summary,raysum_prep,model_raysum,rfpy_check}.py, run_sci_rf_all.sh, run_sci_rf_post.sh -> data/sci/rf_timelapse/ (waveforms /data/wsd02/maleen_data/MTJ_RF/wf); conda env 'rf' (PyRaysum 1.0.0 + RfPy 0.1.2).
- scripts/sci_restart_polarity.py (env POST_DELAY_D) -> data/sci/restart_polarity{,_delay7d}/, figures/sci_restart_polarity{,_delay7d}.png.
- scripts/sci_rf_lvz_synth.py [rf env], scripts/sci_rf_lvz.py [lfe env, --from_pkl] -> data/sci/rf_lvz/, figures/sci_rf_lvz_{static,timeseries,contrasts,sensitivity}.png. Rerun logs: logs/sci_rf_raysum_fix.log, logs/sci_rf_summary_fix.log.
- scripts/sci_lfe_phases{,_common,_extract,_atten,_timelapse,_summary,_figs}.py -> data/sci/lfe_phases/ (stacks/ 1.5 GB + raw/ 0.6 GB only for reruns), figures/sci_lfe_phases_{scan,sections,atten,timelapse}.png.
- scripts/sci_eq_above_{dl,fm,cluster,measure,lapse,mf,diff,seis,figs}.py -> data/sci/eq_above/ (bulk waveforms /data/wsd02/maleen_data/eq_above/), figures/sci_eq_above_{map,lapse,seismicity,mf}.png, logs/sci_eq_above_*.log.
- scripts/sci_extras_codaq{_extract,_extract_coh,,_figs}.py (data/sci/extras/codaq/), sci_extras_quakes2.py (data/sci/extras/quakes2/), sci_extras_rf_aniso{,_raysum}.py (data/sci/extras/rf_aniso/), sci_extras_trigger.py (data/sci/extras/trigger/); figures/sci_extras_*. Bulk codaq data /data/wsd02/maleen_data/extras/codaq/. Running: Ducellier-vs-Shelly ETS timing comparison.
- scripts/sci_ducellier_{safe_pickle,catalog,availability,compare,pnsn_tremor,tremor,mf,validate,daylist,timelapse}.py; data/sci/ducellier/ (18 MB); figures/sci_ducellier_{compare_timeline,compare_sea_ccf,compare_tides,tremor_timeline,tremor_sea_ccf_tides}.png; bulk /data/wsd02/maleen_data/ducellier/ (scan output mf/scan/, log logs/sci_ducellier_scan.log; Phase 2 scan running, ETA 2026-11-27 ~03:00 PST).
- scripts/sci_noise_lp{,_download,_dvv,_net,_kernels,_figs}.py; scripts/run_noise_lp_finish.sh (log logs/run_noise_lp_finish.log); raw LH /data/wsd02/maleen_data/MTJ_LH/raw; small outputs data/sci/noise_lp/. Running, not finished.
- scripts/sci_noise_lp_2022check.py -> data/sci/noise_lp/check2022/.
- scripts/sci_noise_dvv_sc_full.py (download/dvv/powreg/plot), scripts/run_sc_full_finish.sh -> data/sci/noise_dvv_sc_full/, figures/sci_noise_dvv_sc_full_{STA}.png, _{STA}_10day.png, _all.png.
- scripts/sci_depth_summary.py -> data/sci/depth_summary.csv, figures/sci_depth_summary.png. scripts/sync_repo.sh extended for deep-change test outputs/figures (GitHub synced, commit d1ff4b7).
- scripts/sci_noise_dvv_sc_5back_figs.py -> figures/sci_noise_dvv_sc_5back_{all,m7,STA}.png; data/sci/noise_dvv_sc_full/sc_5day_back.csv.
- scripts/run_sc_10back.sh; sci_noise_dvv_sc_5back_figs.py generalized via env NBACK (5 or 10) -> figures/sci_noise_dvv_sc_{5,10}back_{all,m7,STA}.png; data/sci/noise_dvv_sc_full/sc_10day_back.csv. Report v40, GitHub commit 2c1c91e.
- scripts/archive_mtj_20hz.py -> /data/wsd02/maleen_data/MTJ_20Hz/ (manifest.csv, StationXML/; copy in /data/wsd03/maleen_MTJ_20Hz/).
- data/sci/noise_dvv_sc_full/sc_30day_back.csv; figures/sci_noise_dvv_sc_30back_{all,m7,STA}.png (NBACK=30). Report v41, GitHub 6366af2.
- scripts/sci_dvv_3d_{data,kernels,...}.py -> data/sci/dvv_3d/ (PLAN.md), figures/sci_dvv_3d_*.png, bulk /data/wsd02/maleen_data/dvv_3d/. Running. [SUPERSEDED by the ~14:40 review revision: primary is the ~80-100-parameter GLS model; 3-D volume for figures only; 0.1-5 Hz pilot stopped]
- scripts/sci_dvv_attr_{download,drivers,lib,fit,figs}.py -> data/sci/dvv_attr/ (PLAN.md), bulk /data/wsd02/maleen_data/dvv_attr/ (code review running).
- scripts/sci_dvv_3d_{data,kernels,obs,codafit,G,tt,gls,valid,tension,figs}.py -> data/sci/dvv_3d/ (production results), figures/sci_dvv_3d_{deep,validation,ak,petrolia,shallow,fit}.png.
- data/sci/dvv_attr/ (production), figures sci_dvv_attr_*. scripts/sync_repo.sh extended (dvv_3d, dvv_attr, noise_lp/check2022); report v43, GitHub 100de3e.
- data/sci/dvv_3d/stage3/ (PLAN.md; viewer.json planned); viewer in session scratchpad viewer/index.html (+coast.js). In progress.
- scripts/sci_ducellier_tides_time.py (rewritten) -> data/sci/ducellier/tides_time{,_contrasts,_validation}.csv, figures/sci_ducellier_tides_time.png; data/sci/ducellier/validate_scan.csv.
- scripts/sci_dvv_3d_s3_map.py (map export; reviewed, NO-GO until fixes), s3_amp / s3_inv production runs in data/sci/dvv_3d/stage3/.
- scripts/sci_lfe_vs_noise_steps.py -> data/sci/lfe_vs_noise/steps.csv, figures/sci_lfe_vs_noise_{steps,series}.png.
- scripts/sci_lfe_vs_noise_steps.py (monthly mode) -> data/sci/lfe_vs_noise/steps_monthly.csv, figures/sci_lfe_vs_noise_{steps,series}_monthly.png.
- scripts/run_ducellier_after_scan.sh (waits for scan, then validate -> tides_time -> timelapse; logs logs/sci_ducellier_*_final.log, logs/run_ducellier_after_scan.log).
- scripts/sci_repeater_tides.py -> data/sci/repeater_tides/tides.csv.
- scripts/sci_dvv_3d_s3_{amp,inv,map,products}.py -> data/sci/dvv_3d/stage3/, figures sci_dvv_3d_s3_{stations,maps_k1,maps_kprof,validation}.png; viewer https://claude.ai/artifact/8HoEvd1EbyHGZ7r6xkit15 (copy report/dvv_model/); report v45, GitHub d46d1ba.

## 2026-11-26 Family 001 (080401.05.050) time-lapse stacks at WDC + CWIRE dv/v
- Catalogue 2004–2011, strength cc*nch >= 2: 682 detections -> 468 events (strongest within 40 s) -> stacks of G consecutive events,
  dated by last event. scripts/fig_ducellier_stack_timelapse.py (options: station, lag window a-b, 'align', 'svdK'); stacks saved to
  data/sci/ducellier/timelapse/stacks_family001_080401.05.050_min2_G{G}_WDC.npz.
- S on WDC ~14.2 s (BHN), 14.9 (BHE), 15.2 (BHZ) after detection; per-stack S shifts +-15–20 ms, common to all 3 components (r 0.75–0.84)
  = catalogue detection-time jitter; SVD denoise (rank 3/10) does not reduce it.
- First pairwise attempt (delay-slope per pair + plain WLS, sum m = 0, no damping) was NOT CWIRE -> renamed scripts/sci_ducellier_pairslope_stacks.py,
  figures/pairslope_*. Proper CWIRE: scripts/sci_ducellier_cwire_stacks.py (reuses dvv_cwire.py nodes_for/build_G/reg_matrix/solve).
- CWIRE, coda S+3..S+15 s, cc>=0.5: G=10 median pair cc 0.25 -> only 90/3243 rows pass; G=25 pair cc 0.45, 167/513 rows; G=50 pair cc 0.61, 128/135.
  Joint curves flat: std 0.023/0.010/0.006 %, trend -0.011/-0.005/-0.004 %/yr (G=10/25/50). Stack-vs-reference eps scatter ~+-0.1–0.2 %
  and is not shared between channels (noise). Bootstrap band (~0.005 %) reflects the damped curve, not per-stack precision.
- 2026-11-26 all-station joint CWIRE for family 001 (stacks_*_ALL.npz; S per channel = reference envelope max; coda S+3..S+15 s; QC median
  cc_ref>=0.4; lambda by leave-stations-out 5-fold CV): G=10 16/26 channels, 1202 rows; G=25 24/26, 1107 rows; G=50 26/26, 683 rows.
  CV picks the strongest damping (3000 = grid edge for G=10/25; 300 for G=50) -> joint curve flat (std <=0.003 %). Per-station curves wander
  +-0.3 % and disagree (noise). Median over channels per stack: std 0.10/0.041/0.035 % (G=10/25/50); trend +0.003/+0.011/+0.000 %/yr,
  bootstrap 1-sigma ~0.005–0.009 %/yr -> no detectable change 2004–2011 (|trend| < ~0.02 %/yr at 2 sigma).
- 2026-11-26 moving stacks (fig_ducellier_stack_timelapse.py ... WDC 12-20 align move): 459 stacks of 10, step 1 event, dated by mid-point;
  S shifts +-16 ms, components r=0.79 (jitter). S-shift search now +-0.2 s. Stacks saved as *_G10_moving_WDC.npz.
- S-wave dv/v (scripts/sci_ducellier_swave_dvv.py): align on S, stretch about S over S+0.5..20 s, joint eps = max of channel-mean cc.
  Moving G10: joint scatter 0.45 %, Weaver 1-sigma 0.21 %, channels' dv/v correlate only 0.1 -> noise-dominated; trend -0.000 +- 0.025 %/yr
  (block bootstrap). Block G10 same (+0.013 +- 0.033 %/yr). Window is only ~5 s after S -> poor lever arm.
- 2026-11-26 per-station S-wave dv/v, family 001, all 18 template stations (sci_ducellier_swave_dvv.py <G10_moving_ALL.npz> +5.5 0.5 0 <STA>;
  grid: fig_ducellier_station_dvv_grid.py). Changes per user: channels combined by cc-weighted mean of per-channel dv/v (Clements & Denolle),
  window S+0.5..S+5.5 s (= WDC's stable 'to 20 s'); ONE S per station from summed reference envelopes (per-channel picks differed by up to 9 s).
  Station trends -0.053..+0.067 %/yr, all within ~2 sigma (LPG +0.040+-0.019 the largest in sigma); inverse-variance mean -0.0001 +- 0.0066 %/yr,
  reduced chi2 0.77 -> consistent with no change 2004-2011. Per-stack scatter 0.3 % (LRB) to 0.8 % (far/weak stations).
- 2026-11-26 CORRECTION + Fable plan review (plans/ducellier_common_mode_plan.md):
  * S shifts are NOT common catalogue jitter: between stations they are uncorrelated (median r 0.05, block-subsampled); only the 3 components
    of one station agree. => per-station alignment noise / source scatter. Earlier notes calling them 'detection-time jitter' are wrong.
  * dv/v correlates with the station's S shift (r up to 0.73 WDC, 0.5-0.55 LRB/LBP/LDB/B935): alignment-stretch coupling inflates scatter.
  * S-aligned stretching (S+0.5..S+5.5 s) is nearly blind to a source-localized change: weight of a source ball relative to uniform change
    ~0.02 (R=5 km), ~0.06-0.10 (R=10 km), single-scattering MC upper bound. 'Common = deep' not supported with this measurement.
  * Recommended: joint shift+stretch (or dt(tau) slope+intercept); S-P differential time for the deep target; multi-family x station
    decomposition eps_jk = source_j + receiver_k; date-shuffle full-pipeline null; episode-based stacks.
- 2026-11-26 coda-only joint shift+stretch fit (sci_ducellier_swave_dvv.py ... +5 1 0 STA joint; window S+1..S+5 s, stretch about S, free
  shift +-0.2 s, no S alignment -> S-pick/timing errors go to the shift). G10 moving: scatter 0.64–1.2 %, many edge hits (too noisy).
  G20 moving (449 stacks): best stations LRB/GASB/WDC/LVR scatter 0.48–0.56 %; network mean trend +0.012 +- 0.013 %/yr; station trends
  differ (reduced chi2 2.4): WDC +0.137+-0.034, LVR -0.102+-0.046, KKP -0.31+-0.10, KIP -0.17+-0.09 %/yr. Coherent multi-month
  excursions at LRB/KHBB/LVR (+-1 %) not shared between stations.
  NB: running 9 numpy jobs without thread caps put load at 260 and slowed the ext2026 scan 3-5x; always set OMP/MKL/OPENBLAS_NUM_THREADS.
- 2026-11-26 SOURCE/RECEIVER SEPARATION (plans/ducellier_common_mode_plan.md; Fable code review -> 10 fixes applied).
  17 families (one template each, >=200 events, stack cc>=0.6), 2004-2011, strength>=2, 90-day bin stacks (>=10 events; G15 variant too),
  per (family,station) coda dv/v S+1..S+5 s joint shift+stretch (sci_ducellier_swave_dvv.py ... joint), inversion
  scripts/sci_ducellier_src_rcv_inversion.py: d_jkb = C_b + s_jb + r_kb + o_jk; lambda 1-SE CV (=10); full-cov errors; injection recovery.
  G10: 2539 meas., 17 fam, 31 sta, 200 pairs, 32 bins; reduced chi2 0.93.
  * Common C: -0.003 +- 0.009 %/yr, rms 0.04 %; 0.5 % common step recovered x0.96.
  * Source terms: median rms 0.08 %; 3/17 trends >2 sigma: 018 -0.072+-0.017 (4.3 sigma), 027 +0.085+-0.035, 017 -0.063+-0.031.
    BUT 024 at the same place (41.05N, 1 km shallower) has +0.013+-0.014, 011 (41.10N) +0.016 -> 018's trend is not a medium change
    shared by co-located sources (likely source-specific: event mix / template). Step recovery x0.3-0.87 (median 0.59).
  * Receiver terms: median rms 0.07 %; 1/31 >2 sigma (LSF +0.064+-0.023); median recovery x0.48.
  * G15 variant agrees (C -0.004+-0.010 %/yr; 2/16 and 2/31 >2 sigma).
  => 2004-2011: no common, deep (source-side) or shallow (receiver-side) change above ~0.1-0.2 %; method validated for the 2012-2026 run
     (2021/2022 quakes, 2024 M7).
- 2026-11-26 SHELLY 27x27 SOURCE/RECEIVER SEPARATION, 90-day bins (scripts/sci_shelly_bin_stacks.py -> sci_ducellier_swave_dvv.py joint S+1..S+5 s
  (measured S picks) -> sci_ducellier_src_rcv_inversion.py; reviews: 2 Fable rounds, fixes applied; formal covariance unusable -> Monte Carlo
  + EMPIRICAL NULL from quake-free placebo dates). 26,017 measurements, 675 pairs, 77 bins, reduced chi2 0.89, lambda 10; planted 0.5 % steps
  recovered x0.95-1.03 (breaks) / x0.83-1.01 (no breaks). Measurement is stack-vs-reference (NOT CWIRE pairs; CWIRE-pair version proposed).
  * Breaks vs no breaks vs placebo dates: CV prefers quake breaks at larger lambda; common steps: breaks M7 -0.068, Fern -0.070, Pet -0.055;
    NO breaks M7 -0.082, Fern -0.043, Pet -0.056; placebo dates +0.005/-0.006/+0.002 (+-0.02). => breaks do not create the steps; 30/60-d
    runs can go without breaks (user's plan).
  * No-breaks, empirical-null z (data/sci/ducellier/srcrcv_shelly_G10_bins90_tau1-5_nobreaks/*_steps_empirical_null.csv):
    COMMON M7 -0.082 % (z -3.9), Petrolia -0.056 (-2.7), Ferndale -0.043 (-2.1); yearly cycle with winter lows from ~2021.
    SOURCE (deep): M7 0/26 |z|>2 (median -0.007 %); Ferndale 1/27; Petrolia 4/27 (chance 1.4, mixed signs).
    RECEIVER (shallow, 19 stations with long records): M7 4/19 (BRIC -0.27 z-3.5, BJES +0.14 z+3.3, KMPB -0.16 z-2.4, B047 +0.07);
    Ferndale 3/19 (GHOP -0.21 z-4.4, PRDS -0.06, HUNT +0.06); Petrolia 2/15 (KMPB -0.16, B934 -0.09).
  * The 2026-11-23 separation is NOT valid (user); do not cite.
- 2026-11-26 WINDOW CHECK (user): the S+1..S+5 s window is mostly the direct S packet (S peak ~S+1.3 s; S packet lasts ~2-4 s), not coda.
  "Coda = phases that repeat across time" (user). scripts/fig_shelly_coherence_windows.py: median cc of 60-day stacks vs all-time stack in
  sliding 1-s windows (no stretch): family 23 median cc 0.94 (S..S+3), 0.77 (S+3..S+6), 0.44 (S+6..S+10); coherent (>0.5) to S+6.5 s
  (median; S+4-9 s at good stations; INGL/ETSL/BJES ~0, SHWD weak). Also scripts/fig_shelly_template_windows.py (templates + picks +
  fixed-length window) and fig_shelly_coda_windows.py (envelope/noise; superseded by the coherence criterion). Window to be set by user.
- 2026-11-26 SHELLY CODA WINDOW S+3..S+7 s (user), 60-day bins, channels with window coherence cc>=0.6 (648/1873;
  scripts/sci_shelly_window_coherence.py), no breaks, empirical null. Two measurements (figure figures/srcrcv_shelly60_tau37_compare.png):
  * free shift (joint shift+stretch): 16,863 meas, 25 fam x 26 sta, chi2 0.99, lambda 30 (recovery C x0.82, s x0.37, r x0.44).
    Common: M7 -0.059 % (z -3.0), Ferndale -0.050 (-2.6), Petrolia +0.022 (n.s.).
  * ALIGNED ON S (max cc, S-0.5..S+2.5 s, then stretch about S): 17,670 meas, chi2 0.82, lambda 30 (recovery C x0.94, s x0.73, r x0.70).
    Common: M7 -0.059 % (z -3.1; first bin after M7 ~-0.2 % then recovery), Ferndale -0.052 (-2.7), Petrolia -0.017 (n.s.); yearly
    cycle with winter lows clear in all years (amplitude ~0.05 %, larger after 2021).
    Source (deep): |z|>2 0/24, 2/25, 5/25 (chance ~1.2), mixed signs, median steps ~0.
    Receiver (shallow): M7 8/19 (RBOW -0.04 z-3.7, KMPB -0.13 z-3.4, BRIC -0.12 z-3.3, BJES -0.03; B047 +0.05 z+3.6),
    Ferndale 5/19 (GHOP -0.09 z-4.2, B046 +0.07, B935 -0.05, PRDS -0.03), Petrolia 3/15. BJES/BLAS nulls short (data from 2019/2022).
- 2026-11-27 S-TIMING PATTERNS (user: "you are too easy to dismiss signals"; "find the cause"; "do the direct check").
  * Shared S-shift pattern across families (scripts/fig_shelly_S_shifts.py; figures/shelly_S_shift_shared_vs_common.png): between-family r 0.21;
    2016 dip (min Mar-Apr 2016, -4 ms), plateau 2017-21 (+2 ms), drops at Ferndale (-1.5) and M7 (-2.5 ms).
  * 2016 dip: borehole (PB) stations only (-2..-5.5 ms), NC KMR/KMPB ~0; not travel-time/azimuth/family. NC dataloggers replaced 2015-10-27
    (response stages, sensitivity) and decimation-delay metadata changed 2016-04-28 (0.330 -> 0.047 s). PB metadata unchanged since 2008.
    PB-minus-NC monthly S timing (data/sci/ducellier/timelapse/pb_nc_timing_2014_2017.csv, figures/pb_nc_timing_2014_2017.png): +1.8 ms before
    Oct 2015, -1.7 ms after Apr 2016 to mid-2017. Coincides with NC logger change AND the very wet 2016 winter after the 2012-15 drought:
    instrumental vs near-surface hydrology NOT separable for 2016.
  * Quake drops: PB boreholes all earlier at Ferndale (-2.7 ms median) and M7 (-2.5 ms); surface (BK/NC) ~0, mixed.
    DIRECT CHECK (scripts/sci_borehole_surface_timing.py, figures/borehole_minus_surface_S_timing.png): borehole-minus-surface S timing
    (catalogue time cancels): Ferndale -2.6+-1.4 ms (all surface) / -2.2+-1.1 (fixed KMR+KMPB); M7 -2.0+-1.4 / -2.5+-0.8; Petrolia ~0; both
    recover within ~1 yr like the common coda dv/v; corr with common dv/v r 0.31 / 0.21; no seasonal correlation with soil moisture (r~0).
    No metadata changes at PB/KMR/KMPB near the quakes (only BK.HUNT 2024-08, PRDS 2022-09, SHWD 2023-02, KCPB end 2022-11).
    => surface S delayed ~2-2.5 ms relative to borehole sensors after Ferndale and M7, healing in ~1 yr: near-surface (above the borehole
    sensors, top few hundred m) slowdown of order 0.5-1 %. Geophysical, shallow. Long-term decline of borehole-minus-KMR/KMPB to ~-3 ms by
    2021-24 unexplained (instrumental or slow near-surface).
- 2026-11-27 S-timing split into same-at-every-station offset vs travel-time-proportional slope (scripts/sci_S_timing_slope.py;
  figures/S_timing_slope_split.png; data/sci/ducellier/timelapse/S_timing_slope_*.csv). Per family/bin: shift_k = a + b*S_k.
  Offset a carries the 2016 dip (-2.9 ms Jan-Jun 2016, -4.3 min) and the 2017-21 plateau (+1.4 ms), back to ~0 after Ferndale 2022.
  Path-averaged dv/v from the slope (SE 0.012 %/bin): 2010-15 -0.001, Jan-Jun16 +0.015, 2017-21 -0.001, 2023-24 +0.004, 2025 +0.010 % ->
  no path-averaged velocity change; the plateau/dip are either catalogue timing or a delay confined near the sources (same at all stations).
  S alone cannot separate those -> S-P (P and S delayed differently by a source-region change; timing cancels) proposed.
- 2026-11-27 P-pick check + S-P (user-approved cut: pick within 0.5 s of the S-P-vs-distance line, p_ratio>=3, P-window cc across 60-d
  stacks >=0.6 -> 102 vertical channels; before 2019 only B049 and KMR (+KMPB, B047 in 1-2 families)). P picks: 431, S-P slope 0.096 s/km,
  10 % off by >1 s (B046, HUNT, KMPB, SHWD, BJES ...). scripts/sci_shelly_P_coherence.py, sci_shelly_SmP_timing.py; figures shelly_P_pick_check.png,
  shelly23_P_timelapse_bins60.png, shelly_SmP_timing_bins60.png. P shifts follow S shifts in time (2016 dip, 2017-21 plateau) but are LARGER:
  dP/dS = 2.0 (dip), 1.6 (plateau) [timing -> 1; uniform-Vp/Vs change near the sources -> ~0.57]. S-P change: dip +1.3+-1.0 ms, plateau
  -1.1+-0.5 ms (2 sigma). Neither simple timing nor a uniform-Vp/Vs source-region change; P moving more than S could mean a Vp-dominated
  change (e.g. pore fluid/saturation) or a P-measurement bias (few stations, weaker P). Unresolved.
- 2026-11-27 KMR vs B049 separately, 6-month averages (figures/SmP_KMR_B049_6month.png), relative to 2010-15:
  KMR (13 fam): S and P BOTH ramp later from mid-2016 to +4-5 ms (2017-21 dS +4.2, dP +4.6; 2023-24 +5.4/+4.8), S-P flat (-0.3+-0.4) ->
  a timing offset at KMR after its logger change (2015-10-27 / 2016-04-28), not the medium. KMR also drives much of the "plateau".
  B049 (17 fam): S roughly flat (+0.9 2017-21, -1.5 2023-24), P later (+2.9, +2.5) -> S-P -1.7+-0.5 (2017-21), -3.8+-0.8 ms (2023-24),
  ~-5 to -7 ms by 2025. P-only delay at B049 (EHZ): instrument (vertical channel) or a real Vp change on B049's paths - open.
  Next: per-station S and P timing audit for all stations to flag instrument/clock problems before interpreting any shared timing.
- 2026-11-27 STATION TIMING AUDIT (scripts/sci_station_timing_audit.py; figures/station_timing_audit.png; data/.../station_timing_audit_*.csv):
  each station's S timing minus the other stations' median per family-bin, 6-month means. Stable: B932, B934, B935, B047, BRIC, GHOP, HALS,
  JEWT, USAL, PRDS, KCPC. Drifting: KMR (+5.8 ms over the record, gradual, S-P flat -> timing drift) and KMPB (+6.8 ms) relative to the
  PB boreholes; B933 erratic after 2022; B045/B046 noisy episodes; new BK stations BJES, HAYF, HUNT, SHWD noisy in their first years.
  B049: S-P declining (~-4 ms by 2025). KMR/KMPB drifts explain the long-term decline in borehole-minus-KMR/KMPB timing and part of the
  pre-2019 shared S-timing patterns.
- 2026-11-27 DISK: /home was 100 % full (14 GB free). Moved data/sci/noise_dvv_sc_full (5.8 GB) and data/continuous (97 GB) to
  /data/wsd02/maleen_data/{noise_dvv_sc_full,LFE_continuous}; symlinks left at the old paths (verified: identical file counts and byte
  sums, no rsync differences, 200-file md5 sample). sci_noise_dvv_sc_full.py free-space check now uses the real output path.
  Deleted earlier (user): /data/wsd02/maleen_data/OOI-Data/HYS11, HYS12, HYS13.
- 2026-11-27 SC noise dv/v backfill started: KMR, KMPB, KCPB from 2008-01-01 (were from 2016-04-01) to fill the pre-2016 gap.
- 2026-11-27 Vertical P/S picks for NC short-period stations (scripts/pick_vertical_templates.py -> data/locations/vertical_picks_shortperiod.csv; envelope half-peak onset, calibrated to the 3-C convention on 601 3-C verticals: S -0.88 s, P -0.24 s; S scatter ~0.7 s). KBU excluded (user): template dominated by a continuous narrow-band ringing. Reason they were missing everywhere: bin stacking required an S pick and the 3-C pick files have none for vertical-only stations.
- 2026-11-27 User channel calls (family 23 templates): KCR.03.EHZ keep (P good, S weak but maybe useful); KKP..SHZ keep (P and S good); KKP..EHZ drop (bad). Broken templates (single giant spike, SNR 0) found for BRIC.00.HHE (23 fam), KCR.02.EHZ, KKP..EHZ, KSM.02.EHZ, KCS..EHZ, KPP..EHZ (NC digital channels from 2011-11-02): data/templates/broken_template_check.csv.
- 2026-11-27 Broken templates rebuilt (scripts/templates_fix_broken.py -> data/templates/fam*_templates_v2.h5; originals untouched): 144 family-channels; cause = gap-filled traces (zero/near-zero RMS in the signal window) blown up by RMS normalisation; 0.6-1.2 % of traces dropped. After fix (median SNR): BRIC.00.HHE 53, KCR.02.EHZ 28, KSM.02.EHZ 23, KCS..EHZ 15, KKP..EHZ 14-81 (fam 23: 51), KPP..EHZ 6 (drop), BJES.00.HHN 0.5 (drop). Vertical picks redone on v2 templates; user decisions in data/locations/vertical_picks_user_decisions.csv. Earlier 'KCS/KSM/KKP EHZ no signal' came from the broken templates.
- 2026-11-27 Rebuilt templates made ROBUST (user): whole-trace RMS normalisation + median stack (fixed=2 in fam*_templates_v2.h5); the false early 'P' at KKP..EHZ (-4.4 s; absent in yearly stacks, true P at -2.5 s every year) is gone. Median SNR after: KKP..EHZ 63, BRIC.00.HHE 57, KCR.02 51, KCS..EHZ 36, KSM.02 34, BJES.00.HHN 21, KPP..EHZ 8 (drop). Picks: S ok 451, P ok 200 of 702.
- 2026-11-27 v2 rebuild started (scripts/run_shelly_v2.sh): 60-day stacks with NC short-period stations (vertical S picks, one key per recording era e.g. KCR02E, KKPS) + fixed templates (_v2) -> stacks_shelly*_bins60_ALLv2.npz -> window coherence S+3..7 (window_coherence_bins60_3-7v2.csv) -> aligned dv/v (cc>=0.6 channels). KKP..EHZ kept (user).
- 2026-11-27 REVISED (user: "I personally don't see a massive change when the logger changed"): the NC datalogger change (2015-10-27 /
  2016-04-28) is NOT the leading explanation of the 2016 S-timing dip: (1) the dip is transient (PB-NC +1.8 -> +0.3 -> -1.7 ms -> ~0 by
  Aug 2017), an instrument change would leave a lasting step; (2) KMR's own S/P timing has no jump at either date - its drift is gradual
  over 2009-2025 (also KMPB). Only the timing coincidence linked them. Leading candidate now: near-surface hydrology (2012-15 drought,
  WY2014 rain 55 % of mean, deep soil moisture lowest; WY2016 118 %, WY2017 180 % record wet) slowing surface S relative to boreholes.
  Tests pending: short-period stations (no 2015 logger change) and KMR/KMPB noise dv/v 2014-2016 (backfill running).
- 2026-11-27 Drift-corrected borehole-minus-surface S timing (figures/borehole_minus_surface_drift_corrected.png): straight-line timing drift
  fitted to each station's audit residual away from the quakes (+-1 yr) and removed: KMR +0.27 ms/yr, KMPB +0.73 ms/yr (S-P flat at KMR ->
  timing). Results: quake drops persist (Ferndale -2.5..-3.1 ms; M7 -1.8+-1.2 all surface, -2.4+-0.45 fixed KMR+KMPB), Petrolia ~0.
  Hydrology-like pattern now visible in the pre-2019 KMR/KMPB comparison: borehole-minus-surface rises to +2..+3.7 ms during the 2013-15
  drought (dry -> fast near-surface), drops to -2.5 ms (min -4.3) in the wet 2016 winter, recovers by mid-2017 (-0.9 Jul16-Jul17, +0.9 2017-21).
  Caveat: only 2 surface stations before 2019; the short-period stations (v2 run) are the independent test.
- 2026-11-27 REPEATER STATION LIST + MAP (user request). scripts/repeater_station_list.py -> data/sci/repeater_stations/stations.csv (inventories
  cha_ncedc.txt, cha_iris.txt: FDSN channel level, box 38.9-41.7 N, 126.4-122.0 W, open since 2008, HH/BH/EH/SH/DP + HN). Stations within 100 km of
  the 2015-2026 repeaters (353 clusters, 1002 events) and open during at least one event: 166 velocity-sensor stations (121 permanent, 45 temporary:
  7D Cascadia OBS 2014-15, 5E 2014-15, GM AF 2024-25, TA, Z5) + 72 accelerometer-only. 29 have >=100 repeater events within 50 km; best: KCO, B046,
  B932, KCT, B047, KMPB (>800 events within 50 km), PETL, B045, KSM, KPR, RBOW. Counts only cover 2015-2026 (catalog starts 2015).
  Figure figures/repeater_stations_map.png (scripts/fig_repeater_stations_map.py).
- 2026-11-27 Same day: started extending the repeater catalog to 2008: NCSN M>=1.5 2008-2014 (2333 events) merged with 2015-2026 ->
  data/sci/repeaters_2008_2026/ncedc_events.txt (8000 events, 6177 candidates). Waveform download (scripts/sci_dvv_deep_shallow_repdl.py with env
  REP_OUT) STOPPED by user after ~80 events because another session is downloading to wsd02; resume later. scripts/sci_dvv_deep_shallow_{repdl,rep}.py
  now read OUT from env REP_OUT (default unchanged).
- 2026-11-27 Ray paths: scripts/fig_repeater_raypaths_3d.py (PyKonal eikonal in Furlong 2024 3-D model, source at station, trace_ray back from cluster
  median hypocentre; 0.5 km grid 350x231x97; nearest-edge velocity west of model edge lon -124.81 (39 of 353 clusters outside); np.infty patch for
  pykonal 0.4.1 + NumPy 2). One-station test (NC.KMR, S): rays end within 0.18 km of station, ~9 min per station on 1 core (trace_ray dominated).
  Full run pending user choice of station set.
- 2026-11-27 STATION SELECTION FOR TIME-LAPSE TOMOGRAPHY OF THE LFE REGION, 2008-now (user: wants 2008-now; asked why stations near LFEs were not chosen; there are repeaters near the LFE families).
  First ranking (repeaters within 50 km) favoured Cape Mendocino stations (KCT, B046, B047, B932, B045, KMPB, JCC, KHMB) - wrong target. Repeaters near LFE families: 35 clusters / 82 events within 30 km, the closest at 18-29 km depth (LFE depth 22-29 km); group near BRIC (40.14 N, 123.84 W, ~22 km, 12 clusters 2015-2026); most near-LFE clusters are few-day bursts; multi-year: 418 (2016-22, 5 ev), 478 (2017-23), 2253 (2023-25), 1193 (2020-23), 1626 (2022-24).
  scripts/repeater_station_selection_lfe.py -> data/sci/repeater_stations/selection_lfe.csv: straight rays; target = 5 km cells <=25 km from any LFE family, 0-35 km (826 cells); sources = 208 repeater clusters spanning >=180 d (<=80 km) + 27 LFE families (<=65 km); a cell is resolved if crossed in >=2 directions (30-deg bins), each with accumulated station time fraction >=0.5; greedy.
  Base 2008-now (19): KMR, KKP, B935, KPP, B934, KIP, B933, KBN, KBS, B049, KCPB, KFP, KRK, KCR, KSM, KCS, KHBB, KMPB (+KCO from 2012). Additions 2019-now: KLR, RVIT, HALS, KPPB, HUNT, BRIC, BLAS, BJES, KCPC, HAYF, KPR, KBSB, SHWD. Resolved cells: 289 of 826 (2008-now weights), 355 with 2019+ additions.
  Caveats: 5 base stations closed Nov 2020-2022 (KKP, KPP, KCS, KBS, KCPB; replacements KPPB 2022, KBSB 2024, KCSB 2024, KCPC 2023; KKP none); NC short-period SH->EH (analog->digital) switch Nov 2011 at all NC SP stations; JEWT/SPRL/USAL/KBU not selected by this crude metric (rays duplicate others). Figure figures/repeater_lfe_stations.png (scripts/fig_repeater_lfe_stations.py).
- 2026-11-27 REPEATER CATALOG 2008-NOW, 56 STATIONS (user choices: whole region 39.8-40.8 N, 125.2-123.2 W, 0-35 km; 2008-now; all 8000 NCSN M>=1.5 events, not only the 6177 prefilter candidates; user forced B046, B047, B932, B045, KCT, JCC, KHMB, JEWT + short-term SPRL, USAL, KBU, KZE, PETL, WLKR, PRDS, KTJ).
  Final station list data/sci/repeater_stations/final_stations.csv: 28 'base 2008-now' + 28 'additions 2019-now' (whole-region crossing-ray ranking, scripts/repeater_station_selection_region.py -> selection_region.csv; figure figures/repeater_final_stations.png). 18 NC short-period stations are vertical-only (SHZ analog before Nov 2011, EHZ after); 8 PB boreholes 3-C; 30 broadband.
  Download (running, ~3.3 h): scripts/sci_dvv_deep_shallow_repdl.py with REP_ALL=1, REP_OUT=data/sci/repeaters_2008_2026, REP_WF=wf56, REP_STATIONS=final_stations.csv; requests only channels open at the event time (inventory epochs); PB from EarthScope, NC/BK from NCEDC (EarthScope has no NC/BK waveforms: HTTP 204); 3 threads; log logs/repeaters_2008_2026_wf56_dl.log.
  Search code scripts/sci_repeaters_2008_2026.py (plan plans/repeaters_2008_2026_plan.md; Fable plan review + Fable code review applied): per-station float16 arrays on a 100 Hz grid anchored at origin-10 s (Lanczos), one band per event (HH>EH>SH), S-window SNR vs median noise sub-windows, CC per component with distance-scaled windows, S-window CC, legacy-window CC; variants legacy (9 stations, validation vs 2015-26 catalog), fixed (base stations, >=2 votes AND >=50 % of eligible, same band, SNR>=5, co-located sites one vote), all56; per cluster x station quality table.
  Test on 300 early events (scratchpad): runs end to end; example 2009-08-20 pair CC 0.96-0.99 at 12 stations incl. analog SH (figures/repeaters_2008_test_pair.png). Homogeneous Vs 3.5 put S ~3 s early at KMR (69 km) -> windows now from Furlong 3-D model P/S times (scripts/sci_repeaters_tt3d.py -> data/sci/repeaters_2008_2026/tt3d.npz; legacy validation keeps homogeneous windows).
- 2026-11-27 Ducellier ext2026 scan PAUSED (user, to free compute): 3295/5441 days done in /data/wsd02/maleen_data/ducellier/mf/ext2026/
  (det_<day>.csv = complete). Resume: scripts/resume_ducellier_ext2026.sh [workers] (skips done days, redoes .partial days).
- 2026-11-27 2016 TEST with short-period NC stations (scripts/run_Stiming_allch.sh -> data/sci/ducellier/timelapse_Sall/, all-channel
  direct-S lags on v2 stacks, no coda cut, 1148 family x station series; scripts/sci_Stiming_shortperiod.py -> audit_S.csv, drift.csv,
  diffs.csv, windows.csv, figures/Stiming_shortperiod_{diffs,audit}.png). Groups: BORE 8 PB, FIX KMR+KMPB, SP 11 NC short-period (all eras).
  Drift (vs other stations, away from quakes): KMPB +0.63+/-0.07, KMR +0.23+/-0.10 ms/yr; SP all |z|<3 (KCR +0.32+/-0.16).
  Window means (ms; relative to each station's full-record median; +/- = family SE, UNDERSTATED because families share stations):
  BORE-FIX drought +2.66 -> wet 2016 -1.47 (swing -4.1); BORE-SP +0.74 -> -4.14 (swing -4.9 +/- 1.2; drift-corr -5.2);
  SP-FIX +1.81 -> +2.61 (+0.8 +/- 1.5; drift-corr +1.9). => the wet-2016 drop appears against 8 independent surface stations, not a
  KMR/KMPB clock effect. Remaining non-physical alternative: a PB-network-wide borehole timing shift (no non-PB borehole pre-2019 to test).
  SP-FIX itself is not flat (+-3-4 ms swings, e.g. 2015 H1 -3.6, 2019-20), and BORE-SP also dips in 2011 (~-4 ms). Next: station
  jackknife; noise dv/v at KMR/KMPB 2014-17 (backfill) as the independent near-surface velocity test.
- 2026-11-27 S-P at the NC short-period stations (scripts/sci_SmP_shortperiod.py -> timelapse_Sall/SmP_shortperiod{,_windows}.csv,
  figures/SmP_shortperiod.png): only 69 of 200 SP channel-families have a P that repeats across 60-d stacks (median cc >= 0.6; KBN 24,
  KCR 23, KPR 6, KKP 5, KIP 4, KLR 4, KFP 3; KBS/KCS/KSM 0). 2257 station-bins, 7 stations, 19 families; only 3 stations in wet 2016.
  Wet 2016 minus drought (SE over stations): dS -1.4+/-2.8, dP -3.8+/-3.3, d(S-P) +2.4+/-4.1 ms. Stations disagree (KIP +10, KCR -3).
  INCONCLUSIVE: P on short-period verticals at 30-60 km is too weak to resolve a few-ms S-P change.
- 2026-11-27 Leave-one-station-out + per-station test of the 2016 swing (scripts/sci_Stiming_shortperiod_loo.py -> timelapse_Sall/
  loo_2016.csv, per_station_2016.csv; figures/Stiming_shortperiod_loo.png, Stiming_2016_per_station.png). Swing = wet 2015-12..2016-05
  minus drought 2013-07..2015-09, drift-corrected. LOO: BORE-SP stays negative for every leave-out (-2.7 [without KKP] .. -7.7 [without KBN]);
  BORE-FIX -2.8..-3.9. Station-jackknife SE of the median-based group statistic is large (3.8 ms) and unreliable for medians.
  Per surface station (boreholes minus that station alone): KMR -3.9+/-1.0, KMPB -2.8+/-1.1; SP: KBS -5.9+/-1.7, KSM -5.4+/-2.6,
  KFP -5.6+/-3.5, KCR -4.1+/-2.7, KCS -10.7+/-5.3, KKP -11.2+/-16.6, but KBN +1.7+/-1.9 and KIP +0.1+/-1.7 (the two best-measured: NO dip).
  SP mean -5.2+/-1.6 (SE over stations, 6/8 negative); inverse-variance mean -2.8+/-0.9 (x sqrt(chi2/dof 2.3) -> +/-1.3).
  => the 2016 dip is real at most surface stations but site-dependent (absent at KBN, KIP). Consistent with near-surface water if site
  conditions differ (not checked); a PB-network-wide timing shift would show at every surface station equally, which KBN/KIP argue against.
- 2026-11-27 PAIR PATTERNS in the deep (source-side) terms (user idea: do families that fire together change together?).
  Separation rerun with saved nulls: data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks_mc200/ (100 white-noise solves,
  100 LEAKAGE solves = fitted C+r+o with s=0 + residuals sign-flipped per station-bin; source series identical to the original run).
  scripts/sci_srcrcv_pair_patterns.py (Fable-reviewed; fixes: leakage null, detrended raw, diff without quake bins, >=2 stations per
  family-bin, time-resolved station overlap, label-permutation p for B, shift surrogates + observed-sd scaling for SVD, BH-FDR) ->
  <run>/pair_patterns/, figures/srcrcv_pair_patterns_{A,B,C}.png. PRIMARY (diff, co-firing G_1h, Mantel): Spearman +0.008, p 0.85;
  partial (dist, overlap) +0.014, p 0.78. A: no relation with G (10 min/1 h/6 h), distance or overlap in any version (all p > 0.18).
  B: no leader->follower or west->east lag asymmetry (lags 1-3 bins). C: no mode beyond shift surrogates/leakage (smallest p 0.04
  before FDR; participation 9-12 families). BH-FDR over 306 p: none. Overall pair excess |z|>2 8% vs 4% null (sd z 1.10): slight
  unstructured excess. INJECTION (post-inversion, shared random-walk per Cascades II cluster: central/south/west/east): detected 50% at
  0.002 %/60 d rms, 95% at 0.003 %, 100% at >= 0.004 % (observed rms 0.011 %); allowing ~0.7 inversion recovery -> ~0.004-0.005 %.
  => NO detectable co-firing-linked or migrating deep change, at the level of ~0.004 % per 60 days shared within clusters.
- 2026-11-27 LAG SCAN of the deep terms (user: "are u super sure there's no patterns of lag?"; my earlier "no lag patterns" from test B
  was OVERSTATED: B had no injection and only tested average 60-180 d leader->follower / west->east asymmetry).
  scripts/sci_srcrcv_lag_scan.py (+ scratchpad s1_surrogate.py), figures/srcrcv_lag_scan.png, <mc200 run>/pair_patterns/lag_scan_*.csv.
  diff series, lags -8..+8 bins (+-16 months), 300 pairs, leakage null.
  S1 pairs correlated at SOME lag: 33 vs 13.8 vs the leakage null (p 0.01) BUT 15 vs 12.1 vs per-family circular-shift surrogates
  (p 0.26) -> the excess is each family's own time structure (e.g. multi-year excursions), not pair coupling. Zero-lag same (15 vs 12.9).
  S3 average pair r vs lag: max |z| 2.3 (lag +7), p 0.28. Injection: S3 detects shared delayed signals at >= 0.004 %/60 d 100%.
  S2 migration (mean lag vs separation): along strike -0.11 (p_leak 0.40), down dip +0.14 (p_leak 0.14, p_perm 0.03), depth p 0.68,
  east p 0.38, leader-follower -0.08 (p 0.59). POWER WEAK: delayed shared signal of 0.008 %/60 d detected only 20-47 %. So a
  directional migration pattern is NOT excluded; down-dip is a weak hint (not significant over 5 directions). Lags < 60 d untestable.
- 2026-11-27 Noise backfill DONE (KMR, KMPB 2008-2016; KCPB 2008-2016; download finished 08:08) and SC dv/v rerun for KMR/KMPB/KCPB
  (sci_noise_dvv_sc_full.py dvv/plot; logs/noise_sc_backfill_{dvv,plot}.log). Note: reference = all days before 2024-11-30, now incl.
  2008-2016. KMR 2008 months unstable (+-1 %), excluded from the figure. figures/noise_dvv_KMR_KMPB_KCPB_2008_2026.png (1-3 Hz,
  3-5 Hz monthly vs borehole-surface S timing and KMR rain).
  Drought (2013-07..2015-09) -> wet 2016 (Dec-May), 1-3 Hz: KMR -0.048 %, KCPB -0.065 %, KMPB -0.015 % (monthly errors ~0.007 %).
  3-5 Hz noisy (KMR +0.07, KMPB -0.01, KCPB -0.02). Normal summer->winter drop at 1-3 Hz: KMR 0.03-0.07 % every year (2016: 0.054,
  not exceptional); KCPB 2016 (0.100) and 2017 (0.122) are its largest winter drops apart from 2011. => surface noise dv/v drops in the
  wet 2016 winter as the S timing predicts (wet = slower), but at KMR it is the size of a normal winter; KCPB shows an unusually large
  2016-17 drop. Consistent with drought/rain, not a separate signal.
- 2026-11-27 60-DAY BACKWARD noise dv/v (user): scripts/sci_noise_dvv_sc_full.py got a lean mode, env SC_ONLY_BACK=N -> only the
  N-day backward series (same line notch, reference, pair selection), pickles _dvv_<prod>_bN.pkl, output sc_<N>day_back.csv; main
  products untouched. Validated: SC_ONLY_BACK=30 for KCPC reproduces sc_30day_back.csv exactly (30,240 rows, max diff 0.0; original
  file restored, md5 checked). Ran N=60 for all 27 stations (8 workers, ~25 min): data/sci/noise_dvv_sc_full/sc_60day_back.csv
  (2.31 M rows incl. EN/EZ/NZ pairs: FILTER combo == 'SC'). figures/noise_dvv_{30,60}day_back_27sta_5bands.png.
  Median errors 30-d -> 60-d: 0.1-0.3 Hz 0.074 -> 0.057, 0.3-0.6 0.046 -> 0.036, 0.5-1 0.040 -> 0.033, 1-3 0.0092 -> 0.0078,
  3-5 0.067 -> 0.060 % (less than sqrt(2) gain). Note: sc_30day_back.csv also has per-pair rows (combo EN/EZ/NZ); sc_monthly.csv is SC only.
  BK stations BJES, HAYF, RBOW, RVIT, USAL have glitch blocks 2022-24 in the low bands.
- 2026-11-27 QUAKE vs SEASON test for noise dv/v (user: "I can't see any drop at earthquakes"): figures/noise_dvv_quake_vs_season.png.
  Network median of the 2-day backward SC series (5-d smoothed; each station zeroed on days -30..-1), quake year vs the same calendar
  window in 14 other years. Step = mean(+1..+15) - mean(-30..-1). M7: 0.3-0.6 Hz -0.130 vs -0.009+/-0.020 (z -6.2), 0.5-1 -0.095 (z -3.1),
  1-3 Hz -0.128 vs -0.014+/-0.017 (z -6.8; sharp at day 0, still -0.12 at day +120), 3-5 Hz -0.166 (z -3.3), 0.1-0.3 -0.059 (z -1.4).
  Petrolia: 1-3 Hz -0.066 (z -2.0, recovers in ~50 d), 3-5 Hz -0.124 (z -2.2), low bands z -1.5..-1.8. Ferndale: weak, z -1.0..-1.8.
  Caveat: other years use the long-record stations only (~11), quake years 15-25 stations (different station mix).
  => the drops ARE there; the 30/60-d backward figures hide them (ramp over the window + winter onset + per-band scaling).
- 2026-11-27 B046 TIMING PROBLEM 2018-2021 (found in the LP inter-station correlations, figures/noise_lp_correlation_functions.png):
  every 0.1-0.2 Hz ZZ pair with B046 (B932, B047, B933, B934, B935) shifts by ~1-4 s in 2018-2021 (yearly means -0.8..-3.8 s
  2018-19, +1..+2.8 s 2020-21); pairs without B046 (B932-B933, B047-B933, B933-B935) are flat. B934 pairs jump erratically
  (possibly cycle skips on weak correlations; not resolved). LFE data at B046 degrade in the same years: direct-S coda cc 0.69 (2009-17)
  -> 0.58 (2018), 0.36 (2019), 0.30 (2020), 0.51 (2021); fraction of S lags at the +-0.2 s edge 3 % -> 11-14 %; audit residual -5.5 ms
  (2019). => EXCLUDE B046 2018-2021 from LFE S-timing and coda work (and LP pairs with B046). Single-station noise dv/v unaffected.
  Also: KMPB (and PB) LH data missing 2020-2025 in the LP set (NCEDC hang), so LP has no PB/KMPB coverage at Ferndale/M7.
  New inter-station 0.1-2 Hz run (user: option a, 2019-2026, components ZZ and TT only) must include a per-station clock solve.

- 2026-11-27 REPEATER CATALOG 2008-NOW RESULT (scripts/sci_repeaters_2008_2026.py all, 16 procs, normal priority; outputs data/sci/repeaters_2008_2026/{clusters.csv, cluster_variants.csv, pairs_cc.parquet, snr.npz, cluster_station_quality.csv, tt3d.npz, station_snr_summary.csv}; log logs/repeaters_2008_2026_search.log).
  Download: all 8000 events x 56 stations complete (5.1 GB, 0 failures). 269,268 candidate pairs. Windows from Furlong 3-D P/S times (sci_repeaters_tt3d.py; 3-D minus homogeneous S median +1.0 s, 5-95 % -2.8..+3.9 s).
  Validation: legacy rule (9 stations, legacy window) on the old event set recovers 1341/1341 (100 %) of the old 2015-26 same-cluster pairs, all 1002 old repeater events, +52 new pairs.
  Variants (CC>=0.95): legacy 567 clusters / 1752 events; fixed (main) 448 / 1309; all56 448 / 1286. CC>=0.90: legacy 689/2681, fixed 652/2162, all56 650/2153. Fixed-set clusters spanning >=1 yr 255, >=5 yr 184, >=10 yr 100 (long-lived along the Mendocino fracture zone offshore at ~8-12 and ~20 km depth).
  Near LFE families (<=30 km): 115 events, 52 clusters (35 events <=10 km, incl. 2012-2014); only 6 clusters span >=180 d -> earthquake repeaters alone too sparse near LFEs; LFE stacks needed there.
  Pairs by region (fixed_95, eligible CC>=0.9 SNR>=5 same band): offshore 1351 pairs (1110 span >=1 yr, 582 >=5 yr); other onshore 252 (146, 74); near LFE 74 (6, 5). -> yearly steps feasible offshore/coast, multi-year onshore.
  Station SNR by year (figures/repeater_station_snr_by_year.png): dead/noise-only periods KBS 2008-12 & 2017-21, KCS 2016-20, KKP 2019-20, KPP 2012 & 2018-20, KSM 2019-20, LBP 2020+, LGP 2019+, KTJ all, B933 2020, KMR 2026 (e.g. KKP EHZ flat +-3 counts for an M3.6 at 36 km, Feb 2017); handled by per-event SNR>=5 eligibility.
  Quake-step candidates (scripts/quake_step_candidates.py -> data/sci/quake_steps/): 63 ComCat M>=4.5 within 150 km; ShakeMap PGV sampled at stations; 17 dates with PGV>=1 cm/s at >=5 stations (2024 M7: 80 cm/s max, 10 cm/s at LFEs).
  Double-difference catalog (NCEDC catalog=DD) data/catalogs/ncedc_DD_studybox_2008_2026.txt, 4005 events; relocates 80-97 % of NCSS M>=1.5 events 2008-2017 but only 9-30 % from 2019; far offshore mostly absent; figure figures/dd_catalog_studybox.png.
  Figures: figures/repeaters_2008_2026_{years,map,near_lfe}.png, figures/study_box_earthquakes.png.
- 2026-11-27 INTER-STATION 0.1-2 Hz PILOT done (scripts/sci_noise_is.py v2 after Fable plan + code reviews; 123 days Jul 2024 +
  Nov 2024-Jan 2025; 41-43 sites/day, ~715-751 pairs; /data/wsd02/maleen_data/MTJ_IS/, 1.5 GB per variant; ak287's job slowed it ~5x).
  Evaluation scripts/sci_noise_is_pilot.py -> data/sci/noise_is/pilot/, figures/noise_is_pilot_{coherence,sections,clock}.png.
  Median cc of 10-day ZZ stacks vs pilot mean (coda window), none vs onebit: 0.1-0.3 Hz 0.80/0.75 (<=25 km) .. 0.71/0.64 (75-100 km);
  0.3-0.6 Hz 0.92/0.77 .. 0.51/0.36; 0.5-1 Hz 0.92/0.46 .. 0.39/0.30; 1-2 Hz (<=25 km) 0.78/0.30. TT similar or better.
  Fraction of pair-bands with 10-d cc >= 0.6 (ZZ BB/PB, none): 0.90 / 0.65 / 0.43 / 0.81. Short-period pairs as good as BB/PB.
  => DECISION: no time-domain normalisation ('none'); one-bit dropped. NC short-period verticals kept (ZZ).
  CLOCK test FAILED its target: ballistic-window clock term (dt+ + dt-)/2, ZZ 0.1-0.3 Hz, 15-day stacks, pairs <= 30 km: scatter
  95 ms per pair (90th pct 186), triangle closure rms 215 ms (clocks would close exactly) -> estimator noise/source effects, not clocks.
  Needs the coda-intercept estimator dt(tau) = delta + eps*tau, higher bands (0.3-1 Hz short pairs, cc ~0.9) and longer stacks.

## 2026-11-27 — Inter-station 0.1-2 Hz FULL RUN started; clock estimator v2 (coda intercept)
- Full run 2019-01-01..2026-11-23, variant 'none' only, 12 workers, nice 10: `scripts/run_noise_is_full.sh [workers]` (resume-safe), log logs/noise_is_full.log. ~110 s/day/worker -> ~7-8 h.
- First launch FAILED (wrong python, no obspy -> every station 'error'); the script had written '.none' markers that would have skipped those
  days on resume. Removed the 2761 bogus markers/QC files (only days where all stations were 'error'); kept the 123 pilot npz.
  FIX in sci_noise_is.py: station 'error' now retried like fetch_failed; >= 50 % stations erroring -> STOP the run, nothing written.
- Network grows 22 sites (Jan 2019) -> 43 (2024+): BK stations installed 2019-02 .. 2024-07 (NCEDC epochs checked), NC.KPR 2019-05, KLR 2022-10, KZE 2025-06.
  => network medians must use constant-pair subsets.
- scripts/sci_noise_is_clock.py: MWCS shifts in short windows on both lag signs, fit dt(tau) = delta + eps*tau (delta = clock change
  c_b - c_a, eps = -dv/v), 3 iterations undoing the fitted clock+stretch (removes the ~5-10 % MWCS under-estimate). Synthetic test on a
  real pilot CCF: clock and stretch recovered to 0.02 ms / 1e-6 in all bands 0.1-2 Hz. Modes 'all' (from tau=0) and 'coda' (|tau|>=t1).
  Network solve per stack window (Huber WLS, sum=0). Dev run on the pilot with +20 ms injected at KCPB in the 2nd half -> data/sci/noise_is/clock_dev/.
- Fable code review of the clock estimator v1: signs all correct; problems = large clock errors silently dropped (cc/|dt| gates before
  alignment), coherence weights degenerate, MWCS errors too small, window set varying, gauge moving, inj_err not a precision number.
  v1 dev run stopped before results (v1 kept in scratchpad). v2 = cascade prior (0.1-0.3 Hz full-waveform xcorr, then band to band),
  failures kept as rows, symmetric +-c window pairs (immune to dv/v and odd-in-tau shifts), independent-bin MWCS errors with floor,
  leave-window-out reference, coda start d/1 km/s + 3/fmin, sigma_eff with pair MAD, robust rescale, fixed core gauge, step-test noise
  (std over core stations), injection from mid-window. Synthetic: +20/-15/+1200 ms recovered to 0.02 ms, all bands, both modes.
- CLOCK v2 PILOT RESULT (data/sci/noise_is/clock_dev/precision.csv, figures/noise_is_clock_dev.png; 123 days, 247 pairs <= 40 km):
  combined over ZZ+TT and all 5 bands, mode 'all': station clock scatter median 5.8 ms (10-day) / 3.9 ms (20-day), p90 9.4 / 8.6 ms;
  step-test noise (1 sigma) 8.7 / 7.4 ms; +20 ms injection at KCPB recovered with error -2.0 / +2.6 ms. => target ~10 ms MET.
  Single bands: 0.1-0.3 Hz ~40-50 ms (useless alone), 0.5-1 and 1-2 Hz ~6-11 ms best. 'coda' mode much worse (2-5x; low coherence,
  success 25-70 %) -> use 'all' mode (symmetric averaging still cancels dv/v). Pilot contains the M7 and July vs winter sources: included.
  Detection: ~25 ms (3 sigma) steps per station per 10-20 days; KMR/KMPB ms-level drifts are below this; B046 seconds trivially.

## 2026-11-28 — Repeater delay measurements (P/S/coda), 2008-2026, 56 stations
- `scripts/sci_repeater_delays.py` (plan plans/repeater_delays_plan.md; Fable plan + code reviewed), run `all --procs 16`, conda env lfe, log logs/repeater_delays.log.
  Outputs data/sci/repeater_delays/{pairs,calib,direct,coda_windows,coda_fit}.parquet.
- 5675 within-cluster pairs (fixed_95 u fixed_90). Origin-offset pre-alignment: |L0| median 150 ms, 95% 560 ms; refine pass (P Z 2-8 Hz, >=3 stations)
  changed the pre-alignment median by 10 ms.
- AIC picks: P 19449/22199 ok, S 16629/22199 ok; pick - Furlong 3-D prediction median -0.12 s (P), -0.04 s (S).
- Direct windows: 1,174,649; 67.8% kept (CC >= 0.9, not at the +-50 ms search edge). Edge fraction 10.7% overall (P 5-7%, S 12-16%; worst KRP, KKP, RVIT ~22%).
  All 56 stations and 5664 pairs contribute.
- Raw delays are dominated by origin-time error (|delay| median ~165 ms, common to all stations).
- Per-pair Huber fit of a source shift (dx,dy,dz,dt0) with Furlong 3-D travel-time gradients (tt3d.npz gp/gs), 2-8 Hz P+S, pairs with >= 5 stations (5322):
  |dx,dy| median 106 m, |dz| 39 m, |dt0| 167 ms. Residual MAD after the fit: P 1.7-2.0 ms, S 1.8-2.2 ms, and it does NOT grow with time separation
  (<30 d: P 1.73 / S 1.81 ms; >5 yr: P 1.83 / S 1.89 ms). (Exploratory, scratchpad; not yet the inversion.)
- Coda (2-8 Hz, 4 s windows from S+3 s, delay = a + b*lapse, dv/v = -b): 153,277 pair x station x comp fits; dv/v median 0.003%, MAD 0.05%;
  no trend with separation (<30 d 0.0065%, >5 yr -0.0023%; MAD 0.04-0.06%).

## 2026-11-28 — NCEDC phase picks 2008-2026
- `scripts/dl_ncedc_picks.py`: FDSN event, includearrivals, monthly QuakeML; XML guard refuses DOCTYPE/ENTITY. Raw in data/catalogs/ncedc_picks_raw/,
  table data/catalogs/ncedc_picks_studybox.csv.
- 380,066 picks, 8006 events; P 326,884, S 53,182; 97% manual.
- P picks/event rise from ~21 (2008) to ~35-45 (2010-2024) to ~57-66 (2025-26); S/event 2-10; picking stations per year 193-486.
  This coverage change must be controlled in the ordinary-earthquake 4-D (method 2).
- Next: time-lapse inversion plan -> Fable plan review; example figure of a long-lived cluster.

## 2026-11-28 — Repeater 4-D tomography: rays + main inversion
- Plan: plans/repeater_timelapse_inversion_plan_v2.md (resolution-matched 4-D; supersedes v1). Earlier bulk test (scripts/sci_repeater_bulk_dvv.py, data/sci/repeater_bulk_dvv/):
  apparent quake steps (2010 +0.0065 %, 2019 -0.0088 %, 2022 +0.0121 %) were NOT real, placebo dates gave the same.
  Defensible result: path-averaged |dv/v| < ~0.01 % at any date, seasonal <= 0.004 %.
- Rays: scripts/sci_repeater_4d_rays.py (PyKonal, Furlong 3-D model, 0.5 km grid, source at station by reciprocity; 1100 family median hypocentres
  fixed_95+fixed_90 x 56 stations x P,S). Outputs data/sci/repeater_4d/rays_cells.parquet (10x10x5 km TM cells), rays_summary.parquet.
  Check: ray-integrated/eikonal time - 1: median 0.0007, 5-95 % [-0.003, 0.005].
  P ray-time fraction by depth: 0-5 km 0.14, 5-10 0.16, 10-15 0.12, 15-20 0.13, 20-25 0.19, 25-30 0.22, 30-50 0.03 (S similar).
  => ~40 % of ray time is at 20-30 km (rays dive to the fast deep layer); the earlier straight-ray estimate of ~2 % was wrong.
- Inversion: scripts/sci_repeater_4d.py (stages main|all). Event-level closure of pair delays (2-8 Hz, CC>=0.9) -> joint P+S system: per-event dt0+dx
  (Furlong gradients), station-phase epoch terms, response-era offsets, 8 blocks (West/Cape/EastN/EastS x 5-15, 15-45 km) x 7 epochs between the
  2010, 2014, 2019, 2021, 2022, 2024 quakes; time-mean gauges (R_diag ceiling 0.857).
- Main run (logs/repeater_4d_main.log): 55,520 pair data -> 43,791 event-level data; 28 station-phase keys present in all epochs; families straddling
  boundaries 39/140/159/131/124/105; 15,554 whitened rows, 5617 unknowns, trR 3725; chi2/dof 1.01 (P), 1.00 (S); sig_e 1.33/1.37 ms.
  Cape and East blocks R_diag 0.75-0.85, formal sd 0.006-0.03 %; West blocks unresolved (R 0.02-0.71, sd 0.04-0.09 %) -> mask West P and West_5-15.
  All resolved block-epochs within +/-0.05 %; no jumps at the quakes. Hints (formal only, ~3 sigma): EastS both layers and EastN_15-45 drift
  ~0.03-0.04 % faster after 2019; Cape_15-45 S -0.05 % in the 2019-21 epoch. Awaiting placebo/injection.
  Figure: figures/repeater_4d_main_blocks.png (scripts/fig_repeater_4d_main.py).
- Fable code re-review: no MUST bugs. Applied: KMR clock injection moved to 2018-01-01 (2016 date fell inside a short response era and was absorbed);
  sensitivity runs with different data use iters=5 (sig_e re-estimated); F-test also with effective k = trR(with blocks) - trR(no blocks) (~80 vs 96 nominal);
  band 1-4 run renamed band_1-4_Sonly (no P keys); checker restricted to 5-45 km; old null-space check (1e-6*max eigenvalue) was meaningless
  (threshold dominated by gauge rows) -> replaced by prior-scaled check.
- Fable prior-scaled result: only 25 of 5617 modes prior-dominated, all West blocks / weak era offsets / dx at KRP:S, KCT:S; no gauge leak into
  non-West blocks (WC 10..1000 changes blocks < 0.002 sd). Block sd plausible (naive 0.0015-0.005 %, inflated 4-10x by trade-off with event dt0/dx).
  WARNING: a 0.5 % change at 0-5 km near the coast leaks up to 0.11 % into a block (rms 0.03 %) -> important for the "no deep change" claim; check in injections.
- Full test run started (logs/repeater_4d_all.log): 500 family bootstraps, 200 placebo epoch-boundary sets, 9 injections, 12 sensitivity runs, F-test.

## 2026-11-28 — Repeater 4-D full tests + shallow post-quake S transient
- Full 4-D run (logs/repeater_4d_all.log; scripts/sci_repeater_4d_summary.py -> data/sci/repeater_4d/summary_*.csv): blocks show NO change beyond random-date placebo:
  max|t| 3.63 vs placebo 95 % 3.74 (p=0.10); rms 0.020 % vs placebo median 0.018 % (p=0.27); 1 of 78 resolved block steps > placebo 95 % (~4 expected).
  Wiggles do not reproduce: correlation with main 0.98 no_KMR, 0.86 band 4-12, 0.78/0.50 even/odd families, 0.27 post-2019, 0.00 fixed_90.
- Injections: 0.1 % block steps recovered 0.89-0.98, leak <= 0.01 %; checker 0.96; decay 1.02; KMR 5 ms clock leaks 0.012 %; shallow 0.5 % coast change
  leaks 0.11 % into EastN_5-15 P (shallow can fake deep, not hide it). Minimum detectable block step 0.035-0.07 %.
  F-test blocks vs station-only: F=1.54 (k=96) / 1.85 (k_eff=80) on 11829 dof.
- Epoch-averaged station terms: KCT S +11.3 ms at 2024 M7.0 (placebo null95 6.6 ms), P -1.1 ms.
- Direct pair-residual check at all 56 stations (source-corrected residuals srcres from per-pair 4-param fit; data/sci/repeater_4d/straddle_steps.csv,
  straddle_placebo.csv; figure figures/repeater_station_steps.png, scripts/fig_repeater_station_steps.py): BK.PETL P and S both rise ~+8-10 ms gradually
  during 2023-early 2024 (P ~ S in ms -> timing/clock-like, not velocity).
- FINDING (candidate): transient S slowdown after the 2024-12-05 M7.0 at onshore stations around Cape Mendocino/Petrolia (KCT +14.5, KSM +9.3, KPR +8.8,
  PETL +7.8, WLKR +7.5, RBOW +5.8 ms S; P mostly ~0, KCT P +4.6) in the first 30 d, decaying to ~+4 ms at 50-90 d and ~0 by ~200 d.
  Mean S jump over 24 stations 2.43 ms vs placebo (40 random dates) mean 0.04, sd 0.51, max 0.99. Same stations (KCT, KPR, RBOW, KMPB) +3.5-6 ms S after
  the 2021-12-20 M6.2, but network mean there (0.23 ms) is within placebo.
  Caveats: only 6 families active in first 30 d after M7.0; cluster chosen after looking (selection bias); pre-quake running-median excursions reach -4.5 ms;
  source effects of early post-mainshock repeaters not excluded.
  Rough size: ~10 ms S in top ~0.5-1 km -> dlnVs ~1-3 %, S >> P (crack/fluid-type shallow damage + healing).
  Figure figures/repeater_postseismic_S.png (scripts/fig_repeater_postseismic_S.py). Epoch-based 4-D cannot see this (averages over ~2-yr epochs).

## 2026-11-28 — Inter-station 0.1-2 Hz archive COMPLETE: 2884/2884 days, 26 GB (ccf_none). 22 sites (2019-01) -> 44 (2026-11).
- 2025-03-29/30: NCEDC archive has corrupt Steim2 records for PB B045/B046/B047/B049 -> new status 'corrupt' (not retried; sci_noise_is.py
  catches InternalMSEEDError); those two days done without the 4 boreholes.
- Clock solve over 2019-2026 started: 20-day windows, mode 'all', <= 40 km, +20 ms injection at KCPB -> data/sci/noise_is/clock_full/, log logs/noise_is_clock_full.log.
- CLOCK SOLVE 2019-2026 (20-day, ALL bands/comps, 293 pairs <= 40 km): many real timing problems found (figures/noise_is_clock_full_stations.png,
  per-window median gauge): B046 drift to -6 s during 2020, reset early 2021 (= the known B046 problem, found blind); KPR -200..-300 ms
  2019-2020 then back to 0 mid-2020; KLR clean -210 ms step mid-2026; KBN smooth -1.2 .. +2.3 s excursion 2025-26; BRIC 2022-23 seconds
  excursion; DMOR 2022-23 erratic seconds; KMR ERRATIC +-seconds from 2025-11 to 2026-10 (matters for LFE products using KMR late 2025-26:
  check!); KBS/KKP erratic throughout (short-period); KCR ~-150 ms 2024-25; KMPB within +-10 ms (good).
- Per-window network solve is INCONSISTENT when pairs come and go (each pair's delta is vs its own reference span): injected +20 ms at
  KCPB recovered only ~8 ms at network level while pair level gave ~17 ms. Fix: joint all-window solve delta_ab(w) = c_b(w) - c_a(w) + o_ab
  (scripts/sci_noise_is_clock_clean.py), flags |c| > 30 ms / isolated jumps, 3 passes.

## 2026-11-28 — Repeater family 151 deep-dive + coda-wave interferometry of co-located pairs (user driving)
- User took the driver's seat; terminology: "random-date null test" not "placebo".
- Family view: figures/repeater_family_timeline_fixed_95.png (scripts/fig_repeater_family_timeline.py), figures/repeater_families_regions.png. 448 fixed_95 families, 286 are 2-event; offshore families mostly start after 2024 M7.0 (55/93); ~100 Cape families span 2008-2026.
- Family 151 (16 ev 2008-2020, 40.29N 124.49W, 20.7 km; merges with family 234 at 90 % -> 29 ev 2008-2024): fig_family_waveforms.py; fig_family_moveout.py (35 stations, azimuth 22-131 deg only); fig_family_corrected.py (origin correction); fig_p_align_s_check.py.
  Pair 2014-12-29 vs 2020-12-29: catalog origin difference ~-125 ms; S ~30 ms early at eastern stations, +11 KCT -> explained by ~290 m eastward source offset (small M1.8-2.1 events = neighbouring patch). KCO -24 ms P = station problem (drifts since 2017). PETL P=S +10 ms step early 2024 = timing problem, not precursor.
- fig_before_quakes.py + fig_path_changes.py: no precursory change at ~1-2 ms; path dt/T across quakes same as quiet control (~0.01-0.02 %).
- Fable idea session: combine direct P, S-P and coda. Late coda forgets source offset (pair 2330/4227 coda delay returns to origin-time difference by S+25-45 s, +3+-4 ms); coda CC loss gives separation (~220-300 m) independent of model. Figures figures/coda_lapse_pairs.png, joint_direct_coda_fit.png.
  Lesson: our "late coda >= S+8-10 s" is not late enough for separated pairs; separated pairs confound source-fade with dv/v -> use co-located pairs (<50 m).
- New scripts/sci_repeater_coda_joint.py (Fable-reviewed; fixes: sh rounding double count; dv/v from coda-only slope tl>=8 s with per-station intercepts, joint fit kept as check with free coda step; per-station fit with own intercept; record-end 2 s trim).
  Data data/sci/repeater_coda/ (srcfit_pairs.csv = per-pair direct-wave source fit from exploratory step; windows.parquet 3.2 M windows; pairs_fit.parquet; station_fit.parquet); log logs/repeater_coda_joint.log; figure figures/repeater_coda_joint.png (scripts/fig_repeater_coda_joint.py). 853 co-located pairs (<50 m), 2-4 Hz.
- RESULT (dv/v %, + = faster, median +- error of median): quiet controls before 2024 M7.0 +0.0053+-0.0013 (method baseline); across 2010 +0.0065+-0.0037, 2014 +0.0042+-0.0022, 2019 +0.0042+-0.0021, 2021 +0.0084+-0.0059, 2022 -0.0009+-0.0124 (all = baseline, no change); across 2024 M7.0 -0.0200+-0.0034 (~0.025 % drop vs baseline, ~7 sigma).
  Recovery: controls starting 0-30 d after M7.0 +0.023 %, 30-90 d +0.012, 90-365 d +0.007, >1 yr -0.003; 2024-spanning pairs drop shrinks with later-event delay (30-180 d -0.023, 180-400 d -0.021, 400-800 d -0.010).
  Per-station drop across M7.0 at nearly all stations (-0.01 to -0.1 %), smallest at Cape stations; per-station values noisy and baseline includes post-M7.0 healing controls -> to refine.
  Coda (volume) sees a region-wide co-seismic slowdown + ~1 yr healing that direct-wave blocks (detection ~0.05 %) could not.

## 2026-11-28 — Continuous dv/v(t) from repeat pairs (first look)
- User asked for continuous change over time across paths, not quake bins.
- Method: each co-located pair (i,j) at station s gives d = v_s(tj) − v_s(ti) (coda ≥ 8 s after S, 2–4 Hz, from data/sci/repeater_coda/). Solve v(t) on 3-month nodes with linear interpolation, plus a constant per-pair bias term (fitted +0.006%, unexplained), random-walk smoothing (0.008%/node, chosen by 5-fold cross-validation), a data noise floor (0.015% network, 0.03% station, because the jackknife sd is about 5× too small) and Huber robust weights. Gauge: mean over 2010–2023 = 0. Errors come from a 200× bootstrap over pairs. Null = random-sign null test (pair signs flipped at random, which keeps the sampling but removes any time signal).
- Script: scripts/sci_continuous_dvv_firstlook.py (scratch copy). Figure: figures/continuous_dvv_firstlook.png.
- Result:
  - Network curve is flat within the null from 2010 to late 2024.
  - It drops about 0.03% at the 2024 M7.0, then partly recovers to about −0.015% by 2026.
  - There is a small drop at the 2010 M6.5 (about −0.01%, at the edge of the null).
- Per station:
  - 2024 drop at most stations, strongest in the south (HALS, B934, JEWT, KCPC) and at the Cape (KBU, B049, PETL).
  - KHMB in the north does not drop.
  - In 2010 the northern stations (KHMB, JCC, KCR, KMR, KIP) drop.
  - KBU, B049 and KHBB slow from about 2021–2022, which matches the 2021 M6.2 and 2022 M6.4, but coverage there is thinnest (about 10 pairs).
- Caveat: each station curve mixes families at different locations. Not yet Fable-reviewed; exploratory.

## 2026-11-28 — Per-path dv/v(t) (path = repeat family fixed_90 → one station), first look
- Script: scripts/sci_paths_dvv_firstlook.py.
- Method: unknown v at each event of the family. Data are pair coda dv/v (2–4 Hz, ≥ 8 s after S) minus the +0.0062% pair bias. Random-walk smoothing 0.008%/√quarter, noise floor 0.03%, Huber weights. Gauge: mean of pre-2024 events = 0. Bootstrap over pairs.
- Figures:
  - figures/paths_fam259_firstlook.png: family 259, 37 events, 40.29N 124.51W, 20 km; one panel per station.
  - figures/paths_2024_map_firstlook.png: 2024 step per path drawn as source–station lines.
- Counts: 541 paths with ≥ 5 events (45 families); 115 have a usable 2024 step (17 families).
- Result:
  - 2024 step: 77% of paths are slower; median −0.007% (IQR −0.011 to 0.000).
  - 41 paths have |step| > 2 sd, nearly all slower, mostly paths going east and SE from the Cape.
  - Family 259 paths are mostly flat at ±0.01%. JCC, KCR and KMR slow by about 0.012%.
  - Some paths show 2010–2014 dips (B049, KFP, KHMB) or a step down around 2014–2016 (B933, KSM). These are not yet tested.
- Limits:
  1. Pairs per path ≈ events − 1. Only co-located pairs (< 50 m), which do not span more than one quake, were measured, so the pair graph is a chain with no redundancy. Flat lines across gaps come from the smoothing.
  2. All big families sit near 40.29N, so the paths fan east from one small source area. Spatial coverage is a fan, not a grid.
- Next: measure all within-family pairs (incl. > 50 m with source correction, and pairs spanning more than one quake) for redundancy.
- JOINT CLOCK SOLVE (fixed: flags seeded from per-window solves, flagged vs station median): 418/4511 station-windows flagged (9 %);
  clean station clock scatter median 5.5 ms, p90 9.1; +20 ms injection at KCPB recovered 16.6 ms (pair-level ~17; ~85 % recovery from
  reference mixing); step-test noise 4.0 ms. figures/noise_is_clock_joint.png, data/sci/noise_is/clock_full/{clock_joint_real.csv, clock_flags.csv}.
  Flagged: PETL clean +55..60 ms offset from late 2023 (digitiser/FIR metadata?); KBS, KKP unsolvable (erratic); KCR, KBN, KFP, KIP, KSM
  (short-period) episodes; B046 2019-2021 drift (known); KPR -190 ms 2019-20; BRIC 2022-23; DMOR 2022-23; KMR from 2025-08: pair fits
  fail (16 -> 1-2 pairs) + seconds-scale erratic clock => KMR DATA bad from ~2025-08 (not only timing); KLR -230 ms 2026; RBOW 2025-10/11.
  ~30 stations clean throughout (all PB boreholes except B046, B93x, KMPB, KCT, KHBB, new BK).
- Per-pair files assembled: /data/wsd02/maleen_data/MTJ_IS/pairs/ (941 pairs).
- dv/v script scripts/sci_noise_is_dvv.py v2 after Fable review (fixes: clock masks 'big' for both-sides / any flag for one-sided,
  absent clock windows of solved sites = bad, flagged with < 3 pairs = bad; unit energy per day/band; split-half coherence + per-block cc;
  REF_END 2024-10-05; t1 = d/1 km/s for >= 0.5 Hz; grid-edge NaN). Output /data/wsd02/maleen_data/MTJ_IS/dvv_v2/. Smoke test: 60-day
  series wander ~+-0.1 %; M7 drop visible ~-0.06..-0.1 % on B045_B047 and KCPB_KMPB (ZZ and TT). Full run started (10 workers, ~30 min).
- Network stage scripts/sci_noise_is_net.py written (per-event frozen coherence from pre-event blocks, placebos incl. seasonal,
  injection detection limits, back-fit series, subsets all/le25/const/noSP); under Fable review.
- Network script fixed after Fable review (2019 M5.6 weakly frozen with 1-2 pre blocks; coh_series = block median for all; weights
  capped at p90 + n_eff; 'const' = >= 80 % overall and >= 50 % every year; unweighted median step; seasonal robust + step_minus_seas +
  n_eff_seas; claim rule (ZZ+TT, caus, acaus, ZZ, TT all < 5th placebo pct) -> claims.csv; CCMIN 0.5/0.7 sensitivity; det90 = lower
  bound). Trial on ~270/941 pairs (preliminary): 0.1-1 Hz ZZ+TT steps M7 -0.11 % (z -14, claimed all W), Ferndale -0.04 % (z -5..-6,
  claimed), Petrolia -0.02 % (z -2..-3, claimed W=30 only), 2019 M5.6 none; 0.5-1 Hz M7 -0.155 %; det90 ~0.03-0.05 %.


## 2026-11-28 — All within-family pairs → per-path dv/v(t) (Fable plan + code reviewed)

**Code changes** to scripts/sci_repeater_coda_joint.py:
- `--sepmax` and `--keep-multi` (allow pairs that span more than one quake) and `--swap` (symmetry test).
- Coda starts 8/15/25 s after S.
- Optional per-station decaying source-leak term (tau 5/10 s).
- Per-station robust fits with a 'var' column.

**Production run:** sepmax 300 with keep-multi, 4138 pairs, 13.9 M windows. Output in data/sci/repeater_coda_all/; log logs/repeater_coda_all.log. About 20 min on 12 procs.

**Symmetry test (100 pairs, i/j swapped):** d_ij + d_ji = 0.0000 +/- 0.0001%, so the measurement is symmetric.

**The old +0.006% "pair bias":**
- It is not a measurement artefact.
- Fable found it is mostly real post-quake recovery (controls starting 0-10 d after a quake give +0.03%).
- Loop closure is about 0, so it is not a constant per-pair term.
- Decision: no bias term in the inversions any more.

**Separation check** (scripts/sci_coda_sepdiag.py, figures/coda_sepdiag.png). Quiet-period controls (no quake spanned, first event > 1 yr after any quake, dt < 2 yr), 2-4 Hz coda8:

| Separation | Bias (%) | Scatter (%) |
|---|---|---|
| < 50 m | +0.004 | 0.02 |
| 50-100 m | -0.004 | 0.04 |
| 100-150 m | -0.005 | 0.07 |
| 200-300 m | -0.029 | 0.15 |

- Loop-closure scatter grows similarly with separation.
- The decaying-term variants don't reduce the scatter at 2-4 Hz.
- Decision: pairs < 100 m, coda8; the noise floor grows with separation (x1 below 50 m, x1.8 at 75 m, x3.2 at 125 m).

**Per-path inversion** (scripts/sci_paths_dvv_allpairs.py). No bias term; errors from a delete-20%-of-events jackknife. Figures: figures/paths_fam259_c8_sep100.png and figures/paths_2024_map_c8_sep100.png.
- c8 < 100 m: 912 paths, 75 families, median 10 pairs per path (was a chain before). The 2024 step is measured on 210 paths: median -0.009%, 76% slower, 87 paths beyond 2 sd (78 of them slower).
- Robustness:
  - c8 < 50 m gives -0.0098% (77% slower).
  - c15 < 150 m gives -0.0058% (65% slower).
- Family 259 paths east and SE (B932, B934, B935, B045, B047, KMR, JCC, KMPB, BRIC) slow by about 0.02-0.04% between the 2021-12-15 event and the 2023-06-30 event.
  - That gap contains both the 2021-12-20 M6.2 and the 2022-12-20 M6.4, so we can't yet tell a gradual decline from a coseismic step.
  - From 2023-06 to 2024-10, before the M7.0, there's a further small drop of about 0.01%, within the errors.
  - Then there's a further drop after the M7.0, and partial recovery by 2026 on some paths.
- Other patterns:
  - B045 speeds up by about +0.05% over 2009-2021 (a slow trend).
  - KFP slows over 2009-2014.
  - These are not yet tested.

## 2026-11-28 Inter-station 0.1-2 Hz noise dv/v: final network results, spatial pattern, comparison
- Final network run (941 pairs; scripts/sci_noise_is_net.py; data/sci/noise_is/{steps,claims,summary}.csv/txt; figures/noise_is_{series,steps}.png). 30-day steps, ZZ+TT, all pairs: M7 0.1-0.3/0.1-1/0.3-0.6/0.5-1/1-2 Hz = -0.070/-0.072/-0.077/-0.100/-0.138 % (z -3.8/-10.7/-15.2/-12.7/-13.3); Ferndale -0.040/-0.047/-0.049/-0.078/-0.104 (z -1.9/-6.8/-8.3/-10.2/-8.9); Petrolia -0.010/-0.023/-0.034/-0.042/-0.070 (z -0.7/-4.0/-5.6/-5.6/-5.6); 2019 M5.6 none. Detection limits ~0.02-0.04 %. Drop grows with frequency => shallow. Supersedes the partial-data trial (M7 -0.11 %).
- Per-pair steps: scripts/sci_noise_is_pairsteps.py -> data/sci/noise_is/{pair_steps,station_terms}.csv; figure script scripts/sci_noise_is_pairsteps_fig.py -> figures/noise_is_pairsteps_{M7_2024,Ferndale_2022}.png. M7 0.1-1 Hz: 84 % of 397 pairs negative, 85 with z<-3 vs 6 with z>+3.
- SPATIAL: M7 drop largest for pairs near the coast/epicentre (~-0.16 % at 60 km midpoint distance) decaying to ~-0.03 % at 140 km, all bands. Near(<90 km) minus far(>120 km) median step: 0.1-1 Hz -0.090 % (z -8.8 vs 834 random dates, -8.1 vs 140 same-season dates), 0.3-0.6 -0.093 (z -6.9/-7.3), 0.5-1 -0.128 (z -9.0/-8.5); no random date as negative. Ferndale (<40 vs >70 km): 0.5-1 Hz -0.051 (z -3.6, seasonal -3.0), 0.1-1 -0.030 (z -2.6/-2.0), 0.3-0.6 ~0. Consistent with shaking-induced shallow damage decaying with distance (test script in session scratchpad dist_null.py).
- Comparison, M7 30-day network medians: single-station SC 0.1-0.3/0.3-0.6/0.5-1/1-3/3-5 Hz -0.087/-0.165/-0.147/-0.121/-0.196 (SC 0.1-1 Hz -0.31 = microseism artefact); long-period inter-station 0.05-0.1/0.1-0.2/0.2-0.3 Hz -0.059 (n.s.)/-0.045/-0.039. All same sign; SC ~2x IS at 0.3-1 Hz (SC samples the station's own top layer, IS averages over paths). Station level: IS station terms vs SC per-station step r 0.35/0.35/-0.36 (0.1-0.3/0.3-0.6/0.5-1 Hz, n 18-19): weak, SC per-station noise 0.1-0.17 %.
- Depth kernels for these bands: scripts/sci_noise_is_kernels.py (reuses sci_noise_lp_kernels; outputs data/sci/noise_is/kernels/). NB a first driver version would have redirected outputs into data/sci/noise_lp/ (shared module globals); killed before writing, LP files verified unchanged (06:52 Nov 25 timestamps).


## 2026-11-28: Sudden vs gradual change, Cape-area families combined (first look, not Fable-reviewed)
- **Scripts:** scripts/sci_steps_vs_gradual.py and scripts/fig_steps_vs_gradual.py. **Figure:** figures/steps_vs_gradual.png.
- **Outputs:** data/sci/repeater_coda_all/steps.parquet, steps_null.parquet, steps_bg.npz.
- **Data:** per station, all Cape-area families (fixed_90 median 40.15-40.45N, 124.75-124.05W; 257 families), pairs < 100 m, 2-4 Hz coda8. 35 stations, 15282 station-pair values.
- **Model:** d_ij = b(tj) - b(ti) + sum_q s_q [H(tj - tq) - H(ti - tq)].
  - b is a smooth background on monthly nodes (random walk 0.008%/sqrt(quarter)).
  - s_q is a free step at each of the 6 big quakes.
  - Huber weights; separation-dependent noise floor; errors from a delete-20%-of-events jackknife.
- **Random-date null test:** an extra step at a random date (> 120 d from real quakes), 60 dates per station. Per-station 95% range -0.036 .. +0.035%; the null network median spans about -0.004 .. +0.010%.
- **Results** (median step over stations with >= 5 straddling pairs):

| Quake | Median step (%) | Stations | Slower | > 2 sd | vs null |
|---|---|---|---|---|---|
| 2010 M6.5 | -0.0085 +- 0.0016 | 20 | 85% | | just outside |
| 2014 M6.8 | -0.0093 +- 0.0018 | 21 | 81% | | just outside |
| 2019 M5.6 | -0.0006 | | | | none |
| 2021 M6.2 | -0.0009 +- 0.0020 | | | | none |
| 2022 M6.4 | -0.0143 +- 0.0043 | 26 | 81% | 3 slower | outside |
| 2024 M7.0 | -0.0361 +- 0.0078 | 33 | 79% | 17, all slower | outside |

- **2024 M7.0 pattern:** significant at the stations east and SE of the Cape and to the south (HALS, JEWT, B934, KIP, KHMB, JCC, KMR, ...).
- **Answer to "when did the family-259 paths slow 2021-2023":** it is a sudden step at the Dec 2022 M6.4 Ferndale quake, not at the Dec 2021 M6.2.
- **Background (gradual part):** mostly speeds up between quakes (recovery). There is no widespread gradual slowdown before the 2024 M7.0.
- **Caveat:** steps and background trade off partly; the step-only random-date null is the check.
- 2026-11-28 DEPTH PUSH (user: "pushing our observations at different depths is very important"). Plan data/sci/noise_is/DEPTH_PLAN.md; Fable plan review: 10 must-fixes (lateral dilution vs depth, matched pair sets, TT coda not pure Love, covariance + kernel discrepancy, fine-grid/LVZ kernels, omega^2 P band weights, lapse-time ambiguity, seasonal, recovery W, deep limits weak) + levers (seasonal cycle as empirical kernel, deep-only exclusion, ZR/RR). Ballistic antisymmetric dv/v is clock-immune but NOT directivity-immune (bias ~0.1-1 % at 0.2 Hz): consistency check only, >=0.3 Hz.
  - Kernels: scripts/sci_noise_is_kernels2.py -> data/sci/noise_is/kernels/perfreq_{none,ref,soft,stiff,thin}.npz (24 freqs 0.1-2.5 Hz, 0.05-km cells in top 3 km; Furlong regional + LVZ variants of sci_dvv_depth2_kernels). Furlong alone has Vs 2.6 km/s at the surface (no soft layer). (Superseded the coarse 1-km scripts/sci_noise_is_kernels.py run, killed.)
  - Band weights (omega^2 x coda power, Tukey-tapered per side): scripts/sci_noise_is_bandweights.py -> kernels/band_weights.csv; effective f 0.23/0.48/0.75/1.35 Hz for 0.1-0.3/0.3-0.6/0.5-1/1-2 (first version with a rectangular mask leaked to 1.6 Hz; fixed).
  - Seasonal cycle: scripts/sci_noise_is_seasonal_ratio.py -> data/sci/noise_is/seasonal_ratio.csv. Inter-station annual amplitude tiny (0.006-0.025 %); 0.3-2 Hz peak ~day 265-277 (end of dry season = hydrology), 0.1-0.3 Hz peak ~day 205 (July; likely noise-source seasonality, not a hydrology reference). M7/annual ratio 0.3-0.6/0.5-1/1-2 Hz = -11.6/-8.6/-6.3 (all pairs), -16/-10/-6.3 (<=25 km): M7 relatively stronger toward low frequency than hydrology => deeper than the seasonal change (kernel-free).
  - Matched pairs: on <=25 km pairs the M7 30-day step is ~flat with frequency (ZZ -0.111/-0.095/-0.103/-0.115, TT -0.122/-0.151/-0.179/-0.167 %); coastal (<90 km from M7) TT up to -0.24 % at 1-2 Hz. The all-pairs frequency trend (-0.07 -> -0.14) is partly pair geography. TT > ZZ at the M7 in every band.
  - Joint depth fit: scripts/sci_noise_is_depthfit2.py -> kernels/{depthfit2_obs,depthfit2}.csv; figure scripts/sci_noise_is_depthfit2_fig.py -> figures/noise_is_depth.png. Ensemble 5 velocity x f_Love {0.5,0.75,1} x body fraction {0,0.2,0.4}; covariance from simultaneous random dates (or same-season); 25 % kernel discrepancy; envelope dchi2.
    Petrolia & Ferndale: best uniform-from-surface H ~0.75-1 km; deep-only (>=3 km) rejected dchi2 7-24 (W30/W60). M7: best H ~3-7 km; top <=1 km disfavoured dchi2 4-11 (<=25 km and coastal sets, all W, both nulls) but only 0.3-1.6 on all pairs (3 bands); deep-only >=3 km dchi2 4-10, >=10 km only 1-4 (crude body kernel lets flat spectra fit; LFE paths exclude -0.5 % at 10-30 km). Bottom of the M7 change not bounded by noise.
    CAVEAT: lateral footprint not modelled - M7 damage offshore/near rupture could reach the wide low-frequency coda footprint and mimic depth (Petrolia/Ferndale epicentres near the coast). Fable code review of these scripts running.


## 2026-11-28 - CORRECTION after Fable review: sudden vs gradual steps
Corrects the previous entry, "Sudden vs gradual change, Cape-area families combined".

**Fable verdict:** partly supported. Fixes applied in scripts/sci_steps_vs_gradual.py and scripts/fig_steps_vs_gradual.py; figure figures/steps_vs_gradual.png regenerated.

- **Fixes:**
  - **Null:** a network-level random-date null test (same date at all stations, 300 dates). The old per-station pooled null was about 2x too narrow.
  - **Pair filter:** a station's step counts only with >= 5 EXCLUSIVE pairs, i.e. pairs spanning only that quake. Previously pairs spanning both 2021 and 2022 counted for each.
  - **Smoothing:** steps reported over smoothing x0.25 / x1 / x4.
  - **Background panel:** masked outside each station's data span.
- **Outputs:** data/sci/repeater_coda_all/steps_srw{0.25,1,4}.parquet, steps_netnull_srw*.parquet, steps_bg_srw*.npz.
- **Network null (x1):** sd 0.0057%, 95% range -0.0092 .. +0.0126.
- **Results** (median step %, range over smoothing, sd from null at x1):

| Quake | Median step (%) | Range over smoothing | Sd from null | Verdict |
|---|---|---|---|---|
| 2024 M7.0 | -0.036 | -0.024 .. -0.048 | -6.6 | robust; 31 stations, 17 individually > 2 sd, all slower |
| 2022 M6.4 | -0.012 | -0.007 .. -0.026 | -2.0 to -2.6 | only 6 stations with exclusive pairs, all slower; fraction of random dates as extreme 0.003-0.01 |
| 2021 M6.2 | -0.001 | | | nothing at any smoothing |
| 2019 M5.6 | | | | nothing |
| 2010 M6.5 | -0.007 .. -0.012 | | -1.2 to -2.0 | marginal, not significant (6 quakes tested) |
| 2014 M6.8 | -0.004 .. -0.021 | | -1.4 to -2.1 | marginal, not significant (6 quakes tested) |

- **Claim 1, reworded:** the family-259 slowdown between its 2021-12 and 2023-06 events fits a step at the 2022 M6.4, not at the 2021 M6.2. Family 259 has no events in the gap, so the attribution comes from other families.
- **Claim 3, now an upper limit:** no precursor is detected. A synthetic recovery test (a -0.03% ramp over 2 yr before 2024) shows slowdowns smaller than about 0.02-0.03% cannot be excluded; there are only about 3 pairs per station between 2022 and 2024.
- **Other Fable points:**
  - A step includes the early post-seismic recovery (days to weeks), so it is not a pure coseismic drop.
  - Pairs straddling no quake still show about +0.004% (86% of stations positive). Unexplained; adding a bias term lowers the background trend by about 1/3 but leaves the steps unchanged.
  - Background and steps trade off, and only their sum is well fixed by the data.
- **Open SHOULDs:** a post-seismic log-recovery term or a drop-first-30-d variant; model-free pair medians.
- 2026-11-28 Fable CODE REVIEW of the depth fit: no indexing/weighting bug, but headlines weaker: (a) deep-only rejection holds only for H1 = 3 km with beta <= 0.4; deep >= 10 km dchi2 M7 1.5-3.3, Ferndale 5.5, Petrolia 1.8-7.8 (beta free => flat spectra fit at any depth) => noise does NOT exclude a change only below 10 km; deep limits must come from LFE/repeaters. (b) M7 "3-7 km" depends on the 25 % kernel term and TT (KERR=0: chi2 16.9/8, best H 2 km; ZZ alone: no depth resolution; TT alone best 3 km, top-1-km dchi2 3.1); no isotropic model gives TT/ZZ ~1.4-1.7. (c) kernel-term iteration not a proper likelihood; (d) same-season median not subtracted (Petrolia deep>=3 12.3 -> 9.6); (e) covariance from ~10-40 effective dates; (f) amplitudes member-dependent; (g) random dates include M7 recovery.
  - LATERAL FOOTPRINT confound confirmed: low-frequency coda windows (30-90 s) average 2-4x larger areas than 1-2 Hz (18-38 s). M7 per-pair: 1-2 Hz step falls 3-15x from near-coast (59-79 km) to far (>100 km) pairs, 0.1-0.3 Hz barely falls => far pairs see the coastal change only at low frequency and flatten the pooled spectrum. Local changes (Petrolia/Ferndale) are diluted more at low frequency, mimicking "shallow". So the M7-vs-smaller-quake depth contrast is NOT established.
  - Test scripts/sci_noise_is_lapse_footprint.py -> data/sci/noise_is/lapse_footprint.csv (per-pair step ~ log lapse + log epicentral distance, W30): M7 distance slope +0.10..+0.16 %/ln-unit (dominant), lapse slope +0.02..+0.10 (modest dilution). At 30 s lapse & 80 km: M7 ZZ -0.125/-0.120/-0.142/-0.128 (0.23/0.48/0.75/1.35 Hz, flat; 0.1-0.3 extrapolated from 60-110 s), TT -0.128/-0.173/-0.192/-0.207 (rising). Petrolia TT -0.04/-0.05/-0.06/-0.05; Ferndale TT -0.10/-0.11/-0.12/(n.s.). Between-band footprint differences (U, scattering) remain uncontrolled.
  - ROBUST: drops strongest where shaking strongest; high-frequency bands (top ~1-2 km) show the largest coastal drops => shallow damage certain. NOT ROBUST: depth extent of the M7 change (1-2 km vs several km) from coda spectra alone. Next decisive test: ballistic (direct-wave) dv/v at >=0.3 Hz (path-only sampling, no footprint) + forward footprint model (klat2 x damage map).

## 2026-11-28

## Recovery after the quakes (first look, not Fable-reviewed)
- **Scripts:** scripts/sci_recovery_after_quakes.py and scripts/fig_recovery_after_quakes.py.
- **Figure:** figures/recovery_after_quakes.png. **Log:** logs/recovery_srw1.log.
- **Outputs:** data/sci/repeater_coda_all/recovery_modelfree.parquet and recovery_srw1.pkl.
- **Data:** Cape-area families, pairs < 100 m, 2-4 Hz coda8, 35 stations.
- **(a) Model-free:** pairs spanning ONLY the 2024 M7.0 (first event before, second after); dv/v vs days after the quake of the second event. Bin medians:

| Days after the M7.0 | dv/v (%) | Pairs |
|---|---|---|
| ~55 | -0.048 | 91 |
| ~120 | -0.031 | 53 |
| ~250 | -0.024 | 278 |
| ~500 | -0.014 | 366 |

  This is a clear log-like healing curve. It is about halved by about 1 yr and not finished after 1.5 yr.
- **(b) Model:** d = background random walk + sum_q A_q [g(tj) - g(ti)], with Snieder et al. (2017) relaxation g (tmin 1 d, tmax from a grid over 30/100/300/1000/3000 d or a permanent step). The tmax values are fitted jointly for 2024, 2022 and the rest. Event jackknife (10 draws).
  - **2024:** best tmax 3000 d in all 10 jackknife draws. A permanent step is strongly rejected (misfit +88) and 1000 d gives +19. With only 1.9 yr of post-quake data this means "longer than about 3 yr"; the upper end is not pinned.
  - **2024 drop size:** the fitted drop at day 1 is +0.063% (slower; jackknife sd of the median 0.026). This is an extrapolation: the first post-quake data are at about 50 d.
  - **Model vs data:** the model curve sits above the model-free medians at 50-500 d, because the background absorbs part of the change. Trust the model-free curve more.
  - **2022 M6.4:** only one model-free bin (~500 d, 74 pairs, -0.002%), so the recovery is not resolved (jackknife tmax spread 30-3000 d).
  - **2010, 2014, 2019, 2021:** the fitted drops (-0.10 to +0.05) are meaningless extrapolations; there are no data in the first weeks.
  - **Per-station 2024 drop map:** inland and east stations look slower and some coastal Cape stations faster, but the values are noisy extrapolations. Not interpreted.


## 2026-11-28 - CORRECTION after Fable review: recovery after the 2024 M7.0

This corrects the previous entry "Recovery after the quakes (first look)".

**Verdicts:**
- **Slowdown after the M7.0:** supported. The random-date null level is +0.005..+0.012%.
- **Healing-curve shape:** weak.
  - The bins hold few events: 5 events at ~55 d and 3 at ~120 d.
  - Event-bootstrap errors are 2-2.5x the pair-level errors.
  - The recovery trend is +0.033 +- 0.011 %/decade pooled and +0.016 +- 0.008 within family+station, i.e. ~2 sigma. Random-date null slopes reach -0.04 +- 0.013.
- **Pre-quake time:** mixing different pre-quake times is NOT the issue. First events >= 2023-06 give the same curve.
- **Healing time:** NOT resolved.
  - In a synthetic recovery test, a true 100 d was recovered as 1000 d.
  - 3000 d is the grid edge.
  - Rejecting a permanent step depends on the background stiffness (held-out misfit +7 at SRW x4).
  - The step rejection is dominated by 6 stations, BK.HALS alone giving 49 of the 140.
- **The "0.06% drop at day 1":** not a valid number. The measured value is -0.048 +- 0.014% at 40-50 d (5 events).
- **2010 / 2014 / 2019 / 2021 fitted drops:** meaningless; do not quote them.

**New figure (model-free only):** figures/recovery_after_quakes.png from scripts/fig_recovery_after_quakes.py, with event-bootstrap errors and pairs/events per bin:

| Days after M7.0 | dv/v (%) | Pairs | Events |
|---|---|---|---|
| 0.2 | -0.009 +- 0.008 | 42 | 2 |
| 6 | -0.036 | 6 | 1 |
| 55 | -0.048 +- 0.015 | | 5 |
| 117 | -0.031 +- 0.013 | | 3 |
| 243 | -0.024 +- 0.006 | | 16 |
| 506 | -0.014 +- 0.005 | | 27 |

**Observation:** the hours-after bin (2 events) is less slowed than the 55 d bin. This could be coda contamination by the aftershock sequence or a delayed drop, but it rests on 2 events only and is not interpreted.

**Open SHOULDs:** choose tmax by held-out events; station jackknife; SRW x0.25/x4 profiles; tmin sensitivity; random-date null curve.

(Addendum: pair counts for the 55/117/243/506 d bins above are 91/53/278/366.)

- 2026-11-28 Literature check: deep dv/v from ambient noise (subagent; PDFs in session scratchpad dl/, not kept)
  - Deep (>5-10 km) claims all follow large events with large signals and rest on period->depth mapping (fundamental-mode coda) or late-coda body-wave arguments; never independently resolved:
    Rivet 2011 GRL (Guerrero 2006 SSE, -0.2% at 11-15 s, 5-20 km); Rivet 2014 GJI (2009-10 SSE, -0.8% at 12-24 s, mid/lower crust, inversion resolves to ~20 km, error 0.1-0.2% per 40 d);
    Froment 2013 GRL (Wenchuan, >0.2% at 12-20 s vs <0.1% at 1-3 s; ~10-20 km); Obermann 2014 JGR (Wenchuan lapse-time RT kernels, late coda -> >20 km, 100-d stacks);
    Wang 2019 JGR (Tohoku, Hi-net tilt 8-50 s, follows viscoelastic/afterslip strain, abstract only); Chaves & Schwartz 2016 Sci Adv (Nicoya, 0.4-0.6% at 3-10 s, 5-15 km).
  - Shallow: Brenguier 2008 (Parkfield, 0.1-0.9 Hz, "deep" from timing only; Weaver 2011 source caveat), Hobiger 2012/2016, Brenguier 2014 (abstract), Gorkha, Kumamoto, tidal.
  - Pitfalls: source seasonality ~0.05% spurious (Zhan 2013); lateral-vs-depth trade-off in lapse time; late coda body waves -> fundamental-mode kernels mis-state deep sensitivity; monsoon/basin loading at 12-20 s.
  - Our 0.05-0.1 Hz deep bound (-0.07 +/- 0.07%, 30 d) is ~2x finer per window than Guerrero; would have detected Guerrero/Wenchuan-size deep changes (0.2-0.8%); near the ~0.05% source-artefact level.
- 2026-11-28 REPEATERS WEST OF THE CAPE / SEARCH REGION (user asked "no repeaters west of the Cape zone?"). The catalog request (ncedc_events.txt, 8000 events, NCSN M>=1.5, per-year counts look complete) covers only 39.8-40.8N, 125.2-123.2W, so the offshore Mendocino fault west of 125.2W (most of the 2024 M7.0 rupture) was never searched. fixed_90 families by longitude: 125.0-125.2W 19 fams/56 ev (20 before M7.0, 7 fams >=2 before; 68% depths fixed at 10 km); 124.75-125.0W 58/181 (32 before, 11 fams); 124.5-124.75W 153/570; 124.05-124.5W 298/1040. West of 124.75W: 77 families, 18 repeating before the M7.0; 19% of western events fall in a family vs 29% east. Map: scripts/fig_repeater_families_west.py -> figures/repeater_families_west.png. Proposed (not started): extend catalog + waveforms to ~127W along the Mendocino fault and rerun the repeater search; pending user choice / Fable plan review.

- 2026-11-28 M7.0 NEW FAMILIES + ALL-QUAKE STEPS (more paths).
  - New-family check (scripts/fig_m7_new_families.py -> figures/m7_new_families.png): 116 fixed_90 families with 0 events before the 2024 M7.0 and >= 2 after, 61 with 1 before. M7.0 zone (W of 124.75W): 47 families, first event median 3.5 d, 23 still repeating after 180 d, 15 after 365 d, 15 done within 30 d; recurrence interval grows ~ time since M7.0; their rate decays like the whole aftershock sequence (~1/t) from ~5 to 500 d; consecutive-event median |dM| 0.10. Comparison: 69 'new' families elsewhere start at median 157 d (normal appearance of new families near catalog end). Cannot yet separate afterslip-driven repeaters from aftershocks; proposed repeater slip histories (not started).
  - User point: Cape box ignores the quakes outside it (2010, 2014, 2020, 2022, 2024), and the old 6-step model omitted 2015-01-28 M5.7 (inside the box) and 2020-03-09 M5.7. Outside-box families (240 fams, 3183 paths, pairs < 100 m) were measured but unused.
  - Plan (scratchpad plan_steps_allquakes.md) -> Fable plan review: conditional GO, 7 required changes (matched random-date null on the reporting stations with the same gate; synthetic recovery test; sums for close quake pairs 2014+2015, 2019+2020, 2021+2022 which trade off; near-vs-far families at the same stations with one shared background; drop the outside-only set; quake list by PGV >= 1 cm/s at >= 20 stations (quake_candidates.csv) with merges: 2010-01 M6.5(+02 M5.9), 2014 M6.8, 2015 M5.7, 2019 M5.6, 2020-03 M5.8(+03-18 M5.2), 2021-12 M6.2+M5.7, 2022-12 M6.4(+2023-01-01 M5.4), 2024 M7.0, min distance to all epicentres; old-vs-new on identical pairs; family jackknife; gate >= 5 exclusive pairs, >= 3 pre and >= 3 post events, >= 2 families). Fable: near15 for 2015/2019 is entirely inside the Cape box (not independent); 2024 first-7-day aftershocks span 125.2-124.4W (reach the Cape).
  - Code: scripts/sci_steps_allquakes.py SET [SRW] [SEPMAX], SET = cape | all | near15 | nearfar. Synthetic test changed: a pure injected step is recovered exactly (unpenalised column), so we inject a GRADUAL -0.03 % ramp over the year before/after each quake: 20-43 % of it appears as a step. Added a conservative null (>= 3 reporting stations per date) because the strict matched null has too few dates for 2024. Primary test declared before running: set all + nearfar 2024 (epicentre 15 km), SRW x1, sep < 100 m.
  - Smoke results (60 null dates; NOT final): Cape 2024 -0.038 % (36 sta, -5.0 sd conservative null); all others within ~1.5 sd; old 6-step vs 8-step identical on same pairs. near15_2024 -0.063 % (10 sta, all slower); nearfar_2024_epi15 near -0.051, far -0.039, diff -0.020 (9/10 slower) but null not testable (~5 dates). Code sent to Fable code review.

- 2026-11-28 ALL-QUAKE STEPS, PRODUCTION (scripts/sci_steps_allquakes.py; figure scripts/fig_steps_allquakes.py -> figures/steps_allquakes.png; log logs/steps_allquakes.log; outputs data/sci/repeater_coda_all/steps8_{summary,families,null,bg}_{SET}_srw{m}_sep{s}.*).
  - Fable code review fixes applied before the run: unique + stratified null dates (one per 30 d); nunique stations per date; two-sided empirical fraction + largest null excursion (z indicative only, neighbouring dates correlated); per-quake family table + network delete-one-family jackknife; random family-label test for near-minus-far; null fits keep the real near/far split; sums skip the split quake; nearfar labels fixed; empty jackknife columns -> NaN.
  - KEY CAVEAT (Fable): stations see the same few pre-quake events per family, so station counts are not independent; family-level values are about half the station medians for 2024.
  - Set all (652 families, SRW x1, sep<100): 2024 M7.0 -0.042 +- 0.014 (family jackknife), 39 sta, outside all 119 null dates (largest 0.018; z -6.4 indicative); family mean -0.016 +- 0.006 (33/43 families slower); model-free -0.021; SRW x0.25..x4: -0.029..-0.064; sep<150: -0.045. 2022-12 -0.016 +- 0.007 (0/119 dates as extreme) but family mean +0.021 +- 0.018 (3/10 slower) and SRW range -0.006..-0.038 -> not robust; sum 2021+2022 -0.018 +- 0.009 (0/119). 2010 -0.012 +- 0.007 (4/119; family mean +0.008) not robust. 2014, 2015, 2019, 2020, 2021: no significant step. Cape set: same picture (2024 -0.038 +- 0.008; old 6-step = 8-step on identical pairs).
  - Synthetic recovery test (gradual -0.03 % over the year before / after): 22-43 % leaks into the step at SRW x1 (up to 74 % at x0.25, <= 16 % at x4); post-quake event median delay 2024 323 d, 2021 4-11 d, 2010/2015 ~1000 d -> steps are net changes over different intervals, not comparable between quakes.
  - Near-source (15 km of epicentres): 2010, 2014, 2022 not measurable; 2015/2019/2021 near sets are inside the Cape box (not independent), no step. 2024 near15: -0.063 +- 0.022 (10 sta) but only 5 families (3 slower), family mean -0.022 +- 0.027; random-date null not testable (14 dates).
  - Near vs far at the same stations, 2024: epicentre 15 km: near -0.051 +- 0.017, far -0.039 +- 0.008, diff -0.020 +- 0.013 (family jackknife, 1.5 sd); random family-label test 0/212 draws as extreme (sep<150: diff -0.023, 2/233) -> suggestive only (5 near families, one pre event each). Aftershock-zone definition (349 near families, 78 % in Cape box): near -0.032, far -0.014 (only 8-9 far families), diff -0.011 +- 0.005; label test frac 0.09 (sep<150: diff -0.015 +- 0.007, frac 0.01). 2015 near/far: no difference.
  - Map: in 2024 inland/southern stations show larger slowdowns than coastal stations near the Cape.

- 2026-11-28 Ballistic (direct-wave) inter-station dv/v for depth: plan data/sci/noise_is/BALLISTIC_PLAN.md (Fable plan review + revisions),
  scripts sci_noise_is_ballistic{_dev,_disp,_recsec,,_net}.py (Fable code review, fixes verified). Output /data/wsd02/maleen_data/MTJ_IS/ballistic/ (941 pairs).
  - Mode check (figures/noise_is_ballistic_recsec_env.png): direct waves 2.1-2.6 km/s; clean to 50-75 km at 0.25-0.63 Hz, only d < ~30 km at
    0.63-1.6 Hz; slow LVZ fundamental modes (ref/stiff variants, U 1-1.6 km/s) NOT seen -> 'none' variant for t_ph; depth fractions similar across variants.
  - Injection (spectral phase shift from top1/top3 profiles): recovered 94-104 % (2 test pairs).
  - Selection frozen on reference metrics (SNR>=8, ampratio<=4, split-half coh>=0.95, |tp-tn|<=1/f1 (0.5/f1 kept 5-35 %), HF d<=30 km).
  - PRECISION GATE FAILED (no event values opened): M7 near-coast (<90 km) W30 network random-date SD 0.065-0.096 % (ZZ 0.4-0.63 0.065, n 34;
    requirement 0.03). W60 near 0.041-0.088; all pairs W30 0.026-0.035 % at 0.25-0.63 Hz (n 94-125) but 0.053-0.067 at >= 0.63 Hz (n 22-34).
    Median per-pair SD 0.15-0.33 %. Awaiting user choice on how to proceed.

- 2026-11-28 Between quakes, first look: figures/between_quakes_firstlook.png (scratch bg_look.py; data steps8_bg_all_srw1_sep100.npz). Per-station background b(t) with each station mean removed; a node counts only with events within 6 months on both sides.
  - Network total (gradual + steps): -0.01 % in 2008-09; recovery after 2010 through 2017; 2017-18 bump +0.01 % (possibly hydrology, untested); flat 2019-24; -0.04 % at the 2024 M7.0, recovering to about -0.01 % by late 2026.

- 2026-11-28 Time-lapse coda map plan -> Fable review NO-GO. Plan (scratchpad plan_timelapse_coda_maps.md): 5 km x quarterly joint inversion with 2-D diffusion kernels.
  - Fable NO-GO reasons: ~1171 family-level independent differences; the 2024 step resolves only ~4-7 spatial parameters; kernels overlap (cosine similarity 0.72-0.93); synthetic recovery of a 20 km patch only 4-31 %; family-correlated error alone makes +-0.05-0.08 % spurious spots; 2-D diffusion is wrong for early coda (lapse/tS ~ 2).
  - Required if ever done: slope kernel of the measured quantity; radiative-transfer / single-scattering kernels with l* fixed and bracketed; 6-12 coarse regions, yearly; 2024 step map only; remove the network-uniform term; competing models with family holdout; per-event nuisance terms; map-level random-date null test; pre-defined mask; 40/80 km checkerboards; extended grid; source-offset leak check.
  - Correction recorded: stations are NOT all east of the sources (azimuths 0-360, 10-90 % range 46-145 deg).
  - Decision with user: do data-space path maps (step 1) and a competing-models test (step 2) instead.

- 2026-11-28 Step 1: data-space path maps (no inversion). scripts/fig_path_maps.py -> figures/path_maps_2024.png, figures/path_maps_between.png. 2-4 Hz, c8, within-family pairs < 100 m. Path = family x station, value = median of its pairs; station/family value = median of path values.
  - 2024 M7.0 exclusive pairs: 1121 rows, 710 paths, 43 families, 44 stations. Path median -0.021 % (IQR 0.060). Station medians: median -0.020 (IQR 0.024); strongest slowing at far S/inland stations KIP -0.085, HALS -0.083, B934 -0.068, KCPC -0.054 (126-145 km from epicentre).
  - Family medians IQR 0.034; families <30 km from epicentre -0.050 (7 fams), 30-60 km -0.019 (31), 60-100 km -0.005 (4); family-distance rank corr +0.31, station-distance -0.07. Removing family medians shrinks path IQR 0.060 -> 0.044, removing station medians -> 0.053; but family medians carry shared-event noise, so this is not evidence of a source term.
  - ShakeMap PGV (data/sci/quake_steps/pgv_at_stations.csv): rank corr station step vs PGV +0.22 over 37 stations (wrong sign for simple shaking damage); the most-slowed stations had PGV 4-7 cm/s.
  - Between quakes (pairs spanning no quake, span >= 0.5 yr, rate = dvv/span): 2010-14 +0.004 %/yr (346 paths), 2015-19 +0.0015 (192), 2022-24 +0.0035 (211), after the M7.0 +0.017 %/yr (1007 paths, 57 fams, 40 stations; recovery at nearly all stations).
  - Step vs recovery: station rank corr between 2024 step and post-quake recovery rate -0.62 (32 stations). Shared post-quake events could fake this, so re-done with NO shared events (step uses post events before cut, recovery uses pairs starting after cut): -0.72/-0.79 (cut 2025-03, 23/11 stations), -0.62/-0.66 (cut 2025-06, 25/19 stations). Stations that slow more recover faster. Scratch check heal.py.
  - Next: step-2 plan (scratchpad plan_where_change_lives.md): LOFO competing models (uniform / station / source region / station+source region / 3x3 coarse path map / PGV model), random-date null, within-family station permutation, synthetic recovery tests; sent to Fable for plan review.

## 2026-11-28 — Long-period inter-station v2: adding BK.HOPS, NC.KHMB, NC.KRP (user: "do it", cheap add-on)
- Why: v1 (39 sites) had very few pre-2019 pairs (2010 deep limit from 1 pair). Goal: more 2010/2014 pairs and a constant-station 2008-2026 trend.
- v1 outputs, figures and original scripts backed up: data/sci/noise_lp_v1_39sites/ (*.bak = original sci_noise_lp.py, sci_noise_lp_download.py).
- Data: HOPS LH 2008-now. KHMB/KRP LH only from 2015-10-28 -> new scripts/sci_noise_lp_download_hh.py: HH 100 sps 2008-01..2015-10-27, decimated 10x10 zero-phase FIR to 1 sps, HH channel codes kept, resp xml re-fetched with LH?,HH?. Validation 2016-06-01 (both exist) through the real loader: HH-decimated vs LH cc 1.0000, amp 1.002-1.003, constant +5.4 ms (all bands, ZNE, both stations) -> negligible (~0.005 % on coda).
- Code changes (Fable review): addsite now includes new-new pairs and rewrites sites.csv; correlate_extra requires --pid-min and refuses to run until all download markers for the added stations exist; extra pass skips days with no added-station data; assemble --pid-min only reads ccf_extra; net: HOPS pairs excluded for the M7 (HOPS epochs 2024-10-17, 2024-11-12 inside the W30/W60 pre-windows); map ylim widened.
- v1 vs v2 comparison = data/sci/noise_lp_v1_39sites (existing pairs' dvv files are not recomputed). Caveats: added paths lie 80-130 km SE (HOPS) or N (KHMB/KRP near Eureka); net stage has no spatial grouping. Downstream consumers of data/sci/noise_lp (sci_dvv_3d_*, sci_dvv_attr_fit, sci_noise_is meta stage) will see v2 if rerun; do not rerun sci_noise_is.py meta (would renumber its pairs).
- Running: LH download (logs/sci_noise_lp_download_v2.log), HH download (logs/sci_noise_lp_download_hh.log, ~2.5 h). Next: addsite -> correlate_extra --pid-min 734 -> assemble --pid-min 734 -> dvv pairs -> net -> figs.
- 2026-11-29 ~00:20 PB LONG-PERIOD GAP WAS OURS: 395 PB station-months (mid-2022..2026, except 2024-11..2025-01) had been marked "skipped" on 2026-11-25 (NCEDC PB LH hang), not missing. NCEDC serves them now (0.5 s/request). Markers moved to /data/wsd02/maleen_data/MTJ_LH/skipped_markers_20261125/; re-download running (logs/sci_noise_lp_download_pb.log). The LP v1 results had no PB coverage at Ferndale/M7 (0.1-0.3 Hz 'all' groups). Single-station, short-period inter-station and LFE datasets were NOT affected (separate downloads; PB near-full 2019-2026).
- Real PB gaps found: B933 2023-2024 not at NCEDC (LFE downloader got it from EarthScope fallback; noise runs have none); B047 mostly down in 2026 (all datasets agree).
- HH add-on (sci_noise_lp_download_hh.py) restarted with HH_START (KHMB 2008-09-25, KRP 2008-06-19: earlier HH sensor is a 1-s CMG-40T-1), integer-second segment alignment, no done-marker on parse failure (Fable review).
- Data-completeness audit started (user: "make sure we are not missing any more stations"): scripts/sci_data_audit.py -> data/sci/data_audit/ (NCEDC availability per station-day vs LP/IS/SC/LFE coverage; EarthScope dataselect probe for PB months missing at NCEDC).

## 2026-11-29 — Step 2: where does the 2024 M7.0 change live? (competing models, leave-one-family-out)
- Scripts: scripts/sci_where_change.py (switches WC_BG=0/1 background correction, WC_CAP=all/post180/short365 lag caps; outputs data/sci/where_change/scores_A{suffix}.parquet, scores_B, terms_real{suffix}.csv, datasets; logs logs/where_change.log (BG on), where_change_nobg.log, _nobg_post180.log, _nobg_short365.log), scripts/sci_step_recovery.py (data/sci/where_change/step_recovery_*.csv), scripts/fig_where_change.py -> figures/where_change_2024.png. Plan: scratchpad plan_where_change_lives.md. Fable plan review GO-with-changes (event-pair nuisance, family holdout, two scoring levels, timing covariate, inner-CV ridge). Fable code review GO-after-fixes (level-B log predictive score, OMP before numpy, synthetic noise scaled by sd, size-matched random-date null, 2025 dates excluded as recovery period, epoch check). Follow-up GO for BG-off.
- Level A = within-event-pair station contrasts scored on left-out families; models A1 station terms, A2 PGV, A3 borehole, A4 seasonal amplitude, A5 station + 3x3 path cells, A6 path cells, A7 PGV+bh+seas. Level B = family means vs timing/source region (low power).
- IMPORTANT ARTIFACT: the background correction (b(t) from steps8_bg_all, fitted with all families) leaks the held-out family: the correction alone gives an A1 gain +0.141 +- 0.012; BG-on station terms have rank corr 0.83 with the correction pattern. BG-on A1 gain +0.258 +- 0.035 is a leaky upper bound. Primary = uncorrected.
- A1 gain vs A0 (uncorrected): all spans +0.046 +- 0.016 (26/43 fams; beats all 15 size-matched random dates; S0 false-pref 0.08); pre & post <= 365 d +0.094 +- 0.026 (14/19 fams, beats 3/3 dates); post <= 180 d +0.150 +- 0.062 (8/11, 1 null date). Gain grows as spans shorten (station contrast decays with post-quake recovery). Without epoch-spanning rows: +0.070 / +0.126.
- Path cells add nothing beyond station terms (A5 vs A1 -0.002..-0.003); PGV, borehole, seasonal amplitude not preferred on their own. Synthetic recovery tests: S1 station signal recovered 1.00, S4 path cells -> A5>A1 1.00, S2/S3/S5 no false station/path preference.
- Level B: no source-region or timing dependence detected in any version (low power; not evidence of absence).
- Station terms (uncorrected, <= 365 d; relative to other stations seeing the same event pair): coast median +0.016 %, inland N +0.006, inland S -0.012; most negative HALS -0.049, KCPC -0.035, B934 -0.028. Rank corr with ShakeMap PGV +0.66 (stations that shook MORE slowed LESS), opposite to shallow shaking damage; PGV and distance are confounded (rank -0.83), so this could also be a distance/sampling effect. Rank corr short vs all spans 0.88.
- Step vs recovery (no shared events, cut 2025-06-01, nmin 5): r -0.66 (19 stations); family-block bootstrap 95 % [-0.74, +0.24] (frac >= 0 0.13); station permutation p 0.0015; leave-one-station-out -0.72..-0.60; sensitivity -0.13..-0.79; without epoch-spanning rows -0.79 (11 sta); random-date null untestable (1 date); replication at 2021/2022 impossible (no data). Verdict: suggestive, not established. Step pattern does not repeat at 2021/2022 (+0.10..+0.25) and is not seasonal (-0.08).
- Instrument epochs: new channel epochs KCPC 2023-06/2024-05, HALS 2023-09 (real sensor swap CMG-3T->MBB-2, but all HALS pre events are after it), JEWT 2023-08/2024-02 (metadata only). KCPC large step is suspect (rests on pre-epoch pairs).
- Land repeaters (user asked; already covered 2026-11-27, pairs by region): 235 of 652 fixed_90 families are onshore but 128 are bursts within 30 d; only 16 have >= 3 events over >= 2 yr (offshore 135); 2556 of 3264 onshore events are in no family; only 5 onshore families reach the 2024 exclusive data (100 of 1121 rows). Options not started: M >= 1.0 catalog, land-station weighting, separation < 150 m for land families.
- 2026-11-29 ~01:20 DATA AUDIT RESULTS (scripts/sci_data_audit.py, sci_data_audit_bb.py; data/sci/data_audit/summary.txt, summary_bb.txt, gaps_by_station.csv, lp_bb_missing.csv, earthscope_probe*.csv). Station-days held at NCEDC (>= 12 h, Z) but missing in ours: single-station SC 5/87,933 (0.01 %), short-period inter-station IS 11/94,258 (0.01 %, counting 'ok_z_only' vertical-only SP stations), LFE windows 233/146,408 (0.16 %; B047 2019-22 47 d, scattered NC SP). => SC, IS, LFE complete w.r.t. NCEDC.
  LONG-PERIOD RUN WAS MISSING BROADBAND HH FOR KEY v1 STATIONS: NC stations got LH channels only on 2015-10-27..29 (KMR 2025-09-17) but recorded broadband HH since 2008: KMR STS-2 2008-01..2025-09 (above the LFEs), KCPB/KMPB/KCT CMG-3ESPC 2008-04..2015-10, KHBB 2008-09..2015-10 (CMG-40T-1 1-s sensors before these dates, excluded). Added to sci_noise_lp_download_hh.py (STATIONS/HH_START); HH download restarted (22,545 station-days, logs/sci_noise_lp_download_hh.log). This is why v1 had ~1 broadband pair before 2013.
  PB days missing in ours AND not at NCEDC: EarthScope dataselect probe (1 sample/month) finds data in 318 of 476 such station-months (2009 nearly complete for all PB; B933 2023-24 12/12; scattered 2019-2026 months). Not yet fetched (affects LP 2009 PB, and SC/IS PB gaps 104-858 d/station).
  PB B045 LH: NCEDC month requests return 160-200 MB (~30 min each) vs 9 MB as day requests -> PERDAY = {PB.B045} in sci_noise_lp_download.py; no done-marker if any day request fails.
  Processing consequence: v1 stations gain days (HH 2008-2015, PB 2022-2026) -> plan a full LP recompute (ccf/ -> backup, correlate all days, assemble, dvv all pairs) instead of the correlate_extra patch path; needs Fable review before running.

## 2026-11-29 — Continuous curves (A), coda depth lever (B), repeaters as creepmeters (C) — Fable plan + code reviewed
- User choices: A+B+C; C over ALL repeaters incl. onshore. History: USGS ComCat M>=5 1970-2008 shows the onshore Petrolia/Honeydew sequence: 1990-01 M5.4 (4 km), 1991-08-17 Honeydew M6.0 (8 km), 1992-03-08 M5.3 (9 km), 1992-04-25 M7.2 (40.335N 124.229W, 10 km), then 1992-04-26 M6.45 and M6.57 offshore (18-22 km) (data/sci/continuous_creep/comcat_m5_1970_2008.csv, comcat_1992_first7d.csv). User: ambient-noise work is done by another agent, do not do it here. User wants fault maps to link creep to faults (C9, pending: their map location unknown; options USGS Qfaults + McCrory 2012 interface + Slab2, focal mechanisms, DD catalog). Next step D (later): compare creep episodes with other interferometry methods (not ambient noise).
- Plan (scratchpad plan_continuous_and_creep.md). Fable plan review: GO-with-changes; A3 NO-GO as written (shallow-vs-deep across 2024 reduces to family 320 vs 259); B only descriptive; C changes for completeness, edge censoring, burst null. Region Mc (maxcurv+0.2), 2008-18/2019-26: W 2.8/3.6, Cape offshore 2.7/2.2, Petrolia 2.0/1.9, E 2.0/1.9.
- C code scripts/sci_creep.py (Fable code review GO-after-fixes 1-9, then fix verification A-E applied): uniform cut per region (W 3.6, CapeOff 2.7, Petrolia 2.0, E 2.0) primary; constant-rate renewal synthetic with count- and cut-aware recurrence; ratios normalised by the between-quake level (from 2012, excluding 1 yr after each of 8 quakes); 'between' series removes events within 1 yr after any quake before binning; stars need renewal band + family-bootstrap + nfam >= 10 + between-share >= 0.5; bursts in operational time (binom.sf(k-2,N-1,p), strong < 1e-4, compact 10 km, no M>=4 within 30 km from t0-max(w,30d)); 1992 box from first 13.6 h aftershocks, depth <= 15 km. Variants run (NSYN 200): uniform, epoch, fixed_95, DMMAX 0.5, CUTSHIFT -0.2; logs logs/creep_{uniform,epoch,fixed95,dm05,cutm02}.log; outputs data/sci/continuous_creep/creep_*; figures figures/creep_between_quakes_fixed_90_uniform.png, creep_quakes_map_fixed_90_uniform.png (scripts/fig_creep.py); also _epoch versions.
- C results:
  - CORRECTION: earlier smoke "burst candidates" (Cape offshore 2021-08 at 29 km, 2025-04 at 21 km) were NOT real (aftershocks of a nearby M5.1 / contained an M4.1); corrected to the user. Production: 0 burst candidates in all variants (537-2073 windows).
  - W (M7.0 zone): no between-quake repeats above M3.6 (detection-limited).
  - Between quakes (uniform): Cape offshore (35 fams) low 2016-18 (0.0-0.6, few events), ~2x 2019, 0.3x in 2024 before the M7.0 (significant in uniform, fixed_95, cut-0.2; 0.7 epoch), pre-6-month 0.0; 2026 2.6x (afterslip > 1 yr). Petrolia (29 fams) 2013 2.3x (significant all variants), 0 repeats in 2021 before the Dec 2021 M6.2 (significant). East too sparse.
  - Stacked pre-quake windows ~1.0 (2 yr, 6 mo), <= 1 (30 d): no general acceleration. Exception candidate: Cape offshore before the 2021-12 M6.2: 6 mo 2.6x (p 0.01), 30 d 6.1x (p 0.04), ~1 of 40 tests.
  - Afterslip: 2024 post-30 d 40x Cape offshore, 26x all; post-1 yr 2.6-3x; 2021 post-30 d 14x Cape offshore; Petrolia ~8-9x after 2015 and 2022. 2024 M>=3.5 repeater fraction peaks 0.5 at 10-30 d; cumulative NJ slip ~144 cm by 300 d (absolute uncertain ~x2).
  - 1992 M7.2 box (<= 15 km): 16 families (8 creep) uniform; 8-27 across variants -> parts of the 1992 zone host repeaters today (local aseismic slip); cannot distinguish locked vs smooth creep elsewhere.
- A/B code scripts/sci_continuous_curves.py (Fable code review GO-after-fixes; verification GO after bootstrap relabel fix): monthly nodes + double node at each of the 8 quakes (jump allowed, sd 0.02 %, width 1e-6 yr), increment sd = srw*sqrt(dt/0.25), Huber on increments; CV over SRW with family holdout chose 0.004 (grid edge) for groups; ramp recovery per curve; family-polarity null; all 330 depth relabellings; logs logs/continuous_curves.log, continuous_curves_qnodes0.log (sensitivity, outputs data/sci/continuous_creep/sens_qnodes0/; main copy in main_qnodes1/); figure figures/continuous_curves.png (scripts/fig_continuous.py).
- A results: no pre-quake decline with quake nodes (v(2024-11) -0.003..+0.004 for groups); monthly-only model leaked -0.016..-0.026 into Nov 2024 (artifact, now fixed).
  - M7.0 jump to Mar 2025: inland S -0.048, inland N -0.030, coast -0.016, all -0.028; by Sep 2026 inland S -0.025, inland N -0.012, coast -0.004.
  - Max |v| 2010-2024 0.013-0.025; visible smaller drops 2010 (inland N ~-0.02), 2022; 2017-18 inland bump +0.01-0.02.
  - Ramp recovery groups 0.86-0.94 (2015-19), 0.45-0.74 (2022), 0.75-0.92 (2023-24); many stations < 0.7 in short intervals.
  - A3(ii) deep-minus-shallow 2010-2021: RMS 0.014, (count+1)/330 = 0.97 as large -> no source-depth signal.
  - A3(i) 2024 family 320 (11 km) -0.032 vs 259 (20 km) +0.005, diff -0.029 +- 0.006 BUT 259 has only 2 post events (-0.049 at 202 d, +0.017 at 643 d) -> inconclusive.
- B (descriptive, uncalibrated; seasonal reference unusable -0.49 +- 5.2): 2024 family-median steps on matched rows: c15 -0.0076 vs c8 -0.0174, diff +0.0085 +- 0.0036 (15 % of random dates as extreme, not significant); c25 -0.0098 vs c8 -0.0108 (n.s.); 1-2 Hz -0.047 vs 2-4 Hz -0.016, diff -0.022 +- 0.012 (0.9 % of random dates as extreme). Later coda does not drop more; lower frequency drops more.
- 2026-11-29 ~03:40 LH TIMING CALIBRATION (scripts/sci_noise_lp_lhcal.py -> data/sci/noise_lp/lh_timing_cal.csv, lh_timing_table.csv; 89 LH epochs, 35 non-PB stations, 3 days x 3 bands x ZNE per epoch, test days with LH files on disk). Response-corrected LH vs decimated HH (BH) of the same station/day: constant offsets (all bands, spread <= 1.3 ms) that cluster at -52.7/-51.4, -27.3, -0.5, 0.0, +5.4, +18.1 ms and CHANGE AT METADATA EPOCHS: PETL -52.7 -> -0.5 ms at 2023-07-27 (51 ms step between Ferndale and M7), KHBB -27.3 -> +5.4 at 2019-06-07, JCC/GASB/HOPS 0 -> +18.1 at 2010-06..2011-06, BJES/BRIC/RVIT/DMOR -51.4 -> -52.7 (2024-05), KCPB -27.3 throughout. So v1 LH-only data carry timing steps of 18-51 ms at these dates (up to ~0.03-0.05 % apparent on ~100 s codas if not cancelled two-sided). HH responses agree across stations -> HH = reference. Loader (sci_noise_lp.load_station_day) shifts LH onto HH timing when LP_LHCAL=1; verified: HH vs corrected LH -0.1..+0.1 ms (KCPB, KHBB, KMPB 2016-06-01; PETL 2021-06-01). correlate refuses to run with LP_LHCAL=1 if any LH day lies in an uncalibrated epoch.
- 2026-11-29 ~02:45 SECOND LP GAP TYPE: NCEDC LH archive has multi-year holes while HH/BH exist: KCT and KMPB 2020-04..2025 (none on disk), KZE (no LH at all; HH 2026), Nov-Dec 2015 for NC stations, scattered days. scripts/sci_noise_lp_fill_tasks.py -> data/sci/noise_lp/hh_fill_tasks.csv (4,235 station-days: broadband HH/BH epoch + NCEDC holds >= 12 h + no LP file + not in the running HH ranges); downloaded by sci_noise_lp_download_hh.py fill mode (logs/sci_noise_lp_download_fill.log). Not at NCEDC in any form (real gaps): HOPS 2021-2023, HALS 2020-2023. BRIC 2023-08..2024-03 HH comes in 2.5-min pieces with 3-4 s gaps -> unusable (0 output).
- 2026-11-29 ~01:40 INCIDENT: `ps aux | grep` truncated command lines -> I wrongly thought the downloaders had died and started duplicates; killed all by PID, validated the 6,224 files written since 00:55 (all readable; KMR 2010-03-09 genuinely short), restarted one of each with setsid.
- 2026-11-29 ~04:30 LP v2 CODE REVIEW (Fable) fixes: data_complete() now also requires every row of data/sci/noise_lp/hh_fill_tasks*.csv; run stamp (LP_LHCAL flag + lh_timing_table md5) written to MTJ_LH/ccf/RUN_STAMP.txt and dvv/RUN_STAMP.txt; correlate/dvv refuse on mismatch or on non-empty unstamped dirs (so v1 leftovers or a forgotten LP_LHCAL cannot mix in); sci_noise_lp_lhcal.py forces LHCAL_ON=False (cannot overwrite the table with residuals); loader skips LH on days in no calibrated epoch (1-2 boundary days at 14 BK stations).
  KMR posthole LH (2026-03-12..): N/E vs HH cc 0.52, amp 0.55 (Z fine) -> LH metadata for horizontals inconsistent with HH; 229 KMR LH day files moved to /data/wsd02/maleen_data/MTJ_LH/moved_KMR_LH_posthole/ and replaced by HH (hh_fill_tasks_kmr_posthole.csv). PB 2025-03-30 day parse failures (B045/46/47...) = corrupt at NCEDC (SC run failed the same days).
  Run script: scripts/run_noise_lp_v2.sh (preflight -> addsite -> move ccf/pairs/dvv/qc to *_v1 -> correlate (LP_LHCAL=1, 8 workers) -> assemble -> dvv -> net/figs -> variants v1/nokmr to data/sci/noise_lp_v2_{v1,nokmr}/ -> station map). Start after all downloads finish.

## 2026-11-29 LP v2: downloads complete, recompute started
- All downloads finished 07:42 (HH main, fill lists, PB LH). Preflight: 0 missing days; uncalibrated LH days 1-2 per BK station (loader skips those LH days).
- addsite: KHMB, KRP, HOPS -> 87 new pairs (pid 734+). v1 bulk dirs moved to ccf_v1/pairs_v1/dvv_v1/qc_v1 under /data/wsd02/maleen_data/MTJ_LH.
- correlate started 07:43 with run stamp LP_LHCAL=1 table_md5=97d23906784df904b4cca0cd6bf14bd6.
- BB-BB pairs (3-150 km, >=60 days/yr): v1 as actually run (from pairs_v1 day lists) 0 per year 2008-12, 2 per year 2013-15,
  19 in 2016, 399 in 2026. v2 available on disk: 35 per year 2008-12, 44 in 2013-16, 496 in 2026.
  (data/sci/noise_lp_v1_39sites/bb_pairs_per_year.csv; figures/sci_noise_lp_station_map.png). The earlier map's "v1" bar used on-disk data and overstated v1.

## 2026-11-29 PB borehole LH fill for the LP run (v2.1)
- User approved the EarthScope PB fill. Plan data/sci/PB_FILL_PLAN.md (Fable plan review + code review applied).
- PNWstore (/data/wsd01, PB LH to 2022-12-31; 2016 volume not mounted) and EarthScope both hold PB LH1/LH2/LHZ.
  Gate: sample-for-sample identical to NCEDC LH on the overlap (8 stations x 2010/2016/2021/2024), except B047 2010-06-15
  where NCEDC's first ~280 s are shifted by 9 s (PNWstore = EarthScope). No calibration needed.
- scripts/sci_pb_fill_lh.py: tasks (7,946 PB station-days missing or < 12 h LHZ) -> run into MTJ_LH/pbfill_staging ->
  install into raw/ after the v2 chain. Log data/sci/noise_lp/pb_fill_log.csv.
- v2 (NCEDC-complete) results kept in data/sci/noise_lp_v2_prePBfill/ and MTJ_LH/*_v2_prePBfill; v2.1 = clean rerun of
  run_noise_lp_v2.sh (scripts/run_noise_lp_v21.sh, queued by scratchpad chain_v21.sh; log logs/noise_lp_v21_chain.log).
- SC/IS EH fill (phase 2) not started.

## 2026-11-29 FAULT MAP, LAND BURSTS, PRE-QUAKE SUMMARY, WEST EXTENSION
- Fault map: USGS Quaternary fault database 2020 downloaded (data/faults/qfaults/Qfaults_GIS.zip, SHP/), clipped by scripts/read_qfaults.py
  to -126.5..-122.5, 39..42 -> data/faults/qf_Qfaults_US_Database_mtj.csv (1967 features in box; fields fault_name, slip_sense, dip_direct, age,
  slip_rate; no dip angle) and qf_ca_offshore_mtj.csv (124; Mattole Canyon, San Andreas, Surf Zone, Noyo Basin). The Mendocino transform is NOT in
  either. Slab models already local (data/slab: McCrory DS633, Slab2, Bloch 2023).
- Full ComCat NC catalog with errors (scripts/dl_c9_catalog.py): data/faults/cat/comcat_nc_YYYY.csv, 10714 events 2008-2026 in 39.5-41.0N,
  125.6-123.0W; median horizontalError 0.54 km, depthError 0.61 km; 97% of clusters.csv events matched. Focal mechanisms (ComCat focal-mechanism
  products, 2383 events) downloading -> data/faults/cat/focal_mechanisms.csv.
- User point: "all repeating earthquakes do occur together in time on land". Correction of my earlier wording "no creep bursts": the burst test only
  asked whether many families speed up together WITHOUT a nearby M>=4 (beyond ordinary clustering); windows near big quakes were excluded and
  counted as afterslip.
- Descriptive look (scratchpad land_timing.py; figure figures/land_repeater_timing.png via scripts/fig_land_timing.py): land (E of 124.35W) 264
  fixed_90 families: 81 last < 1 d, 63 last 1-30 d, 40 last 30 d-1 yr, 80 > 1 yr (offshore mostly > 1 yr). Of 144 short land families, 57 have a
  bigger quake (M >= Mmax+0.3) within 10 km from 30 d before to end, 87 do not. Episodes (first repeats within 3 d and 15 km): 229; 215
  single-family, 11 with 2, 3 with >= 3: 2022-12-20 M6.4 (21 families, ~18 km depth near Petrolia), 2021-12-20 M6.2 (3), 2020-09-16 near
  -123.37/39.86 at 7 km (3, largest M3.0).
- C9 fault-linking plan (scratchpad plan_C9_fault_linking.md): Fable review GO-with-changes. Fable checks: land family median depth 18 km
  (167/260 > 15 km); within 3 km of a mapped trace (map view): land families 74%, ordinary land quakes 68%, random points 27%; short 73% vs long
  75%; vs Slab2: 114 > 2 km above, 53 within 2 km, 81 > 2 km below; Slab2 ends 39.55N; families < 1 d: 74/81 doublets, median 2 h apart, 14
  within 10 min.
  Changes: dip projection only where z*(cot dmin - cot dmax) < 3 km (strike-slip to ~11 km, thrusts ~2 km); thrust belt as one zone; catalog
  ERH/ERZ errors; interface class vs spread of McCrory/Slab2/Bloch t/m; mechanism quality cuts; null = distance distributions vs depth-matched
  ordinary events (<= 12 km), resample by episode; 6c replaced by pairs within 2 km and 0.3 M units: inter-event times of waveform-similar vs
  non-similar pairs; Mendocino transform from Gorda Escarpment / Bird 2003; land defined by coastline (235). User said ok; repeat-timing test
  first. Not yet coded.
- User asked "what happened to repeaters leading up to big earthquake" (answer from creep_quakewin_fixed_90_uniform.csv, ratio vs between-quake
  rate):
  - before 2024 M7.0: Cape offshore 2 yr 0.55x (p 0.04), 6 mo 0 repeats (p 0.08); Petrolia 2 yr 1.7x (p 0.01), 6 mo 0.6x; all regions 6 mo
    0.24x (p 0.02).
  - before 2021 M6.2: Petrolia 6 mo 0, 2 yr 0.43x (p 0.03); Cape offshore 6 mo 2.6x (p ~0.01), 30 d 6.1x (p 0.04).
  - before 2022 M6.4: Cape offshore 6 mo 0 (p 0.06). 2014, 2015, 2019, 2020 normal; 2010 no data.
  - Overall: quiet rather than acceleration (3 cases), one speed-up (2021 offshore); ~40 tests so candidates only. Gaps: M7.0 rupture west of
    the search box; 1992 before 2008.
- WEST/NORTH EXTENSION (user: "extend the search west"; user noted it also covers the 2014 M6.8, at 40.829N 125.134W, north of the old 40.8N edge;
  70 of its 123 first-3-month aftershocks were outside the old box). Also covers 2016-12-08 M6.6 (126.19W), 2008-11 M5.9, 2016-09 M5.6, 2017-09
  M5.7, 2018-01 M5.8, 2023-05 M5.6. Plan scratchpad plan_west_extension.md; Fable plan review GO-with-changes (non-family per-station CC>=0.90
  rate 0.28% at 0-30 km, 0.50% 60-90, 0.08% 120-200 km; nothing > 200 km measured).
  Changes: window -10..+150 s; 1-D Gil7 times (not clamped 3-D; Pn); SNR S window S-0.02r..S+0.04r; differential S-P co-location test
  |dSP| <= 0.03 s at >= 2 stations, sd <= 0.05 s; 1-6 Hz 'similar' check; west of 125.2W >= 4 eligible sites and >= 3 votes; neighbour radius
  10 km (15 km W of 126W), depth ignored W of 125.2W; amplitude ratio within x3; null pairs 15-40 km apart by station distance, null within
  2014/2016/2024 sequences; overlap check with stations > 100 km; Materna et al. 2018 as a check only; merge via shared EventIDs only; regions
  W1 124.75-125.5, W2 125.5-127.3, N strip reported separately.
- Catalog data/sci/repeaters_west/ncedc_events.txt: 2207 NCEDC M>=1.5 events (A 39.9-41.3N x 127.3-124.9W: 1727; B 40.8-41.3N x 124.9-123.2W:
  480); west of 125.2W median M 2.9, 38% depths fixed at 10 km. scripts/sci_dvv_deep_shallow_repdl.py gained env REP_POST (default 60).
- Waveform download running (REP_POST=150, REP_ALL=1, REP_OUT=data/sci/repeaters_west, REP_WF=wf, 56 stations; log
  logs/repeaters_west_dl.log; ~1 h).
- Code scripts/sci_repeaters_west.py (stages load, tt, snr, pairs, cluster, validate, merge; reuses sci_repeaters_2008_2026.py with NS 16000).
  Stage tt done: tt1d.npz; 1-D minus 3-D on 767 overlap events: P median -1.26 s (0-50 km) to -0.09 s (200-300 km), S -1.8 to -0.58 s
  (data/sci/repeaters_west/tt_1d_minus_3d.csv). Fable code review in progress.

## 2026-11-29 (cont.) REPEAT TIMING v2, WEST CODE REVIEW, SLIP-RATE MAP (option 1), MATERNA 2018 REPRODUCTION

REPEAT TIMING (scripts/sci_repeat_timing.py v2; v1 in scratchpad sci_repeat_timing_v1.py; outputs data/sci/fault_link/repeat_timing_pairs.parquet, repeat_timing_v2.json, repeat_timing_v2_tables.csv, figures/repeat_timing.png). Question: do waveform-similar (repeating) same-patch pairs (<=2 km, |dM|<=0.3) recur faster than non-similar close neighbours (median CC 0.70 to threshold)?
- v1 CORRECTED: v1 claimed land 0.46 vs 0.15 and offshore "no effect" (p 0.21); Fable review showed pair combinatorics and nearest-neighbour clustering drove it. v2 = group-paired statistic over connected components, within-group permutation, group bootstrap, measured separation from lags + S travel-time gradients, decorrelation control, magnitude-scaled trigger radius (Wells & Coppersmith 1994).
- v2 (thr 0.90): land +0.28 (95% 0.10-0.46, p 0.0005, 15 up/5 down of 28 groups); offshore +0.32 (0.08-0.56, p 0.003, 9/5 of 17). At thr 0.95: land +0.06 (p 0.25), offshore -0.04. At fixed measured separation the effect mostly disappears (land 0-0.15 km 0.65 vs 0.53; 0.15-0.4 km 0.075 vs 0.071; offshore 0-0.15 km 0.63 vs 0.78).
- Survives: quick same-patch repeats are less often triggered by a bigger quake (land <1 d R 0.23 vs C 0.42; 1-30 d 0.11 vs 0.27; offshore <1 d 0.24 vs 0.52). Next partner within 1 d: land R 33% vs C 19%, offshore 10% vs 8%. Land effect only at M<2.5 (+0.32, p 0.001).
- NEW: land families decorrelate with time: in-family per-station CC 0.942 (<1 d), 0.914, 0.859, 0.801 (1-5 yr), 0.833 (>5 yr); offshore 0.92-0.94 throughout.
- v2 not sent back to Fable for fix verification.

WEST EXTENSION (scripts/sci_repeaters_west.py; plan scratchpad plan_west_extension.md): Fable code review fixes applied (dSP quality gate ccP/ccS>=0.8 with P/S lags within +-0.2 s of long-window lag; max lag 3 s west + atlim flag; SNR noise window ends at P - max(1.5, 0.03r) + pcheck stage; overlap check restricted to old candidate pairs + force_west; load completeness assert + atomic downloader writes (.part -> os.replace in scripts/sci_dvv_deep_shallow_repdl.py, REP_POST env); same-sequence null + west/east split; 1-6 Hz variant de-dup on cc6; n_dsp; M4_clip, sp_all; S-window end max(6, 0.04r)); pandas-3 object-dtype bug in sim line fixed. Download finished 2026-11-29: 2207/2207 events, 0 FAIL (logs/repeaters_west_dl.log). load/snr/pcheck running (logs/repeaters_west_stage1.log); pairs/cluster/validate/merge only after inspecting pcheck.csv.

SLIP-RATE MAP plan (scratchpad plan_sliprate_map.md). Fable plan review: GO-with-changes, "fraction aseismic" NO-GO as worded. 22 rate families (>=3 ev, span>=2 yr) CapeOff 14, Petrolia 7, W 1, E 0. Detection floor M2-2.8: 3 events in 19 yr -> >= 9-13 mm/yr NJ; 2-event -> >= ~5 mm/yr; onshore faults 1-5 mm/yr are below it. NJ = stated convention; crack 3 MPa ~x10 lower. User chose option 1 (cheap: land re-link, MFZ zone creep rates, Materna reproduction); option 2 (template-matching land scan for M<=1 repeats) deferred.

OPTION 1 CODE: scripts/sci_sliprate_map.py (stages relink, rates, rates_relink, materna, fig; v1 backup scratchpad sci_sliprate_map_v1.py). Paper saved: papers/Materna_Taira_Burgmann_2018_GRL.pdf/.txt (eScholarship open access). Materna methods: Oct 2008-Jul 2017, NCSN, 8 PBO borehole + 5 broadband stations, coherence >0.97 at >=2 stations 0.5-15 Hz (SNR>5 band), sequences spanning >1 yr, NJ 1998 slip, zone rate = sum slip of all CREs / N_seq / T; 83 sequences; upper 10-17 km 23+-4 (17 seq), lower 18-25 km 29+-12 (38 seq), west of 124.6W 27+-3 mm/yr; 29/44 (MORVEL) = 65%; possible quiescence after 2015 M5.7; no CREs east of 124W.
- Fable code review: GO-with-fixes. Applied: Neyman belt from inclusive tail probabilities with upper-limit-only flag at the floor plateau (3-event families); NSIM 2000; zone table reports above-cut V, no-cut V and common-rate v with family-bootstrap ranges (common-rate model is rejected by data in MFZ_E_low: family belts disjoint); fixed_95 PRIMARY (fixed_90 chains patches: fixed_90 family 259 = 7 fixed_95 sub-families, window 57 -> calibrated 206 mm/yr is a chaining artefact); quick (<1 d) chains keep the largest event; COV only from >=3 intervals else 0.5; figure guards; any_85 dropped; fixed_85 with 2 km horizontal link cap added; window-only (_w17) linking for the Materna comparison; multi_patch flag (Mrange>1 or >1 fixed_95 sub-family).
- RELINK (land; base stations SNR>=5): rate families (>=3 ev, span>=2 yr) fixed_90 23, fixed_85 42, fixed_85_cap2 38, any_85 86 (unusable: chaining, max family 151), mat_97 12. Link pass fraction by catalog 3-D separation (land) 0-1 / 3-5 km: fixed_95 2.7% / 0.07%, fixed_90 7.3% / 0.12%, fixed_85 12.1% / 0.23%, any_85 43.8% / 1.6%. Fable: of fixed_85's 42, 11 merge >=2 fixed_90 families, 7 bursts, 16 exceed 3 km diameter -> sensitivity variant only; "23 -> 42" overstates the gain.
- MATERNA LIKE-FOR-LIKE (mm/yr, upper / lower / west): fixed_95 25.9 / 37.3 / 29.1 (12/41/3 seq); fixed_95 window-only linking 25.2 / 35.3 / 29.1; mat_97 26.7 / 39.6 / 29.1; fixed_90 40.1 / 58.3 / 37.7 (chaining), fixed_90 window-only 28.0 / 50.1 / 35.6; Materna 23+-4 / 29+-12 / 27+-3 -> REPRODUCED within errors with strict catalogs. Repeats-only slip (first event excluded) fixed_95 15.8 / 26.0 / 16.6. Caveats: our catalog M>=1.5 ~2950 events in window vs their 18,000; 28 base stations CC vs 13 stations coherence; NCSN vs DD depths for the upper/lower split; their box/lat band not stated (we use 40.22-40.40N, -124.6..-124.0).
- Production run started (logs/sliprate_run.log): materna done; rates (fixed_95 primary, fixed_90 sensitivity), rates_relink (fixed_85, fixed_85_cap2), fig -> data/sci/sliprate/, figures/sliprate_map.png, figures/sliprate_materna.png.
- User question 2026-11-29 "what do we have beyond Materna 2018": answered: 2017-2026 extension incl. 2019/2020/2021 M6.2/2022 M6.4/2024 M7.0 (pre-M7 quiescence 0.24x all regions 6 mo p 0.02, Cape offshore 0 in 6 mo; afterslip 40x Cape offshore first 30 d; 116 new families after M7), land families (Materna found none E of 124W), west extension (running), calibrated rates with detection floor, repeater time-lapse velocity. Proposed headline: MFZ creep through a full cycle to the 2024 M7.0.

## 2026-11-29 (cont. 2) CORRECTION pre-M7 quiet; CODA DECORRELATION; WEST CREEP; SLIP-RATE MAP

CORRECTION (important): the pre-M7.0 "quiet" result (2026-11-27 sci_creep: all regions 0.24x in the 6 months before, p 0.02; Cape offshore 0 repeats) is NOT robust.
- Cause: asymmetric counting. The window can only contain repeats of families old enough, while the baseline counts all repeats incl. young families' early repeats; the significance came from the renewal synthetic expectation.
- Symmetric age rule (repeat counts only if family first event >= 1 yr earlier, both sides), creep families, old box, between-quake 2012..M7-0.5: 1 repeat observed vs 2.2-2.6 expected, conditional binomial P 0.27-0.37; NJ slip ratio 0.33-0.39 (same direction, not significant). The asymmetric version reproduces P 0.04.
- New wording: "slightly fewer repeats than expected before the M7.0, not significant".
- Other pre-quake numbers given to the user earlier (Petrolia 2 yr 1.7x before M7; 0 repeats before 2021 M6.2; etc.) must be rechecked with the symmetric rule (pending).

USER Q&A 2026-11-29:
- (a) Repeats after M7.0 increased only offshore (Cape offshore 40x first 30 d, 2.6x 30 d-1 yr; Petrolia/E 0 in 30 d, ~1.2-1.3x later).
- (b) Other quakes: offshore families respond to MFZ quakes (2021 14x, 2024 40x), land (Petrolia) to near-coast quakes (2022 M6.4 8x then 2.4x for 1 yr; 2015 M5.7 8.9x first 30 d); distant quakes (2014 M6.8, 2020 M5.8) no early response (data/sci/continuous_creep/creep_quakewin_fixed_90_uniform.csv).
- (c) Land bursts and CWI: 144/264 land families last < 1 month; long-gap land pairs: 252 land pairs (146 >= 1 yr, 74 >= 5 yr), near LFE 74 (6 >= 1 yr).

CODA DECORRELATION (scripts/sci_coda_decorr.py; plan scratchpad plan_coda_decorrelation.md; Fable plan + code reviews; outputs data/sci/coda_decorr/, figures/coda_decorr.png; log logs/coda_decorr.log).
- Question: why do land families decorrelate with time (CC 0.94 -> 0.80)? Answer: mainly source separation.
- Direct-wave separation median: land 72 m (< 1 d) -> 197 m (1-5 yr); offshore 78 -> 146.
- Plateau coda decorrelation D=1-CC (2-4 Hz, 16-40 s) rises ~ sep^2 (k_obs 0.028-0.035 per (100 m)^2 vs Snieder & Vrijlandt 2005 k_pred 0.049).
- Within family x station, same separation, long-gap excess g (D clipped 0.3): land +0.024 (0.008-0.044), offshore +0.022 (0.007-0.036).
- Same epoch (pre-M7): land +0.013 (-0.002..0.021), offshore +0.008.
- Pre-M7 and without PB.B046/B045/NC.KMR: land +0.014 (-0.008..0.027), offshore -0.003 (-0.023..0.017).
- Direct-window g ~0. Separation difference (104 vs 156 m) alone gives ~+0.05.
- Triplet closure: land long 24 m, short 15 m -> separation inflation negligible.
- Raw-OLS "land null / offshore +0.035" from the smoke run was WITHDRAWN (heavy tails, post-M7 short-pair epoch, 3 stations).
- Conclusion: land drift = later repeats from neighbouring patches 100-300 m away; a small medium change on land <= ~0.02 not excluded; offshore none.

WEST CREEP (scripts/sci_creep_west.py; plan scratchpad plan_creep_west.md; Fable plan + code reviews; outputs data/sci/creep_west/, figures/creep_west.png).
- Cuts from pre-M7 data: W1a (124.75-125.2W) 2.8, W1b (125.2-125.5W) 2.9, W2 3.1, N 2.5, CapeOff 2.7, Petrolia/E 2.0.
- Pre-M7 test in the M7 rupture zone pre-declared untestable: expected 0.1-0.2 repeats per 6 months; observed 1 (fam 4169, 2024-09-17 M2.9, 125.07W, ~5 km from hypocentre).
- After M7, W1a: 7 pre-existing families 2 repeats in 30 d vs 0.015 expected, 6 vs 0.17 in 30 d-1 yr (p<0.001); all families 33 repeats in 30 d (23 new families), repeats per above-cut event 0.10 (CapeOff 0.11); NJ slip per active family 24 cm (CapeOff 19 cm).
- Land 0 repeats in 30 d excludes only a Cape-offshore-size increase (not < ~9-15x).
- Consistency: merged = old catalog counts in old box. Not done: fixed-network re-clustering.

SLIP-RATE MAP production (scripts/sci_sliprate_map.py -> data/sci/sliprate/, figures/sliprate_map.png, figures/sliprate_materna.png).
- fixed_95 primary: 53 non-burst families >= 2 ev above cut, 10 rate families (8 are upper limits at the floor).
- Zone common-rate NJ (above cut, family bootstrap 95%): MFZ_E_low 16 (10.5-21), no-cut 28 (21-37); MFZ_E_up 11 (7-17); MFZ_E_shallow 17 (10-25); MFZ_W 20 (10-29); land_N 9 (8-13), land_S 7 (6-9) = at the detection floor (upper limits).
- Plate fraction MFZ_E_low 0.34 (0.21-0.60) of 47 mm/yr. Crack ~10x lower.
- fixed_85 relink: MFZ_E_low 22 (15-29), land_N 15, land_S 10 (still floor-limited).
- Materna-zone cumulative slip per sequence (fixed_95, mm/yr): lower 18-25 km 27 (2008.8-2015.1) -> 17 (2015-2019.5) -> 17 (2019.5-M7) -> 13-14 after M7 (slowdown after 2015 M5.7 persists, Materna saw its start); upper 10-17 km 15 -> 12 -> 20 -> 52 (first yr after M7) -> 39; west of 124.6W 6 -> 10 -> 17 -> 170 (first yr after M7) -> 79.
- Caveat: normalised by all sequences, family turnover affects slopes.

## 2026-11-29 (cont. 3) CORRECTION: ALL PRE-QUAKE REPEATER RESULTS WITHDRAWN (sci_creep LEVEL bug)

- Fable plan review of scratchpad plan_prequake_symmetric.md (prototype scripts scratchpad/pq/d1-d4.py). Root cause: scripts/sci_creep.py 'around quakes' multiplied each synthetic realisation by LEVEL (0.68) instead of thinning counts -> null distribution too narrow -> spurious significance. Example all regions pre6m 2024 M7.0: 10.0 cm obs vs 42.4 cm exp, p_lo 0.025 = 1 repeat vs 3.58 expected; honest Poisson P(<=1) 0.13. Minor contributors: families first appearing after the window (14 % of expectation), age asymmetry, renewal variance (negligible <= 6 mo).
- Exposure method (family at risk from first event + 1 yr, between-quake mask, conditional binomial): 2024 pre6m all 1 vs 3.9 (P 0.11; A 0.5 yr P 0.09; A 2 yr 0 vs 3.4 P 0.04; age-stratified P 0.13-0.21; prospective P 0.18); CapeOff 0 vs 1.6 (P 0.21); Petrolia 1 vs 1.9 (P 0.45). 2024 'pre2y' (masked length 0.96 yr) all 3 vs 7.6 (P 0.07; prospective 1 vs 6.9 P 0.014, but >= 1-yr windows are not calibrated: quiet 2-yr windows give P < 0.05 at 24-35 % of dates).
- WITHDRAWN headlines: all regions pre6m 2024 0.24x p 0.02 (now P 0.11-0.18); CapeOff pre2y 2024 0.55x p 0.04 (now 1 vs 3.2, P 0.20); Petrolia pre2y 2024 1.7x p 0.01 (9 of 11 repeats were 2022 M6.4 afterslip; masked 1 vs 3.9); 2021 M6.2 Petrolia pre6m 0 (0 vs 1.4, P 0.25) and pre2y 0.43x p 0.03 (0 vs 2.3, P 0.11); CapeOff 2021 pre30d 6.1x p 0.04 = one M3.9 repeater (family 636, earlier events 2010, 2019) 5.8 h before the M6.2 = foreshock; CapeOff 2021 pre6m 2.6x (3 vs 1.2, P 0.14); 2022 M6.4 pre6m not testable (inside 1 yr after M6.2).
- Statement now: no significant pre-quake change in repeater rate before any quake; year before M7 low (between-quake rate per 100 family-years: 2012 24, 2013 20, 2016 3, 2017 11, 2018 4, 2019 27, 2021 9, 2024 5, 2026 12) -> 2024 similar to 2016/2018. Power: 0 repeats in 6 months occurs at 46-49 % of quiet dates regionally.
- Still to recompute with the fix: post-quake p values and yearly 'star' flags of sci_creep (afterslip effects 14-40x expected to survive). Production script scripts/sci_prequake_sym.py (counts primary, NJ slip secondary, no level scaling, effective masked window lengths, prospective + age-stratified variants, baseline-before-M7 sensitivity, family bootstrap, power, yearly table, number of tests) - to be written, reviewed, run.
- The user was told the corrected numbers on 2026-11-29.

## 2026-11-29 (cont. 4) SPACE-TIME SLIP HISTORY PRODUCT (for the user's time-lapse comparison)

- User 2026-11-29: build the space-time slip history (repeaters = creepmeters, land + ocean, incl. LFE families), 2008-2026 only (no dv/v products before 2008); the user does the comparison with ambient CC, SC, repeater CWI, LFE CWI. "Make no mistakes".
- Script scripts/sci_slip_history.py (plan scratchpad plan_slip_history.md; Fable plan review GO-with-changes, 12 changes; Fable code review GO-with-fixes, 11 fixes; re-verification: all fixes verified, outputs byte-identical on rerun). Product data/sci/slip_history/ with README.md (every file/column), primary = 95-level families, _90 files = sensitivity; figures figures/slip_history_{spacetime,units,response,epochs,lfe}.png. Logs logs/slip_history.log, logs/slip_history_90.log. 11/11 self-checks pass (NJ/HK unit tests, unique events, one unit per event/family, unit sums, finite-fault Mw 6.41/6.98 vs 6.40/7.00, moment conservation, Materna 25.9/37.3/29.1, LFE totals).
- New inputs: ComCat all networks 2000-2026, box 39.5-41.5N 127.5-123.0W (scripts/dl_catalog_ext.py -> data/faults/cat_ext/; 11,614 events 2008+; non-nc mainshocks incl. 2016 M6.6, 2017 M5.7, 2018 M5.8, 2008 M5.9); USGS finite-fault models only for 2022 M6.4 (nc73821036) and 2024 M7.0 (nc75095651) -> data/faults/ffm/.
- Units (exclusive, priority): Far_west, MFZ_M7, North_2014, Gorda_offshore, MFZ_E_{shallow,upper,lower,deep}, Offshore_S, Petrolia_TJ_land, Land_N, Land_E, LFE_interface; grid 0.1 deg x depth bins (east of 124.75W). Only MFZ_E_upper (22 families at cut, 10 rate families) and MFZ_E_lower (13, 6) are constrained for rates; others flagged no_constraint.
- Families: old fixed_95 + west_95 components that contain an event outside the old box (472 families). Versions allM 759 repeats / mc 226 / cut 119. Magnitudes: ComCat preferred (97.2 % matched incl. 248 by 16 s / 50 km fallback); automatic ComCat replaced by NCEDC where NCEDC is not a placeholder; 193 NCEDC Mh placeholders (post-M7) excluded from mc/cut. Post-M7 afterslip repeats are mostly M~2.7 below the MFZ_M7 cut (3.0): use allM for the post-M7 response (MFZ_M7 23 repeats in 30 d, 20 from new families; MFZ_E_shallow 12; MFZ_E_upper 27 in 30-365 d).
- 2022 M6.4 finite-fault moment: 91 % under land (Land_N, 2-38 km), 9 % Gorda_offshore. M7.0: 83 % MFZ_M7, 8 % MFZ_E_shallow, 8 % MFZ_E_upper.
- LFE: source != v1_only, 2009-01..2026-06; affecting quakes <= 100 km or M >= 6.5; M7 0-10 d ratio 0.018; 2021 pair 1.33; 2020-03 M5.8 (129 km) 0.57 in 0-30 d, unflagged; detection changes (channels 40 -> 61-64, threshold 4.2 -> 5.4) documented, fixed-ccsum variant removed (ccsum grows with channels).
- Handed to the user 2026-11-29.

## 2026-11-29 15:20 — LP inter-station v2.1 finished (v2 + PB borehole LH fill)
- Fill installed: 5,302 PB day files added, 250 short files replaced, 2,644 days with no data at any source. 2009 pairs/day 35 -> 90–136.
- Chain ran 12:45–15:19 with no errors. v2 kept in data/sci/noise_lp_v2_prePBfill/. Comparison: data/sci/noise_lp/summary_v1_v2_v21.csv, figures/sci_noise_lp_v21_summary.png.
- Steps, 30 d, both lag sides, p from the random-date test:
  - 2010 M6.5, 0.2–0.3 Hz, all pairs (n 35 -> 136): -0.038 %, 3.7x, p = 0.020. New detection.
  - M7 2024, 0.2–0.3 Hz: -0.053 %, 8.3x, p = 0.
  - M7 2024, 0.1–0.2 Hz: -0.051 %, 2.5x, p = 0.031.
  - Ferndale ZZ BB, 0.2–0.3 Hz: -0.203 %, p = 0.009 (BB only, so unchanged).
  - 2014, 0.1–0.2 Hz: p 0.044 -> 0.060.
  - 0.05–0.1 Hz (deepest band): no event above about 1.3x scatter. Unchanged, because PB is not used at this band.

## 2026-11-29 ~16:10 — PRE-2019 NOISE FILL, round 1 running (plans data/sci/PRE2019_PLAN.md, PRE2019_ROUND2_PLAN.md; Fable plan + code reviewed)
- IS 0.1-2 Hz correlate 2008-01-01..2018-12-31 (22 workers) into the same archive MTJ_IS/ccf_none (2019+ untouched): responses from
  MTJ_IS/resp_full/ (scripts/sci_is_resp_full.py; all 2019+ epochs identical to resp/: 0 differences), IS_RESP_DIR env; 'noepoch' skip;
  NC short-period 2008-2011 = SHZ 50 Hz (EHZ from 2011-10/11). Pilot 5 days OK: 2008-06 15 sites/84 pairs, 2010-06 23/221, 2018-06 25/247.
  Log logs/noise_is_pre2019.log. Rate ~13 days/min early.
- SC: 13 broadband stations appended to STATIONS (KCT, KHBB, JCC, GASB 2008-; DCMP, PETY 2017; PETL, DMOR, INGL, DLIK, KNEE, WLKR, KZE);
  download 16 workers, logs/sc_add13.log. StationXML for them: data/sci/noise_dvv_sc_full/stations_ncedc_add13.xml.
- PB EH EarthScope third source (IS fetch + SC _fetch; <= 4 concurrent via file locks /data/wsd02/maleen_data/es_locks; only after a
  definite NCEDC no-data). Gate scripts/sci_pb_eh_gate.py: 69/69 channel-hours identical to NCEDC (2012/2017/2021); 2009-2010 vs PNWstore:
  identical. EarthScope discovery flaky -> client without service discovery; anonymous 503 'too many requests' frequent (retried);
  ~/.earthscope/token expired (2026-11-22), not used. SC PB refill: 3,466 .none station-days (data/sci/noise_dvv_sc_full/pb_fill_none.csv)
  moved to {PB.STA}/days_none_prefill/ (scripts/sci_sc_pbfill_list.py move|restore), refetch logs/sc_pbfill.log.
- EarthScope holds only PB (no NC/BK).
- Coverage figures: scripts/fig_noise_coverage.py -> figures/noise_coverage_{lp,is}.png (LP: 42 stations = 34 BB + 8 PB; IS: 49 = 31 BB + 8 PB + 10 SP).
- Round 2 (code being implemented, not run): IS 2008-2026 clock/assemble/dvv/net into NEW paths (pairs_2008, dvv_2008, data/sci/noise_is_2008);
  2010 W=15 primary (M5.9 on 2010-02-04 inside W=30/60); SC dvv for 13 new + 8 PB; sc_steps_2008.csv for 2010/2014.
- 2026-11-29 17:08 CHANGE: IS 2008 run stopped (115/248 days RETRY: PB EarthScope anonymous 503s). New PB EarthScope cache
  scripts/sci_pb_es_cache.py -> /data/wsd02/maleen_data/pb_es_cache/ (3,471 station-days; Fable-reviewed GO); fetch_earthscope reads the
  cache first and stores live successes. IS restarted 2010-2018 (logs/noise_is_pre2019_b.log). SC PB refill stopped (rerun from cache).
- 17:17 scripts/run_round2.sh launched (Fable plan + code reviewed, fixes applied; default modes bit-identical to existing products):
  waits for cache + correlate, finishes round 1 (IS 2008-2018 resume from cache || SC PB refill; retry pass), GATE (abort if > 40 IS days
  missing or any STOP), copies SC 27-station outputs to data/sci/noise_dvv_sc_full_v27/, then IS 2008-2026 clock -> clock_clean (per
  instrument epoch) -> assemble (pairs_2008) -> dvv (dvv_2008) -> net (data/sci/noise_is_2008/) || SC dvv 21 stations (+collect 40) ->
  60-day-back -> powreg -> plot -> sc_steps_2008; then coverage figures. Log logs/round2_main.log.
  IS 2008 masks: KCT<2008-05-01, KHBB<2008-09-25, KCPB<2008-04-29, KMPB<2008-04-30 (1-s sensors). 2010 W=15 primary (M5.9 2010-02-04).

### 2026-11-29 18:20 — PB EarthScope cache finished
- sci_pb_es_cache.py: 3,471 station-days -> ok 1,136, none 2,198, already had 131, failed 6 (rate-limited, B046/B932/B933 2024-10-12..18; the live fetchers retry these).
- IS correlate 2010-2018: 467 days done (2010-01-01..2011-04-15) at ~190 days/h -> ~15 h left at the current rate (network shared with the SC 13-station download, ~10,600 station-days done). Round-2 results now expected Monday afternoon, not morning.

## 2026-11-29 — Interactive slip atlas (three.js) + user's pre-2021 family cluster

- Interactive atlas web/slip_atlas/index.html (made by scripts/make_slip_atlas_web.py from data/sci/slip_history), artifact https://claude.ai/artifact/Rph3auCYcwcWXQAip64TyF (v19). Features: 3D/Map/Section views, Shelly 2026 plate structure (Gorda slab, Pioneer fragment, LFE plane strike 293 dip ~45 NNE), McCrory interface contours, Furlong 2024 Vp slices regridded 0.05 deg, Quaternary fault traces + 9 schematic fault-zone surfaces, LFE family activity, timeline brush, mainshock chips, scale bar, IDs + click/box selection with Copy list, and a switch "Families at their centre" (draw every family event at the family median location; default off).
- Location scatter: ComCat routine locations scatter ~1 km within families offshore, up to 4-6 km in the M7 zone/far west. NCEDC DD extract (data/catalogs/ncedc_DD_studybox_2008_2026.txt, 4,005 events, old box only, 40% of family events) halves within-family scatter (median 0.83 -> 0.46 km). Example F7186: 3 events 2.2-4.5 km apart in the catalog but CC 0.98-0.99 at 11-23 stations -> same patch; new family ~6 months after the M7.0, 17-19 km depth, ~35 km east of the M7 epicentre.
- Quick test "families outside the main patch before big quakes" (distance bands vs 300 random dates): nothing significant (best: 2024 M7.0 at 60-120 km 13 vs median 5, P 0.10; 2021 at 0-30 km 47 vs 22, P 0.19).
- User found 12 families active Apr-Dec 2021 before the 2021-12-20 pair (ML 5.65 at 40.298N 124.626W 16.5 km; Mw 6.2 at 40.390N 124.298W 27.0 km). Check:
  - (1) F4401, F4410, F4390 (MFZ_E_deep, 28.5-31.2 km, born 2021-07-18..07-30) are repeating aftershocks of an M5.12 on 2021-07-18 06:46 UTC (40.324N 124.426W, 30.9 km), ~13 km horizontally from the M6.2 hypocentre; sequence also has M4.35 (07-21), M4.00 (08-31), M4.47 (09-09). Catalog events within 10 km of 40.31N 124.37W deeper than 24 km: 45 in 2021 before the M6.2 (Jul 12, Aug 16, Sep 12) vs ~1-9 per year 2008-2020. Already noted 2026-11-29 (creep C, burst candidate Cape offshore 2021-08 at 29 km = aftershocks of a nearby M5.1). The product's quake list is M>=5.5, so these families have no trigger in it.
  - (2) The other 9 (8 MFZ_E_lower 18.9-21.6 km, 1 Land_N 25 km) are mostly old families that repeated once Apr-Nov 2021, 1.6-14 km from the ML 5.65; MFZ_E_lower repeats Jan 1-Dec 19: 2021 = 20 vs 2012-2020 6-18 (2019 18, 2024 17): high end, within range.
  - No formal test yet; scripts scratchpad pre2021_look.py / pre2021_b.py (not kept).

## 2026-11-29 — Build-up before the 2021-12-20 Petrolia doublet (user's atlas finding) — Fable plan + code reviewed

- User finding: 19-22 km MFZ-east families near the ML 5.65 (patch S: 40.27-40.345 N, 124.645-124.455 W, family-centre depth 17.5-25 km, 66 families) active 2016/2020 -> doublet; deep families F4401/F4410/F4390 (28-31 km) = aftershocks of M5.12 2021-07-18 (30.9 km), 13.7 km from the Mw 6.2. Doublet: ML 5.65 (16.5 km) then Mw 6.2 (27.0 km) 11.0 s later, 31.5 km apart. Nearby sequence: 2020-03-09 M5.77 offshore (53 km W) -> 2020-03-18 M5.21 at 28.6 km 0.6 km from the midpoint of the doublet line -> 2021-04-02 M4.36 in S (19.1 km) -> 2021-07-18 M5.12 -> 2021-11-03 M4.38 -> 2021-12-20 14:25 M3.98 in S (repeater family 672, 5.7 h before) -> doublet.
- Script scripts/sci_pre2021_buildup.py (plan scratchpad plan_pre2021_buildup.md; Fable plan review GO-with-changes 14 changes; Fable code review GO-after-fixes: per-family conditional R(T), synthetic null without detection thinning as primary + smoothed-Mc thinning variants sigma 0.1/0.2/0.4, injection from each base, Q3 aftershock M6s dropped). Production NSIM 2000, log logs/pre2021_buildup.log, outputs data/sci/pre2021_buildup/, figure figures/pre2021_buildup.png (8 panels incl. creep).
- Results, patch S, fixed family sets (families with >= 2 events before the set date):
  - Step 2015-16 -> 2017..doublet: 3.32x (binomial P 0.009); synthetic null P 0.005 (0.004-0.011 across null variants); jitter 2.9-5.6x, leave-one-family-out 2.6-4.4x; M>=2.2 floor 2.21x (null P 0.066); in-patch M>=4 aftershock mask 2.19x (P 0.09); local quake mask 2.05x (P 0.16); _90 catalog 1.09x (P 0.43). The 2015-16 low follows the 2014 M6.8 / 2015 M5.72.
  - No ramp within 2017-21 (set-2017 repeats 6, 6, 9, 8, 7; slope P 0.30). 2017..doublet vs 2012-14 = 0.81x (recovery to earlier level).
  - Drop after the doublet (1 yr, before the 2022 M6.4): 0.28x (P 0.035); synthetic null P 0.011 without thinning, 0.09-0.23 with detection thinning (partly detection?); all variants 0.17-0.44x; _90 0.44x (P 0.04). Joint step+drop null P 0.0005 (floor 0.003).
  - Catalog seismicity M>=2.2 in S: NO step (0.81x vs 2015-16; masked 0.89x) -> repeater step is not just more earthquakes; after the doublet catalog 1.9x up (aftershocks) while repeaters 0.28x.
  - Random-date null (per-family conditional R): window before the doublet is the highest in S among non-overlapping windows (frac <= 0.042 T=3, 0.021 T=5; 2.5-6 independent windows); R(2) curve peaks mid-2021. Scan: top 6-17 % of patch-dates; ~5 independent patches.
  - Creep (NJ; crack ~x10 lower), set-2015 (21 families): 5, 16, 30, 30, 30, 40, 37 mm/yr (2015 .. doublet), 9 mm/yr in the year after, 15-22 mm/yr since. User's 15 selected families: 0 in 2015-16, 97 mm/yr in 2021 before the doublet (selection-biased). Deep trio: ~27 cm per family within ~2 months of the M5.1 (afterslip).
  - Synthetic recovery (allM): step x2 detected 90 % (step test), ramp x3 89 %; drop to 0.25x detected 77 %.
- Other mainshocks (Q2): repeaters usable for 3 cases only (doublet rise min P 0.089 / drop 0.0048; 2019 M5.58 none; 2022 M6.4 rise P 0.045, window contains the doublet). Catalog version (M>=2.2, 30 km, T=5): rise before 2024 M7.0 (P 0.0004), 2022 M6.4 (includes doublet aftershocks), 2019 M5.58 (P 0.024), doublet (P 0.0025); none before 2014 M6.8, 2016 M6.6, 2015-2018 events.
- Foreshock M5 test (Q3, 1970-2026 within 80 km; 1992 M6.45/M6.57 dropped as aftershocks; 7 M>=6): M>=5 within 20 km in 1-2 yr before (excluding last day): 3-4 of 7 vs 1.0-1.6 expected (P 0.04-0.06); hits 1992 M7.2, doublet, 2022 M6.4 (+1991 M6.0 at 2 yr); without doublet and M6.4: 1-2 of 5.
- User ideas parked (to come back): (1) after big quakes separate repeats of pre-existing families (reactivated) from first-time families (new slip); (2) families F4725/F4749/F4815/F4878 (+F2551) at ~40.48 N 124.31 W 19 km, born 2021-12-31..2022-05 after the doublet, ~10 km from both the Mw 6.2 and the 2022 M6.4 hypocentres.

## 2026-11-29 — After the 2021 doublet + page 'Dynamics before large earthquake rupture' (Fable plan, code, design and fact-check reviewed)

- Script scripts/sci_doublet_after.py (plan scratchpad plan_dynamics_doublet.md; Fable plan review GO-with-changes 11 changes; code review GO-after-fixes 12 fixes). Log logs/doublet_after.log, outputs data/sci/doublet_after/, figure figures/doublet_after.png. Window doublet .. strictly before the 2022 M6.4 (494 events within 60 km; M>=2: 361).
- CORRECTION: my quick look (spread 4 -> 16-18 km, shallowing, approach to the M6.4) was wrong: it ran to M6.4 + 1 d (185 of 680 events were M6.4 aftershocks) and late bins are background (quiet-year background median distance 14.5 km, depth 19.8 km).
- Results, excess over background (quiet years 2012, 2013, 2017-2019):
  - S (ML 5.65) side at background after ~30 d (30-200 d: 21 vs 26.6 expected); D (Mw 6.2) side elevated to ~200 d (30-200 d: 29 vs 15.5, P 0.0014).
  - Background-corrected median distance: D 6-9 km; S 7 km (3-10 d), 13 km (10-30 d; 4 % of no-migration synthetics reach it, one bin of many).
  - Spearman distance vs log t (0.05-30 d): S 0.13 (P 0.42), D 0.02 (P 0.87) -> no migration beyond a stationary zone (synthetic recovery test with fixed kernels).
  - S-vs-D aftershock timing: medians 4.8 vs 2.3 d, two-sided P 0.14 (not significant). DD extract uninformative after the doublet.
- Repeaters doublet..M6.4 within 60 km: 38 families, 14 new (0.37 vs random-window median 0.38).
  - Within 15 km of the M6.4 hypocentre: 5 new families (4676, 4725, 4749, 4815, 4878; born 2, 11, 22, 70, 151 d after) vs random same-length windows 2012-2021 median 0.5, max 3 (~10 independent windows).
  - Four (4725, 4749, 4815, 4878) are one cluster at 19 km, 10.2-10.9 km from the M6.4 hypocentre, ~10 km N of the Mw 6.2; 4676 at 25 km.
  - Ring test (15 km circles 18.4 km around D, by azimuth 0-330): 5,5,1,0,0,0,2,4,6,6,3,5 (M6.4 at 325 deg) -> new patches formed an arc N and WSW of the Mw 6.2; the M6.4 started inside it; not unique. Births within 15 km of D: 7 in window vs 6 the year before.
- M6.4 lead-in: within 15 km 27 vs null 18 is Mw 6.2 aftershocks (not evidence); outside D's 15 km circle 9 vs 11; last 30/65 d: nothing unusual -> no final acceleration.
- Page: web/dynamics/index.html (+ data/*.json from scripts/make_dynamics_web.py), artifact https://claude.ai/artifact/6edd8wh4X6qSuVxTnYV1PQ (v2, private until the user shares).
- Fable fact-check: 20 corrections applied in v2, e.g.:
  - M5s are between the hypocentres 13-14 km WSW of D, not under D; foreshock is M3.98, 3rd repeat of family 672 (2010, 2019, 2021).
  - Joint step+drop = none of 2000 synthetics; 'nearly stopped' -> 'slowed to about a quarter for a year' (2 repeats).
  - 2.9 km/s is not evidence of triggering: ML 5.65 rupture ~3 km, so Mw 6.2 nucleated separately; S waves arrived 2.7 s before it.
  - Crack/NJ ratio ~1/13 not 1/10.
  - Materna et al. 2018: 29 +- 12 mm/yr at 18-25 km 2008-2017 and possible quiescence after the 2015 M5.7; station medians 24-26 (2015-16), 14 (2020), ~20 (2021).
  - Q3 foreshock result only marginal (20 km only).

## 2026-11-29 — Creep-beside-rupture rows, post-rupture spread (repeaters vs non-repeaters), rupture maps; page v5-v10

- Page https://claude.ai/artifact/6edd8wh4X6qSuVxTnYV1PQ (web/dynamics, v10). User feedback: show only data carrying the message (no background clutter), true-scale sections; the user's families are not all families -> use all nearby families; show figures before adding them to the page.
- Rows 'each rupture started beside families that had just been active' (scripts/make_dynamics_loading.py -> web/dynamics/data/loading.json): all families within 15 km (3-D, family centre) existing before each rupture; repeats in the 12 months before vs every earlier 12-month window since 2013 (monthly steps, ~9-10 independent years):
  - ML 5.65: 107 fams, 23 active, 24 repeats vs median 13 / max 20.
  - Mw 6.2: 25 fams, 8 active (incl. F4405, not in the user's selection), 13 vs 2 / 6.
  - M6.4: 11 fams, 4 active, 6 vs 0 / 5.
  - Nearest active family: 2.9 km (ML 5.65; nearest family of any age 1.8 km, F200 quiet since 2008), 9.9 km (Mw 6.2, deep trio, 1.5 km deeper), 10.3 km (M6.4, new cluster, same depth).
  - Quick (not reviewed) depth-matched comparison: ordinary M2-4 at +-5 km depth within 30 km: nearest-family median 5.4 km near Mw 6.2 (16 % farther than it), 1.4 km near M6.4 (10 %), 1.7 km near ML 5.65 (48 %); 2024 M7.0 not judgeable (depth fixed 10 km).
- Post-rupture spread: scripts/sci_radiate.py (Fable plan review GO-with-changes, 10 changes; code review GO-after-fixes on wording).
  - Jump (user idea: jump in cumulative count) = contiguous log-time bins with excess >= 10 and P < 0.01: ~30 d for both doublet (149 non-repeaters, 7 % background) and M6.4 (219, 5 %).
  - Spearman(distance, log t) in the jump: doublet 0.25 (P 0.013-0.023 depending on kernel), M6.4 0.21 (P 0.031-0.060, marginal); no trend within 0.01-10 d (P 0.46, 0.13).
  - Trend comes from the 10-30 d bin = delayed secondary sequences 12-15 km out: doublet M3.8 day 11 at 40.48 N 124.32 W (near the new repeater cluster) and M4.6 day 16 offshore 124.76-124.86 W; M6.4: M5.35 2023-01-01 18:35 UTC at 40.409 N 123.971 W, 30.6 km.
  - Wording: fixed zone for 10 d, then delayed sequences; NOT an outward front.
  - Repeaters: existing families excess only 0-10 d (doublet 4 vs 0.51); early new families mostly aftershock pairs (rise ~33x like ordinary aftershocks); new-family background 2017-19 is the lowest birth period (7, 13, 6 per yr vs 12-41 in 2020-25); pushed repeats 0 of 7 and 0 of 10.
- Rupture maps: scripts/fig_rupture_maps.py -> figures/rupture_maps_draft.png (user: 'I love it'), on the page as data/rupture_maps.png. Per rupture 4 time windows (14 min-2.4 h, 2.4 h-1 d, 1-10 d, 10-30 d), large events labelled (doublet M4.84 +3 min 23 km W, M4.58 day 16; M6.4 M4.92 +5 min at 124.19 W 26.6 km, M5.35 2023-01-01).

## 2026-11-29 — Case 3: 2024 M7.0 locked stretch vs creeping zone (Fable plan x2 + code reviewed); page v11-v12

- User ideas: gap in repeaters across the M7 rupture (locked), west-side repeaters approaching, gap filling after. Plans in scratchpad plan_m7.md and plan_m7_v2.md (Fable: GO-with-changes, 11 + 12 changes).
- Script scripts/sci_m7_locked.py -> data/sci/m7_locked/ (profile_M2.9.csv, profile_allM.csv, E7_detectability.csv, E4_filling.csv, summary.json).
  - Denominator = searched candidate lists (clusters.csv of each run) with base-station SNR>=5 counts; each run on its own rule (old fixed_95 E of 125.2 W; west_95).
  - Mh magnitudes excluded; pre-M7 families >= 2 events before the M7; within 10 km of the FFM top trace.
- Results:
  - M>=2.9: slipped stretch 125.1-124.65 W (old run) 0/70 repeater events vs creeping strip 124.65-124.45 W 27/108 (14 families), Fisher P 5e-7.
  - Synthetic recovery (station- and magnitude-matched to the strip): ~19 expected; pooled upper limit ~1/6 of the strip.
  - West run: west flank 125.3-125.1 W 6/40 vs hypocentre segment 0/35 (P 0.027).
  - M 2.5-2.9: slipped stretch 16/218 (7 %) vs strip 75/238 (32 %), ~1/4.
  - 29 pre-M7 repeater events in 16 families under the rupture at all M (R_fade 10 families ~19 km deep beneath the eastern end of slip) -> 'repeater-poor', not repeater-free.
  - Depth-matched contrast survives (>=17 km, M>=2.9: 23/73 vs 0/21).
  - FFM slip >=20 % ends 124.66-124.71 W; strip starts 124.65 W; 3-d aftershocks p95 124.48 W.
  - Block circular-shift (10 km, 7 blocks) r -0.49, P 0.29.
  - Slip budget: no M>=6.5 in 125.0-124.7 W since 1970 (1994 M7.1 at 125.68 W; 1992 M6.45/6.57 at 124.56 W); >= 54 yr x assumed 3.5 cm/yr >= 1.9 m vs FFM mean ~1 m, peak 2.3 m (consistency box).
  - b-value Mc 2.9: west 0.86+-0.08, rupture 0.73+-0.10, east 1.07+-0.04 (unstable; table only).
- 2024 west side:
  - Apr-May swarm, largest M3.99 5th in time (swarm-like); repeats with pre-M7-defined families 2 vs max 2 in other 7-week windows -> NOT unusual. My interim 'more than any other window' is withdrawn: 3 of 4 events defined by post-M7 partners.
  - F6107 first event 2024-12-05 06:30 UTC M2.35 6 km W of the hypocentre, 12 h before the M7; hindsight base rate (pre-M7 events within 10 km gaining only post-M7 partners) 2.7-6.2 % excluding F6107.
- After M7 (2 d..): peak-slip stretch 5/35 M>=2.9 non-Mh events in >=3-event families vs strip 0/30 (two families, P 0.057); 3 of 4 such families in the slipped stretch repeat > 1 yr after (full membership).
- Edge/E5 dropped (hindsight, 5 km = scatter).
- Figures: figures/m7_before_after_draft.png (2024 3-month windows vs 14 min-30 d), figures/m7_profile_draft.png (slip, repeater share per segment, time-longitude), figures/ferndale_leadup_draft.png (Ferndale lead-up: the four nearest families active in the year before, found among all families: F4725, F4815, F4749, F4878 at 10.3-11.0 km; F4676 16.7 km; F2551 inactive). All on the page v11-v12 (https://claude.ai/artifact/6edd8wh4X6qSuVxTnYV1PQ).
- Offered (not started): rerun west-flank comparison with the looser west_90 rule; extend the repeater search back to 2000-2008.

## 2026-11-29 — M7.0 looser-rule check (user: "looser-rule version now")
- scripts/sci_m7_locked.py loose (fixed_90 / west_90) -> data/sci/m7_locked_90/. M>=2.9 pre-M7 within 10 km of the trace: west flank 125.3-125.1 W (west run) 11/40 (28 %); slipped stretch 125.1-124.65 W (old run) 4/70 (6 %; R_hyp 3/35, R_peak 0/20, R_fade 1/15); creeping strip 32/108 (30 %, 16 families). Fisher: slipped vs strip P 4.5e-5; west flank 11/40 vs west-run hypocentre segment 2/35 P 0.013; west flank vs strip P 0.84. All M: west flank 29 %, peak-slip 7 %, strip 47 %. Null-pair links 10 (0.90) vs 6 (0.95) of 21,643 west test pairs. Added to the page (v13) as a sensitivity paragraph; strict rule remains primary.
- 2026-11-29 Literature search for the page findings: papers/lit_creep_repeaters_MTJ_2026-11-29.md (33 verified refs; flags: Yoon & Shelly 2024 doublet Mw 6.1/6.0 vs our ML 5.65/Mw 6.2; Pollitz 2025 M7 nucleation 20-30 km; Atterholt 2025 stall then supershear; Liu 2026 no pre-M7 accelerating slip).
- 2026-11-29 Priority check (M7 gap): rupture end at the repeater-dense creeping zone already stated (Ulrich et al. 2025 preprint; Pollitz et al. 2025 snippet); repeater afterslip after M7 (Mohanna et al. 2025 ESSOAr, closest competitor, full text unread); new sequences (Song et al. SSA 2025, withdrawn). Not found: pre-M7 repeater-poor slip patch (detection-matched), two-sided flanks, filling of the slipped segment. Details papers/lit_creep_repeaters_MTJ_2026-11-29.md.

## 2026-11-29 — Dynamics page v14
Added the strict-vs-looser repeater-rule profile (figures/m7_profile_rules_draft.png -> web/dynamics/data/m7_profile_rules.png) to the M7.0 section, right after the looser-rule paragraph. Artifact https://claude.ai/artifact/6edd8wh4X6qSuVxTnYV1PQ v14.

## 2026-11-29 — Dynamics page v15 (fix)
Page was broken since v13: an unescaped apostrophe ("catalog's 54 years") in a single-quoted JS string in the Holds/Limits table (line 296) threw a SyntaxError, so no charts drew (0 SVGs). Replaced it with a typographic apostrophe; headless check: no errors, 25 SVGs. Republished as v15.

## 2026-11-29 — Dynamics page v16: manuscript layout
User asked for a paper look ("not like an AI website"), white background. Restyled web/dynamics/index.html: white page, STIX Two Text serif body (justified), Source Sans 3 for chart labels; title block, Abstract, Key points; numbered sections (Data and methods moved to section 1, no longer collapsed); 12 numbered figures with captions below (s1 intro and radiate legend text moved into captions); booktabs Table 1 (holds/limits); References (Bakun 1984; Materna et al. 2018; Nadeau & Johnson 1998). Supporting Figures S1/S2 stay collapsible. "your selection" wording in chart tooltips/labels changed to "atlas selection"/"creeping patch S". No content numbers changed. Backup of v15: scratchpad index_v15_backup.html. Headless check: no JS errors, 25 charts.

## 2026-11-29 — Repeater tides (user: "final check: how do the repeaters respond to tides")
Earlier answer (2026-11-25, sci_repeater_tides.py): no detectable M2 modulation in 1002 NCSN repeater events 2015-26 (-0.02 +/- 0.08, limit ~12-16%), astronomical phase only. New plan (scratchpad plan_tides_repeaters.md, copy data/sci/plan_tides_repeaters.md): full 2008-26 repeater set, tidal stress (body + SPOTL ocean load incl. direct water load offshore) on the MFZ/slab planes, Schuster + modulation fits, creeping patches vs ordinary quakes, sensitivity through time before the doublet/M6.4/M7 (Tanaka-style), synthetic recovery test for power. Sent to Fable plan review.

## 2026-11-29 — Repeater tides v2 (scripts/sci_repeater_tides_v2.py -> data/sci/repeater_tides_v2/)
Fable plan review GO-with-changes; Fable code review NO-GO -> fixed (my common integer-day shift null was an identity for the phase-free amplitude; replaced by independent shifts per 30-day block, 1000 draws; Bernoulli thinning in the synthetic recovery test; Q3 null without overlap, leave-window-out background, block-shift p; diurnal off-tide band; same 80 km volume). Run ~10 min single-thread.
- Data: 1104 repeater events (allM, within 80 km), 904 kept after excluding 60 d after each of 11 M>=5.5; 3166 ordinary M>=2 kept.
- M2 amplitude (signed, day-block debiased; p from block-shift null; 5 predeclared groups -> p<0.01):
  all repeaters 0.02 +/- 0.08 (p 0.33) -> none; ordinary all -0.03 (p 0.68).
  ONSHORE repeaters (E of 124.35 W; 174 events, 89 families, median depth 18 km): 0.33 +/- 0.16, p 0.007 (all-times 0.20; M>=2 0.34); ordinary quakes onshore 0.05 (p 0.23). N2/O1/K1 not detected (O1 -0.09).
  patch S repeaters 0.18 +/- 0.18 (p 0.09); O1 0.21 (p 0.03, not corrected); ordinary in patch S -0.14 (none).
  creeping zone 0.08 (p 0.17); Mendocino offshore -0.15 (p 0.87); deep>=20 km (report only) 0.19 (p 0.06).
- Power (synthetic recovery, 80%): all ~0.15; creeping zone ~0.27; patch S, offshore, onshore ~0.33-0.38.
- Q3 (last 3 yr before vs 2008-18, projected on full-set phase, which is itself noise p 0.33): doublet repeaters +0.06 (p 0.40-0.50; detectable 0.31); doublet ordinary +0.17 (p 0.03-0.07); M6.4 repeaters untestable (11 events); M6.4 ordinary +0.30 (p 0.09-0.18); M7 repeaters -0.09 (p 0.6), ordinary -0.01.
- Reading: no regional tidal response of repeaters; onshore repeaters respond to the M2 tide (~33%), like the onshore LFEs (0.20-0.32), while ordinary earthquakes there do not. No measurable rise in repeater tidal sensitivity before the ruptures (limit ~0.3-0.4). Stress-model stage (offshore load, FE kernels 5-15 km) not run.

## 2026-11-29 — Dynamics page v18: tides section
Added section "Onshore repeaters follow the tides; ordinary earthquakes there do not" (before Aftershocks of the doublet) with Figure 13 (figures/repeater_tides_draft.png from scripts/fig_repeater_tides.py -> web/dynamics/data/repeater_tides.png) and a Holds/Limits row. Numbers from data/sci/repeater_tides_v2. Tidal-stress model (phase interpretation) still not run.

## 2026-11-30 — Slip atlas v20: M>=4 diamonds
User: show M>4 earthquakes in the 3-D atlas (the M5.21 2020-03-18 nc73355700 and M5.12 2021-07-18 nc73594531 near the Mw 6.2 are ordinary ComCat events, not repeaters, so they were only small grey dots). Added layers m4 (hollow ink diamond, size 14+6(M-4) px, M 4-5.5; M>=5.5 keep their stars) and m4rep (ink diamond with a depth-coloured dot when the event is itself a repeat: 4 events, incl. nc73666136, the M3.98 repeater 5.7 h before the doublet, rounded to 4.0 in the atlas catalog); toggle "M >= 4 earthquakes (diamonds)"; two key entries. 274 M>=4 events. Artifact https://claude.ai/artifact/Rph3auCYcwcWXQAip64TyF v20; backup scratchpad atlas_backup.html. Diamonds tried on the dynamics page Figure 1 were reverted at the user's request (page stays v18).

## 2026-11-30 — Slip atlas v21: rolled back the diamonds, stars for M >= 5
User: no M>=5 event is a repeater (only two M>=5 pairs were comparable: 2015 M5.7 / 2021 ML5.65 median CC 0.24, 2020 M5.2 / 2021 M5.1 median CC 0.26, 1-12 Hz, not suited to M5s), so roll back the v20 diamonds and show stars for M >= 5 instead of 5.5. index.html restored from v19 (scratchpad atlas_backup.html) + star size 5.5 + 4.5 (M - 5) px, timeline stem height (M - 4.8)/2.2, key and about text "M >= 5"; data/quakes.json rebuilt with M >= 5.0 (17 -> 35 events; old entries unchanged); scripts/make_slip_atlas_web.py threshold changed to 5.0. Labels still only for M >= 6. Artifact v21.

## 2026-11-30 — Dynamics page v19: Figure 1 clipping fixed
Depth sections now span hypocentre depth +/- 16 km and +/- 16.5 km across, so the whole 15 km circle shows; axis title moved below the tick labels; M5.21/M5.12 star labels shortened and placed beside the stars; timeline event labels moved above the raster (no overlap with date ticks or repeat ticks). No numbers changed.

## 2026-11-30 — Publication figures started; dynamics page v20 uses the new Figure 1
User asked for publication-quality figures for all page figures and did not understand the running 12-month count panel.
- scripts/paperfig.py: shared style (AGU widths 95/190 mm, Nimbus Sans 7 pt, panel letters, Okabe-Ito/blue ramp, PDF + 600 dpi PNG to figures/paper/).
- scripts/fig01_families_near_hypocentres.py -> figures/paper/fig01_families_near_hypocentres.pdf/png: per rupture (a) true-scale depth section, (b) repeats of active families in the final 2 yr with M>=5 stars above, (c) repeats per 12 months ending on the rupture anniversary since 2013 (replaces the running count). Final year 24/13/6 vs highest earlier year 17/5/4 (the running monthly windows gave 20/6/5; same final values).
- Page v20: interactive Figure 1 rows replaced by the image (web copy 2200 px), static caption with the bar numbers, drawRows() no longer called; p-gap text says "any earlier year since 2013 (Figure 1c, f, i)".

## 2026-11-30 — Patch near the M6.4 crept before (2015-16 swarm); page v21; all figures being redone
- The four new 2021-22 families near the M6.4 (F4725, F4815, F4749, F4878; 40.47-40.49 N, 124.31 W, 19 km) sit within 1-2 km of F2702 and F2716 (40.50 N, 124.30 W, 18 km), which repeated in a swarm of ~25 events (M1.1-2.9) within ~2 km, 2015-12-19 to 2016-03-11, with no local M>=4 trigger (nearest M4.3 24 km, M4.4 38 km, both in early January after the swarm began). F2551 at the same spot repeated 2015-07 and 2020-07. -> the patch creeps in episodes; 2021-22 episode followed by the M6.4. This is the '16 bar (4 repeats) in Figure 1i, now annotated.
- Page v21: Figure 1 image updated, sentence added to the M6.4 section, caption line.
- User: other page figures are low resolution / not publication quality -> all to be redone in scripts/paperfig.py style (figures 2-13, S1, S2) by four parallel agents, brief scratchpad fig_brief.md; outputs figures/paper/figNN_*.pdf/png; integration into the page after the user sees the drafts.

## 2026-11-30 — "patch S" renamed "Petrolia creeping patch"
User OK. Page v22: defined once in section 3 (40.27-40.345 N, 124.645-124.455 W, 17.5-25 km, 64 families; part of Materna et al. 2018 creeping zone), all page mentions renamed; the four figure agents told to use "Petrolia creeping patch" and avoid bare S/D letters. Analysis scripts and data keep the internal name S.

## 2026-11-30 — Publication figures 2-13, S1, S2 drafted (four agents, brief scratchpad fig_brief.md)
Scripts scripts/fig02_patchS_repeaters.py, fig03_creep.py, fig04_slab_m5.py, fig05_doublet_timing.py, fig06_ferndale_leadup.py, fig07_m64_families.py, fig08_aftershock_spread.py, fig09_rupture_maps.py, fig10_m7_profile.py, fig10_11_m7_common.py, fig11_m7_rules.py, fig12_m7_maps.py, fig13_repeater_tides.py, figS1_synthetic_tests.py, figS2_aftershock_front.py -> figures/paper/*.pdf/png (paperfig style). Same data/numbers. Sent to the user as drafts; not yet on the page.
Text/caption corrections found while redrawing (to apply when integrating):
- Fig 4: deep families "repeated 2-5 times" -> 2-5 events (1-4 repeats) in the first two months (F4390 2, F4401 4, F4410 5 + one 2 d after the doublet); 27 cm per family OK.
- Fig 8 / p-rad: doublet "typical 6-7 km" in the first 10 d -> bins 7.3, 7.0, 6.8, 11.0, 6.2 km, i.e. 6-11 km. "Existing families repeated in excess only in the first 10 d": doublet yes (4 vs 0.51, P 0.002); M6.4 2 vs 0.5 (P 0.09), not significant.
- Fig 7 tick colours now as Fig 1 (blue = existed before, black = new) - page caption had the opposite.
- Figs 10-11 panel (a) is depth-averaged slip (peak 1.17 m); text 2.3 m is the peak patch slip -> caption "depth-averaged slip".
- Fig 10 keeps the east-catalogue west-flank point 0/19; Fig 11 omits it (old script) - consider dropping in Fig 10.
- Fig 2 shared axis now starts 2008 (page started (b),(d) at 2012); Okabe-Ito depth colours; open diamond = first event.
- Fig 5 adds the S arrival at 8.3 s (2.7 s before the Mw 6.2), from the text.
- Fig 9 legend lacks the grey stars (M >= 4.5 of earlier windows).

## 2026-11-30 — Dynamics page v23: all figures replaced by publication figures
All 13 figures + S1 + S2 on the page are now static publication figures (web copies data/figNN.png, 2200 px two-column / 1100 px one-column; originals figures/paper/*.pdf/png). drawAll() emptied (no interactive charts left); S2 and S1 inside their details blocks. Captions rewritten with panel letters. Text/caption corrections applied: Fig 4 "2-5 events (1-4 repeats)"; p-rad "typically 6-11 km (6-7 km in most bins, 11 km at 1-3 d)" and existing-family excess "4 vs 0.5 (P 0.002) after the doublet, 2 vs 0.5 (P 0.09) after the M6.4"; M7.0 "up to 2.3 m (about 1.2 m averaged over depth)"; Fig 10 caption "depth-averaged slip"; Fig 7 tick colours as Fig 1. Headless check: no JS errors, all text filled, all images load. Backup of v22 scratchpad index_v22_backup.html.

## 2026-11-30 — PARKED IDEAS 2026-11-30 (user: "add these to ideas to pursue a bit later")
1. New vs reactivated patches after each big quake (repeats of pre-existing families vs families born after the quake). Start: data/sci/slip_history families.csv (born_after_quake), response_matrix.csv (rep_newfam_*).
2. General M >= 5 activation test: do repeater families activate before M >= 5 earthquakes? Motivating case: F4725/F4749/F4815/F4878 before the 2022 M6.4, same spot as the 2015-16 swarm (F2702, F2716).
3. Tidal-stress model for the onshore repeaters (M2 0.33, P 0.007; data/sci/repeater_tides_v2): body tide + SPOTL ocean load; FE kernels 5-15 km (new file), offshore direct-load validation, two fault planes (Fable plan review changes 3, 4, 9).
4. Low-frequency (0.05-1 Hz, unclipped broadband) correlation, moment tensors and relative relocation of the two M5 pairs: 2015-01-28 M5.7 (nc72387946) / 2021-12-20 ML 5.65 (nc71127029); 2020-03-18 M5.2 (nc73355700) / 2021-07-18 M5.1 (nc73594531). 1-12 Hz CC median 0.24 / 0.26.
5. M7.0 "Related work" paragraph on the page (Ulrich et al. 2025; Pollitz et al. 2025; Mohanna et al. 2025) — user to read Mohanna et al. first (papers/lit_creep_repeaters_MTJ_2026-11-29.md).
Earlier parked: extend repeater search to 2000-2008. Memory file user-ideas-to-return-to.md updated.
