# Repeater catalog 2008–now at 56 stations — plan (2026-11-27)

Goal: repeating-earthquake catalog 2008-now for time-lapse tomography of the whole MTJ region
(39.8–40.8 N, 125.2–123.2 W, 0–35 km), plus a per-cluster x station quality table (which stations
record each repeater well, over which years).

## Inputs
- Catalog: NCEDC fdsnws/event M>=1.5, 2008-01-01..2026-11-27, same box -> data/sci/repeaters_2008_2026/ncedc_events.txt (8000 events).
- Candidates (unchanged rule from scripts/sci_dvv_deep_shallow_repdl.py): catalog neighbour <=2 km (depth scaled /1.5),
  |dM|<=0.5, >60 d apart -> 6177 events (candidates.csv).
- Waveforms: origin -10..+60 s, 56 stations (data/sci/repeater_stations/final_stations.csv), channels HH?, EH?, SH? all
  locations, NCEDC -> data/sci/repeaters_2008_2026/wf56/{evid}.mseed (running).

## New script scripts/sci_repeaters_2008_2026.py (per-station processing; old 9-station code kept unchanged)
Old code held all stations in one (n_ev, n_sta, 3, 7000) array: 29 GB at 56 stations -> per-station memmaps instead.

1. load: one pass over events (Pool). Per station pick ONE channel set per event: band priority HH > EH > SH,
   location = the one with most components (ties: lowest code). Resample to 100 Hz if needed (PB/BK may be 100/200).
   Demean, taper not needed (bandpass later on full 70 s). Write 1-12 Hz bandpassed float16 into
   arrays/{NET.STA}.npy (n_ev, 3, 7000) open_memmap (NaN = missing; vertical-only stations fill comp 0 only).
   Keep band/location per event x station in meta (instrument era: SH->EH Nov 2011 at NC short-period, etc).
   Gaps: require >=90% of the window, else missing (as before).
2. pairs: same candidate-pair rule as before (<=5 km horiz, <=5 km depth, |dM|<=0.5). Per station: window
   P-1 .. S+5 s (homogeneous Vp 6.0, Vs 3.5 from catalog location — same window for both events of a pair),
   CC with lag +-1 s per component, mean over components with data. NEW: SNR per event x station =
   RMS(P-1..S+5) / RMS(0.5..P-1.5 s pre-event), 1-12 Hz. Output pairs_cc.csv: i, j, sta, cc, lag, ncomp,
   snr_i, snr_j, band_i, band_j.
3. clusters: as before — repeater pair if CC>=0.95 at >=2 stations (and cl90 at 0.90), connected components.
   NEW: count a station only if snr_i, snr_j >= 5 (avoids noisy distant stations). Report how many clusters
   change if the SNR rule is dropped (comparability with the 2015-2026 catalog: 353 clusters / 1002 events).
4. quality table cluster_station_quality.csv: for every cluster x station: n events with data, n member pairs
   with CC>=0.9 & SNR>=5, median CC, first/last usable event time, time span, bands used (era flags).
5. Validation: (a) 2015-2026 part vs the existing catalog (data/sci/dvv_deep_shallow/rep/clusters.csv):
   recovered fraction of old repeater pairs; (b) per-station CC distribution vs distance; (c) a few
   waveform overlays per station type (NC SP vertical, PB borehole, broadband) for 2008-2014 clusters.

## Notes / risks
- 2008-01..2008-09 no PB boreholes; pre-2011-11 NC short-period are analog SH (lower dynamic range).
- Pairs across instrument changes (SH->EH, logger changes) are still valid for detection (waveform shape),
  but flagged for later time-lapse use.
- Clock problems (KMR, KMPB drifts; B933 after 2022) do not affect detection (CC with lag); flagged for tomography.
- Disk: arrays ~14.5 GB float16 on /home (113 GB free).
