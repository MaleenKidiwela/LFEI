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
