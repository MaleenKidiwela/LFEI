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
