# Plan v2: Vp/Vs around the Ferndale fault, static 3-D + time change as block estimates / upper bounds (user 2026-12-01)

Supersedes plans/ferndale_timelapse_vpvs_plan.md after the Fable review (plans/ferndale_timelapse_vpvs_review.md, GO-with-changes).
Same event set as the hypoDD relocation (1162 events, run_main), same NCEDC picks (<= 100 km).

## Epochs (counts checked by the reviewer)
E1 Jan 2014 - Petrolia doublet (449; split E1a 2014-18 = 322, E1b 2019-21 = 127 for a real-data null), E2 doublet - M6.4 (124, low power),
E3a M6.4 + 0-30 d (264), E3b 30 d - M7.0 (227), E5 after M7.0 (98, low power). Sensitivity: E1 without 2014.

## Step A — data-space check first (decides whether step C can find anything)
- For each event-station pair with both P and S picks: S-P time residual r = (tS - tP)_obs - (TS - TP)_3D (rays, fixed hypocentre).
- Per fixed station x source block x epoch (blocks: slip patch x 0..16, |y| <= 2, z 14..22 km; interseismic-cluster box x 5..10,
  y -7..-4, z 17..20; Fortuna box x 26..31, |y| <= 2, z 16..20; deep band y -12..-3, z 22..28), median r and bootstrap over events;
  same stations, same instrument band (EH/HH/HN separated), magnitude-matched where possible. Changes E_k - E1 per station, then
  combined over stations. Also E1b - E1a (no big quake) as the real-data noise floor.
- If no block changes beyond ~20-30 ms, the 4-D inversion cannot find more: report the bound in Vp/Vs (d(S-P)/(S-P)).

## Step B — static 3-D model
- S-P times (same event, same station: ~10k) for d ln(Vp/Vs), P absolute times for d ln Vp; per-event dt0 free (P only); dx fixed by
  default (ladder of dx priors 0 / 0.2 / 0.5 / 1 km reported); station terms per code x phase x band (EH/HH/HN).
- Grid in fault coordinates: 5 x 4 x 4 km source region, coarse outer grid over the whole ray volume (no sector blocks).
- Dense normal equations / Cholesky (as scripts/sci_repeater_4d.py) for resolution and covariance; Huber reweighting; checkerboard.
- Reference S model: Vp/1.78 (hypoDD) vs the Furlong 3-D S model: report static residual rms by epoch and source block for both and
  use the one with smaller position-dependent residuals.

## Step C — time change as block estimates (not cell maps)
- Pre-declared blocks: slip patch (E3a, E3b vs E1) and interseismic-cluster box (E2 vs E1). Unknown per block per epoch:
  d ln(Vp/Vs) (and d ln Vp from P), only from rays to station-phase-bands with >= 30 picks in both E1 and the epoch; common-station
  system is primary; a run with per-epoch station terms as check.
- Noise floor: (a) static-earth synthetic null with the real geometry, location error and unmodelled heterogeneity scaled to the
  real residual rms (100-200 realisations); (b) E1b vs E1a; (c) random labels within E1 for the E2 comparison.
- Detection limit: inject -1 / -3 / -5 % Vp/Vs in the block into synthetic picks, re-run hypoDD (35 s), invert; detection limit = the
  smallest injection recovered above the (a) floor.
- Checks: M >= 2 only; no HN; E3a without the first 2 days; P-only run (should show no Vp/Vs signal by construction).
- Report per block: estimate, (a) floor, (b) value, dx-ladder range, injection recovery, side by side. Cell maps only exploratory.

## Step D — in-situ Vp/Vs (Lin & Shearer 2007), independent check
- Differential P and S times of event pairs within 2 km at common stations, per cluster per epoch (Fortuna, interseismic clusters,
  aftershock clusters); robust total least squares; bootstrap over events. Before/after only where a cluster exists in both epochs.

Outputs data/sci/ferndale_4d/; figures as drafts to the user. Pre-declared: E3a - E1 and E3b - E1 d ln(Vp/Vs) in the slip-patch block,
E2 - E1 in the interseismic-cluster box, each with (a) floor and injection detection limit.
