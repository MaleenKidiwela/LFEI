# Plan: common (deep, source-side) vs station-specific (shallow, receiver-side) dv/v from one repeating LFE family

Status: DRAFT for review (2026-11-26). No code yet.

## Idea (user)
Same repeating source (Ducellier family 001, template 080401.05.050, 35 km deep, 40.09N 122.88W) recorded at 18 stations.
All paths share the source region; they differ near the receivers. So the change common to all stations = deep/source-side,
the station-specific remainder = receiver-side/shallow.

## Data (exists)
- Catalogue 2004-2011, strength cc*nch >= 2: 682 detections -> 468 events (strongest within 40 s).
- Moving stacks of G=10 consecutive events (step 1 event, dated by mid-point): data/sci/ducellier/timelapse/stacks_family001_080401.05.050_min2_G10_moving_ALL.npz
  (20 Hz, 1.5-9 Hz, 0-40 s after detection, per channel, events std-normalised before stacking).
- Per-station dv/v: scripts/sci_ducellier_swave_dvv.py: one S per station (summed reference envelopes), each stack aligned on S to the
  all-event stack ([S-0.5, S+2.5] s, +-0.2 s), stretching about S over tau = S+0.5..S+5.5 s, eps grid +-2 %; channels combined by
  cc-weighted mean (Clements & Denolle). Outputs swave_dvv_..._tau0.5-5.5_<STA>.csv, summary csv.
- Current result: station trends -0.05..+0.07 %/yr, inverse-variance mean -0.0001 +- 0.0066 %/yr, reduced chi2 0.77; per-stack scatter
  0.3 % (near, high cc) to 0.8 % (far, low cc). WDC components disagree (r ~0.1).
- Extension 2012-2026 (running) will give the same for 2012-2026 incl. 2021/2022 quakes and 2024 M7.

## Model
eps_i(t) = a_i * C(t) + s_i(t) + n_i(t)
- C(t): common (source-side/deep) dv/v; s_i(t): station-specific (receiver-side); a_i: source-region weight of station i's measurement.
- Step A (data-driven, no physics): a_i = 1. Estimate C(t) and s_i(t) on a common time grid (e.g. 30-60 d bins; using block
  (non-overlapping) stacks for independence, moving stacks only for display).
- Step B (physics kernel): compute a_i (and shallow weight b_i) from a sensitivity kernel of THIS measurement:
  aligned-on-S stretching => measured eps = weighted [t K_coda(x,t) - t_S K_ray(x)] / (t - t_S) over the window, with
  K_coda from 3-D diffusion / radiative-transfer intensity (layered 1-D model, mean free path from regional coda Q; test a range),
  K_ray along the direct S ray. Integrate over a source box (e.g. within 10 km of the source) and a receiver box (0-3 km within
  ~5 km of station) and the rest. If a_i are all ~equal, Step A is already the physical answer; if they differ, use them.
- Identifiability: with free s_i, C is the cross-station mean (weighted). Constraint/prior: s_i zero-mean? NO - that would define
  away a regional shallow change. Instead: C is what is common; a regional shallow change is ALSO common -> must be discriminated by
  (i) kernel weights (receiver-box weights vary with site / distance, source-box weights do not), (ii) comparison with surface data
  (ambient-noise dv/v at the same stations, precipitation/groundwater, GNSS). State this limitation explicitly.

## Noise model (key)
- Per station and time bin: split each stack's events into odd/even halves -> eps_odd - eps_even gives the empirical noise
  (not Weaver formula, which underestimates by ~2x).
- Test 1: is the station-specific part s_i(t) larger than noise? chi2 of s_i against noise; between-station correlation of residuals
  vs distance.
- Test 2: is C(t) different from zero / constant? trend + steps with block bootstrap over stacks.

## Recovery tests (before believing anything)
- Inject into the real stacks (stretch the waveforms, like dvv_cwire --inject):
  (a) common change (e.g. -0.2 % step at a date) at all stations -> recovered in C, not in s_i?
  (b) station-only changes at 3 stations -> recovered in s_i, not leaking into C?
  (c) regional shallow change scaled by b_i -> how much leaks into C?
- Report the minimum detectable common step (2 sigma) and leakage fractions.

## Outputs
- C(t) with band; s_i(t) per station (grid + map of mean/trend/steps); noise level per station; recovery-test table.
- Figure + NOTES.md entry. Then rerun on 2012-2026 when the extension finishes (adds M7 2024-12-05, 2021-12-20, 2022-12-20 quakes).

## Questions for reviewer
1. Is the kernel for S-aligned stretching (coda kernel minus direct-ray term) right, and does alignment on S remove sensitivity to the
   source region (because the direct S path also starts there)? Could C(t) be blind to a change confined to the source region?
2. Best way to pick a time grid and combine moving/block stacks without false independence.
3. Is the odd/even split a valid noise estimate here (events not identical; repeating family)?
4. Anything that would make 'common = deep' wrong (e.g. detection-time jitter, template catalogue bias, network-wide instrument changes
   such as NC SHZ -> EHZ changes in 2011)?
