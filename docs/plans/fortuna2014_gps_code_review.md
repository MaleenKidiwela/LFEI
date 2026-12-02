# Code review: scripts/sci_fortuna2014_gps.py (2026-11-30)

**Verdict: GO-with-fixes.** One sign bug changes a headline conclusion (load), the deep patch is not where the docstring says, and
two smoke-summary statements are unsafe. Fix 1-5, rerun, then interpret.

Checks run (scratch only, nothing in the project overwritten): module imported, `series()` cached, Green's functions and fits
recomputed.

## Verified correct
- Okada: rake 0 on 254/84 moves the NNW side WSW (left-lateral); rake 90 lifts the NNW (hanging) side. Basis is mm per 1 m slip,
  x in m, Mw with MU 30 GPa: consistent. Fault centre passes within ~1 km of Fortuna.
- `deep_geom` strike/dip algebra (dip direction = depth gradient, strike = dipdir - 90): correct. Result 356/16, thrust moves
  the network west and up.
- Design ordering (station-major, component-minor) matches `o.ravel()` and `g.ravel()`. Null exclusion logic, delta-chi2/p_null,
  synthetic recovery (index 0 = left-lateral / thrust), episode selection and quake exclusion, figure reconstruction of
  T + part: all correct. Load vertical sign and `water_mm` sign: correct.

## Required fixes
1. **Load horizontal sign is reversed (l.138-140).** `de, dn` point station -> load, and `ur = -F...` is positive for unloading,
   so unloading moves stations toward the land. Measured: basis median E +7.1, U +44.8 mm per m; it must be E -7.1 (away from
   the unloaded land). Use `ur = +F*(1-2nu)/(4 pi mu r)`. With the sign fixed (resid): load alone dchi2 73.9, p_null 0.008,
   30 mm water removed; T+load vs T dchi2 14.5, p_null 0.005 (was 4.7, p 0.19). So "T+load adds nothing" is a bug artefact.
   Unloading of land to the east gives exactly west + up. Caveat to state: half-space, 40 GPa (Okada uses 30), uniform load;
   predicted E/U is 0.16 vs observed 0.75, so the amplitude in mm water is good to a factor ~2 at best and load alone
   under-predicts the west.
2. **Deep patch is misplaced (l.170, 177-180).** slab2 in the box is 42-73 km deep, so `z.between(30, 45)` keeps 33 nodes on the
   west edge only. Patch centre comes out at 40.50 N, 122.96 W, 43 km; tremor median is 40.4 N, 122.77 W, 31 km. Drop the z
   filter, fit the plane to all box nodes, centre on the tremor centroid, and say that slab2 (~48 km) and PNSN tremor depth
   (31 km) disagree; run both depths.
3. **noseas variants need a same-season null (l.257-260).** The all-season null puts the seasonal cycle in sigma (T chi2 = 10.6
   for n = 165), so those p-values mean nothing. With starts within 21 d of Dec 24 in other years (59 windows): noseas E -0.54
   is the most westward (0 of 59); U -3.36 vs a normal -4.14, 5 % of windows as high.
4. **Template correlation measures the translation, not the pattern (l.333-337).** `corrcoef` on interleaved E,N removes one
   joint mean, so any E-vs-N contrast correlates. With per-component network median removed: resid+cme +0.45 -> +0.03
   (36 % of null >=); resid +0.14 -> +0.08 (30 %). Remove the medians and compare the network-median vectors separately
   (template E -0.06, U +0.14; target E -0.60, U +0.80).
5. **Add model-alone detection and report deep-alone (l.294-308).** Detection is only run as T+model vs T. Deep thrust alone
   (resid): dchi2 45, p_null 0.05, 6.5 mm = Mw 6.0, physically sensible sign; T+deep adds nothing because the far-field of the
   patch is nearly a translation. Deep-alone detection: Mw 6.0 43 %, Mw 6.2 100 %.
6. Minor: map quiver with `angles='xy'` under aspect 1/cos(lat) stretches north by 31 % (l.358, 367, 374): plot dE/cos(lat).
   `med` (l.267) unused. Null windows overlap heavily (599 starts, ~50 independent): quote "1 of 599", not 0.2 %.

## Unsafe conclusions in the smoke summary
- "T+load adds nothing": wrong (fix 1). Load anomaly is now the best physical candidate for part of the signal.
- "Seasonal model creates the up": misleading. Without seasonal terms the network sinks 3.4 mm, against 4.1 mm in a normal
  year: 0.8 mm less winter subsidence, the same number as resid U +0.80. It is real but ordinary (2008, 2009, 2016, 2017 as
  large). The west is robust: most westward of 13 years in both resid (-0.60; next -0.21) and noseas.
- "T+deep adds nothing" does not rule out deep slip: Mw <= ~6.1 is undetectable and looks like T. The better argument against
  it is the template: 15 other episodes of similar tremor count give network E -0.06 mm.
- "Template corr +0.45 (13 %)": translation artefact (fix 4).
- The west signal is relative to the far stations (CME E +0.19 the other way); with CME restored it is unremarkable (30 %).
