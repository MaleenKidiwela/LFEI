# Review: plans/fortuna_ferndale_fault_plan.md (2026-11-30)

**Verdict: GO-with-changes.** The plan is sound and cheap, but my quick checks already answer C1 (negative) and show the "line" is narrow only in the west. The claim that survives is likely "the swarm sat on the eastward continuation of the M6.4 fault, which lit up within minutes of the mainshock", not "the same patch re-ruptured".

## Quick checks (read-only; ComCat M>=1.5, 12-28 km, 60 d)
- Line fit: all aftershocks az 73.6 deg; excluding 6 km around Fortuna az 74.8 deg, Fortuna 1.3 km off. USGS FFM strike 254 = az 74 deg, dip 84. Good agreement.
- But across-strike scatter is 7 km for the full set. West of ~124.15 W the line is narrow (sd 1.6-2.4 km, az 79-80 deg; Fortuna 1.8-2.5 km off its extrapolation). East of that it is a ~20 km wide cloud; 56 aftershocks lie beyond Fortuna.
- The 60-d window contains the 2023-01-01 M5.4 (40.409 N 123.971 W, 30.6 km) and the 10:39 M4.9 (124.19 W, 26.5 km). Their aftershocks contaminate the east end.
- Fortuna box (5 km) after the M6.4: 51 events, first at 0.01 d, 23 in the first day, 33 before the M5.4. So Fortuna responded immediately.
- pairs_cc.parquet: candidates are <= 5 km horizontal, <= 5 km depth, |dM| <= 0.5, no time limit. 1900 of 3672 possible 2014 x aftershock pairs exist (median 18 stations vs 28 within 2014).
- C1 result already: 2014 x aftershock median CC 0.27, best pair-median 0.56, **0 pairs with CC >= 0.9 at >= 3 stations** (within 2014: 226 pairs, median 0.49; aftershock x aftershock: 20 pairs). Same-box comparison levels: 2014 x pre-2014 0.26, 2014 x 2015-22 0.34.
- Locations: ComCat hErr 0.3 km, depth err 0.5 km in both periods. DD has 70 swarm events but only 17 aftershocks; DD centroids differ by 0.7 km N and 1.0 km deeper (18.2 vs 19.2 km), aftershock depth IQR 4.9 km vs 0.7 km.

## REQUIRED changes
1. **Split the claim in two and state C1 as negative.** No 2022-23 event repeats a 2014 waveform; cross-period CC equals the ordinary same-box level. Report "same structure, different asperities / not the same patch" unless C2 shows overlap. Do not let the figure imply re-rupture.
2. **A1: fit the line on the narrow western part only** (west of ~124.15 W, i.e. over the FFM slip), then extrapolate to Fortuna with a bootstrap CI. That is the non-circular test. Report the full-set fit as secondary.
3. **Clean the aftershock set**: primary window 2022-12-20..2022-12-31 (before the M5.4), and exclude a radius around the M5.4 and the 26.5 km M4.9 in the 60-d version. Add a depth criterion (swarm 17-19 km vs M5.4 sequence ~30 km).
4. **B1 null**: draw swarm locations from smoothed 2008-2013 deep on-land declustered density (before the swarm, so Fortuna does not raise its own probability); report uniform as a bound. Define the strip from change 2 with its real length; say up front that with ~10-12 swarms and k = 1 the p-value will be weak (likely 0.1-0.3) and is supporting evidence only. Fix M >= 2.0 and 3 km before running.
5. **Add the productivity comparison** (answers the circularity directly): aftershock density at Fortuna vs equal-size boxes at the same along-strike distance on the line and off it, and vs pre-2014 background rate there. If Fortuna is no richer than its neighbours on the line, "aftershocks favour old spots" is not what places it on the line.
6. **C2**: use DD for the swarm but note only 17 DD aftershocks; give the 1 km depth offset with errors, and compare both to the slab2 top (17.2 km) and the FFM plane (dip 84: near-vertical fault vs a slab-top swarm cloud 0.8 km across).
7. **Add the immediate-response panel/number**: time of first Fortuna-box events after the M6.4 (0.01 d), versus the box response to the 2021-12-20 M6.2 (a control mainshock at similar distance).

## Optional
- Static Coulomb stress of the FFM at Fortuna on the M6.4 plane (ENE left-lateral) and on the slab interface; ~5-10 km beyond the slip end should be positive on the along-strike continuation. One number plus sign.
- E1 mechanisms are the strongest independent test (swarm plane parallel to az 74-80 deg, near-vertical?); promote to required if >= 3 FPFIT solutions exist.
- 2015-16 swarm: ~3-4 km south of the narrow line, beside the main slip. Show it, keep it out of the counts (B2 as written is right), call it "beside the fault".
- Mc 1.8-1.9 deep on land: the swarm median M is 1.8 (27 of 72 at M >= 2), so run the yearly ratio (D2) at M >= 2.0 too.
- Figure D: one message = "narrow western line, extrapolated, passes through the 2014 swarm; that end lit up within minutes". Map with true-scale strip and the west-only fit drawn as a line with CI fan, then the along-strike vs time panel. Put D2 and the CC result in small insets; mark the M5.4 so the eastern cloud is not read as fault.
