# Review: slab_interface_afterslip_plan.md (Fable, 2026-12-01)

**Verdict: GO-with-changes.** The question is good and worth a section, but as written the tests mostly cannot tell
H1 (interface afterslip) from H0 (aftershocks on strike-slip structures / depth error). Three quick checks I ran
(scratch script, numbers below) already lean towards H0 for 2022, so the plan should start with the cheap
discriminating checks (depth, mechanism, source overlap) before the stress and statistics machinery.

## What I checked (quick python, read-only)
Families within +-8 km of the fault (same selection as fig_repeaters_alongfault.py), 38 families:
- **Family sizes:** 24 of 38 have only 2 events, 7 have 3. **23 of 38 have all their events within 30 days** (most at
  2022.97, i.e. inside the M6.4 aftershock sequence). Only 4318 (2022-12 to 2026-04, 3 events), 4309, 4560, 4627, 4405, 4012
  span months or more.
- **Depth vs interface models:** Slab2 and McCrory differ by **2.5-3.5 km** along most of the fault (e.g. x 6-9 km: Slab2
  14.3-14.8, McCrory 17.2-18.1). The "in-slab" families at 17-19.5 km are 3-5 km below Slab2 but only 0-1.5 km below
  McCrory. With the plan's delta = |S2-Mc|/2 + precision (~1.5-2 km), most families become "interface" and the classes collapse.
- **Absolute depth vs Shelly DS1 (266 shared events, time match +-2 s):** ours shallower by median 0.66 km (IQR 0.24-1.04),
  growing eastwards (x 25-35 km: 1.17 km). For the shallow Fortuna families **4309, 4318, 4433 Shelly gives 17.4-17.5 km,
  not 15.2-15.7 km**, i.e. at Slab2 and at the same depth as the rest of Shelly's Fortuna events. Shelly's Fortuna depths
  are themselves piled up at 17.40-17.57 km (5-75 %, n = 783), which looks like a velocity-layer artefact. So the
  "2 km above Slab2" depth is not confirmed by an independent relocation, and neither catalogue's absolute depth is good to +-2 km here.
- **hypoDD check runs:** dz_med_all over the 28 runs is 0.00-0.24 km. All runs share the velocity model and starting
  depths, so they measure **relative** precision only and say nothing about absolute depth.
- **Focal mechanisms (Shelly DS2, time-matched to repeater events):** 28 repeater events have mechanisms. **None is thrust.**
  Fortuna shallow families 4309/4318/4433: strike-slip (strike 144-147, dip 62-78, rake 151-167), the same as the
  aftershocks. 4289/4337: normal. 4405 (the "near Slab2" one at x 12.5): strike 127 / dip 14 / rake -148, so oblique
  normal on a gentle plane, not convergence-sense thrust. In DS2 all 303 Fortuna events with mechanisms (x 27-32) are strike-slip.
  The mechanisms look like cluster mechanisms (identical values within a `cl` number), so this is a statement about clusters, not single events.
- **Stress model geometry:** Shelly depth-constrained FFM is a vertical plane, 3.2 x 3.2 km cells, **Htop = 13.5 km**
  (unconstrained: 3.9 km). The fault model therefore reaches up through the interface depth, and the Fortuna families
  sit **0.6-0.8 km** from the model plane.

## Must-fix
1. **Make mechanisms the first test, not a missing item.** Interface afterslip predicts low-angle thrust
   (convergence-sense) repeaters; aftershocks on the slab fault predict the strike-slip of the aftershock zone.
   DS2 already gives strike-slip for the key Fortuna families (above). Add a stage that: (a) time-matches all
   repeater events to DS2; (b) for families without DS2, computes mechanisms or at least P-polarity agreement with
   a thrust vs strike-slip template (or waveform-correlates them with DS2 events of known mechanism); (c) states the
   prediction up front: H1 needs thrust or at least a gently dipping nodal plane consistent with the interface.
   If the shallow families stay strike-slip, the 2022 case supports H0 and the paper should say so.
2. **Replace absolute-depth classes with tests that do not need absolute depth.** Slab2 vs McCrory (2.5-3.5 km) and
   ours vs Shelly (0.7-2 km at Fortuna) are both larger than the effect. Do instead:
   - a **relative depth** test inside one hypoDD run: are the post-2022 Fortuna families shallower than the 2014 Fortuna
     families at the same x? Confirm with **direct S-P differential times** at the nearest stations (about 0.1 s per km at
     short distance; a 2-3 km offset should give ~0.2-0.3 s, easy to see on stacked waveforms) and with cross-correlation
     differential times between the two groups, not catalogue picks only;
   - an **absolute-depth sensitivity** set: classify with Slab2, McCrory, Bloch 2023 (data/slab/bloch2023) and Shelly's
     interface if given in the paper, with our depths and with ours shifted by the Shelly offset (+0.7 / +1.2 km).
     A class that flips between models is "unresolved", not "interface". Report how many families are interface under ALL models (likely 0-3).
   - Do not use the 28 hypoDD runs as depth uncertainty for the class boundary; they are relative.
3. **dCFS at 0.6-3 km from a 3.2 km-cell model is not meaningful as a point value.** The families sit within one cell of a
   vertical model plane that cuts through the interface depth, where the sign of the stress change is set by unresolved slip
   detail (the earlier review found 1.6 MPa rms raw-vs-bilinear differences at 0.5 km). Change P2 to:
   - compute interface dCFS averaged over a ~3 x 3 km interface patch around each family, with smoothed slip (as in the
     reviewed sci_fd_stress.py), and mark anything within ~3 km of the model plane as "near field, sign uncertain" unless all
     variants (depth-constrained / unconstrained, raw / bilinear / smoothed, Slab2 / McCrory, mu' 0.2-0.6) agree on sign;
   - note that with Htop 13.5 km the depth-constrained model already puts slip at the interface depth, so "slab quake loads
     the interface above it" depends on which interface model you choose; state this.
   - Use **Shelly's own postseismic slip model (ps_slip_dist_outfile.txt)** as the main spatial prediction: are the
     sustained families inside or outside the patches with inferred afterslip (mostly S of the rupture)? This is a
     cleaner P2 than dCFS sign.
4. **"Sustained vs dies in days" does not separate H1 and H0.** Afterslip-driven repeaters also decay roughly as 1/t
   (Parkfield 2004), and 2-event families give one interval, so no decay shape can be fitted. Use instead:
   - **source overlap check** (Waldhauser & Ellsworth 2002 style): for each family, event separation (hypoDD relative error
     ez is 40-60 m) vs source radius (M2 ~ 100 m). Families whose events do not overlap are aftershock neighbours, not repeats of one patch;
   - **repeater slip vs geodetic afterslip:** convert each sustained family to slip (Nadeau & Johnson, already in sci_creep)
     and compare with Shelly's <= 4 cm interface afterslip at that place. Order-of-magnitude agreement supports H1; far more
     slip than GNSS allows argues for aftershock re-rupture;
   - define "sustained" in advance (e.g. >= 1 repeat later than 30 days after the quake AND >= 3 events) and count it per class.
5. **Detection and masking.** For each quake, start all post-quake windows after the masking time (estimate from the catalogue's
   magnitude of completeness vs time, e.g. Mc(t) from the maximum-curvature method in 0.5-day bins; typically 1-3 days for
   M6.4), apply one magnitude floor above Mc for both pre- and post-quake counts (repeaters are M2.0-2.8, near the cut), and
   handle the 2019 network change. A family that "starts" after a quake may simply have been below detection before: check
   each new family's template against continuous data before the quake (template matching on the existing waveforms) before
   calling it new.
6. **Null tests must control for distance and for being in an aftershock zone.** A random-date null test (no M>=5.5 within
   100 km) will trivially reject, because quiet dates have no aftershocks at all; it only checks the false-alarm rate of the
   rate statistic. The H1-vs-H0 contrast needs:
   - a **distance-matched comparison**: interface-class vs slab-class families at the same distance from the rupture (the
     shallow Fortuna group is also at the rupture end, where all activity is high);
   - an **aftershock-expectation null**: the number of 2-event "families" you get from the 2022 aftershocks alone if you
     shuffle event times within the aftershock zone (or apply the same CC >= 0.90 grouping to a time-shuffled aftershock
     catalogue), to estimate how many short-lived families appear by chance in a dense sequence;
   - the class-label permutation and family bootstrap as planned.
7. **Fix the 2022.97 decimal-year plotting issue before anything else** (stated in caveats); use UTC times everywhere, and also
   check the sci_creep post-quake p values are recomputed after the 2026-11-29 fix (NOTES line ~2189) before reusing them.

## Should-fix
1. **Power / framing.** In practice there are ~3-6 candidate families for 2022, at most 1-2 for 2021, and none near the
   2010/2014/2016 offshore events. Frame P3 as a case study with bounds ("at most N of M families ... at 90 %"), and run the
   synthetic recovery test at these real counts (3-6 families, 2-4 events each) so the reader sees the detection limit.
2. **2024 M7.0 family 5812 at ~12 km** (4 km above Slab2): the M7 is a Mendocino-fault strike-slip event, not a slab quake.
   Keep it out of the H1 test or treat it as its own case, and check its mechanism/depth the same way.
3. **Name the H0 alternatives separately:** (a) strike-slip aftershock structure in the upper slab (mechanism + location test);
   (b) depth error (relative depth + S-P test); (c) upper-plate faulting (shallower than all interface models; mechanism).
   Each needs its own pass/fail.
4. **P4 (GNSS)**: Shelly already did this for 2022; a re-test with random dates is fine, but note GNSS postseismic signals
   south of the rupture also include viscoelastic and poroelastic contributions; keep it weak and do not count it as an independent detection.
5. **Pre-register thresholds** (sustained, interface, dCFS sign agreement) in the plan before looking at the classes;
   Fortuna and x 9-13 km were picked from the quick-look figure, so state that the tests on them are not blind.
6. **Figure**: one across-fault section at Fortuna showing our depths, Shelly depths (lines between the same events), Slab2,
   McCrory, Bloch, and mechanism beachballs of the shallow families. That one panel decides most of the story.

## Suggested order
(1) mechanisms + relative depth / S-P check of the shallow families -> (2) source-overlap and pre-quake template check ->
(3) only if some families survive as possibly-interface and non-strike-slip: stress, Shelly afterslip overlap, repeater-slip
vs GNSS, nulls. If (1) shows strike-slip at the aftershock depth, report "the shallow repeaters are aftershocks on the slab
fault structure; no repeater evidence for triggered interface afterslip above 2022 (bound: ...)".
