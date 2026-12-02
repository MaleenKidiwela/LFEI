# Plan: do sudden slab earthquakes trigger aseismic slip on the plate interface above? (user idea, 2026-12-01)

## Idea (user)
When the top of the Gorda slab slips suddenly (intraslab M6+), the plate interface 2-4 km above it is loaded.
Where the interface is locked and strong it just stores the stress; where it is partly coupled or creeping it slips
aseismically (afterslip). Shelly et al. 2024 (Sci. Adv. 10, eadl1226) proposed this for the 2022 M6.4 from 2 months of GNSS
(<= ~4 cm interface slip, mostly S of the rupture; dCFS on the interface > 200 kPa near the rupture; no thrust aftershocks).
User has seen shallower repeaters along the same fault line.

## What we already see (quick look, figures/repeaters_alongfault.png, scripts/fig_repeaters_alongfault.py)
- 38 repeater families (98 events, sci_creep catalogue fixed_90 uniform) within +-8 km of the 2022 fault; 98 % hypoDD-relocated.
- Fortuna zone (x 28-31 km): 2014 Fortuna-swarm repeaters at 17.6-18.7 km (0-1 km below Slab2, ~17.5 km);
  NEW families from the 2022 M6.4 on at 15.2-15.7 km (~2 km ABOVE Slab2, ~1.5 km NE across the fault), one (fam 4318)
  repeating until 2026-04. Matches Shelly's "linear aftershock zone in the Fortuna cluster 1-2 km shallower".
- x 9-13 km: post-2022 families at 15.6-16.8 km, near Slab2 (14.7-15.2). Family 5812 after the 2024 M7.0 at ~12 km (4 km above Slab2).
- Most other families (x 6-9 km, 2021-2023) at 17-19.5 km, inside the slab (with the aftershocks).
- Earlier results (NOTES 2026-11-29, sci_creep): Petrolia repeaters 8-9x after 2015 and 2022; Cape offshore 14x after the
  2021 doublet; post-quake p values still to be recomputed after the fix noted on 2026-11-29.

## Hypothesis and predictions
H1: slab quakes trigger interface afterslip. Predictions:
 P1 families AT the interface (not in the slab) start or speed up after slab quakes, and keep repeating for months-years (creep-like), unlike in-slab aftershock repeats that die out in days.
 P2 they sit where the slab quake raised the Coulomb stress on the interface (thrust sense), not where it lowered it.
 P3 the pattern recurs for every slab quake close enough to load the interface near our repeaters, and not on random dates.
 P4 (weak) GNSS south of the rupture moves opposite to the coseismic motion for ~2 months (Shelly Fig 4B), more than on random dates.
H0: shallow families are ordinary aftershocks on structures in the upper slab or upper plate; their depth near the interface is location error / Slab2 error.

## Data
- Repeaters: data/sci/continuous_creep/creep_events_fixed_90_uniform.parquet (+ fixed_95, epoch variants for robustness); family table creep_families_*.csv (set = creep / burst).
- Relocations: data/sci/ferndale_hypodd/run_main/reloc.csv (28 check runs in checks_metrics.csv for depth precision); Shelly DS1 relocations (data/faults/ffm/shelly2024/DS1-MTJ_2022_relocations.csv) for an absolute-depth cross-check of the shared events.
- Interface models: Slab2 (data/slab/cas_slab2_dep_02.24.18.xyz), McCrory 2012 (data/slab/mccrory), and the depth difference between them as the interface uncertainty.
- Slab quakes and slip models: 2022 M6.4 (Shelly depth-constrained FFM, data/faults/ffm/shelly2024); 2021 onshore Mw 6.0 (Yeck et al. 2023 data release, ScienceBase 636a7ebbd34ed907bf6a6904, to download; point source as fallback); 2010 M6.5, 2014 M6.8, 2016 M6.6 offshore (USGS FFM or point source; far, mostly controls); 2015-01-28 M5.7.
- Stress code: scripts/sci_fd_stress.py (cutde half-space, reviewed) — reuse its geometry handling; receiver = interface (Slab2 strike/dip at each family, thrust rake = plate convergence, also rake-free max shear).
- GNSS: data/sci/gnss/near_clean.csv.gz (CME removed); Shelly postseismic offsets for 2022.

## Steps
1. Depth classes. For each family: median relocated depth, its precision (spread over the 28 hypoDD runs), depth relative to Slab2 and to McCrory. Classes: interface (within +-delta of the interface, delta = max(1 km, |Slab2 - McCrory|/2 + precision)), slab (deeper), upper plate (shallower). Cross-check absolute depths on events shared with Shelly DS1 (median depth offset).
2. Repeat behaviour per family: duration, recurrence, set (creep vs burst), onset relative to each quake; Omori-like decay (dies in days) vs sustained repeats.
3. Stress. dCFS (thrust on the interface; mu' 0.4, also 0.2/0.6) and shear stress change at each family's interface point, from each slab quake. Variants: depth-constrained vs unconstrained 2022 model, Slab2 vs McCrory geometry.
4. Test P1/P2: per quake, compare post-quake rate change (30 d, 1 yr vs the between-quake rate, sci_creep normalisation) between interface and slab families, and between dCFS > 0 and < 0 families. Statistic: rank correlation / logistic regression of 'started or accelerated' on dCFS and class. Uncertainty: family bootstrap; random-date null test (same windows at random dates without M>=5.5 within 100 km); class-label permutation.
5. Test P3: repeat for each slab quake; stack across quakes; report quakes whose loading is too small to expect a response (controls).
6. Test P4: southern-group GNSS east residual after each quake (Shelly groups), 2-month change vs random dates.
7. Synthetic recovery test: inject a sustained repeat sequence at interface depth in dCFS > 0 cells into a shuffled catalogue; check the statistic recovers it at the observed family counts.
8. Figures: along-fault and across-fault sections with interface lines, families coloured by class and by dCFS; time plots of interface vs slab families per quake.

## Caveats / risks
- Absolute depths: Slab2/McCrory differ by km here; relocation depth bias vs Shelly; this decides the class of the 15-16 km families.
- Detection: aftershocks mask small events for days; Mc changes (2019 network); repeaters are M2.0-2.8 near the cut.
- Few families (tens): low power; must state bounds, not only detections.
- Repeaters as 'creepmeters' assume the surrounding fault creeps; in-slab repeats right after a quake may be aftershock re-rupture.
- Decimal-year convention: one Fortuna event at 2022.97 plotted in the pre-M6.4 colour; use exact UTC times for all windows.

## Outputs
data/sci/slab_interface/ (family_classes.csv, dcfs_by_quake.csv, tests.csv, null.csv), figures/slab_interface_*.png, NOTES.md entry.
Scripts scripts/sci_slab_interface.py (stages classes / stress / tests / gnss / figs).
