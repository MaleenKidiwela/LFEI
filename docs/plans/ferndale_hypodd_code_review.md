# Code review: scripts/hdd_select.py, hdd_inputs.py, hdd_run.py (2026-12-01)

**Verdict: GO-with-fixes.** The file formats, the hypoDD.inp line order, the units and the ID join are correct, and the
trial run (run_main) is a valid hypoDD run. Fixes 1-4 should go in before any run is used for a result; 5-9 are small.

## Checked and correct
- **phase.pha**: 1171 events, 45,430 picks, 15 fields per header, 4 per pick, unique integer IDs (max 75470036, fits
  integer*4 / i9-i10). Travel time = pick time - ComCat origin (full precision). No duplicate event/station/phase. No S
  before P. us6000jal4 has no picks, so it never reaches `int(e.eid)`; hdd_run drops it with `isdigit()`.
- **ph2dt read** (ph2dt.f 131-150): list-directed, matches the header written. 1169 of 1171 kept: 72873110 (6 picks) and
  72981086 (1 pick) have fewer than MINOBS 8.
- **station.dat**: 4 columns -> ph2dt and getdata.f both read the elevation; getdata.f divides by 1000, so **metres is
  right**. partials.f adds the elevation to the source depth and shifts layer tops 2..n (top layer thickened). Numeric
  codes (1023, 1582, ...) read fine: "phases at stations not in station list = 0".
- **hypoDD.inp vs getinp2.f**: line order is right, including output order sta (l=7) then res (l=8); IMOD 0 = NLAY RATIO
  / TOP / VEL; CID 0; the log echoes the 25 layers and all 3 iteration sets as intended. TOP line is ~150 characters
  (limit 220).
- **WRCT** (weighting.f 131-150): values >= 1 are multiples of the robust residual spread (MAD/0.67449, P and S pooled
  for IDAT 2); < 1 would be seconds. WRCT 6 and 4 behave as planned (CT kept 94 % and 77 %).
- **Model**: vel_p.1d step pairs parsed correctly; 4.5 km/s from 0, 4.55 from 0.5 km, ... 8.06 from 38 km.
- **hypoDD.reloc**: 2.1b writes exactly the 24 columns in `cols`, fixed widths with 1x separators. All 1160 rows join
  to the selection (no missing group).
- **MAXDATA**: 565,018 dtimes of 1,500,000 (29,125 pairs, 19 per pair). Hard bound is 46,760 pairs x ~60 = 2.8 M, so
  MAXDIST 150 or larger MAXNGH variants could approach it; see fix 1 for why that must not fail silently.

## Fixes
1. **hdd_run.py: a failed hypoDD is not detected and stale output is read.** hypoDD `stop`s with exit code 0, and an
   existing hypoDD.reloc is left untouched. Tested in the scratchpad: bad dt.ct -> exit 0, old 875-byte hypoDD.reloc
   still there. A rerun under the same tag (MAXDATA exceeded, bad model line, ...) would report the previous run's
   locations. Fix: delete hypoDD.reloc*, hypoDD.loc, hypoDD.log, dt.ct, event.sel, station.sel before running; require
   "Program hypoDD finished" in stdout and a non-empty hypoDD.reloc; same for ph2dt ("Done.").
2. **Station NP.1582 has the wrong coordinate for 933 of 992 picks.** Location codes 10 and 01 (2018-10 onward) sit at
   40.69765 N, 124.19183 W (cha_*.txt), 0.78 km east of the station-level position used (40.69901, -124.20100). The
   NCEDC distances and azimuths confirm it. It is one of the most-used near stations for the aftershocks. Fix: take
   coordinates per net.sta.loc from the channel files and give the two sites two codes (e.g. 1582 and 1582B). 1582 is
   the only code whose pick distances disagree with its coordinates by more than 0.5 km.
3. **Gross pick outliers go in at full weight.** 730 picks have NCSN |residual| > 1 s (143 > 2 s, 26 > 5 s, max 13.9 s);
   all have NCSN location weight 0. The first 4 iterations have no residual cut, and ph2dt only removes dt outliers
   beyond offset/4 + 0.5 s. Fix: drop picks with |time_residual_s| > 1 s in hdd_inputs.py (print the count). Do not drop
   all time_weight = 0 picks (11,278, mostly distance-weighted, median |res| 0.40 s).
4. **Damping is too low and results are unscreened.** CND is 266 -> 215 at DAMP 70 (target 40-80). 58 events move
   > 3 km horizontally and 11 > 5 km; 72136006 and 72727530 (a linked offshore pair) move 10.7 and 12.9 km with origin
   time shifts of ~1.5 s. Fix: raise DAMP until CND is 40-80 (expose per-set damping); add to the summary the count of
   events moved > 3 km and their IDs, and flag events with few links (nctp < ~50) in reloc.csv.
5. **hypoDD MAXDIST is measured from the cluster centroid**, not the event pair. At 100 km it drops 15 of 105 stations
   (4,701 P dtimes) that ph2dt had accepted, and it does so unevenly along the 65 km box. Set the hypoDD.inp MAXDIST to
   ~200 and let the ph2dt value (pair to station) decide.
6. **Summary line prints the wrong unit**: `rct` is in seconds; `round(out.rct.median(), 1)` prints 0.1 labelled ms.
   Use `out.rct.median() * 1000`.
7. **Not-relocated events are not listed** (plan review item 15). 1229 selected -> 1171 with picks -> 1169 after
   MINOBS -> 1165 with links -> 1160 relocated. `len(S)` in the summary prints 1228. Write a table of all selected
   events with a status column (no picks / < 8 picks / unlinked / lost in iteration / relocated).
8. **pick_table.csv is not the picks used**: it holds 45,454 rows; 24 with travel time <= 0 are not written to
   phase.pha. Apply the 0 < tt < 60 filter before writing the table.
9. **Three events have a different origin in ComCat and in the NCEDC pick table** (75096976: 2.5 s, 16 km, 4.7 km depth;
   75091996: 0.6 s, 4 km; 73821116 small). Times and start locations both come from ComCat, so they are consistent, but
   check these three in the output. Also: docstring says 0.2 km for the epoch split, code uses 0.1 km; K001 elevation
   -2 m is written as 0 (fine).

## Not checked
- Between-group link counts in dt.ct and the planned sensitivity runs.
- hdd_select.py's reused trace/zone code from poster_ferndale_fault_slip.py (read, not re-derived); the output
  selection is consistent (1229 events, unique IDs, 1228 nc + 1 us).
- Whether the events with large shifts are bad catalogue locations or runaway solutions (fix 4 will show).
