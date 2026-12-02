# Code review: sci_dvv_nearfar_back.py (2026-11-30)

**Verdict: GO-with-fixes. 2014 results hold in weakened form; most 2022 results change, because the 2022 "fixed" sets are not fixed.**

Checked OK: entity selection (LP `select`, 0.05-0.1 broadband only; IS `SPAN2008`, `ok_series`, ZZ+TT); units; alignment (all LP/IS/SC arrays 6902 days, 2008-01-01..2026-11-23; SC dates contiguous, no station skipped); back-stack convention (value at d = days d-n+1..d for all three, so the event test is t0+1..t0+n vs t0-n..t0-1, event day excluded); REF referencing; near definitions; l.149-150 match `stat`; figure.

## Required fixes
1. **Sets are not fixed in 2022 (l.121, 130).** 70 % coverage does not mean present at both test days. Near entities at t0-1 -> t0+n, M6.4, 30-day: LP 39 listed, 24 -> 19 (18 on both); LP 0.05-0.1 22: 15 -> 11; IS 26: 15 -> 15 (26 before the pre-window); far 205 -> 133. 2014 is clean (all present). Use per-entity steps over entities finite at both days, then median(near) - median(far); report those counts.
2. **Null uses a different set each day (l.143-146).** Apply the same both-days rule and require >= 50 % of the episode's entities.
3. **Pre-event null (l.144)** excludes quakes within +-(n+10) of i, but the windows span i-2n..i-1; exclude i-2n-10..i+10.
4. **n_eff (l.151)**: the statistic spans 2n days, so n_eff ~ n_null/2n (~100, not 201). Same-season = 13-18 years, 1-2 independent values each: "0 %" means no better than ~1 in 20. Write a same-season n_eff.
5. **2014 tests overlap.** "Swarm start" post-window (03-03..04-01) holds 22 post-M6.8 days; M6.8 pre-window holds 8 swarm days. They are one signal, not two; at n=10 swarm start is not unusual (LP 0.1-0.2 11 %).
6. **No cc mask / minimum days** on LP/IS (`s{n}_both_cc` unused); SC stacks accept 1 day of 30. Minor: l.87 comp-average is not referenced per comp.

## NOTES.md results (30-day; my rerun with fixes 1-2; % of null, same-season)
- **2014 LP 0.1-0.2 swarm start**: -0.042 (5 %; 1.6 %), was -0.063 (2.5 %). Holds, weaker.
- **2014 IS 0.1-0.3**: swarm start -0.048 (3.4 %; 0.7 %); M6.8 -0.038 (7 %). Holds.
- **2014 IS 0.3-0.6 M6.8**: -0.024 (5.9 %). Marginal.
- **2014 SC 1-3**: M6.8 -0.029 (5 %), swarm start -0.024 (9 %); 4 stations -0.01..-0.08. Marginal.
- 2014 pre-swarm "nothing": safe.
- **2022 SC 1-3 M6.4**: -0.206 (0.3 %). Safe but thin: stations -0.27, -0.03, -0.28.
- **2022 IS 0.1-1 M6.4**: -0.042 (0.4 %; 15 pairs). Safe.
- **2022 IS 0.5-1 pre-M6.4**: -0.024 (15 %). UNSAFE (17 -> 14 pairs).
- **2022 IS 0.5-1 doublet**: -0.041 (5.6 %). Marginal.
- **2022 SC 0.3-0.6 pre**: -0.268 (0.2 %) but stations -0.35, -0.22, -0.03, and +0.07 at the M6.4 itself. Not a result.
- **2022 LP 0.05-0.1 pre**: -0.081 (12 %). UNSAFE.
- **Missed: LP 0.2-0.3 M6.4** -0.054 (0.35 %; 18 near pairs; 10-day -0.096, 0.3 %); script gave -0.023 (16 %).

The two statistics differ by 0.02-0.04 % even with fixed sets (2014 LP 0.1-0.2), the size of the effects: quote per-entity values only.

Check script: scratchpad `nf_check.py`, `nf_check.out` (not in repo).
