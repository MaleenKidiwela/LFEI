#!/bin/bash
# Round 2 (data/sci/PRE2019_ROUND2_PLAN.md incl. "Revisions after Fable plan review" and the Fable code review, GO after fixes):
# IS 2008-2026 clock/assemble/dv/v/network and SC dv/v for the 13 new + 8 PB (refilled) stations. Written 2026-11-29.
#   nohup bash scripts/run_round2.sh > logs/round2_nohup.log 2>&1 &
# Order:
#   R1 (finish round 1): (a) wait for the PB EarthScope cache downloader (sci_pb_es_cache.py) and any live IS correlate;
#      (b) IS correlate 2008-01-01..2018-12-31 (resumes; fills the 2008 RETRY days and 2009) || (c) SC PB refill (pb_fill_none.csv days);
#      (d) wait for every SC download (incl. the 13-station run); one retry pass of correlate for 2008-2018 days still missing;
#      gate: abort (exit 1) if > 40 days are still missing or any correlate log has a STOP line; counts logged.
#   R2: copy SC outputs -> noise_dvv_sc_full_v27; then in parallel
#      IS: clock (2008) -> clock_clean (2008) -> assemble (2008) -> dvv (2008) -> net (2008)
#      SC: dvv 21 stations (+ collect of all 40 in the same stage) -> 60-day-back lean mode for the 21 (+ collect) -> powreg -> plot ->
#          sc_steps_2008
#      then fig_noise_coverage.py.
# Every step logs start/end to logs/round2_main.log and its output to logs/round2_<step>.log. set -e: a failing step stops its chain;
# the script exits non-zero after both chains have been waited for. Waits match processes by argv (argv[0] = python, script among the
# next arguments), so this script, pgrep and awk never match themselves.
set -euo pipefail
cd /home/seismic/LFE
PYBIN=/home/seismic/anaconda3/envs/lfe/bin/python
PY="nice -n 10 $PYBIN -I -W ignore"
MAIN=logs/round2_main.log
RESP_FULL=/data/wsd02/maleen_data/MTJ_IS/resp_full
CLOCK_WORKERS=12
DVV_WORKERS=8
SC_WORKERS=8
IS_CORR_WORKERS=22
MAX_MISSING_DAYS=40
PB_STATIONS="B045 B046 B047 B049 B932 B933 B934 B935"
SC_STATIONS="KCT KHBB JCC GASB DCMP PETY PETL DMOR INGL DLIK KNEE WLKR KZE $PB_STATIONS"

say() { echo "$(date '+%F %T') $*" | tee -a "$MAIN"; }
step() {            # step <name> <command...>
    local name=$1; shift
    say "START $name: $(echo "$*" | head -c 400)"
    if "$@" > "logs/round2_${name}.log" 2>&1; then
        say "END   $name (ok)"
    else
        local rc=$?
        say "FAIL  $name (exit $rc) -> see logs/round2_${name}.log"
        return $rc
    fi
}
# number of live python processes running <script> [<stage>] (stage "" = any)
live() {
    { pgrep -af "$1" || true; } | awk -v s="$1" -v st="${2:-}" '
        $2 ~ /python[0-9.]*$/ {
            hit = 0; stg = (st == "")
            for (i = 3; i <= NF && i <= 8; i++) { n = length(s); if (substr($i, length($i) - n + 1) == s) hit = 1 }
            for (i = 3; i <= NF; i++) if ($i == st) stg = 1
            if (hit && stg) c++
        }
        END { print c + 0 }'
}
wait_for() {        # wait_for <script> [<stage>]
    say "waiting for live $1 ${2:-} (now $(live "$1" "${2:-}"))"
    while [ "$(live "$1" "${2:-}")" -gt 0 ]; do sleep 300; done
    say "no live $1 ${2:-}"
}
missing_is_days() {     # 2008-2018 days without ccf_none/YYYY/DAY.npz or .npz.none (RETRY / failed / not yet run)
    $PYBIN -I - <<'EOF'
import os
import pandas as pd
B = '/data/wsd02/maleen_data/MTJ_IS/ccf_none'
for d in pd.date_range('2008-01-01', '2018-12-31'):
    f = f'{B}/{d:%Y}/{d:%Y-%m-%d}.npz'
    if not (os.path.exists(f) or os.path.exists(f + '.none')):
        print(d.date())
EOF
}

# ================================================================== R1: finish round 1
say "round 2 script started"
wait_for sci_pb_es_cache.py                                   # (a) cache of PB EarthScope day files
wait_for sci_noise_is.py correlate                            # the running 2010-2018 correlate (noise_is_pre2019_b.log)
PB_DAYS=$($PYBIN -I -c "import pandas as pd; print(' '.join(sorted(pd.read_csv('data/sci/noise_dvv_sc_full/pb_fill_none.csv', dtype=str).day.unique())))")
say "(b) IS correlate 2008-2018 resume || (c) SC PB refill ($(echo $PB_DAYS | wc -w) distinct days)"
( step is_correlate_2008_2018 env IS_RESP_DIR=$RESP_FULL $PY scripts/sci_noise_is.py correlate --start 2008-01-01 --end 2018-12-31 \
      --workers $IS_CORR_WORKERS --variants none ) &
P_B=$!
( step sc_pbfill $PY scripts/sci_noise_dvv_sc_full.py download --stations $PB_STATIONS --days $PB_DAYS --workers 6 ) &
P_C=$!
rc=0
wait $P_B || rc=$?
wait $P_C || rc=$?
[ $rc -eq 0 ] || { say "R1 (b)/(c) FAILED ($rc)"; exit $rc; }
wait_for sci_noise_dvv_sc_full.py download                    # (d) the 13-station SC download (and any other SC download)
M=$(missing_is_days)
if [ -n "$M" ]; then        # one retry pass for days still missing (EarthScope / NCEDC fetch failures)
    step is_correlate_retry env IS_RESP_DIR=$RESP_FULL $PY scripts/sci_noise_is.py correlate --days $M --workers 16 --variants none
fi
# ---- gate (review MUST): missing days, STOP lines, PB fetch_failed station-days
M2=$(missing_is_days)
NMISS=$(echo $M2 | wc -w)
NSTOP=$(cat logs/noise_is_pre2019.log logs/noise_is_pre2019_b.log logs/round2_is_correlate_*.log 2>/dev/null | grep -cE '^[0-9]{4}-[0-9]{2}-[0-9]{2} STOP' || true)
COUNTS=$($PYBIN -I - <<'EOF'
import glob, os
import pandas as pd
n_ff, n_days = 0, set()
for f in glob.glob('/data/wsd02/maleen_data/MTJ_IS/qc/20[01][0-9]/*.csv'):
    if f.split('/')[-2] > '2018':
        continue
    q = pd.read_csv(f, usecols=lambda c: c in ('net', 'status', 'day'))
    k = (q.net == 'PB') & (q.status == 'fetch_failed')
    n_ff += int(k.sum())
    if k.any():
        n_days.add(os.path.basename(f)[:10])
T = pd.read_csv('/home/seismic/LFE/data/sci/noise_dvv_sc_full/pb_fill_none.csv', dtype=str)
D = '/home/seismic/LFE/data/sci/noise_dvv_sc_full'
nm = sum(not (os.path.exists(f'{D}/PB.{r.sta}/days/{r.day}.npz') or os.path.exists(f'{D}/PB.{r.sta}/days/{r.day}.npz.none'))
         for r in T.itertuples())
print(f'IS qc 2008-2018 PB fetch_failed station-days {n_ff} (on {len(n_days)} days); SC PB refill station-days without a day file or marker {nm} of {len(T)}')
EOF
)
say "GATE: IS 2008-2018 days still missing $NMISS (max $MAX_MISSING_DAYS): $(echo $M2 | head -c 400); correlate STOP lines $NSTOP; $COUNTS"
if [ "$NMISS" -gt "$MAX_MISSING_DAYS" ] || [ "$NSTOP" -gt 0 ]; then
    say "GATE FAILED -> abort before round 2"
    exit 1
fi

# ================================================================== R2.0: keep the 27-station SC outputs (v27) before anything is rewritten
V27=data/sci/noise_dvv_sc_full_v27
SCD=data/sci/noise_dvv_sc_full
say "copy SC outputs -> $V27 (no overwrite of an existing copy)"
mkdir -p "$V27/figures"
for f in $SCD/sc_*.csv $SCD/sc_meta.json; do
    case "$(basename "$f")" in sc_steps_2008*) continue ;; esac
    cp -pn "$f" "$V27/"
done
cp -pn figures/sci_noise_dvv_sc_full_*.png "$V27/figures/"
for d in $SCD/PB.*; do                       # the PB per-station pickles (incl. _b60) are rewritten by the rerun below
    mkdir -p "$V27/$(basename "$d")"
    cp -pn "$d"/_dvv_*.pkl "$V27/$(basename "$d")/"
done
say "v27 copy done: $(ls $V27 | wc -l) entries"

# ================================================================== R2.1: IS chain (2008-2026) | SC chain, in parallel
(
    set -e
    step is_clock $PY scripts/sci_noise_is_clock.py --start 2008-01-01 --end 2026-11-23 --ndays 20 --modes all --maxdist 40 \
        --anchor 2019-01-01 --core per_window --ref sum --workers $CLOCK_WORKERS --out data/sci/noise_is/clock_full_2008
    step is_clock_clean $PY scripts/sci_noise_is_clock_clean.py --dir data/sci/noise_is/clock_full_2008 \
        --fig figures/noise_is_clock_joint_2008.png --inj-win auto --epochs --qc-report \
        --compare data/sci/noise_is/clock_full/clock_joint_real.csv
    step is_assemble env IS_SPAN=2008 $PY scripts/sci_noise_is_assemble.py
    step is_dvv env IS_SPAN=2008 $PY scripts/sci_noise_is_dvv.py pairs --workers $DVV_WORKERS
    step is_net env IS_SPAN=2008 $PY scripts/sci_noise_is_net.py
) &
IS_PID=$!
(
    set -e
    # dvv for the 21 stations; the same stage then collects the pickles of all 40 stations -> sc_*.csv, sc_meta.json
    step sc_dvv $PY scripts/sci_noise_dvv_sc_full.py dvv --stations $SC_STATIONS --workers $SC_WORKERS --nboot 200
    # 60-day backward lean mode (as 2026-11-27) for the 21 -> _dvv_*_b60.pkl; its collect rewrites sc_60day_back.csv from all _b60
    step sc_60day_back env SC_ONLY_BACK=60 $PY scripts/sci_noise_dvv_sc_full.py dvv --stations $SC_STATIONS --workers $SC_WORKERS
    step sc_powreg $PY scripts/sci_noise_dvv_sc_full.py powreg
    step sc_plot $PY scripts/sci_noise_dvv_sc_full.py plot --stations $SC_STATIONS
    step sc_steps_2008 $PY scripts/sci_noise_sc_steps_2008.py
) &
SC_PID=$!
rc=0
wait $IS_PID || { rc=$?; say "IS chain FAILED ($rc)"; }
wait $SC_PID || { rc=$?; say "SC chain FAILED ($rc)"; }
[ $rc -eq 0 ] || exit $rc

# ================================================================== R2.2: coverage figure
step coverage $PY scripts/fig_noise_coverage.py
say "round 2 done"
