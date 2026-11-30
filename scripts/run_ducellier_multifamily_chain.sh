#!/bin/bash
# measure each family as soon as its 90-day-bin stacks exist (download script writes 'saved stacks for all channels' to its log)
cd /home/seismic/LFE
T="080420.05.032 080415.19.030 080410.13.055 080424.05.060 080408.16.026 080408.08.007 080413.07.015 080412.03.029 080415.24.028 080412.22.047 080414.10.058 080420.08.042 080417.15.043 080414.12.016 080422.12.039 080422.15.030"
done_=""
while true; do
  left=0
  for t in $T; do
    case " $done_ " in *" $t "*) continue;; esac
    left=$((left+1))
    if grep -q "saved stacks for all channels" logs/mfam_dl_$t.log 2>/dev/null; then
      F=$(ls data/sci/ducellier/timelapse/stacks_family*_${t}_min2_G15_bins90_ALL.npz 2>/dev/null | head -1)
      [ -n "$F" ] && scripts/run_ducellier_multifamily_measure.sh $F 3 && done_="$done_ $t"
    elif grep -qE "Traceback|Error" logs/mfam_dl_$t.log 2>/dev/null && ! pgrep -f "[f]ig_ducellier_stack_timelapse.py $t" >/dev/null; then
      echo "$t FAILED download"; done_="$done_ $t"
    fi
  done
  [ $left -eq 0 ] && break
  sleep 60
done
echo ALL MEASURED
