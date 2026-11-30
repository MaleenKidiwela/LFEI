#!/bin/bash
# v2 (2026-11-27): 60-day stacks incl. NC short-period stations (vertical picks) + fixed templates -> coherence S+3..7 -> aligned dv/v
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
seq 1 27 | grep -vx 11 | xargs -P 4 -I{} sh -c "nice -n 5 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_shelly_bin_stacks.py {} 60 10 > logs/shelly_stack_v2_{}.log 2>&1; echo stacked {}"
echo STACKS DONE
STACK_SUFFIX=v2 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_shelly_window_coherence.py 60 3 7 | tail -1
export SWAVE_KEEP=data/sci/ducellier/timelapse/window_coherence_bins60_3-7v2.csv SWAVE_KEEP_MIN=0.6 WIN_T1=7 WIN_TAU0=3 WIN_MODE=align
for F in $(seq -w 1 27); do scripts/run_ducellier_multifamily_measure.sh data/sci/ducellier/timelapse/stacks_shelly${F}_min0_G10_bins60_ALLv2.npz 6; done
echo V2 MEASURED
