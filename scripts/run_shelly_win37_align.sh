#!/bin/bash
# ALIGN-THEN-STRETCH variant: each stack aligned on the S packet ([S-0.5, S+2.5] s, +-0.2 s, max cc), then stretch about S on S+3..S+7 s
cd /home/seismic/LFE
until [ -f data/sci/ducellier/timelapse/window_coherence_bins60_3-7.csv ]; do sleep 30; done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export SWAVE_KEEP=data/sci/ducellier/timelapse/window_coherence_bins60_3-7.csv SWAVE_KEEP_MIN=0.6 WIN_T1=7 WIN_TAU0=3 WIN_MODE=align
for F in $(seq -w 1 27); do scripts/run_ducellier_multifamily_measure.sh data/sci/ducellier/timelapse/stacks_shelly${F}_min0_G10_bins60_ALL.npz 6; done
echo MEASURED60_ALIGN
until grep -q "WIN37 DONE" logs/shelly_win37.log; do sleep 60; done      # do not run two big inversions at once
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
PAT="data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALL_tau3-7_[A-Z0-9]*.csv"
SRCRCV_BREAKS=none /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_ducellier_src_rcv_inversion.py "$PAT" shelly_G10_bins60_tau3-7_align_nobreaks > logs/srcrcv_shelly60_tau37_align.log 2>&1
/home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_srcrcv_empirical_null.py data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks "$PAT" > logs/srcrcv_shelly60_tau37_align_null.log 2>&1
echo ALIGN37 DONE
