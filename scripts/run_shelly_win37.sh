#!/bin/bash
# window S+3..S+7 s, channels with 60-day window coherence >= 0.6: measure (60-d) -> no-break inversion -> empirical null
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_shelly_window_coherence.py 60 3 7
export SWAVE_KEEP=data/sci/ducellier/timelapse/window_coherence_bins60_3-7.csv SWAVE_KEEP_MIN=0.6 WIN_T1=7 WIN_TAU0=3
for F in $(seq -w 1 27); do scripts/run_ducellier_multifamily_measure.sh data/sci/ducellier/timelapse/stacks_shelly${F}_min0_G10_bins60_ALL.npz 6; done
echo MEASURED60
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
PAT="data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins60_ALL_tau3-7_joint_*.csv"
SRCRCV_BREAKS=none /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_ducellier_src_rcv_inversion.py "$PAT" shelly_G10_bins60_tau3-7_nobreaks > logs/srcrcv_shelly60_tau37.log 2>&1
/home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_srcrcv_empirical_null.py data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_nobreaks "$PAT" > logs/srcrcv_shelly60_tau37_null.log 2>&1
echo WIN37 DONE
