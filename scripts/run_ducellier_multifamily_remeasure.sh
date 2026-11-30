#!/bin/bash
# re-measure all families (G15 bins) with the reviewed code, and build + measure G10 bins variant from the cache
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
T="080420.05.032 080415.19.030 080410.13.055 080424.05.060 080408.16.026 080408.08.007 080413.07.015 080412.03.029 080415.24.028 080412.22.047 080414.10.058 080420.08.042 080417.15.043 080414.12.016 080422.12.039 080422.15.030 080401.05.050"
rm -f data/sci/ducellier/timelapse/swave_dvv_family*_G15_bins90_ALL_tau1-5_joint_*
for t in $T; do F=$(ls data/sci/ducellier/timelapse/stacks_family*_${t}_min2_G15_bins90_ALL.npz); scripts/run_ducellier_multifamily_measure.sh $F 4; done
echo $T | tr ' ' '\n' | xargs -P 3 -I{} sh -c "nice -n 5 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/fig_ducellier_stack_timelapse.py {} 2 10 8 ALL 12-20 x bins90 > logs/mfam_g10_{}.log 2>&1"
for t in $T; do F=$(ls data/sci/ducellier/timelapse/stacks_family*_${t}_min2_G10_bins90_ALL.npz); scripts/run_ducellier_multifamily_measure.sh $F 4; done
echo REMEASURE DONE
