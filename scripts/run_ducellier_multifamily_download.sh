#!/bin/bash
# download + 90-day-bin stacks (all channels) for the multi-family source/receiver dv/v; 2 families at a time, 8 threads each
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
T="080420.05.032 080415.19.030 080410.13.055 080424.05.060 080408.16.026 080408.08.007 080413.07.015 080412.03.029 080415.24.028 080412.22.047 080414.10.058 080420.08.042 080417.15.043 080414.12.016 080422.12.039 080422.15.030 080401.05.050"
echo $T | tr ' ' '\n' | xargs -P 2 -I{} sh -c "nice -n 5 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/fig_ducellier_stack_timelapse.py {} 2 15 8 ALL 12-20 x bins90 > logs/mfam_dl_{}.log 2>&1; echo {} done \$(grep -E 'bins with|Error' logs/mfam_dl_{}.log | head -1)"
