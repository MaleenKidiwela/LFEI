#!/bin/bash
# all 27 Shelly families: 90-day bin stacks -> per (family, station) coda dv/v (joint shift+stretch S+1..S+5 s)
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
seq 1 27 | grep -vx 23 | xargs -P 4 -I{} sh -c "nice -n 5 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_shelly_bin_stacks.py {} 90 10 > logs/shelly_stack_{}.log 2>&1; echo stacked {}"
for F in $(seq -w 1 27); do f=data/sci/ducellier/timelapse/stacks_shelly${F}_min0_G10_bins90_ALL.npz; [ -f $f ] && scripts/run_ducellier_multifamily_measure.sh $f 6; done
echo SHELLY MEASURED
