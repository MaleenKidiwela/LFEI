#!/bin/bash
# 30- and 60-day bin stacks for all 27 Shelly families (one read each) -> per (family, station) dv/v
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
seq 1 27 | grep -vx 11 | xargs -P 4 -I{} sh -c "nice -n 5 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_shelly_bin_stacks.py {} 30,60 10 > logs/shelly_stack3060_{}.log 2>&1; echo stacked {}"
for B in 60 30; do for F in $(seq -w 1 27); do f=data/sci/ducellier/timelapse/stacks_shelly${F}_min0_G10_bins${B}_ALL.npz; [ -f $f ] && scripts/run_ducellier_multifamily_measure.sh $f 6; done; echo "MEASURED bins$B"; done
echo SHELLY 3060 DONE
