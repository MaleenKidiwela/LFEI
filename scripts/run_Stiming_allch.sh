#!/bin/bash
# all-channel direct-S timing (no coda cut) on the v2 stacks (short-period stations included); aligned mode, same S packet as before.
# Resume-safe: (family, station) jobs whose output csv exists are skipped. usage: scripts/run_Stiming_allch.sh [parallel jobs=20]
cd /home/seismic/LFE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WIN_T1=7 WIN_TAU0=3 WIN_MODE=align SWAVE_OUTDIR=data/sci/ducellier/timelapse_Sall
unset SWAVE_KEEP
PY=/home/seismic/anaconda3/envs/lfe/bin/python
for F in $(seq -w 1 27); do
  f=data/sci/ducellier/timelapse/stacks_shelly${F}_min0_G10_bins60_ALLv2.npz; [ -f $f ] || continue
  for S in $($PY -c "import numpy as np; Z=np.load('$f'); print(' '.join(sorted({k.split('_')[0] for k in Z.files if k not in ('dates','fs') and not k.endswith('_n') and not k.startswith('S_')})))"); do
    [ -f $SWAVE_OUTDIR/swave_dvv_shelly${F}_min0_G10_bins60_ALLv2_tau3-7_${S}.csv ] || echo "$f $S"
  done
done | xargs -P ${1:-20} -L 1 sh -c 'nice -n 5 '$PY' -I scripts/sci_ducellier_swave_dvv.py $0 +7 3 0 $1 align > logs/Sall_$(basename $0 .npz)_$1.log 2>&1'
echo "SALL DONE $(ls $SWAVE_OUTDIR/*.csv | wc -l) csv"
