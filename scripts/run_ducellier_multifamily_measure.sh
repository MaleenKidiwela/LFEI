#!/bin/bash
# per (family, station) coda dv/v on the 90-day-bin stacks: joint shift+stretch, S+1..S+5 s, cc-weighted channels
# usage: scripts/run_ducellier_multifamily_measure.sh <stacks_*_G15_bins90_ALL.npz> [procs]
cd /home/seismic/LFE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
F=$1; NP=${2:-4}
STAS=$(/home/seismic/anaconda3/envs/lfe/bin/python -c "import numpy as np; Z=np.load('$F'); print(' '.join(sorted({k.split('_')[0] for k in Z.files if k not in ('dates','fs') and not k.endswith('_n') and not k.startswith('S_')})))")
B=$(basename $F .npz)
echo $STAS | tr ' ' '\n' | xargs -P $NP -I{} sh -c "nice -n 5 /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_ducellier_swave_dvv.py $F +${WIN_T1:-5} ${WIN_TAU0:-1} 0 {} ${WIN_MODE:-joint} > logs/mfam_meas_${B}_{}.log 2>&1"
echo "$B measured: $(ls data/sci/ducellier/timelapse/ | grep -c "swave_dvv_${B#stacks_}_tau${WIN_TAU0:-1}-${WIN_T1:-5}_joint_.*summary.json")"
