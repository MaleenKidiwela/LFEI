#!/bin/bash
# after 30/60-day measurement: no-break inversions + empirical-null quake steps
cd /home/seismic/LFE
until grep -q "SHELLY 3060 DONE" logs/shelly_srcrcv_3060.log; do sleep 120; done
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
for B in 60 30; do
  PAT="data/sci/ducellier/timelapse/swave_dvv_shelly*_min0_G10_bins${B}_ALL_tau1-5_joint_*.csv"
  SRCRCV_BREAKS=none /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_ducellier_src_rcv_inversion.py "$PAT" shelly_G10_bins${B}_tau1-5_nobreaks > logs/srcrcv_shelly${B}_nobreaks.log 2>&1
  /home/seismic/anaconda3/envs/lfe/bin/python -I scripts/sci_srcrcv_empirical_null.py data/sci/ducellier/srcrcv_shelly_G10_bins${B}_tau1-5_nobreaks "$PAT" > logs/srcrcv_shelly${B}_null.log 2>&1
  echo "INVERTED bins$B"
done
echo ALL 3060 INVERTED
