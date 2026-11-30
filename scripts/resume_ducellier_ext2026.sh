#!/bin/bash
# Resume the Ducellier 2026 extension scan (paused 2026-11-27 at user request to free compute; 3295 of 5441 days done).
# Completed days have det_<day>.csv in /data/wsd02/maleen_data/ducellier/mf/ext2026/ and are skipped automatically;
# days that were in progress (only .partial files) are recomputed. Nothing is deleted.
# usage: scripts/resume_ducellier_ext2026.sh [workers=12]
cd /home/seismic/LFE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "=== resumed $(date) ===" >> logs/sci_ducellier_ext2026.log
nohup /home/seismic/anaconda3/envs/lfe/bin/python -I -W ignore scripts/sci_ducellier_mf.py --daylist data/sci/ducellier/ext2026_daylist.txt --tag ext2026 --workers ${1:-12} >> logs/sci_ducellier_ext2026.log 2>&1 &
