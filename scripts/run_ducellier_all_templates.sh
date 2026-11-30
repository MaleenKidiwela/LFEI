#!/bin/bash
# For every scan template: catalogue histogram (strength >= 3) + stack of the 100 strongest >= 3 vs the template.
cd /home/seismic/LFE
PY="nice -n 10 /home/seismic/anaconda3/envs/lfe/bin/python -I"
for T in $($PY -c "
import sys; sys.path.insert(0,'scripts'); import sci_ducellier_mf as MF
f=MF.families(); u=f[(f.thr_perm>0)&~f.template.str.startswith(('080326','080328'))]
print(' '.join(u.template))"); do
  $PY scripts/fig_ducellier_family_hist.py $T 3 > /dev/null 2>&1
  $PY scripts/fig_ducellier_stack.py $T 3 8 100 > logs/ducellier_stack_$T.log 2>&1
  echo "$T done $(date +%H:%M)"
done
echo "all done $(date)"
