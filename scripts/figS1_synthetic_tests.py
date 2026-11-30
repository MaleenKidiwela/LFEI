#!/usr/bin/env python
"""Supporting Figure S1: synthetic tests of the repeat-rate step and drop in the Petrolia creeping patch. Matplotlib version of the
page's D3 chart 'nullh' (web/dynamics/index.html, drawNull). Data: web/dynamics/data/before.json: null_step (histogram of the step
ratio 2017-21 / 2015-16 in 2000 synthetic catalogs, bin width 0.2 from 0), null_drop (drop ratio year after the doublet / 2017-21,
bin width 0.1 from 0), variants.primary.step / .drop (observed). Synthetic catalogs: constant rate per family, gamma renewal with
the observed variability."""
import sys, json
import numpy as np
sys.path.insert(0, '/home/seismic/LFE/scripts')
import paperfig as P
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

B = json.load(open('/home/seismic/LFE/web/dynamics/data/before.json'))
v = B['variants']['primary']; nsim = B['synth']['allM']['nsim']

P.style()
fig, axs = plt.subplots(1, 2, figsize=(P.COL2, 1.9))
fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.36, wspace=0.22)
for ax, k, dw, mx, ob, xl, let in ((axs[0], 'null_step', 0.2, 8, v['step'], 'Step ratio, 2017–21 / 2015–16', 'a'),
                                   (axs[1], 'null_drop', 0.1, 3, v['drop'], 'Drop ratio, year after the doublet / 2017–21', 'b')):
    h = np.asarray(B[k]); assert h.sum() == nsim, (k, h.sum())
    ax.bar(np.arange(len(h)) * dw, h, width=dw * 0.9, align='edge', color=P.QUIET, lw=0)
    ax.axvline(ob, color=P.INK, lw=1.2)
    ax.text(ob + mx * 0.012, h.max() * 1.17, f'observed {ob:.2f}', fontsize=6.5, ha='left', va='top')
    ax.set_xlim(0, mx); ax.set_ylim(0, h.max() * 1.2)
    ax.set_xlabel(xl); ax.set_ylabel('Synthetic catalogs')
    P.letter(ax, let, x=-0.1, y=1.0)
hl = [Patch(color=P.QUIET, label=f'{nsim} synthetic catalogs, constant rate per family (gamma renewal, observed variability)'),
      Line2D([], [], color=P.INK, lw=1.2, label='observed')]
fig.legend(handles=hl, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.3)
P.save(fig, 'figS1_synthetic_tests')
