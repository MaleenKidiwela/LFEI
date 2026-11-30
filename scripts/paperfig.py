"""Shared style for the publication figures of the 'Dynamics before large earthquake rupture' manuscript (user 2026-11-30).
AGU-style sizes: one column 95 mm, two columns 190 mm; Helvetica-equivalent font (Nimbus Sans); 7 pt text, 8 pt panel letters;
colour-blind-safe colours (Okabe-Ito for categories, a single-hue blue ramp for counts); vector PDF + 600 dpi PNG."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MM = 1 / 25.4
COL1, COL2 = 95 * MM, 190 * MM
OUT = '/home/seismic/LFE/figures/paper'

INK = '#1a1a1a'; MUTED = '#666666'; GRID = '#e6e6e6'; QUIET = '#b3b3b3'
RED = '#c0392b'           # ruptures (stars, final-year bar)
M5 = '#5e3c99'            # M >= 5 earthquakes other than the ruptures
BLUE = ['#9ecae1', '#4292c6', '#08519c']    # 1, 2, >= 3 repeats
OK = dict(orange='#E69F00', sky='#56B4E9', green='#009E73', yellow='#F0E442', blue='#0072B2', verm='#D55E00', purple='#CC79A7')


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.0, 'patch.linewidth': 0.5,
        'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.borderaxespad': 0.2,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 600, 'figure.dpi': 150})


def letter(ax, s, x=-0.02, y=1.02, **kw):
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right', color=INK, **kw)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}/{name}.{ext}', bbox_inches='tight', pad_inches=0.02, facecolor='white')
    print('saved', f'{OUT}/{name}.pdf/.png')
