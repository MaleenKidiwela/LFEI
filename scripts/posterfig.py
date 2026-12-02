"""Shared style for poster figures (user 2026-12-01: folder 'poster' with poster-ready images).
Large text for viewing at 1-2 m, colour-blind-safe colours, vector PDF + 300 dpi PNG into /home/seismic/LFE/poster/."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = '/home/seismic/LFE/poster'
INK = '#1a1a1a'; MUTED = '#5a5a5a'; COAST = '#7a7a7a'; STAR = '#f4c430'


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 13,
        'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.major.size': 4, 'ytick.major.size': 4,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
        'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 100})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}/{name}.{ext}', bbox_inches='tight', pad_inches=0.1, facecolor='white')
    print('saved', f'{OUT}/{name}.pdf/.png')
