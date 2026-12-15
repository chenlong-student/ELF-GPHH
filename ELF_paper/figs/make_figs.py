"""Bake the two data figures from deposited per-run JSON (no new simulations).

Outputs fig_tail_ecdf.pdf/.png and fig_cell_heatmap.pdf/.png next to this
script. Every number in the figures is recomputed here from:
  results_greedy4.json (ELF-Core probe), results_round4.json (GP-B3 probe),
  results_e7_match.json (operator-matched control), results_e6_{gdb,val,egl}.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers science/ieee styles)

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'ELF_validation'

plt.style.use(['science', 'ieee'])
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9,
                     'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix',
                     'text.usetex': False,
                     'pdf.fonttype': 42})

# figures4papers semantic palette: blue = proposed, red = comparator,
# gray = matched control
C_ELF, C_GP, C_CTRL = '#0F4D92', '#B64342', '#767676'


def load(name):
    return json.load(open(DATA / name))['results']


def drift(r):
    return float(np.mean(r['test_cells'][1:]))


def series(res, method):
    return np.array([drift(r) for r in sorted(res, key=lambda r: r['seed'])
                     if r['method'] == method])


def ecdf(ax, x, label, color):
    xs = np.sort(x)
    ys = (np.arange(len(xs)) + 1) / len(xs)
    ax.step(np.r_[xs[0], xs], np.r_[0.0, ys], where='post',
            label=label, color=color, lw=1.4)


probe_elf = series(load('results_greedy4.json'), 'elf_greedy4')
probe_b3 = series(load('results_round4.json'), 'baseline3')
probe_match = series(load('results_e7_match.json'), 'baseline3_match')
bench = {s: load(f'results_e6_{s}.json') for s in ['gdb', 'val', 'egl']}

fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
ecdf(axes[0, 0], probe_elf, 'ELF-Core', C_ELF)
ecdf(axes[0, 0], probe_b3, 'GP-B3', C_GP)
ecdf(axes[0, 0], probe_match, 'matched ctrl', C_CTRL)
axes[0, 0].set_title('Probe (12k sims)')
for ax, s, budget in [(axes[0, 1], 'gdb', '24k'), (axes[1, 0], 'val', '24k'),
                      (axes[1, 1], 'egl', '12k')]:
    ecdf(ax, series(bench[s], 'elf_greedy4'), 'ELF-Core', C_ELF)
    ecdf(ax, series(bench[s], 'baseline3'), 'GP-B3', C_GP)
    ax.set_title(f'{s} ({budget} sims)')
for ax in axes[:, 0]:
    ax.set_ylabel('ECDF over 30 seeds')
for ax in axes[1, :]:
    ax.set_xlabel('drift mean (cost ratio)')
for ax in axes.ravel():
    ax.legend(loc='upper left')
    ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout()
fig.savefig(HERE / 'fig_tail_ecdf.pdf')
fig.savefig(HERE / 'fig_tail_ecdf.png', dpi=200)
plt.close(fig)

rows = ['probe', 'gdb', 'val', 'egl']
M = []
for name in rows:
    if name == 'probe':
        e = {r['seed']: r for r in load('results_greedy4.json')
             if r['method'] == 'elf_greedy4'}
        b = {r['seed']: r for r in load('results_round4.json')
             if r['method'] == 'baseline3'}
    else:
        rs = bench[name]
        e = {r['seed']: r for r in rs if r['method'] == 'elf_greedy4'}
        b = {r['seed']: r for r in rs if r['method'] == 'baseline3'}
    seeds = sorted(e)
    M.append([100 * (np.mean([e[k]['test_cells'][i] for k in seeds])
                     / np.mean([b[k]['test_cells'][i] for k in seeds]) - 1)
              for i in range(8)])
M = np.array(M)
v = np.abs(M).max()
fig, ax = plt.subplots(figsize=(7.0, 2.3))
im = ax.imshow(M, cmap='coolwarm', vmin=-v, vmax=v, aspect='auto')
for i in range(4):
    for j in range(8):
        ax.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=7,
                color='white' if abs(M[i, j]) > 0.6 * v else 'black')
ax.set_xticks(range(8), [f'c{j}' + ('*' if j == 0 else '') for j in range(8)])
ax.set_yticks(range(4), rows)
ax.set_xlabel('test cell (* = training-like, excluded from drift)')
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label('ELF-Core vs GP-B3, cell mean (%)')
fig.tight_layout()
fig.savefig(HERE / 'fig_cell_heatmap.pdf')
fig.savefig(HERE / 'fig_cell_heatmap.png', dpi=200)
plt.close(fig)
print('baked; heatmap matrix (%):')
print(np.round(M, 2))