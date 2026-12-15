"""Fig. 4: eight-cell drift grid (2 sizes x 2 CVs x 2 tightnesses).

Redrawn with SciencePlots + figures4papers palette; editable source is this
script (supersedes fig_driftgrid.drawio).
Run: /opt/homebrew/bin/python3.11 make_driftgrid.py
"""
from elf_style import canvas, box, note, save

W, H = 246, 158
fig, ax = canvas(W, H)

ax.text(W / 2, 148, '8-cell drift grid: 2 sizes $\\times$ 2 cv $\\times$ 2 tightness',
        fontsize=7.5, ha='center', va='center', fontweight='bold', color='#272727')

cw, ch = 44, 24
for x0, n in [(34, 12), (148, 24)]:
    ax.text(x0 + cw, 132, f'$n$ = {n}', fontsize=7.5, ha='center',
            va='center', fontweight='bold', color='#272727')
    for j, t in enumerate(['tight 0.4', 'tight 0.25']):
        ax.text(x0 + j * cw + cw / 2, 118, t, fontsize=6, ha='center',
                va='center', color='#272727')
    for i, cv in enumerate(['cv 0.2', 'cv 0.45']):
        ax.text(x0 - 4, 104 - i * ch - ch / 2, cv, fontsize=6, ha='right',
                va='center', color='#272727')
        for j in range(2):
            train = (n == 12 and i == 0 and j == 0)
            box(ax, x0 + j * cw, 104 - (i + 1) * ch, cw, ch,
                'train' if train else 'test',
                'green' if train else 'blue', fs=6.5, r=1.5)

note(ax, 8, 44, 'train on ($n$=12, cv=0.2, tight=0.4) only;\n'
     'drift mean = average over the other 7 cells;\n'
     'each test cell: 2 instances $\\times$ 3 demand realizations', fs=6.2)

save(fig, 'fig_driftgrid')