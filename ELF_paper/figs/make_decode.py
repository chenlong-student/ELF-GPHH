"""Fig. 3: worked decoding example (graph+route / priority tree / cell lookup).

Numbers follow elf_experiment.py (simulate / cell_of, grid=4): Q=10, demands
4,4,4,2,6,4; refills before edges 3 and 5 with RQ=2,4 -> b1=0.33, b2=0.30 ->
cell (1,1). Redrawn with SciencePlots + figures4papers palette; editable
source is this script (supersedes fig_decode.drawio).
Run: /opt/homebrew/bin/python3.11 make_decode.py
"""
import numpy as np
from elf_style import canvas, box, circ, arrow, note, title, save, PAL, LINE

W, H = 504, 288
fig, ax = canvas(W, H)

# ---- panel 1: graph + route ----
title(ax, 82, 274, '1  UCARP graph + route ($Q$=10)')
nd = {'depot': (30, 128), 'a': (72, 196), 'b': (134, 196),
      'c': (140, 128), 'd': (100, 66), 'e': (44, 66)}
roads = [('depot', 'a'), ('depot', 'c'), ('depot', 'e')]
req = [('a', 'b', '1: d=4', (0, 7)), ('b', 'c', '2: d=4', (10, 0)),
       ('c', 'd', '3: d=4', (10, 0)), ('d', 'e', '4: d=2', (0, -8)),
       ('e', 'a', '5: d=6', (-8, 14)), ('a', 'c', '6: d=4', (6, 6))]
for u, v in roads:
    p, q = np.array(nd[u]), np.array(nd[v])
    ax.plot([p[0], q[0]], [p[1], q[1]], color='#999999', lw=0.8,
            ls=(0, (3, 2)), zorder=1)
for u, v, lab, off in req:
    p, q = np.array(nd[u]), np.array(nd[v])
    ax.plot([p[0], q[0]], [p[1], q[1]], color=PAL['gold'][1], lw=1.6, ls='-', zorder=1)
    m = (p + q) / 2 + np.array(off)
    ax.text(m[0], m[1], lab, fontsize=6.3, ha='center', va='center',
            color='#272727', zorder=4,
            bbox=dict(fc='white', ec='none', pad=0.5))
for name, (x, y) in nd.items():
    circ(ax, x, y, 11, name, 'gray' if name == 'depot' else 'blue',
         fs=6.8 if name == 'depot' else 7.5)
note(ax, 8, 44, 'route serves edges 1..6 in order;\n'
     'refill #1 before edge 3 (RQ=2 left),\n'
     'refill #2 before edge 5 (RQ=4 left);\n'
     'gold = required edges, dashed = roads', fs=6.5)

# ---- panel 2: priority tree ----
title(ax, 252, 274, '2  priority tree scores candidates')
ops = {'root': (252, 232, '$-$'), 'plus': (216, 194, '$+$'),
       'times': (288, 194, '$\\times$')}
leaves = {'ew': (196, 156), 'cfh': (236, 156), 'RQ': (268, 156),
          'ctd': (308, 156)}
for parent, kids in [('root', ['plus', 'times']), ('plus', ['ew', 'cfh']),
                     ('times', ['RQ', 'ctd'])]:
    px, py, _ = ops[parent]
    for k in kids:
        if k in ops:
            qx, qy, _ = ops[k]
            qy += 9
        else:
            qx, qy = leaves[k]
            qy += 8
        ax.plot([px, qx], [py - 9, qy], color=LINE, lw=0.9, ls='-', zorder=1)
for name, (x, y, lab) in ops.items():
    circ(ax, x, y, 9, lab, 'blue', fs=7.5)
for name, (x, y) in leaves.items():
    box(ax, x - 14, y - 8, 28, 16, name, 'green', fs=6.8, r=2)
note(ax, 176, 132, 'value = (ew + cfh) $-$ RQ $\\cdot$ ctd\n'
     'candidate (ew, cfh, ctd, RQ):\n'
     'A (2, 3, 4, 6):  5 $-$ 24 = $-$19\n'
     'B (3, 2, 5, 6):  5 $-$ 30 = $-$25  $\\leftarrow$ min\n'
     'C (4, 4, 2, 6):  8 $-$ 12 = $-$4\n'
     'smallest value wins: serve B next', fs=6.5)

# ---- panel 3: descriptors -> cell ----
title(ax, 422, 274, '3  descriptors $\\rightarrow$ behavior cell')
note(ax, 344, 260, 'refills = 2, nreq = 6  $\\rightarrow$  $b_1$ = 2/6 = 0.33\n'
     'RQ/Q at refills = 2/10, 4/10\n'
     '$\\rightarrow$  $b_2$ = (0.2 + 0.4)/2 = 0.30\n'
     'cell = (floor(4$\\cdot$0.33), floor(4$\\cdot$0.30)) = (1, 1)', fs=6.5)
gx, gy, cs = 384, 66, 24
ax.text(gx + 2 * cs, gy + 4 * cs + 8, '$b_2$ (leftover at refill) $\\rightarrow$',
        fontsize=6.3, ha='center', va='center')
ax.text(gx - 12, gy + 2 * cs, '$b_1$ (refill rate) $\\downarrow$',
        fontsize=6.3, ha='center', va='center', rotation=90)
for r in range(4):
    for c in range(4):
        hit = (r, c) == (1, 1)
        box(ax, gx + c * cs, gy + (3 - r) * cs, cs, cs,
            '(1,1)' if hit else '', 'gold' if hit else 'gray', fs=6.5, r=1.5)
note(ax, 344, 52, 'each cell keeps its best truly\nevaluated tree (elite)', fs=6.5)

save(fig, 'fig_decode')