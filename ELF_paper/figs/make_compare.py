"""Fig. 1: classical GPHH (left) vs ELF GPHH (right), identical-budget bar.

Redrawn with SciencePlots (science+ieee) + figures4papers semantic palette;
editable source is this script (supersedes fig_compare.drawio).
Run: /opt/homebrew/bin/python3.11 make_compare.py
"""
from elf_style import canvas, box, arrow, note, title, save, PAL

W, H = 504, 374
fig, ax = canvas(W, H)
ax.set_ylim(-22, 352)

LX, LW = 10, 232
RX, RW = 262, 232

title(ax, LX + LW / 2, 336, 'Classical GPHH (single population)')
title(ax, RX + RW / 2, 336, 'ELF GPHH (population-level flywheel)')

# left lane
l1 = box(ax, LX, 288, LW, 32, 'UCARP training instances:\nstochastic demands; cost = sim / LB', 'gray')
l2 = box(ax, LX, 240, LW, 26, 'population of priority trees ($P$=30)', 'blue')
l3 = box(ax, LX, 192, LW, 32, 'evaluate every individual:\nnoisy simulation cost ($B$=2 in our baseline)', 'gray')
l4 = box(ax, LX, 144, LW, 26, 'tournament-3 selection on stored noisy fitness', 'blue')
l5 = box(ax, LX, 96, LW, 26, 'crossover 0.5 / mutation 0.4 / reproduction 0.1', 'blue')
box(ax, LX, 26, LW, 50, 'fixed evaluation schedule;\nselection on noisy max stores luck;\nno cross-generation memory', 'red', fs=7)

# right lane
r1 = box(ax, RX, 288, RW, 32, 'same instances,\nsame simulation budget', 'gray')
r2 = box(ax, RX, 246, RW, 26, 'parent pool = archive elites $\\cup$ cohort (30)', 'blue')
r3 = box(ax, RX, 204, RW, 26, '120 offspring (0.4 crossover / 0.6 mutation)', 'blue')
r4 = box(ax, RX, 156, RW, 32, 'RF surrogate prescreen (trained on $\\mathcal{D}$,\nretrain every 5 gens): keep top 30 of 120', 'gold', fs=7)
r5 = box(ax, RX, 108, RW, 32, 'true-eval top 30 ($B$=3);\nelite re-eval every 10 gens', 'green', fs=7)
r6 = box(ax, RX, 66, RW, 26, 'update archive / $\\mathcal{D}$ / cohort', 'blue')
box(ax, RX, 14, RW, 42, 'budget reallocated to believed-good candidates;\nhonest labels; behavior memory across gens', 'green', fs=7)


def vflow(a, b):
    arrow(ax, [(a[0] + a[2] / 2, a[1]), (b[0] + b[2] / 2, b[1] + b[3])])


for a, b in [(l1, l2), (l2, l3), (l3, l4), (l4, l5)]:
    vflow(a, b)
for a, b in [(r1, r2), (r2, r3), (r3, r4), (r4, r5), (r5, r6)]:
    vflow(a, b)

# loop-back arrows
arrow(ax, [(LX, 109), (4, 109), (4, 253), (LX, 253)], 'loop', lxy=(4, 181))
arrow(ax, [(RX, 79), (256, 79), (256, 259), (RX, 259)], 'loop', lxy=(256, 169))

# identical-budget bar
box(ax, LX, -14, RX + RW - LX, 22,
    'identical simulation budget: 12,000 (probe) / 24,000 (gdb, val) / 12,000 (egl)'
    '  —  currency = simulations', 'gray', fs=7)

save(fig, 'fig_compare')