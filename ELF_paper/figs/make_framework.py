"""Fig. 2: operational flowchart of ELF (control / branch / store lanes).

Geometry reuses the QA'd draw.io layout (760x620 canvas), rescaled to the
504 pt IEEE text width; redrawn with SciencePlots + figures4papers palette.
Editable source is this script (supersedes fig_framework.drawio).
Run: /opt/homebrew/bin/python3.11 make_framework.py
"""
import numpy as np
from elf_style import canvas, box, diamond, ellipse, arrow, save

S = 504 / 760.0
TOP = 620


def T(x, y):
    return (x * S, (TOP - y) * S)


fig, ax = canvas(504, TOP * S)

# nodes: drawio (x, y, w, h)
N = {}


def mk(name, x, y, w, h, text, kind, shape='box', fs=7):
    X, Y = T(x, y + h)
    W, H = w * S, h * S
    if shape == 'box':
        N[name] = box(ax, X, Y, W, H, text, kind, fs=fs)
    elif shape == 'dia':
        N[name] = diamond(ax, X + W / 2, Y + H / 2, W, H, text, kind, fs=6.5)
    else:
        N[name] = ellipse(ax, X + W / 2, Y + H / 2, W, H, text, kind, fs=fs)


mk('n1', 30, 10, 250, 40, 'Init: 30 random trees;\ntrue-eval each ($B$=3)', 'green', 'ell')
mk('n2', 30, 64, 250, 40, 'archive[cell] $\\leftarrow$ best per cell;\n$\\mathcal{D} \\leftarrow (\\mathbf{x}, f)$; gen $\\leftarrow$ 0', 'blue')
mk('n3', 45, 118, 220, 50, 'budget covers $B \\cdot k$\n(+ $B \\cdot |\\mathcal{A}|$ on re-eval gen)?', 'blue', 'dia')
mk('n4', 45, 182, 220, 44, '(gen+1) mod 10 = 0?', 'green', 'dia')
mk('n6', 30, 240, 250, 36, 'parent pool $\\leftarrow$ archive elites $\\cup$ cohort', 'blue')
mk('n7', 30, 290, 250, 36, '120 offspring: 0.4 crossover / 0.6 mutation', 'blue')
mk('n8', 45, 340, 220, 50, '$|\\mathcal{D}| \\geq 40$ and\n(gen mod 5 = 0 or no model)?', 'gold', 'dia')
mk('n9', 45, 404, 220, 44, 'model available?', 'gold', 'dia')
mk('n10', 30, 462, 250, 36, 'true-eval selected 30 ($B$=3)', 'green')
mk('n11', 30, 512, 250, 44, 'update archive cells; overwrite/append $\\mathcal{D}$;\ncohort $\\leftarrow$ last 30; gen $\\leftarrow$ gen+1', 'blue', fs=6.8)
mk('m1', 310, 182, 180, 44, 're-eval all elites ($B$ fresh);\nrefresh archive scores', 'green', fs=6.8)
mk('m2', 310, 340, 180, 44, 'retrain RF-12 on $\\mathcal{D}$', 'gold')
mk('m3', 310, 404, 180, 40, 'score = $-\\mu$ ($\\beta$=0);\nkeep top 30', 'gold', fs=6.8)
mk('m4', 310, 452, 180, 36, 'uniform random 30 of 120', 'blue', fs=6.8)
mk('ex', 310, 118, 180, 50, 'freeze best archive tree;\nevaluate 8 test cells; report', 'blue', 'ell', fs=6.8)
mk('sA', 520, 240, 210, 50, 'Archive $\\mathcal{A}$: cell $\\rightarrow$ (fit, tree, $b_1, b_2$)\n4$\\times$4 behavior grid', 'blue', fs=6.5)
mk('sD', 520, 340, 210, 50, 'Dataset $\\mathcal{D}$: $(\\mathbf{x}(T), f)$\noverwrite on re-eval of same structure', 'gold', fs=6.3)
mk('sC', 520, 560, 210, 44, 'Cohort $\\mathcal{C}$: last 30 truly\nevaluated (FIFO)', 'blue', fs=6.8)


def P(*pts):
    return [T(x, y) for x, y in pts]


def ctr(n):
    x, y, w, h = N[n]
    return (x + w / 2, y + h / 2)


def bot(n):
    x, y, w, h = N[n]
    return (x + w / 2, y)


def top(n):
    x, y, w, h = N[n]
    return (x + w / 2, y + h)


def left(n, f=0.5):
    x, y, w, h = N[n]
    return (x, y + h * f)


def right(n, f=0.5):
    x, y, w, h = N[n]
    return (x + w, y + h * f)


def dleft(n):
    cx, cy, w, h = N[n]
    return (cx - w / 2, cy)


def dright(n):
    cx, cy, w, h = N[n]
    return (cx + w / 2, cy)


def dbot(n):
    cx, cy, w, h = N[n]
    return (cx, cy - h / 2)


def dtop(n):
    cx, cy, w, h = N[n]
    return (cx, cy + h / 2)


arrow(ax, [(N['n1'][0], N['n1'][1] - N['n1'][3] / 2), top('n2')])
arrow(ax, [bot('n2'), dtop('n3')])
arrow(ax, [dbot('n3'), dtop('n4')], 'yes', lxy=T(165, 176))
arrow(ax, [dright('n3'), (N['ex'][0] - N['ex'][2] / 2, N['ex'][1])], 'no',
      lxy=T(290, 136))
arrow(ax, [dright('n4'), left('m1')], 'yes', lxy=T(290, 197))
arrow(ax, [bot('m1'), T(400, 249), right('n6', 0.75)])
arrow(ax, [dbot('n4'), top('n6')], 'no', lxy=T(165, 233))
arrow(ax, [bot('n6'), top('n7')])
arrow(ax, [bot('n7'), dtop('n8')])
arrow(ax, [dright('n8'), left('m2')], 'yes', lxy=T(290, 358))
arrow(ax, [left('m2', 0.25), T(288, 373), T(288, 415), T(210, 415)])
arrow(ax, [dbot('n8'), dtop('n9')], 'no', lxy=T(165, 397))
arrow(ax, [dright('n9'), left('m3')], 'yes', lxy=T(290, 418))
arrow(ax, [T(210, 437), T(287, 437), T(287, 461), left('m4', 0.75)], 'no',
      lxy=T(243, 443))
arrow(ax, [left('m3', 0.25), T(298, 434), T(298, 471), right('n10', 0.75)])
arrow(ax, [left('m4'), T(290, 470), T(290, 489), right('n10', 0.25)])
arrow(ax, [bot('n10'), top('n11')])
arrow(ax, [left('n11'), T(15, 534), T(15, 143), dleft('n3')], 'loop',
      lxy=T(15, 340))
arrow(ax, [right('n2', 0.75), T(745, 74), T(745, 252.5), right('sA', 0.75)])
arrow(ax, [right('n2', 0.25), T(738, 94), T(738, 352.5), right('sD', 0.75)])
arrow(ax, [right('m1'), T(505, 204), T(505, 252.5), left('sA', 0.75)])
arrow(ax, [left('sA', 0.25), T(400, 277.5), T(400, 258), right('n6', 0.5)])
arrow(ax, [left('sC', 0.75), T(505, 571), T(505, 267), right('n6', 0.25)])
arrow(ax, [left('sD', 0.75), T(512, 352.5), T(512, 362), right('m2')])
arrow(ax, [right('n11', 0.75), T(752, 523), T(752, 277.5), right('sA', 0.25)])
arrow(ax, [right('n11', 0.5), T(498, 534), T(498, 377.5), left('sD', 0.25)])
arrow(ax, [right('n11', 0.25), T(400, 545), T(400, 593), left('sC', 0.25)])

save(fig, 'fig_framework')