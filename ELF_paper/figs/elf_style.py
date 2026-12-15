# Shared publication style: SciencePlots (science+ieee) base + figures4papers
# semantic palette (blue = proposed, green = honest/positive channel,
# red = contrast/problem, gold = surrogate, gray = neutral).
# Coordinates are in TeX points: full-width figures span 504 pt, single-column
# figures span 246 pt, so fontsize values are the final printed sizes.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  (registers science/ieee styles)
from matplotlib.patches import FancyBboxPatch, Polygon, Circle

plt.style.use(['science', 'ieee'])
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'text.usetex': False,
    'font.size': 8,
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
})

PAL = {
    'blue':   ('#DCE9F7', '#0F4D92'),
    'green':  ('#DDF3DE', '#4C9A4C'),
    'gold':   ('#FFF2CC', '#BF9000'),
    'red':    ('#F6CFCB', '#B64342'),
    'gray':   ('#F2F2F2', '#767676'),
}
INK = '#272727'
LINE = '#4D4D4D'


def canvas(w, h):
    fig = plt.figure(figsize=(w / 72.0, h / 72.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, text, kind='blue', fs=7.5, bold=False, r=3):
    fc, ec = PAL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle=f'round,pad=0,rounding_size={r}',
                 fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, color=INK, zorder=3,
            fontweight='bold' if bold else 'normal', linespacing=1.25)
    return (x, y, w, h)


def diamond(ax, cx, cy, w, h, text, kind='blue', fs=6.8):
    fc, ec = PAL[kind]
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy),
                          (cx, cy - h / 2), (cx - w / 2, cy)],
                 closed=True, fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=INK, zorder=3, linespacing=1.2)
    return (cx, cy, w, h)


def ellipse(ax, cx, cy, w, h, text, kind='green', fs=7.5):
    from matplotlib.patches import Ellipse
    fc, ec = PAL[kind]
    ax.add_patch(Ellipse((cx, cy), w, h, fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=INK, zorder=3, linespacing=1.25)
    return (cx, cy, w, h)


def circ(ax, cx, cy, r, text, kind='blue', fs=7.5):
    fc, ec = PAL[kind]
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=INK, zorder=3)
    return (cx, cy, r)


def arrow(ax, pts, label='', lxy=None, fs=6.5, color=LINE, lw=0.9, ls='-'):
    pts = np.asarray(pts, dtype=float)
    ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, ls=ls,
            zorder=1, solid_capstyle='round')
    ax.annotate('', xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                                linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=6), zorder=1)
    if label:
        p = lxy if lxy is not None else (pts[0] + pts[1]) / 2
        ax.text(p[0], p[1], label, fontsize=fs, color=INK, ha='center',
                va='center', zorder=4,
                bbox=dict(fc='white', ec='none', pad=0.6))


def note(ax, x, y, text, fs=6.8, ha='left', color=INK, style='normal'):
    ax.text(x, y, text, fontsize=fs, ha=ha, va='top', color=color,
            linespacing=1.35, fontstyle=style, zorder=3)


def title(ax, x, y, text, fs=8.5):
    ax.text(x, y, text, fontsize=fs, ha='center', va='center',
            fontweight='bold', color=INK, zorder=3)


def save(fig, stem):
    from pathlib import Path
    here = Path(__file__).resolve().parent
    fig.savefig(here / f'{stem}.pdf')
    fig.savefig(here / f'{stem}.png', dpi=220)
    plt.close(fig)
    print('wrote', stem)