"""Drawing helpers shared by the original figure panels."""
from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap, to_hex

from matplotlib.lines import Line2D

from matplotlib.patches import Rectangle

from property_energy.modeling import paper4_figures as base

MODEL = {"carry_sap": "earlier", "catboost_global": "local", "catboost_shared": "shared"}

OVERALL = "All three classes"

WIDTH, HEIGHT = 160.0, 132.0

INK, SOFT, RULE, GRID = "#20343e", "#50636d", "#b9c8cb", "#e1e9ea"

TILE_W, TILE_H, PITCH = 11.05, 3.93, 4.45

VALUE_MIN, VALUE_MAX = 25.0, 65.0

PALETTE = LinearSegmentedColormap.from_list("recall", ["#f5f6f3", "#c2d9d7", "#78a5ad"])

def text(fig, x, y, s, *, size=7.1, color=INK, align="left", bold=False):
    return base.text_mm(fig, x, HEIGHT - y, s, va="center", ha=align, fontsize=size, color=color,
                        fontweight="bold" if bold else "normal", linespacing=1.08)

def line(fig, x1, y1, x2, y2, *, color=RULE, width=.5):
    fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1 - y1 / HEIGHT, 1 - y2 / HEIGHT],
                          transform=fig.transFigure, color=color, lw=width, solid_capstyle="butt", zorder=0))

def rect(fig, x, y, w, h, color, gid=None):
    patch = Rectangle((x / WIDTH, 1 - (y + h) / HEIGHT), w / WIDTH, h / HEIGHT,
                      transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=0)
    patch.set_gid(gid)
    fig.add_artist(patch)

def heading(fig, letter, y, title):
    text(fig, 2.9, y, letter, size=10.2, bold=True)
    text(fig, 8.3, y, title, size=9.1, bold=True)

def axes(fig, box):
    left, right, top, bottom = box
    ax = base.axes_mm(fig, left, HEIGHT - bottom, right - left, bottom - top)
    ax.tick_params(labelsize=6.7, labelcolor=SOFT, color=RULE, length=1.8, width=.5, pad=1.45)
    for side in ("bottom", "left"):
        ax.spines[side].set(color=RULE, linewidth=.5)
    return ax

def tile_colour(v):
    if not VALUE_MIN <= v <= VALUE_MAX:
        raise ValueError(f"Recall outside the displayed colour scale: {v}")
    return to_hex(PALETTE((v - VALUE_MIN) / (VALUE_MAX - VALUE_MIN)))

def row_layout(recall):
    layout = {}
    for s, block, first in (("housing_type", "left", 80.0), ("tenure", "left", 101.9),
                            ("country", "right", 80.0), ("region", "right", 93.4)):
        ranking = recall.xs((s, "shared"), level=["stratum", "strategy"]).sort_values("recall_pct", ascending=False)
        for i, group in enumerate(ranking.index):
            layout[s, group] = (block, first + PITCH * i)
    layout["all", "All"] = ("left", 126.9)
    return layout

def cell_id(s, group, strategy):
    return f"recall-{s}-{group.lower().replace(' ', '-')}-{strategy}"
