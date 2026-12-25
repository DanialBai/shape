"""Figure 8 tile colors and row order."""
from matplotlib.colors import LinearSegmentedColormap, to_hex

MODEL = {"carry_sap": "earlier", "catboost_global": "local", "catboost_shared": "shared"}
HEIGHT, TILE_H, PITCH = 132.0, 3.93, 4.45
VALUE_MIN, VALUE_MAX = 25.0, 65.0

PALETTE = LinearSegmentedColormap.from_list("recall", ["#f5f6f3", "#c2d9d7", "#78a5ad"])

def tile_colour(v):
    if not VALUE_MIN <= v <= VALUE_MAX:
        raise ValueError(f"Coverage outside the displayed colour scale: {v}")
    return to_hex(PALETTE((v - VALUE_MIN) / (VALUE_MAX - VALUE_MIN)))

def row_layout(coverage):
    layout = {}
    for s, block, first in (("housing_type", "left", 80.0), ("tenure", "left", 101.9),
                            ("country", "right", 80.0), ("region", "right", 93.4)):
        ranking = coverage.xs((s, "shared"), level=["stratum", "strategy"]).sort_values("coverage_percent", ascending=False)
        for i, group in enumerate(ranking.index):
            layout[s, group] = (block, first + PITCH * i)
    layout["all", "All"] = ("left", 126.9)
    return layout
