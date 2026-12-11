"""Draw manuscript Figure 7 from its published aggregate data."""
from __future__ import annotations

from .paths import DATA

import os

from xml.etree import ElementTree as ET

from . import coverage_layout as layout

import matplotlib as mpl

from matplotlib.lines import Line2D

import numpy as np

import pandas as pd

from property_energy.modeling import paper4_figures as base

STEM = "paper4_shared_local_v3"

TEAL, SLATE = "#225b69", "#596b79"

ROW_Y = [24.0, 32.8, 41.6, 51.3]

MAE_BOX, REDUCTION_BOX = (47.2, 94.3, 20.2, 55.0), (104.2, 132.7, 20.2, 55.0)

MAE_RANGE, REDUCTION_RANGE = (4.5, 5.6), (0., .42)

BLOCK_LEFT = {"left": 3.1, "right": 81.6}

TILE_START = {"left": 33.9, "right": 113.6}

TILE_W, TILE_STEP = 13.25, 14.6

def sources():
    sizes = pd.read_csv(DATA / "figures/figure7a.csv").set_index("development_pool", verify_integrity=True)
    coverage = pd.read_csv(DATA / "figures/figure7b.csv").set_index(["stratum", "group", "strategy"], verify_integrity=True)
    return sizes, coverage.rename(columns={"coverage_percent": "recall_pct"})

def horizontal_axis(fig, box, limits, ticks, labels):
    ax = layout.axes(fig, box)
    ax.set(xlim=limits, ylim=(box[3], box[2]), yticks=[])
    ax.set_xticks(ticks, labels)
    ax.spines["left"].set_visible(False)
    for x in ticks:
        ax.axvline(x, color=layout.GRID if x else layout.RULE, lw=.53, zorder=0)
    return ax

def accuracy_panel(fig, sizes):
    text = layout.text
    layout.heading(fig, "a", 4.0, "Predicting the next assessment")
    text(fig, 156.9, 4.0, "CatBoost", align="right", color=layout.SOFT)
    text(fig, 3.1, 12.6, "Local development\npool (homes)", size=7.2, bold=True)
    text(fig, 39.9, 14.0, "Authorities", size=6.8, align="right", color=layout.SOFT)
    text(fig, MAE_BOX[0], 11.3, "Mean absolute error (SAP points)", size=7.55, bold=True)
    text(fig, 103.8, 11.3, "Error reduction with sharing (SAP points)", size=7.55, bold=True)
    for x, label, shape, colour, fill in ((48.3, "Shared model", "o", TEAL, TEAL),
                                          (70.5, "Local model", "s", SLATE, "white")):
        fig.add_artist(Line2D([x / layout.WIDTH], [1 - 16.1 / layout.HEIGHT], transform=fig.transFigure,
                              marker=shape, ms=4.1, mec=colour, mew=.85, mfc=fill, ls="none"))
        text(fig, x + 2.4, 16.1, label, color=colour, size=6.8)
    text(fig, 157.0, 16.1, "Estimate [95% interval]", size=6.55, align="right", color=layout.SOFT)
    pair = horizontal_axis(fig, MAE_BOX, MAE_RANGE, [4.6, 4.8, 5.0, 5.2, 5.4, 5.6],
                           ["4.6", "4.8", "5.0", "5.2", "5.4", "5.6"])
    change = horizontal_axis(fig, REDUCTION_BOX, REDUCTION_RANGE, [0, .2, .4], ["0", "0.2", "0.4"])
    layout.line(fig, 3.1, 46.55, 40.1, 46.55, color=layout.GRID)
    layout.line(fig, 99.5, 9.0, 99.5, 58.9, color=layout.GRID)
    assert len(sizes) == len(ROW_Y)
    for i, ((pool, r), y) in enumerate(zip(sizes.iterrows(), ROW_Y)):
        total = pool == layout.OVERALL
        label = "All sizes" if total else pool.replace("-", "–").replace("and above", "or more")
        text(fig, 3.1, y, label, size=7.4, bold=total).set_gid(f"pool-{i}")
        text(fig, 39.9, y, f"{r.authorities:.0f}", align="right", color=layout.SOFT,
             bold=total).set_gid(f"authorities-{i}")
        pair.plot([r.shared_mae, r.local_mae], [y, y], lw=.95, color="#98acb1", zorder=1)
        for strategy, value, shape, colour, face, offset, align in (
            ("shared", r.shared_mae, "o", TEAL, TEAL, -3.8, "right"),
            ("local", r.local_mae, "s", SLATE, "white", 3.8, "left"),
        ):
            point, = pair.plot(value, y, marker=shape, ms=4.6, mfc=face, mec=colour, mew=.82, ls="none")
            point.set_gid(f"{strategy}-{i}-point")
            pair.annotate(f"{value:.2f}", (value, y), xytext=(offset, 0), textcoords="offset points",
                          ha=align, va="center", color=colour, fontsize=6.9,
                          fontweight="bold" if total else "normal").set_gid(f"{strategy}-{i}-value")
        change.hlines(y, r.ci_low, r.ci_high, lw=1.05, color=TEAL).set_gid(f"reduction-{i}-interval")
        change.plot([r.ci_low, r.ci_high], [y, y], ls="none", marker="|", ms=5.0, mec=TEAL, mew=.8)
        point, = change.plot(r.reduction, y, marker="D", ms=3.55, mfc=TEAL, mec=TEAL, mew=.65, ls="none")
        point.set_gid(f"reduction-{i}-point")
        text(fig, 157.0, y, f"{r.reduction:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]",
             size=7.1, bold=total, align="right").set_gid(f"reduction-{i}-value")

def coverage_panel(fig, recall):
    text = layout.text
    layout.heading(fig, "b", 66.4, "Share of later E–G homes in the 10% review list (%)")
    text(fig, 129.1, 66.4, "25%", size=6.8, color=layout.SOFT, align="right")
    for i, v in enumerate(np.linspace(layout.VALUE_MIN, layout.VALUE_MAX, 5)):
        layout.rect(fig, 130.5 + 3.95 * i, 65.1, 3.65, 2.6, layout.tile_colour(v))
    text(fig, 151.6, 66.4, "65%", size=6.8, color=layout.SOFT)
    for block, left in BLOCK_LEFT.items():
        start = TILE_START[block]
        text(fig, left, 74.2, "Housing type" if block == "left" else "Country", size=7.7, bold=True)
        for i, label in enumerate(("Earlier\nrating", "Local\nmodel", "Shared\nmodel")):
            text(fig, start + i * TILE_STEP + TILE_W / 2, 73.9, label, size=7.0, align="center",
                 bold=i == 2, color=TEAL if i == 2 else layout.SOFT)
        layout.line(fig, left, 77.2, start + 2 * TILE_STEP + TILE_W, 77.2)
    text(fig, BLOCK_LEFT["left"], 97.5, "Tenure at earlier assessment", size=7.55, bold=True)
    text(fig, BLOCK_LEFT["right"], 89.2, "English region", size=7.55, bold=True)
    layout.line(fig, 78.9, 71.0, 78.9, 129.5, color=layout.GRID)
    layout.line(fig, BLOCK_LEFT["left"], 122.0, TILE_START["left"] + 2 * TILE_STEP + TILE_W, 122.0)
    for (s, group), (block, y) in layout.row_layout(recall).items():
        label = "All later E–G homes" if s == "all" else group
        text(fig, BLOCK_LEFT[block], y, label, size=7.15, bold=s == "all")
        for i, strategy in enumerate(layout.MODEL.values()):
            x = TILE_START[block] + i * TILE_STEP
            value = recall.loc[(s, group, strategy), "recall_pct"]
            gid = layout.cell_id(s, group, strategy)
            layout.rect(fig, x, y - layout.TILE_H / 2, TILE_W, layout.TILE_H, layout.tile_colour(value), gid)
            text(fig, x + TILE_W / 2, y, f"{value:.1f}", align="center", size=7.15,
                 color="#172f38", bold=strategy == "shared").set_gid(gid + "-value")

def verify_svg(path, sizes, recall):
    groups = {e.get("id"): e for e in ET.parse(path).iterfind(".//{*}g")}
    pt = 72 / 25.4

    def printed(key):
        return groups[key].find("{*}text").text

    def markers(key):
        return np.array([(float(e.get("x")), float(e.get("y"))) for e in groups[key].iterfind(".//{*}use")])

    for i, (r, y) in enumerate(zip(sizes.itertuples(), ROW_Y)):
        assert printed(f"authorities-{i}") == str(r.authorities)
        for key, value, extent, box in (("local", r.local_mae, MAE_RANGE, MAE_BOX),
                                        ("shared", r.shared_mae, MAE_RANGE, MAE_BOX),
                                        ("reduction", r.reduction, REDUCTION_RANGE, REDUCTION_BOX)):
            assert extent[0] < value < extent[1]
            x = np.interp(value, extent, box[:2])
            np.testing.assert_allclose(markers(f"{key}-{i}-point"), [[pt * x, pt * y]], atol=2e-5, rtol=0)
            value_text = f"{value:.2f}"
            if key == "reduction":
                value_text += f" [{r.ci_low:.2f}, {r.ci_high:.2f}]"
            assert printed(f"{key}-{i}-value") == value_text
        d = groups[f"reduction-{i}-interval"].find("{*}path").get("d").split()
        xs = np.interp([r.ci_low, r.ci_high], REDUCTION_RANGE, REDUCTION_BOX[:2])
        np.testing.assert_allclose([float(d[j]) for j in (1, 2, 4, 5)], pt * np.array([xs[0], y, xs[1], y]),
                                   atol=2e-5, rtol=0)
    for (s, group), (block, y) in layout.row_layout(recall).items():
        for i, strategy in enumerate(layout.MODEL.values()):
            key, value = layout.cell_id(s, group, strategy), recall.loc[(s, group, strategy), "recall_pct"]
            assert printed(key + "-value") == f"{value:.1f}"
            tile = groups[key].find("{*}path")
            assert f"fill: {layout.tile_colour(value)}" in tile.get("style")
            d = tile.get("d").split()
            xy = np.array([[float(d[j]), float(d[j + 1])] for j in (1, 4, 7, 10)]) / pt
            x = TILE_START[block] + i * TILE_STEP
            np.testing.assert_allclose(xy.min(axis=0), [x, y - layout.TILE_H / 2], atol=1e-5, rtol=0)
            np.testing.assert_allclose(xy.max(axis=0), [x + TILE_W, y + layout.TILE_H / 2], atol=1e-5, rtol=0)

def build(out):
    sizes, recall = sources()
    # Matplotlib uses SOURCE_DATE_EPOCH for stable timestamps in both vector files.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796860800")
    with mpl.rc_context({**base.STYLE, "svg.hashsalt": STEM}):
        fig = base.new_figure(layout.HEIGHT)
        accuracy_panel(fig, sizes)
        layout.line(fig, 2.9, 61.85, 157.0, 61.85)
        coverage_panel(fig, recall)
        base.export(fig, out / STEM)
    verify_svg(out / (STEM + ".svg"), sizes, recall)
    return out / f"{STEM}.pdf"
