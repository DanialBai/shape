"""Draw manuscript Figure S1 from its published aggregate data."""
from __future__ import annotations

from .paths import DATA

import re

from xml.etree import ElementTree

import matplotlib as mpl

from matplotlib.lines import Line2D

import numpy as np

import pandas as pd

from . import comparison_layout as previous

from property_energy.modeling import paper4_figures as base

STEM = "paper4_national_screening_v4"

WIDTH, HEIGHT = 160.0, 114.4

SHIFT = HEIGHT - previous.HEIGHT  # panels b and c keep their v2 layout, moved down by this much

INK, SOFT, RULE, GRID = previous.INK, previous.SOFT, previous.RULE, "#dce3e5"

TEAL, STEEL, RUST, SECONDARY, STEM_GREY = previous.TEAL, previous.STEEL, previous.RUST, previous.SECONDARY, "#98acb1"

FAMILIES, FAMILY_NAMES, COLUMNS = previous.FAMILIES, previous.FAMILY_NAMES, previous.COLUMNS

ORDER = ("Shared model", "Local model", "Type weights", "Separate by type", "Earlier rating")

REFERENCE = "Local model"

ROW_Y = dict(zip(ORDER, (15.2, 19.1, 23.0, 26.9, 31.9)))

BASELINE_RULE = 29.4

ERROR_BOX, COVERAGE_BOX = (47.0, 91.0), (108.0, 152.0)

ERROR_RANGE, COVERAGE_RANGE = (4.7, 5.3), (44.0, 54.0)

PANEL_A = (12.8, 34.4)

AXIS_LABEL = "Difference in listed homes rated below the threshold, per 100 nominations (95% intervals)"

def load_values():
    table = pd.read_csv(DATA / "figures/figure_s1a.csv").set_index("strategy", verify_integrity=True)
    comparisons = pd.read_csv(DATA / "figures/figure_s1bc.csv")
    b = comparisons.loc[comparisons.panel.eq("b")].set_index(["comparison", "family"], verify_integrity=True)
    c = comparisons.loc[comparisons.panel.eq("c")].set_index(["comparison", "capacity_percent", "sap_below"], verify_integrity=True)
    return table, b, c

def text(fig, x, y, words, *, size=7.15, color=INK, bold=False, align="left"):
    return base.text_mm(fig, x, HEIGHT - y, words, ha=align, va="center", fontsize=size,
                        color=color, fontweight="bold" if bold else "normal")

def heading(fig, letter, y, title):
    text(fig, 3, y, letter, size=10.1, bold=True)
    text(fig, 8.4, y, title, size=9.05, bold=True)

def divider(fig, y):
    fig.add_artist(Line2D([3 / WIDTH, 156.5 / WIDTH], [1 - y / HEIGHT] * 2, transform=fig.transFigure,
                          lw=0.48, color=RULE, solid_capstyle="butt"))

def axis_at(fig, left, right, top, bottom):
    axis = base.axes_mm(fig, left, HEIGHT - bottom, right - left, bottom - top)
    axis.set_ylim(bottom, top)
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.patch.set_alpha(0)
    return axis

def value_axis(fig, box, limits, ticks, labels):
    axis = axis_at(fig, box[0], box[1], *PANEL_A)
    axis.set_xlim(*limits)
    axis.set_xticks(ticks, labels)
    axis.tick_params(axis="x", length=1.9, width=0.45, color=RULE, labelcolor=SOFT, labelsize=6.55, pad=1.3)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(RULE)
    axis.spines["bottom"].set_linewidth(0.45)
    for tick in ticks:
        axis.axvline(tick, color=GRID, lw=0.43, zorder=0)
    return axis

def strategies(fig, table):
    heading(fig, "a", 3.7, "Prediction error and coverage by training choice")
    text(fig, 156.4, 3.7, f"CatBoost · 10% review capacity · {int(table.authorities.iloc[0])} authorities",
         size=7.1, color=SOFT, align="right")
    text(fig, 3.5, 10.2, "Strategy", size=7.0, color=SOFT)
    text(fig, ERROR_BOX[0], 10.2, "Mean absolute error (SAP points)", size=7.0, color=SOFT)
    text(fig, COVERAGE_BOX[0], 10.2, "Review-list coverage (%)", size=7.0, color=SOFT)
    error = value_axis(fig, ERROR_BOX, ERROR_RANGE, [4.8, 5.0, 5.2], ["4.8", "5.0", "5.2"])
    cover = value_axis(fig, COVERAGE_BOX, COVERAGE_RANGE, [44, 46, 48, 50, 52, 54], ["44", "46", "48", "50", "52", "54"])
    reference = table.loc[REFERENCE]
    for axis, value, key in ((error, reference.mae, "mae"), (cover, reference.coverage_percent, "coverage")):
        line = axis.axvline(value, color=STEEL, lw=0.6, ls=(0, (2.6, 2.0)), zorder=1)
        line.set_gid(f"a-reference-{key}")
    fig.add_artist(Line2D([3.5 / WIDTH, 40.0 / WIDTH], [1 - BASELINE_RULE / HEIGHT] * 2, transform=fig.transFigure,
                          lw=0.43, color=GRID, solid_capstyle="butt"))
    for name, row in table.iterrows():
        y, key = ROW_Y[name], name.lower().replace(" ", "-")
        shared = name == "Shared model"
        colour = TEAL if shared else STEEL
        face = colour if name != "Earlier rating" else "white"
        text(fig, 3.5, y, name, size=7.55, bold=shared)
        for axis, value, base_value, digits, tag in ((error, row.mae, reference.mae, 2, "mae"),
                                                     (cover, row.coverage_percent, reference.coverage_percent, 1, "coverage")):
            weight = "bold" if shared else "normal"
            if tag == "mae" and value > ERROR_RANGE[1]:
                edge = ERROR_RANGE[1]
                axis.plot([base_value, edge], [y, y], lw=0.95, color=STEM_GREY, zorder=2, clip_on=False)
                mark, = axis.plot(edge, y, marker=">", ms=4.0, mfc="white", mec=colour, mew=0.82, ls="none", zorder=4,
                                  clip_on=False)
                mark.set_gid(f"a-{key}-{tag}-beyond")
                axis.annotate(f"{value:.{digits}f}", (edge, y), xytext=(4.2, 0), textcoords="offset points",
                              ha="left", va="center", fontsize=7.2, color=INK).set_gid(f"a-{key}-{tag}-value")
                continue
            if name != REFERENCE:
                axis.plot([base_value, value], [y, y], lw=0.95, color=TEAL if shared else STEM_GREY, zorder=2)
            point, = axis.plot(value, y, marker="o", ms=4.3, mfc=face, mec=colour, mew=0.82, ls="none", zorder=4)
            point.set_gid(f"a-{key}-{tag}-point")
            left = value < base_value
            axis.annotate(f"{value:.{digits}f}", (value, y), xytext=(-4.2 if left else 4.2, 0),
                          textcoords="offset points", ha="right" if left else "left", va="center", fontsize=7.2,
                          fontweight=weight, color=TEAL if shared else INK).set_gid(f"a-{key}-{tag}-value")

def forest_axis(fig, name, top, bottom):
    left, right, _ = COLUMNS[name]
    axis = axis_at(fig, left, right, top, bottom)
    margin = name == "N2"
    limits, ticks = ((-1.25, 1.25), (-1, 0, 1)) if margin else ((-1.05, 6.65), (0, 2, 4, 6))
    axis.set_xlim(*limits)
    axis.set_xticks(ticks, [str(t).replace("-", "−") for t in ticks])
    axis.tick_params(axis="x", length=1.9, width=0.45, color=RULE, labelcolor=SOFT, labelsize=6.55, pad=1.3)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(RULE)
    axis.spines["bottom"].set_linewidth(0.45)
    if margin:
        axis.axvspan(-1, 1, color="#e9f0f1", lw=0, zorder=0)
    for t in ticks:
        color = "#788990" if t == 0 else "#a3b2b6" if margin else GRID
        axis.axvline(t, color=color, lw=0.67 if t == 0 else 0.43,
                     ls=(0, (2.5, 2)) if margin and t else "-", zorder=1)
    return axis

def model_comparisons(fig, b):
    d = SHIFT
    heading(fig, "b", 41.5 + d, "Model families at 10% review capacity")
    text(fig, 156.4, 41.5 + d, "Later rating E–G (SAP <55)", size=7.1, color=SOFT, align="right")
    positions = {fam: 56.2 + d + 4.65 * i for i, fam in enumerate(FAMILIES)}
    for family, y in positions.items():
        text(fig, 3.5, y, FAMILY_NAMES[family], size=7.25, bold=family == "catboost",
                color=RUST if family == "catboost" else INK)
    for name, (left, right, title) in COLUMNS.items():
        x = (left + right) / 2
        text(fig, x, 47.3 + d, title, size=7.55, bold=True, align="center")
        n = int(b.loc[(name, "catboost")].authorities)
        subtitle = f"{n} authorities" + (" · margin ±1" if name == "N2" else "")
        text(fig, x, 51.25 + d, subtitle, size=6.9, color=SOFT, align="center")
        axis = forest_axis(fig, name, 53.8 + d, 72.35 + d)
        for family, y in positions.items():
            row = b.loc[(name, family)]
            main = family == "catboost"
            previous.interval(axis, row, y, base.MARKERS[family], RUST if main else STEEL, f"b-{name}-{family}",
                                 primary=main, size=4.05 if main else 3.65)
            if main:
                s = f"{row.per_100_nominations:+.2f}".replace("-", "−")
                axis.annotate(s, (row.high, y), xytext=(2.9, 0), textcoords="offset points",
                              va="center", ha="left", fontweight="bold", fontsize=6.8, color=RUST)


def threshold_key(fig, x, y, marker, color, label, filled):
    fig.add_artist(Line2D([x / WIDTH], [1 - y / HEIGHT], transform=fig.transFigure, marker=marker,
                          ms=4, markerfacecolor=color if filled else "white", markeredgecolor=color,
                          markeredgewidth=0.85, lw=0))
    text(fig, x + 2.7, y, label, size=6.95)

def capacities(fig, c):
    d = SHIFT
    heading(fig, "c", 82.0 + d, "CatBoost at three review capacities")
    threshold_key(fig, 105.4, 82.0 + d, "D", RUST, "E–G (SAP <55)", True)
    threshold_key(fig, 133.0, 82.0 + d, "o", SECONDARY, "D–G (SAP <69)", False)
    positions = {5: 88.2 + d, 10: 94.4 + d, 20: 100.6 + d}
    for capacity, y in positions.items():
        text(fig, 3.5, y, f"{capacity}%", size=7.25, bold=capacity == 10)
    for name in COLUMNS:
        axis = forest_axis(fig, name, 85.5 + d, 103.15 + d)
        for capacity, y in positions.items():
            previous.interval(axis, c.loc[(name, capacity, 55)], y - 1.08, "D", RUST, f"c-{name}-{capacity}-55",
                              primary=True, size=3.05)
            previous.interval(axis, c.loc[(name, capacity, 69)], y + 1.08, "o", SECONDARY, f"c-{name}-{capacity}-69",
                              open_face=True, size=3.3)
    text(fig, 91.9, 110.4 + d, AXIS_LABEL, size=7.45, align="center")

def check_svg(path, table, b, c):
    """Read the exported geometry back and compare it with the aggregate values."""
    groups = {el.get("id"): el for el in ElementTree.parse(path).iterfind(".//{*}g")}
    pt = 72.0 / 25.4
    number = r"[-+]?\d+(?:\.\d+)?"

    def printed(key):
        return groups[key].find("{*}text").text

    def marker(key):
        use = groups[key].find(".//{*}use")
        return float(use.get("x")), float(use.get("y"))

    for name, row in table.iterrows():
        key, y = name.lower().replace(" ", "-"), ROW_Y[name]
        assert printed(f"a-{key}-coverage-value") == f"{row.coverage_percent:.1f}"
        assert printed(f"a-{key}-mae-value") == f"{row.mae:.2f}"
        x = np.interp(row.coverage_percent, COVERAGE_RANGE, COVERAGE_BOX)
        np.testing.assert_allclose(marker(f"a-{key}-coverage-point"), [pt * x, pt * y], rtol=0, atol=2e-5)
        if row.mae > ERROR_RANGE[1]:
            np.testing.assert_allclose(marker(f"a-{key}-mae-beyond"), [pt * ERROR_BOX[1], pt * y], rtol=0, atol=2e-5)
        else:
            x = np.interp(row.mae, ERROR_RANGE, ERROR_BOX)
            np.testing.assert_allclose(marker(f"a-{key}-mae-point"), [pt * x, pt * y], rtol=0, atol=2e-5)
    for key, value, extent, box in (("mae", table.loc[REFERENCE, "mae"], ERROR_RANGE, ERROR_BOX),
                                    ("coverage", table.loc[REFERENCE, "coverage_percent"], COVERAGE_RANGE, COVERAGE_BOX)):
        xs = np.array(re.findall(number, groups[f"a-reference-{key}"].find("{*}path").get("d")), dtype=float)[[0, 2]]
        np.testing.assert_allclose(xs, pt * np.interp(value, extent, box), rtol=0, atol=2e-5)
    for panel, frame in (("b", b), ("c", c)):
        for index, row in frame.iterrows():
            name = index[0]
            if panel == "b":
                key = f"b-{name}-{index[1]}"
                y = 56.2 + SHIFT + 4.65 * FAMILIES.index(index[1])
            else:
                capacity, threshold = map(int, index[1:])
                key = f"c-{name}-{capacity}-{threshold}"
                y = {5: 88.2, 10: 94.4, 20: 100.6}[capacity] + SHIFT + (-1.08 if threshold == 55 else 1.08)
            left, right, _ = COLUMNS[name]
            limits = (-1.25, 1.25) if name == "N2" else (-1.05, 6.65)
            expected = pt * np.interp([row.low, row.per_100_nominations, row.high], limits, (left, right))
            segment = groups[key + "-interval"].find("{*}path").get("d")
            xlo, ylo, xhi, yhi = map(float, re.findall(number, segment))
            point = groups[key + "-point"].find(".//{*}use")
            np.testing.assert_allclose([xlo, float(point.get("x")), xhi], expected, rtol=0, atol=2e-5)
            np.testing.assert_allclose([ylo, float(point.get("y")), yhi], pt * y, rtol=0, atol=2e-5)

def build(output):
    table, b, c = load_values()
    with mpl.rc_context({**base.STYLE, "text.color": INK, "svg.hashsalt": STEM}):
        fig = base.new_figure(HEIGHT)
        strategies(fig, table)
        divider(fig, 37.65 + SHIFT)
        model_comparisons(fig, b)
        divider(fig, 78.55 + SHIFT)
        capacities(fig, c)
        base.export(fig, output / "figure_s1")
    check_svg(output / "figure_s1.svg", table, b, c)
    svg = (output / "figure_s1.svg").read_text(encoding="utf-8")
    if any(f">{label} " in svg or f">{label}<" in svg for label in ("N1", "N2", "N3")):
        raise ValueError("A protocol label is still printed in the figure.")
    return output / "figure_s1.pdf"
