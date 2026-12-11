"""Draw manuscript Figure 4 from its published aggregate data."""
from __future__ import annotations

from .paths import DATA

import re

from xml.etree import ElementTree

import matplotlib as mpl

from matplotlib.lines import Line2D

from matplotlib.patches import Rectangle

import numpy as np

import pandas as pd

from property_energy.modeling import paper4_figures as base

STEM = "paper4_net_difference_v2"

POOLED = "five-city estimate"

WEST = base.WESTMINSTER + " (previously read)"

CITIES = (*sorted(base.FIVE, key=lambda c: c.split("_")[1]), WEST)

TARGETS = {"SAP": "Energy cost rating (SAP)", "EI": "Environmental impact rating (EI)"}

FAMILIES = base.FAMILY_ORDER

WIDTH, HEIGHT = 160.0, 83.0

PLOT_LEFT, PLOT_RIGHT, NUMBER_RIGHT = 27.0, 58.5, 69.4

LIMITS = (-0.16, 0.16)

ROWS = (14.05, 18.65, 23.25, 27.85, 32.45)

OFFSET = {"SAP": 0, "EI": 39.4}

CITY_LEFT, CITY_PITCH, WEST_LEFT, WEST_RIGHT = 72.0, 13.55, 141.35, 156.8

INK, SOFT, RULE, BAND = "#20323c", "#54666e", "#becbd0", "#e8eff1"

LOW, NEAR, HIGH = ("#bedde2", "#204b57"), ("#f0f3f3", "#354d56"), ("#efcbb7", "#71402c")

def load_values():
    terms = pd.read_csv(DATA / "supplementary/pooled_terms.csv")
    cells = pd.read_csv(DATA / "supplementary/cells.csv", dtype={"segment": str})
    values = pd.read_csv(DATA / "figures/figure4.csv").set_index(["target", "family", "kind"], verify_integrity=True)
    index = pd.MultiIndex.from_product([TARGETS.keys(), FAMILIES, (POOLED, *CITIES)], names=values.index.names)
    if set(values.index) != set(index):
        raise ValueError("The source must contain one pooled result and six city estimates per model and rating.")
    city_sizes = {}
    for target in TARGETS:
        for family in FAMILIES:
            row = values.loc[(target, family, POOLED)]
            independent = base.term(terms, "five_city", target, family, "T", "P_0 - G")
            np.testing.assert_allclose([row.value, row.low, row.high], independent, rtol=0, atol=1e-12)
            pooled_sum = 0.0
            pooled_n = 0
            for kind in CITIES:
                city = base.WESTMINSTER if kind == WEST else kind
                difference, n = base.city_net(cells, city, target, family, "T")
                item = values.loc[(target, family, kind)]
                np.testing.assert_allclose(item.value, difference, rtol=0, atol=1e-12)
                assert pd.isna(item.low) and pd.isna(item.high)
                if city in city_sizes and city_sizes[city] != n:
                    raise ValueError(f"Inconsistent city size for {city}.")
                city_sizes[city] = n
                if kind != WEST:
                    pooled_sum += n * difference
                    pooled_n += n
            assert pooled_n == 43885
            np.testing.assert_allclose(pooled_sum / pooled_n, row.value, rtol=0, atol=1e-12)
    return values, city_sizes

def city_name(kind):
    return kind.split("_", 1)[1].split(" (", 1)[0]

def bounds(kind):
    if kind == WEST:
        return WEST_LEFT, WEST_RIGHT
    left = CITY_LEFT + CITIES.index(kind) * CITY_PITCH
    return left, left + CITY_PITCH

def colour(value):
    if value < -base.DELTA:
        return LOW
    if value > base.DELTA:
        return HIGH
    return NEAR

def signed(value):
    places = 3
    # Keep the side of the prespecified threshold visible after rounding.
    while abs(value) != base.DELTA and round(abs(value), places) == base.DELTA:
        places += 1
    return f"{value:+.{places}f}".replace("-", "−")

def text(fig, x, y, words, *, size=7.15, color=INK, bold=False, align="left"):
    return base.text_mm(fig, x, HEIGHT - y, words, fontsize=size, color=color, ha=align, va="center",
                        fontweight="bold" if bold else "normal")

def box(fig, x, y, w, h, fill):
    item = Rectangle((x / WIDTH, 1 - (y + h) / HEIGHT), w / WIDTH, h / HEIGHT,
                     linewidth=0, facecolor=fill, transform=fig.transFigure)
    fig.add_artist(item)
    return item

def line(fig, x1, x2, y, *, width=0.45):
    fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1 - y / HEIGHT] * 2, lw=width, color=RULE,
                          solid_capstyle="butt", transform=fig.transFigure))

def forest(fig, top):
    upper, lower = top + 11.7, top + 34.8
    axis = base.axes_mm(fig, PLOT_LEFT, HEIGHT - lower, PLOT_RIGHT - PLOT_LEFT, lower - upper)
    axis.set(xlim=LIMITS, ylim=(lower, upper), yticks=[])
    axis.set_xticks([-0.10, 0, 0.10], ["−0.10", "0", "+0.10"])
    axis.tick_params(axis="x", labelsize=6.6, pad=1.1, length=1.7, width=0.45, color=RULE, labelcolor=SOFT)
    axis.set_frame_on(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(RULE)
    axis.spines["bottom"].set_linewidth(0.45)
    axis.axvspan(-base.DELTA, base.DELTA, facecolor=BAND, lw=0, zorder=0)
    for edge in (-base.DELTA, base.DELTA):
        axis.axvline(edge, ls=(0, (2.2, 2.2)), lw=0.42, color="#a5b5b9", zorder=1)
    axis.axvline(0, color="#84969b", lw=0.65, zorder=1)
    return axis

def draw_panel(fig, values, target, n):
    top = OFFSET[target]
    text(fig, 3, top + 3.4, "a" if target == "SAP" else "b", size=10.1, bold=True)
    text(fig, 8.4, top + 3.4, TARGETS[target], size=9.05, bold=True)
    right = bounds(CITIES[-2])[1]
    text(fig, (CITY_LEFT + right) / 2, top + 3.5, f"Five contributing cities · {n:,} homes",
         size=7.25, bold=True, align="center")
    text(fig, (WEST_LEFT + WEST_RIGHT) / 2, top + 3.5, "Prior test set", size=7.1, color=SOFT, align="center")
    line(fig, CITY_LEFT + 0.2, right - 0.2, top + 5.9)
    line(fig, WEST_LEFT + 0.2, WEST_RIGHT - 0.2, top + 5.9)
    text(fig, 3.4, top + 8.9, "Model family", size=6.9, color=SOFT)
    text(fig, (PLOT_LEFT + NUMBER_RIGHT) / 2, top + 8.9, "Five-city estimate (95% interval)",
         size=6.9, color=SOFT, align="center")
    for kind in CITIES:
        left, right = bounds(kind)
        text(fig, (left + right) / 2, top + 8.9, city_name(kind), size=6.7, color=SOFT, align="center")
    axis = forest(fig, top)
    for family, row_y in zip(FAMILIES, ROWS):
        y = top + row_y
        model = base.MODEL_LABELS[family]
        if family == "lightgbm":
            text(fig, 3.4, y, model + " (secondary)", size=6.75)
        else:
            text(fig, 3.4, y, model, size=7.15)
        row = values.loc[(target, family, POOLED)]
        key = f"pooled-{target}-{family}"
        point, _, whiskers = axis.errorbar(row.value, y, xerr=[[row.value - row.low], [row.high - row.value]],
                                           fmt=base.MARKERS[family], ls="none", ms=3.8, color=INK,
                                           mfc="white" if family == "lightgbm" else INK, mec=INK,
                                           mew=0.72, elinewidth=0.90, capsize=1.5, zorder=3)
        point.set_gid(key + "-point")
        whiskers[0].set_gid(key + "-interval")
        text(fig, NUMBER_RIGHT, y, signed(row.value), size=7.35, align="right", bold=True).set_gid(key + "-text")
        for kind in CITIES:
            left, right = bounds(kind)
            value = values.loc[(target, family, kind), "value"]
            fill, ink = colour(value)
            key = f"city-{target}-{family}-{city_name(kind)}"
            box(fig, left + 0.19, y - 2.04, right - left - 0.38, 4.08, fill).set_gid(key + "-cell")
            text(fig, (left + right) / 2, y, signed(value), size=7.0, color=ink, align="center").set_gid(key + "-text")

def legend(fig):
    y = 80.2
    text(fig, 3.4, y, "MAE difference (rating points)", size=7.05, bold=True)
    for x, palette, wording in ((44, LOW, "< −0.05, type-specific lower"),
                                (85.0, NEAR, "Within ±0.05"),
                                (113.2, HIGH, "> +0.05, stock-wide lower")):
        box(fig, x, y - 1.15, 3, 2.3, palette[0])
        text(fig, x + 4.1, y, wording, size=6.95)

def verify_svg(path, values):
    """Check the exported data cells, pooled markers and whiskers, including their positions."""
    tree = ElementTree.parse(path)
    groups = {el.get("id"): el for el in tree.iterfind(".//{*}g")}
    pt = 72 / 25.4
    for target in TARGETS:
        for family, row_y in zip(FAMILIES, ROWS):
            y = pt * (row_y + OFFSET[target])
            pooled = values.loc[(target, family, POOLED)]
            key = f"pooled-{target}-{family}"
            mark = groups[key + "-point"].find(".//{*}use")
            segment = groups[key + "-interval"].find("{*}path").get("d")
            xlo, ylo, xhi, yhi = map(float, re.findall(r"[-+]?\d+(?:\.\d+)?", segment))
            assert LIMITS[0] < pooled.low <= pooled.value <= pooled.high < LIMITS[1]
            expected = pt * np.interp([pooled.low, pooled.value, pooled.high], LIMITS, [PLOT_LEFT, PLOT_RIGHT])
            np.testing.assert_allclose([xlo, float(mark.get("x")), xhi], expected, rtol=0, atol=2e-5)
            np.testing.assert_allclose([ylo, float(mark.get("y")), yhi], y, rtol=0, atol=2e-5)
            assert groups[key + "-text"].find("{*}text").text == signed(pooled.value)
            for kind in CITIES:
                key = f"city-{target}-{family}-{city_name(kind)}"
                value = values.loc[(target, family, kind), "value"]
                printed = groups[key + "-text"].find("{*}text").text
                assert printed == signed(value)
                assert colour(float(printed.replace("−", "-"))) == colour(value)
                rect = groups[key + "-cell"].find("{*}path")
                assert colour(value)[0] in rect.get("style")
                corners = np.array(re.findall(r"[-+]?\d+(?:\.\d+)?", rect.get("d")), dtype=float).reshape(-1, 2)
                actual = (corners.max(axis=0) + corners.min(axis=0)) / 2
                np.testing.assert_allclose(actual, [pt * np.mean(bounds(kind)), y], rtol=0, atol=2e-5)

def build(output):
    values, city_sizes = load_values()
    n = sum(city_sizes[city] for city in base.FIVE)
    with mpl.rc_context({**base.STYLE, "text.color": INK, "svg.hashsalt": STEM}):
        fig = base.new_figure(HEIGHT)
        for target in TARGETS:
            draw_panel(fig, values, target, n)
        line(fig, 3, 156.8, 39.5, width=0.5)
        legend(fig)
        base.export(fig, output / STEM)
    verify_svg(output / f"{STEM}.svg", values)
    return output / f"{STEM}.pdf"
