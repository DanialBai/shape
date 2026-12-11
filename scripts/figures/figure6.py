"""Draw manuscript Figure 6 from its published aggregate data."""
from __future__ import annotations

from .paths import DATA

from itertools import product

import json

from math import hypot, sqrt

import re

from xml.etree import ElementTree

import matplotlib as mpl

from matplotlib.lines import Line2D

from matplotlib.patches import Rectangle

import numpy as np

import pandas as pd

from scipy.stats import spearmanr

from property_energy.modeling import paper4_figures as base

STEM = "paper4_partial_pooling_v2"

WIDTH, HEIGHT = 160.0, 163.0

INK, SOFT, RULE, GRID = "#20343e", "#53666e", "#bbc9cc", "#dfe7e8"

COLOUR = {"T": "#196f78", "A": "#98502e"}

NAMES = {"T": "Housing type", "A": "Construction period"}

FAMILIES = base.FAMILY_ORDER

LEFT = (27.0, 53.0, 79.0, 105.0, 131.0)

COL_WIDTH = 24.5

LIMITS = (-0.33, 0.14)

ROWS = {"T": (14.5, 18.7, 22.9, 27.1, 31.3), "A": (65.3, 69.8, 74.3)}

EDGES = {"T": (12.35, 33.5), "A": (63.05, 76.55)}

DIAMOND = {"T": 40.4, "A": 83.3}

C_LEFT = (22.5, 56.7, 90.9, 125.1)

C_WIDTH = 31.9

C_X = (1000, 52000)

C_TOP, C_BOTTOM = 108.0, 146.3

C_ROW = dict(zip(base.W_LEVELS, (142.0, 134.2, 126.4, 118.6, 110.8)))

DOT_GAP = 1.06  # Millimetres between centres at the final figure width.

def read_sources():
    rows = pd.read_csv(DATA / "figures/figure6.csv")
    terms = pd.read_csv(DATA / "supplementary/pooled_terms.csv")
    rows_test = rows.loc[rows.panel.isin(["a", "b"])].copy()
    assert set(zip(rows_test.panel, rows_test.scheme)) == {("a", "T"), ("b", "A")}
    test = rows_test.set_index(["scheme", "family", "w"], verify_integrity=True).sort_index()
    expected = {(scheme, family, w) for scheme, grid in base.GRIDS.items()
                for family, w in product(FAMILIES, [*map(str, grid), "w*"])}
    assert set(test.index) == expected and set(rows.panel) == {"a", "b", "c"}
    for (scheme, family, w), row in test.iterrows():
        name = "P_w* - G" if w == "w*" else f"P_{float(w):g} - G"
        triple = base.term(terms, "five_city", "SAP", family, scheme, name)
        np.testing.assert_allclose([row.estimate, row.low, row.high], triple, atol=1e-12, rtol=0)
        assert LIMITS[0] < row.low <= row.estimate <= row.high < LIMITS[1]
    counts = {}
    for scheme, expected_count in (("T", 43885), ("A", 44636)):
        eligible = terms.loc[terms.pool.eq("five_city") & terms.target.eq("SAP") & terms.scheme.eq(scheme)]
        assert set(eligible.dwellings) == {expected_count}
        counts[scheme] = int(eligible.dwellings.iloc[0])

    index = ["family", "scheme", "city", "segment"]
    raw_dev = rows.loc[rows.panel.eq("c")].set_index(index, verify_integrity=True).sort_index()
    h5 = pd.read_csv(DATA / "supplementary/h5_cells.csv")
    dev = h5.loc[h5.target.eq("SAP")].set_index(index, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(raw_dev.index, dev.index)
    np.testing.assert_allclose(raw_dev[["n_s", "w_star"]], dev[["n_s", "w_star"]], atol=1e-10, rtol=0)
    dev = dev.reset_index()
    h5_test = json.loads((DATA / "six_city/hypotheses.json").read_bytes())["primary"]["H5"]
    stats = h5_test["families"]
    assert set(dev.city) == set(base.CITY_ORDER) and set(dev.family) == set(stats) == set(base.PRIMARY)
    for family, group in dev.groupby("family"):
        result = stats[family]
        assert group.groupby("scheme").size().to_dict() == {"T": 17, "A": 34}
        assert len(group) == result["cells"] and group.n_s.between(*C_X, inclusive="neither").all()
        for scheme, sub in group.groupby("scheme"):
            assert set(sub.w_star) <= set(base.GRIDS[scheme])
        np.testing.assert_allclose(spearmanr(group.w_star, group.log_n_s).statistic, result["spearman"], atol=1e-12)
        assert (result["upper_97_5"] < 0) == result["met"]
    assert h5_test["met"] == all(row["met"] for row in stats.values())
    return test, dev, stats, counts

def text(fig, x, y, value, *, size=7.0, colour=INK, align="left", bold=False):
    return base.text_mm(fig, x, HEIGHT - y, value, fontsize=size, color=colour, ha=align, va="center",
                        weight="bold" if bold else "normal")

def rule(fig, x1, x2, y):
    fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1 - y / HEIGHT] * 2, lw=0.5, color=RULE,
                          transform=fig.transFigure, solid_capstyle="butt", zorder=0))

def rectangle(fig, x, y, w, h, colour):
    fig.add_artist(Rectangle((x / WIDTH, 1 - (y + h) / HEIGHT), w / WIDTH, h / HEIGHT, color=colour,
                             lw=0, transform=fig.transFigure, zorder=-2))

def heading(fig, letter, y, title, context):
    text(fig, 2.8, y, letter, size=10.2, bold=True)
    text(fig, 8.25, y, title, size=9.05, bold=True)
    text(fig, 156.9, y, context, size=7.1, colour=SOFT, align="right")

def signed(value):
    return base.signed(value, 4 if value and not round(value, 3) else 3)

def interval_text(row):
    return f"[{signed(row.low)}, {signed(row.high)}]"

def effect_axis(fig, left, top, bottom, *, fixed):
    ax = base.axes_mm(fig, left, HEIGHT - bottom, COL_WIDTH, bottom - top)
    ax.set(xlim=LIMITS, ylim=(bottom, top), yticks=[])
    ax.patch.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(fixed)
    ax.axvspan(-base.DELTA, base.DELTA, color="#e5e9e9", lw=0, zorder=0)
    ax.axvline(0, lw=0.57, color="#84969a", zorder=1)
    if fixed:
        ax.spines["bottom"].set(color=RULE, linewidth=0.45)
        ax.set_xticks([-.3, -.1, 0, .1], ["−0.3", "−0.1", "0", "+0.1"])
        ax.tick_params(axis="x", length=1.65, pad=1.1, width=.45, color=RULE, labelcolor=SOFT, labelsize=6.35)
    else:
        ax.set_xticks([])
    return ax

def draw_interval(ax, y, row, gid, colour, *, chosen=False):
    ends = ax.hlines(y, row.low, row.high, color=colour, linewidth=1.15 if chosen else 0.90, zorder=3)
    ends.set_gid(gid + "-interval")
    ax.plot([row.low, row.high], [y, y], ls="none", marker="|", ms=3.8 if chosen else 3,
            mec=colour, mew=.64, zorder=3)
    dot, = ax.plot([row.estimate], [y], ls="none", marker="D" if chosen else "o",
                   ms=3.15 if chosen else 2.8, mfc=colour, mec=colour, mew=.35, zorder=4)
    dot.set_gid(gid + "-point")

def test_panel(fig, scheme, test, count):
    letter, header_y, model_y = ("a", 3.65, 9.55) if scheme == "T" else ("b", 54.45, 60.35)
    heading(fig, letter, header_y, "Pooling by " + NAMES[scheme].lower(), f"Five-city SAP test · {count:,} homes")
    text(fig, 65.0, header_y, "← Lower MAE", colour=SOFT, size=6.7)
    rectangle(fig, 85.1, header_y - 1.15, 3.9, 2.30, "#e5e9e9")
    fig.add_artist(Line2D([87.05 / WIDTH] * 2, [1 - (header_y + dy) / HEIGHT for dy in (-1.15, 1.15)],
                          color="#84969a", lw=.57, transform=fig.transFigure))
    text(fig, 90.0, header_y, "Prespecified ±0.05", colour=SOFT, size=6.7)
    text(fig, 2.9, model_y, "Weight on other homes", colour=SOFT, size=6.85, bold=True)
    grid = base.GRIDS[scheme]
    for weight, y in zip(grid, ROWS[scheme]):
        text(fig, 2.95, y, f"{weight:g}", bold=weight in (0, 1))
        if weight in (0, 1):
            text(fig, 8.9, y, "Segment only" if weight == 0 else "All homes", size=6.7, colour=SOFT)
    top, bottom = EDGES[scheme]
    text(fig, 2.9, bottom + 2.6, "ΔMAE (SAP points)", size=6.7, colour=SOFT)
    chosen_y = DIAMOND[scheme]
    rectangle(fig, 2.4, chosen_y - 2.10, 154.8, 11.6, "#f1f5f5")
    for dy, name in ((0, "Chosen by segment"), (3.9, "ΔMAE vs stock-wide"), (7.3, "95% interval")):
        text(fig, 3.4, chosen_y + dy, name, size=6.7, bold=(dy == 0), colour=INK if dy == 0 else SOFT)
    for family, left in zip(FAMILIES, LEFT):
        centre = left + COL_WIDTH / 2
        family_name = "LightGBM (secondary)" if family == "lightgbm" else base.MODEL_LABELS[family]
        text(fig, centre, model_y, family_name, align="center", size=6.85 if family == "lightgbm" else 7.3, bold=True)
        ax = effect_axis(fig, left, top, bottom, fixed=True)
        for weight, y in zip(grid, ROWS[scheme]):
            row = test.loc[(scheme, family, str(weight))]
            draw_interval(ax, y, row, f"{letter}-{family}-{weight:g}", COLOUR[scheme])
        chosen = test.loc[(scheme, family, "w*")]
        inset = effect_axis(fig, left, chosen_y - 1.55, chosen_y + 1.55, fixed=False)
        gid = f"{letter}-{family}-chosen"
        draw_interval(inset, chosen_y, chosen, gid, INK, chosen=True)
        text(fig, centre, chosen_y + 3.9, signed(chosen.estimate), size=7.45, bold=True,
             align="center").set_gid(gid + "-value")
        text(fig, centre, chosen_y + 7.3, interval_text(chosen), size=6.65,
             colour=SOFT, align="center").set_gid(gid + "-limits")

def centre_offsets(xs):
    """Pack equal-weight points vertically while preserving their exact log-scale x positions."""
    placed = []
    for x in xs:  # The caller sorts by size, then by stable segment identifiers.
        neighbours = [(u, v) for u, v in placed if x - u < DOT_GAP]
        options = [0.0]
        for u, v in neighbours:
            dy = sqrt(max(0, DOT_GAP ** 2 - (x - u) ** 2))
            options.extend((v - dy, v + dy))
        valid = (y for y in options if all(hypot(x - u, y - v) >= DOT_GAP - 1e-9 for u, v in neighbours))
        placed.append((x, min(valid, key=lambda y: (abs(y), y))))
    offsets = np.array([y for _, y in placed])
    return offsets - (offsets.min() + offsets.max()) / 2

def development(fig, dev, stats):
    heading(fig, "c", 96.9, "Chosen weight by segment size", "Six-city development · 51 city–segment pairs per model")
    text(fig, 2.9, 101.6, "Grouping", colour=SOFT, size=6.9)
    for x, scheme, count in ((23.2, "T", 17), (61.7, "A", 34)):
        fig.add_artist(Line2D([x / WIDTH], [1 - 101.6 / HEIGHT], ls="none", transform=fig.transFigure,
                              marker="o" if scheme == "T" else "^", ms=3.25 if scheme == "T" else 3.7,
                              mfc=COLOUR[scheme] if scheme == "T" else "white", mec=COLOUR[scheme], mew=.7))
        text(fig, x + 2.4, 101.6, f"{NAMES[scheme]} ({count})", size=6.95)
    text(fig, 2.9, 106.0, "Chosen weight", size=6.9, bold=True, colour=SOFT)
    for weight, y in C_ROW.items():
        text(fig, 19.6, y, f"{weight:g}", size=6.9, align="right", colour=SOFT)
    text(fig, 89.5, 151.0, "Mean fitting homes per segment (log scale)", align="center", colour=SOFT, size=6.9)
    rule(fig, 2.8, 157.0, 153.0)
    footer = ((155.05, "Spearman ρ"), (158.15, "97.5th percentile"), (161.15, "H5 criterion"))
    for y, label in footer:
        text(fig, 2.9, y, label, size=6.65, colour=SOFT)
    for family, left in zip(base.PRIMARY, C_LEFT):
        centre = left + C_WIDTH / 2
        text(fig, centre, 106.0, base.MODEL_LABELS[family], align="center", size=7.3, bold=True)
        ax = base.axes_mm(fig, left, HEIGHT - C_BOTTOM, C_WIDTH, C_BOTTOM - C_TOP)
        ax.set_xscale("log")
        ax.set(xlim=C_X, ylim=(C_BOTTOM, C_TOP), yticks=[])
        ax.set_xticks([1000, 3000, 10000, 30000], ["1k", "3k", "10k", "30k"])
        ax.minorticks_off()
        ax.tick_params(axis="x", width=.45, length=1.6, pad=1.1, color=RULE, labelcolor=SOFT, labelsize=6.5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set(color=RULE, linewidth=.48)
        for y in C_ROW.values():
            ax.axhline(y, color=GRID, lw=.5, zorder=0)
        group = dev.loc[dev.family.eq(family)].copy()
        for weight, same in group.groupby("w_star"):
            ordered = same.sort_values(["n_s", "scheme", "city", "segment"])
            xs = C_WIDTH * np.log(ordered.n_s.to_numpy() / C_X[0]) / np.log(C_X[1] / C_X[0])
            group.loc[ordered.index, "display_y"] = C_ROW[weight] + centre_offsets(xs)
        for scheme, marker in (("T", "o"), ("A", "^")):
            source = group.loc[group.scheme.eq(scheme)].sort_values(["city", "segment"])
            marks, = ax.plot(source.n_s, source.display_y, ls="none", marker=marker, ms=2.30 if scheme == "T" else 2.48,
                             mfc=COLOUR[scheme] if scheme == "T" else "white", mec=COLOUR[scheme], mew=.48, zorder=3)
            marks.set_gid(f"c-{family}-{scheme}")
        result = stats[family]
        for (y, _), value, key in zip(footer, [signed(result["spearman"]), signed(result["upper_97_5"]),
                                               "Met" if result["met"] else "Not met"], ["rho", "upper", "criterion"]):
            text(fig, centre, y, value, align="center", size=6.85, bold=key == "criterion",
                 colour=INK if key == "criterion" else SOFT).set_gid(f"c-{family}-{key}")

def verify_svg(path, test, dev, stats):
    groups = {el.get("id"): el for el in ElementTree.parse(path).iterfind(".//{*}g")}
    pt = 72 / 25.4

    def markers(gid):
        return np.array([(float(node.get("x")), float(node.get("y"))) for node in groups[gid].iterfind(".//{*}use")])

    def printed(gid):
        return groups[gid].find("{*}text").text

    for (scheme, family, w), row in test.iterrows():
        left = LEFT[FAMILIES.index(family)]
        chosen = w == "w*"
        label = "chosen" if chosen else f"{float(w):g}"
        gid = f"{'a' if scheme == 'T' else 'b'}-{family}-{label}"
        y = DIAMOND[scheme] if chosen else ROWS[scheme][base.GRIDS[scheme].index(float(w))]
        xs = np.interp([row.low, row.estimate, row.high], LIMITS, [left, left + COL_WIDTH])
        expected = pt * np.column_stack((xs, [y] * 3))
        line = groups[gid + "-interval"].find("{*}path").get("d")
        ends = np.array(re.findall(r"[-+]?\d+(?:\.\d+)?", line), dtype=float).reshape(-1, 2)
        np.testing.assert_allclose(markers(gid + "-point"), expected[[1]], atol=2e-5, rtol=0)
        np.testing.assert_allclose(ends, expected[[0, 2]], atol=2e-5, rtol=0)
        if chosen:
            assert printed(gid + "-value") == signed(row.estimate) and printed(gid + "-limits") == interval_text(row)
    for family, left in zip(base.PRIMARY, C_LEFT):
        points = []
        for scheme in NAMES:
            source = dev.loc[dev.family.eq(family) & dev.scheme.eq(scheme)].sort_values(["city", "segment"])
            xy = markers(f"c-{family}-{scheme}") / pt
            assert xy.shape == (len(source), 2)
            expected_x = np.interp(np.log(source.n_s), np.log(C_X), [left, left + C_WIDTH])
            np.testing.assert_allclose(xy[:, 0], expected_x, rtol=0, atol=1e-5)
            assert np.array_equal([min(C_ROW, key=lambda w: abs(C_ROW[w] - y)) for y in xy[:, 1]], source.w_star)
            assert (xy[:, 1] > C_TOP + .5).all() and (xy[:, 1] < C_BOTTOM - .5).all()
            points.extend(xy)
        xy = np.array(points)
        distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        assert np.min(distances[np.triu_indices(len(xy), 1)]) >= DOT_GAP - 1e-5
        result = stats[family]
        assert printed(f"c-{family}-rho") == signed(result["spearman"])
        assert printed(f"c-{family}-upper") == signed(result["upper_97_5"])
        assert printed(f"c-{family}-criterion") == ("Met" if result["met"] else "Not met")

def build(output):
    test, dev, stats, counts = read_sources()
    with mpl.rc_context({**base.STYLE, "svg.hashsalt": STEM}):
        fig = base.new_figure(HEIGHT)
        for scheme in NAMES:
            test_panel(fig, scheme, test, counts[scheme])
        for y in (51.8, 94.1):
            rule(fig, 2.8, 157.0, y)
        development(fig, dev, stats)
        base.export(fig, output / STEM)
    verify_svg(output / f"{STEM}.svg", test, dev, stats)
    return output / f"{STEM}.pdf"
