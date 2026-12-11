"""Draw manuscript Figure 5 from its published aggregate data."""
from __future__ import annotations

from .paths import DATA

from itertools import product

import re

from xml.etree import ElementTree

import matplotlib as mpl

from matplotlib.lines import Line2D

import numpy as np

import pandas as pd

from property_energy.modeling import paper4_figures as base

STEM = "paper4_mechanism_v2"

TERMS = dict(base.TERMS)

RATINGS = ("SAP", "EI")

SCHEMES = {"F": "Age-record format", "T": "Housing type", "A": "Construction period", "TA": "Type × period"}

LEVELS = (0.125, 0.25, 0.5, 1.0)

WIDTH, HEIGHT = 160.0, 163.0

LEFT = (28.0, 60.5, 93.0, 125.5)

A_WIDTH, B_WIDTH = 20.9, 30.1

A_ROWS = (20.6, 27.5, 34.4, 41.3, 48.2)

B_ROWS = (78.8, 85.7, 92.6, 99.5, 106.4)

A_EDGES, B_EDGES = (16.9, 51.7), (75.2, 110.0)

A_LIMITS, B_LIMITS = (-0.30, 0.30), (-0.68, 0.68)

C_TOP, C_BOTTOM = 129.4, HEIGHT - 7.2

C_Y, C_LOG_X = (-0.13, 0.18), (-3.20, 0.20)

RATING_OFFSET = {"SAP": -1.48, "EI": 1.48}

SCHEME_OFFSET = {"quantity": -1.55, "net": 0.0, "specialisation": 1.55}

INK, SOFT, RULE, GRID = "#20343e", "#53666e", "#b9c8cb", "#e2e9ea"

COLOURS = {"tuning": "#657985", "quantity": "#9b502a", "specialisation": "#1b7580", "net": INK}

SHAPES = {"tuning": "o", "quantity": "^", "specialisation": "v", "net": "D"}

def read_sources():
    tables = {name: pd.read_csv(DATA / "six_city" / name) for name in ("x1_data_size.csv", "pooled_modelled.csv")}
    for name in ("pooled_terms.csv", "segment_cells.csv"):
        tables[name] = pd.read_csv(DATA / "supplementary" / name)
    rows = pd.read_csv(DATA / "figures/figure5.csv")
    a = rows.loc[rows.panel.eq("a")].set_index(["target", "family", "term"], verify_integrity=True).sort_index()
    b = rows.loc[rows.panel.eq("b")].set_index(["scheme", "family", "term"], verify_integrity=True)
    c = rows.loc[rows.panel.eq("c")].set_index(["family", "target", "share_of_fitting_rows"], verify_integrity=True)
    if (set(rows.panel) != {"a", "b", "c"} or set(a.index) != set(product(RATINGS, base.FAMILY_ORDER, TERMS))
            or set(b.index) != set(product(SCHEMES, base.FAMILY_ORDER, SCHEME_OFFSET))
            or set(c.index) != set(product(base.PRIMARY, RATINGS, LEVELS))):
        raise ValueError("The three panels do not contain the published set of estimates.")
    terms = tables["pooled_terms.csv"]
    for table, is_property_type in ((a, True), (b, False)):
        for (group, family, term), row in table.iterrows():
            target, scheme = (group, "T") if is_property_type else ("SAP", group)
            expected = base.term(terms, "five_city", target, family, scheme, TERMS[term])
            np.testing.assert_allclose([row.estimate, row.low, row.high], expected, atol=1e-12, rtol=0)
    for target, family in product(RATINGS, base.FAMILY_ORDER):
        parts = a.loc[(target, family), "estimate"]
        np.testing.assert_allclose(parts[["tuning", "quantity", "specialisation"]].sum(), parts["net"],
                                   atol=1e-12, rtol=0)
    limited = base.weighted_net(tables["x1_data_size.csv"], ["family", "target", "level"], ["net"])
    limited = limited.set_index(["family", "target", "level"])
    for (family, target, fraction), row in c.iterrows():
        expected = (base.development_net(tables["pooled_modelled.csv"], target, family) if fraction == 1
                    else limited.loc[(family, target, fraction), "net"])
        np.testing.assert_allclose(row.net, expected, atol=1e-12, rtol=0)
    cells = tables["segment_cells.csv"]
    segment_counts = (cells.loc[cells.city.isin(base.FIVE), ["city", "scheme", "segment"]].drop_duplicates()
                      .groupby(["city", "scheme"]).size().unstack())
    assert set(segment_counts.index) == set(base.FIVE) and segment_counts.notna().all().all()
    assert set(terms.loc[terms.pool.eq("five_city") & terms.scheme.eq("T"), "dwellings"]) == {43885}
    return a, b.sort_index(), c.sort_index(), segment_counts

def text(fig, x, y, value, *, size=7.1, colour=INK, align="left", bold=False):
    return base.text_mm(fig, x, HEIGHT - y, value, fontsize=size, color=colour, ha=align, va="center",
                        weight="bold" if bold else "normal")

def rule(fig, x1, x2, y, *, colour=RULE, width=0.5):
    fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1 - y / HEIGHT] * 2, lw=width, color=colour,
                          solid_capstyle="butt", transform=fig.transFigure, zorder=0))

def key(fig, x, y, term, label):
    fig.add_artist(Line2D([x / WIDTH], [1 - y / HEIGHT], marker=SHAPES[term], markersize=3.5,
                          color=COLOURS[term], linestyle="none", transform=fig.transFigure))
    text(fig, x + 2.2, y, label, size=6.95, colour=COLOURS[term])

def heading(fig, letter, y, title, context=None):
    text(fig, 2.8, y, letter, size=10.2, bold=True)
    text(fig, 8.25, y, title, size=9.05, bold=True)
    if context:
        text(fig, 156.7, y, context, size=7.1, colour=SOFT, align="right")

def model_rows(fig, rows, *, show_rating=False):
    for family, y in zip(base.FAMILY_ORDER, rows):
        if family == "lightgbm":
            text(fig, 2.9, y - 1.25, "LightGBM")
            text(fig, 2.9, y + 1.48, "(secondary)", size=6.55, colour=SOFT)
        else:
            text(fig, 2.9, y, base.MODEL_LABELS[family])
        if show_rating:
            for rating, offset in RATING_OFFSET.items():
                text(fig, 26.8, y + offset, rating, size=6.65, align="right", colour=SOFT)

def signed(value):
    # Retain the sign and visible magnitude of the one tuning estimate smaller than 0.0005.
    return base.signed(value, 4 if value and not round(value, 3) else 3)

def forest(fig, left, width, edges, limits, ticks):
    upper, lower = edges
    ax = base.axes_mm(fig, left, HEIGHT - lower, width, lower - upper)
    ax.set(xlim=limits, ylim=(lower, upper), yticks=[])
    ax.set_xticks(ticks, [base.minus(f"{v:+.1f}") if v else "0" for v in ticks])
    ax.tick_params(axis="x", labelsize=6.65, pad=1.2, length=1.8, width=0.45, color=RULE, labelcolor=SOFT)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set(color=RULE, linewidth=0.45)
    ax.patch.set_visible(False)
    ax.axvline(0, color="#9cacae", lw=0.6, zorder=0)
    return ax

def interval(ax, y, row, term, gid, *, filled=True):
    mark, _, whisker = ax.errorbar(row.estimate, y, xerr=[[row.estimate - row.low], [row.high - row.estimate]],
                                  fmt=SHAPES[term], ms=3.1, ls="none", capsize=1.2, elinewidth=0.88,
                                  mec=COLOURS[term], mew=0.65, color=COLOURS[term],
                                  mfc=COLOURS[term] if filled else "white", zorder=3)
    mark.set_gid(gid + "-point")
    whisker[0].set_gid(gid + "-interval")

def components(fig, rows):
    heading(fig, "a", 3.7, "Why fitting by housing type changes prediction error",
            "Five-city test · 43,885 homes · 95% intervals")
    model_rows(fig, A_ROWS, show_rating=True)
    text(fig, 2.9, 13.3, "Model family", size=6.7, colour=SOFT)
    text(fig, 26.8, 13.3, "Rating", size=6.6, align="right", colour=SOFT)
    subtitles = ("Segment settings", "Fewer homes", "Same-type homes", "Separate − stock-wide")
    op = ("+", "+", "=")
    for i, (term, subtitle) in enumerate(zip(TERMS, subtitles)):
        left = LEFT[i]
        label = "Net difference" if term == "net" else term.capitalize()
        text(fig, left + 15.0, 9.5, label, size=7.8, colour=COLOURS[term], align="center", bold=True)
        text(fig, left + 15.0, 13.3, subtitle, size=6.68, colour=SOFT, align="center")
        if i < 3:
            text(fig, left + 31.65, 9.5, op[i], size=8.35, colour=SOFT, align="center")
            fig.add_artist(Line2D([(left + 31.65) / WIDTH] * 2, [1 - 16.0 / HEIGHT, 1 - 51.2 / HEIGHT],
                                  color=GRID, lw=0.30, transform=fig.transFigure, zorder=0))
        ax = forest(fig, left, A_WIDTH, A_EDGES, A_LIMITS, [-0.2, 0, 0.2])
        for family, centre in zip(base.FAMILY_ORDER, A_ROWS):
            for rating, offset in RATING_OFFSET.items():
                row = rows.loc[(rating, family, term)]
                gid = f"a-{rating}-{family}-{term}"
                interval(ax, centre + offset, row, term, gid, filled=rating == "SAP")
                number = text(fig, left + 30.65, centre + offset, signed(row.estimate), size=6.80,
                              colour=COLOURS[term], align="right", bold=term == "net")
                number.set_gid(gid + "-text")
    for y in (np.array(A_ROWS[:-1]) + np.diff(A_ROWS) / 2):
        rule(fig, 2.8, 156.4, y, colour=GRID, width=0.30)
    text(fig, 2.9, 54.3, "MAE difference (points)", size=6.68, colour=SOFT)

def grouping_schemes(fig, rows, counts):
    rule(fig, 2.8, 156.7, 57.6)
    heading(fig, "b", 61.8, "SAP error differences across four grouping schemes")
    for x, term, label in ((98.5, "quantity", "Quantity"), (117.2, "specialisation", "Specialisation"),
                           (144.6, "net", "Net")):
        key(fig, x, 61.8, term, label)
    model_rows(fig, B_ROWS)
    text(fig, 2.9, 72.0, "Model family", size=6.7, colour=SOFT)
    for i, (scheme, title) in enumerate(SCHEMES.items()):
        left = LEFT[i]
        low, high = counts[scheme].min(), counts[scheme].max()
        span = str(low) if low == high else f"{low}–{high}"
        text(fig, left + B_WIDTH / 2, 68.0, title, size=7.65, bold=True, align="center")
        text(fig, left + B_WIDTH / 2, 72.0, f"{scheme} · {span} groups per city", size=6.65, colour=SOFT, align="center")
        ax = forest(fig, left, B_WIDTH, B_EDGES, B_LIMITS, [-0.5, 0, 0.5])
        for family, centre in zip(base.FAMILY_ORDER, B_ROWS):
            for term, offset in SCHEME_OFFSET.items():
                interval(ax, centre + offset, rows.loc[(scheme, family, term)], term, f"b-{scheme}-{family}-{term}")
    for y in (np.array(B_ROWS[:-1]) + np.diff(B_ROWS) / 2):
        rule(fig, 2.8, 156.4, y, colour=GRID, width=0.30)
    text(fig, 2.9, 112.6, "MAE difference (points)", size=6.68, colour=SOFT)

def development(fig, rows):
    rule(fig, 2.8, 156.7, 116.15)
    heading(fig, "c", 120.3, "Net difference as the fitting sample grows", "Six-city development · exploratory")
    text(fig, 2.9, 130.7, "MAE difference", size=6.65, colour=SOFT)
    text(fig, 2.9, 133.7, "(points)", size=6.65, colour=SOFT)
    for rating, y in (("SAP", 140.0), ("EI", 146.1)):
        filled = rating == "SAP"
        fig.add_artist(Line2D([3.0 / WIDTH, 9.0 / WIDTH], [1 - y / HEIGHT] * 2,
                              ls="-" if filled else "--", lw=0.9, color=INK, transform=fig.transFigure))
        fig.add_artist(Line2D([6.0 / WIDTH], [1 - y / HEIGHT], marker="D", markersize=3.0 if filled else 4.0,
                              mew=0.73, mfc=INK if filled else "white", mec=INK, transform=fig.transFigure))
        text(fig, 10.4, y, rating, size=6.9)
    text(fig, 2.9, C_BOTTOM + 3.35, "Fitting share", size=6.7, colour=SOFT)
    for i, family in enumerate(base.PRIMARY):
        left = LEFT[i]
        text(fig, left + B_WIDTH / 2, 126.2, base.MODEL_LABELS[family], size=7.65, align="center", bold=True)
        ax = base.axes_mm(fig, left, HEIGHT - C_BOTTOM, B_WIDTH, C_BOTTOM - C_TOP)
        ax.set_xscale("log", base=2)
        ax.set(xlim=np.exp2(C_LOG_X), ylim=C_Y)
        ax.set_xticks(LEVELS, ["1/8", "1/4", "1/2", "All"])
        ax.minorticks_off()
        ax.set_yticks([-0.1, 0, 0.1], ["−0.1", "0", "+0.1"] if i == 0 else ["", "", ""])
        ax.tick_params(labelsize=6.7, labelcolor=SOFT, color=RULE, width=0.45, length=1.8, pad=1.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["bottom"].set(color=RULE, linewidth=0.48)
        ax.spines["left"].set_visible(False)
        for value in (-0.1, 0, 0.1):
            ax.axhline(value, color=RULE if value == 0 else GRID, lw=0.6 if value == 0 else 0.4, zorder=0)
        for rating in RATINGS:
            filled = rating == "SAP"
            values = [rows.loc[(family, rating, level), "net"] for level in LEVELS]
            gid = f"c-{family}-{rating}"
            curve, = ax.plot(LEVELS, values, ls="-" if filled else (0, (3.2, 2.3)), lw=1.0,
                             color=INK if filled else SOFT, zorder=2 if filled else 1)
            marks, = ax.plot(LEVELS, values, ls="none", marker="D", ms=2.6 if filled else 4.2,
                             mfc=INK if filled else "none", mec=INK if filled else SOFT,
                             mew=0.74, zorder=3 if filled else 4)
            curve.set_gid(gid + "-line")
            marks.set_gid(gid + "-points")

def verify_svg(path, a, b, c):
    tree = ElementTree.parse(path)
    groups = {el.get("id"): el for el in tree.iterfind(".//{*}g")}
    pt = 72 / 25.4

    def coordinates(key):
        path = groups[key].find("{*}path")
        return np.array(re.findall(r"[-+]?\d+(?:\.\d+)?", path.get("d")), dtype=float).reshape(-1, 2)

    def markers(key):
        return np.array([(float(node.get("x")), float(node.get("y")))
                         for node in groups[key].iterfind(".//{*}use")])

    def check_interval(gid, row, y, left, width, limits):
        assert limits[0] < row.low <= row.estimate <= row.high < limits[1]
        xs = np.interp([row.low, row.estimate, row.high], limits, [left, left + width])
        expected = pt * np.column_stack((xs, [y] * 3))
        np.testing.assert_allclose(markers(gid + "-point"), expected[[1]], atol=2e-5, rtol=0)
        np.testing.assert_allclose(coordinates(gid + "-interval"), expected[[0, 2]], atol=2e-5, rtol=0)

    for (rating, family, term), row in a.iterrows():
        left = LEFT[list(TERMS).index(term)]
        y = A_ROWS[base.FAMILY_ORDER.index(family)] + RATING_OFFSET[rating]
        gid = f"a-{rating}-{family}-{term}"
        check_interval(gid, row, y, left, A_WIDTH, A_LIMITS)
        assert groups[gid + "-text"].find("{*}text").text == signed(row.estimate)
    for (scheme, family, term), row in b.iterrows():
        left = LEFT[list(SCHEMES).index(scheme)]
        y = B_ROWS[base.FAMILY_ORDER.index(family)] + SCHEME_OFFSET[term]
        check_interval(f"b-{scheme}-{family}-{term}", row, y, left, B_WIDTH, B_LIMITS)
    for family, rating in product(base.PRIMARY, RATINGS):
        left = LEFT[base.PRIMARY.index(family)]
        ys = np.array([c.loc[(family, rating, level), "net"] for level in LEVELS])
        assert C_Y[0] < min(ys) <= max(ys) < C_Y[1]
        xy = pt * np.column_stack((np.interp(np.log2(LEVELS), C_LOG_X, [left, left + B_WIDTH]),
                                   np.interp(ys, C_Y, [C_BOTTOM, C_TOP])))
        gid = f"c-{family}-{rating}"
        np.testing.assert_allclose(markers(gid + "-points"), xy, atol=2e-5, rtol=0)
        np.testing.assert_allclose(coordinates(gid + "-line"), xy, atol=2e-5, rtol=0)

def build(output):
    a, b, c, counts = read_sources()
    with mpl.rc_context({**base.STYLE, "svg.hashsalt": STEM}):
        fig = base.new_figure(HEIGHT)
        components(fig, a)
        grouping_schemes(fig, b, counts)
        development(fig, c)
        base.export(fig, output / STEM)
    verify_svg(output / f"{STEM}.svg", a, b, c)
    return output / f"{STEM}.pdf"
