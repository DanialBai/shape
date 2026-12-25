"""Render Figures 3–8 from the archived panel values and published summary tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from shapely.plotting import patch_from_polygon

from property_energy.modeling import paper4_figures as base
from property_energy.modeling import paper4_national_figures as national

from . import coverage_layout as layout
from . import figure2, figure_s1
from .paths import DATA

PANELS = DATA / "figures"
SUP = DATA / "supplementary"
WIDTH = 160.0
INK, SOFT, RULE, GRID = "#20323c", "#53656e", "#bdcbd0", "#dce3e5"
TEAL, STEEL, RUST, SECONDARY, STEM_GREY, BAND = "#255d6e", "#526f7b", "#a05034", "#416c80", "#98acb1", "#e9f0f1"
MAIN = "307 authorities"
DIVERGING = ("#204e69", "#4485a1", "#a9cddb", "#eceeee", "#edc394", "#c87b4c", "#80412d")
EDGES = (-0.5, -0.25, -0.05, 0.05, 0.25, 0.5)


def minus(words: str) -> str:
    return words.replace("-", "\u2212")


class Canvas:
    """A figure of the manuscript's width, addressed in millimetres from its top-left corner."""

    def __init__(self, height: float):
        self.height = height
        self.fig = base.new_figure(height)

    def text(self, x, y, words, *, size=7.1, color=INK, bold=False, align="left", va="center", **kwargs):
        return base.text_mm(self.fig, x, self.height - y, words, ha=align, va=va, fontsize=size, color=color,
                            fontweight="bold" if bold else "normal", linespacing=1.1, **kwargs)

    def heading(self, letter, y, title, x=3.0):
        if letter:
            self.text(x, y, letter, size=10.1, bold=True)
        self.text(x + (5.4 if letter else 0.0), y, title, size=9.05, bold=True)

    def note(self, y, words, x=157.0):
        self.text(x, y, words, size=7.0, color=SOFT, align="right")

    def line(self, x1, y1, x2, y2, *, color=RULE, width=0.48, style="-"):
        self.fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1 - y1 / self.height, 1 - y2 / self.height],
                                   transform=self.fig.transFigure, lw=width, color=color, ls=style, solid_capstyle="butt"))

    def rect(self, x, y, w, h, color, *, edge="none", lw=0.0, hatch=None):
        self.fig.add_artist(Rectangle((x / WIDTH, 1 - (y + h) / self.height), w / WIDTH, h / self.height,
                                      transform=self.fig.transFigure, facecolor=color, edgecolor=edge, lw=lw, hatch=hatch))

    def marker(self, x, y, shape, *, face, edge, size=4.0, width=0.82):
        self.fig.add_artist(Line2D([x / WIDTH], [1 - y / self.height], transform=self.fig.transFigure, marker=shape, ms=size,
                                   mfc=face, mec=edge, mew=width, ls="none"))

    def rows(self, left, right, top, bottom):
        """Axes whose vertical coordinate is millimetres from the top of the figure, for rows of values."""
        axis = base.axes_mm(self.fig, left, self.height - bottom, right - left, bottom - top)
        axis.set_ylim(bottom, top)
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.patch.set_alpha(0)
        return axis

    def chart(self, left, right, top, bottom):
        axis = base.axes_mm(self.fig, left, self.height - bottom, right - left, bottom - top)
        axis.tick_params(labelsize=6.6, labelcolor=SOFT, color=RULE, length=1.9, width=0.45, pad=1.4)
        for side in ("bottom", "left"):
            axis.spines[side].set(color=RULE, linewidth=0.45)
        return axis


def value_ticks(axis, ticks, labels=None, *, zero=False):
    axis.set_xticks(ticks, [minus(f"{t:g}") for t in ticks] if labels is None else labels)
    axis.tick_params(axis="x", length=1.9, width=0.45, color=RULE, labelcolor=SOFT, labelsize=6.55, pad=1.3)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(RULE)
    axis.spines["bottom"].set_linewidth(0.45)
    for tick in ticks:
        strong = zero and tick == 0
        axis.axvline(tick, color="#788990" if strong else GRID, lw=0.67 if strong else 0.43, zorder=0)


def interval(axis, low, value, high, y, *, shape="D", color=TEAL, face=None, size=3.7, caps=True):
    axis.plot([low, high], [y, y], lw=1.05, color=color, solid_capstyle="butt", zorder=3)
    if caps:
        axis.plot([low, high], [y, y], ls="none", marker="|", ms=4.6, mec=color, mew=0.8, zorder=3)
    axis.plot(value, y, marker=shape, ms=size, mfc=color if face is None else face, mec=color, mew=0.75, ls="none", zorder=4)


def check_panel(data, filename):
    pd.testing.assert_frame_equal(pd.DataFrame(data), pd.read_csv(PANELS / filename),
                                  check_dtype=False, rtol=1e-9, atol=1e-10)


def main_contrasts(contrasts: pd.DataFrame, family: str = "catboost") -> pd.DataFrame:
    part = contrasts.loc[contrasts["set"].eq(MAIN) & contrasts["family"].eq(family) & contrasts["capacity_percent"].eq(10.0)
                         & contrasts["sap_below"].eq(55)]
    return part.set_index("contrast", verify_integrity=True)


# ---------------------------------------------------------------------------
# Figure 3: the ways compared
# ---------------------------------------------------------------------------

ERROR_BOX, COVERAGE_BOX = (52.0, 93.0), (111.0, 152.5)
ERROR_RANGE, COVERAGE_RANGE = (4.7, 5.4), (43.0, 54.0)
TEST_BOX, TEST_RANGE = (66.0, 124.0), (-1.6, 3.8)


def ways():
    registered, tests, _ = figure_s1.load_values()
    pick = main_contrasts(pd.read_csv(SUP / "sharing_contrasts.csv"))
    first = lambda name: (pick.at[name, "mae_first"], pick.at[name, "coverage_first"])  # noqa: E731
    second = lambda name: (pick.at[name, "mae_second"], pick.at[name, "coverage_second"])  # noqa: E731
    stored = lambda name: (registered.at[name, "mae"], registered.at[name, "coverage_percent"])  # noqa: E731
    for name, pair in (("Shared model", first("S2")), ("Local model", second("S1")),
                       ("Earlier rating", second("pooled without own records against earlier rating"))):
        np.testing.assert_allclose(stored(name), pair, rtol=0, atol=5e-8)  # the tables hold ten significant digits
    groups = [("Shared", [("Shared model", stored("Shared model")), ("Without own records", first("S1")),
                          ("Regional model", first("regional against shared"))]),
              ("Own", [("Local model", stored("Local model")), ("Type weights", stored("Type weights"))]),
              ("Borrowed", [("Nearest stock", first("S3")), ("Largest in region", first("largest in the region against own")),
                            ("Largest overall", first("largest overall against own"))]),
              ("No model", [("Earlier rating", stored("Earlier rating"))])]
    reference = stored("Local model")

    canvas = Canvas(118.0)
    fig = canvas.fig
    canvas.heading("a", 3.7, "Prediction error and coverage by way of obtaining a model")
    canvas.note(3.7, "CatBoost \u00b7 10% review capacity \u00b7 307 authorities")
    canvas.text(ERROR_BOX[0], 10.2, "Mean absolute error (SAP points)", size=7.0, color=SOFT)
    canvas.text(COVERAGE_BOX[0], 10.2, "Review-list coverage (%)", size=7.0, color=SOFT)
    bottom = 53.4
    error = canvas.rows(*ERROR_BOX, 12.8, bottom)
    error.set_xlim(*ERROR_RANGE)
    value_ticks(error, [4.8, 5.0, 5.2, 5.4], ["4.8", "5.0", "5.2", "5.4"])
    cover = canvas.rows(*COVERAGE_BOX, 12.8, bottom)
    cover.set_xlim(*COVERAGE_RANGE)
    value_ticks(cover, [44, 46, 48, 50, 52, 54])
    for axis, value in ((error, reference[0]), (cover, reference[1])):
        axis.axvline(value, color=STEEL, lw=0.6, ls=(0, (2.6, 2.0)), zorder=1)
    y, plotted = 15.4, []
    for number, (group, lines) in enumerate(groups):
        if number:
            canvas.line(3.5, y - 2.55, 46.0, y - 2.55, color=GRID, width=0.43)
        canvas.text(3.5, y, group, size=6.8, color=SOFT)
        for name, (mae, coverage) in lines:
            shared, baseline = name == "Shared model", name == "Earlier rating"
            colour = TEAL if group == "Shared" else STEEL
            canvas.text(20.5, y, name, size=7.45, bold=shared)
            for axis, value, base_value, digits, limits in ((error, mae, reference[0], 2, ERROR_RANGE),
                                                            (cover, coverage, reference[1], 1, COVERAGE_RANGE)):
                if value > limits[1]:
                    axis.plot([base_value, limits[1]], [y, y], lw=0.95, color=STEM_GREY, zorder=2, clip_on=False)
                    axis.plot(limits[1], y, marker=">", ms=4.0, mfc="white", mec=colour, mew=0.82, ls="none", zorder=4, clip_on=False)
                    axis.annotate(f"{value:.{digits}f}", (limits[1], y), xytext=(4.2, 0), textcoords="offset points", ha="left",
                                  va="center", fontsize=7.2, color=INK)
                    continue
                if name != "Local model":
                    axis.plot([base_value, value], [y, y], lw=0.95, color=TEAL if shared else STEM_GREY, zorder=2)
                axis.plot(value, y, marker="o", ms=4.3, mfc="white" if baseline else colour, mec=colour, mew=0.82, ls="none", zorder=4)
                left = value < base_value
                axis.annotate(f"{value:.{digits}f}", (value, y), xytext=(-4.2 if left else 4.2, 0), textcoords="offset points",
                              ha="right" if left else "left", va="center", fontsize=7.2, fontweight="bold" if shared else "normal",
                              color=TEAL if shared else INK)
            plotted.append({"panel": "a", "group": group, "row": name, "mae": mae, "coverage_percent": coverage})
            y += 3.9
        y += 1.25

    canvas.line(3.0, 60.0, 157.0, 60.0)
    canvas.heading("b", 64.2, "Tests of the differences between two ways")
    canvas.note(64.2, "Listed homes later rated E\u2013G (SAP <55)")
    canvas.text(3.5, 70.3, "First way minus second", size=6.9, color=SOFT)
    canvas.text(62.5, 70.3, "Authorities", size=6.9, color=SOFT, align="right")
    canvas.text(128.0, 70.3, "Criterion", size=6.9, color=SOFT)
    canvas.text(157.0, 70.3, "Result", size=6.9, color=SOFT, align="right")
    axis = canvas.rows(*TEST_BOX, 72.4, 109.6)
    axis.set_xlim(*TEST_RANGE)
    value_ticks(axis, [-1, 0, 1, 2, 3], zero=True)
    registered_tests = [("Local model \u2212 earlier rating", "N1", "above zero"), ("Type weights \u2212 local model", "N2", "within \u00b11"),
                        ("Shared \u2212 local model, 1,000\u20133,999 homes", "N3", "above zero")]
    later = [("Without own records \u2212 local model", "S1", "above zero"), ("Shared \u2212 without own records", "S2", "within \u00b11"),
             ("Nearest stock \u2212 local model", "S3", "below zero")]
    blocks = (("Registered tests", 75.2, registered_tests, RUST), ("Comparisons added later, with criteria fixed before their models were fitted",
                                                                     92.4, later, SECONDARY))
    for title, top, lines, colour in blocks:
        canvas.text(3.5, top, title, size=7.2, bold=True, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        for number, (label, key, criterion) in enumerate(lines):
            y = top + 4.3 * (number + 1)
            if key.startswith("N"):
                row = tests.loc[(key, "catboost")]
                value, low, high, authorities = row.per_100_nominations, row.low, row.high, int(row.authorities)
            else:
                row = pick.loc[key]
                scale = 100.0 / row["places"]
                value, low, high, authorities = scale * row["found_difference"], scale * row["found_lo"], scale * row["found_hi"], int(row["authorities"])
            met = {"above zero": low > 0, "below zero": high < 0, "within \u00b11": low >= -1 and high <= 1}[criterion]
            if not met:
                raise ValueError(f"{key}: the stored interval does not meet its criterion")
            if criterion.startswith("within"):
                axis.fill_between([-1, 1], y - 1.75, y + 1.75, color=BAND, lw=0, zorder=0)
            canvas.text(3.5, y, label, size=7.25)
            canvas.text(62.5, y, f"{authorities}", size=7.0, color=SOFT, align="right")
            interval(axis, low, value, high, y, color=colour)
            shown = "0.00" if abs(value) < 0.005 else minus(f"{value:+.2f}")
            before = high < 0  # a label after a negative interval would cross the zero line
            axis.annotate(shown, (low if before else high, y), xytext=(-3.2 if before else 3.2, 0), textcoords="offset points",
                          va="center", ha="right" if before else "left", fontsize=6.9, fontweight="bold", color=colour)
            canvas.text(128.0, y, criterion, size=7.0)
            canvas.text(157.0, y, "met", size=7.0, align="right")
            plotted.append({"panel": "b", "group": title, "row": label, "test": key, "per_100_listed": value, "low": low, "high": high,
                            "authorities": authorities, "criterion": criterion})
    canvas.text(sum(TEST_BOX) / 2, 115.2, "Difference per 100 listed homes (95% intervals)", size=7.2, align="center")
    check_panel(plotted, "figure3.csv")
    return fig


def borrowed():
    """Panels a and b use deciles of 96,398 pairs. Panel c uses counts by target."""
    by_distance = pd.read_csv(PANELS / "figure4a.csv")
    by_size = pd.read_csv(PANELS / "figure4b.csv")
    primary = pd.read_csv(SUP / "sharing_authority_differences.csv")
    codes = primary.loc[~primary.reported_separately, "authority"]
    donors = pd.read_csv(SUP / "sharing_authority_donors.csv")
    targets = donors.loc[donors.family.eq("catboost") & donors.authority.isin(codes)]
    if targets.authority.nunique() != 307 or len(targets) != 307 or not targets.donors.eq(314).all():
        raise ValueError("Expected 314 other models for each of the 307 target authorities")
    for table in (by_distance, by_size):
        if table.pairs.sum() != targets.donors.sum() or list(table.tenth) != list(range(1, 11)):
            raise ValueError("The donor deciles do not match the donor counts")
    share = 100 * targets.donors_with_lower_mae_than_local.to_numpy() / targets.donors.to_numpy()
    none = int((share == 0).sum())
    counts = np.histogram(share[share > 0], bins=np.arange(0, 101, 10))[0]
    np.testing.assert_array_equal(np.r_[none, counts], pd.read_csv(PANELS / "figure4c.csv").authorities)
    canvas = Canvas(70.0)
    fig = canvas.fig
    canvas.heading("a", 3.7, "Loss by stock distance")
    canvas.heading("b", 3.7, "Loss by donor size", x=62.0)
    canvas.heading("c", 3.7, "Donors that do better", x=114.5)
    limits = (-0.5, 1.75)
    panels = []
    for left, summary, xlabel in ((13.5, by_distance, "Difference in housing mix\nbetween the two authorities"),
                                  (68.0, by_size, "Donor's development pool\nrelative to the target's")):
        axis = canvas.chart(left, left + 41.0, 11.0, 58.5)
        axis.set_ylim(*limits)
        x = summary["x_median"].to_numpy()
        axis.fill_between(x, summary["loss_q10"], summary["loss_q90"], color=TEAL, alpha=0.11, lw=0, zorder=1)
        axis.fill_between(x, summary["loss_q25"], summary["loss_q75"], color=TEAL, alpha=0.20, lw=0, zorder=2)
        axis.plot(x, summary["loss_median"], color=TEAL, lw=1.25, marker="o", ms=3.4, mfc=TEAL, mec="white", mew=0.6, zorder=4)
        axis.axhline(0, color=STEEL, lw=0.6, ls=(0, (2.6, 2.0)), zorder=3)
        ticks = [0, 0.5, 1.0, 1.5]
        axis.set_yticks(ticks, ["0", "0.5", "1.0", "1.5"])
        for tick in ticks[1:]:
            axis.axhline(tick, color=GRID, lw=0.43, zorder=0)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        canvas.text(left + 20.5, 65.6, xlabel, size=6.75, color=SOFT, align="center")
        panels.append(axis)
    panels[0].set_xlim(0.12, 0.60)
    panels[0].set_xticks([0.2, 0.3, 0.4, 0.5], ["0.2", "0.3", "0.4", "0.5"])
    panels[1].set_xlim(-3.6, 3.6)
    panels[1].set_xticks([-3, -2, -1, 0, 1, 2, 3], ["\u215b", "\u00bc", "\u00bd", "1", "2", "4", "8"])
    panels[1].set_yticklabels([])
    canvas.text(3.4, 34.8, "Borrowed minus local model, MAE (SAP points)", size=6.75, color=SOFT, align="center", rotation=90)
    panels[0].annotate("local model", (0.595, 0), xytext=(0, 2.6), textcoords="offset points", ha="right", va="bottom", fontsize=6.6,
                       color=SOFT)
    panels[0].annotate("median", (by_distance["x_median"].iloc[-1], by_distance["loss_median"].iloc[-1]), xytext=(-3, 5),
                       textcoords="offset points", ha="right", va="bottom", fontsize=6.7, color=TEAL)
    panels[0].annotate("middle half", (by_distance["x_median"].iloc[3], by_distance["loss_q75"].iloc[3]), xytext=(0, 1.6),
                       textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=SOFT)
    panels[0].annotate("middle 80%", (by_distance["x_median"].iloc[5], by_distance["loss_q90"].iloc[5]), xytext=(0, 1.6),
                       textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=SOFT)

    axis = canvas.chart(122.5, 156.5, 11.0, 58.5)
    centres = np.concatenate([[-1.1], np.arange(1, 11)])  # authorities without a better donor stand apart
    heights = np.concatenate([[none], counts])
    axis.bar(centres, heights, width=0.78, color=[STEEL] + [TEAL] * 10, lw=0, zorder=2)
    for x, height in zip(centres, heights):
        if height:
            axis.annotate(f"{int(height)}", (x, height), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=6.3,
                          color=INK)
    axis.set_xlim(-1.9, 10.7)
    axis.set_xticks([-1.1, 0.5, 5.5, 10.5], ["none", "0", "50", "100"])
    axis.set_ylim(0, max(heights) * 1.14)
    ticks = [0, 25, 50, 75, 100, 125]
    axis.set_yticks([t for t in ticks if t <= max(heights) * 1.1])
    for tick in axis.get_yticks()[1:]:
        axis.axhline(tick, color=GRID, lw=0.43, zorder=0)
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    canvas.text(139.5, 65.6, "Other authorities' models with the\nlower error (% of 314)", size=6.75, color=SOFT, align="center")
    canvas.text(116.8, 34.8, "Authorities", size=6.75, color=SOFT, align="center", rotation=90)
    return fig


def local_records():
    """All available local models enter the map. Eight authorities are excluded from panels b–d."""
    _, _, _, areas, london, outlines = figure2.load_source()
    table = pd.read_csv(SUP / "sharing_authority_differences.csv").set_index("authority", verify_integrity=True)
    entries = pd.read_csv(PANELS / "figure5bcd.csv")
    difference = table["catboost_mae_difference"]
    step = np.searchsorted(EDGES, difference.to_numpy(), side="right")
    colors = {code: "#ffffff" for code in areas}
    colors.update({code: DIVERGING[k] for code, k in zip(table.index, step)})
    without = set(areas) - set(table.index)
    counts = np.bincount(step, minlength=len(DIVERGING))
    if len(table) != 315 or len(without) != 3:
        raise ValueError("Unexpected number of authorities with a local model")

    canvas = Canvas(158.5)
    fig = canvas.fig
    canvas.heading("a", 3.6, "Shared minus local model error, by authority")
    map_height = 67.7
    map_width = map_height * np.ptp(national.MAP_X) / np.ptp(national.MAP_Y)
    axis = base.axes_mm(fig, 12.1, canvas.height - 8.0 - map_height, map_width, map_height)
    national.draw_map(axis, areas, colors, linewidth=0.20)
    # Keep the published order of the three hatched districts across Python sessions.
    for code in sorted(without, reverse=True):
        axis.add_patch(PathPatch(areas[code]["path"], facecolor="#bdc1c4", edgecolor="#626b71", lw=0.25, hatch="//////", zorder=3))
    axis.add_patch(patch_from_polygon(outlines[0], facecolor="none", edgecolor="#67757a", linewidth=0.23, zorder=4))
    axis.set(xlim=national.MAP_X, ylim=national.MAP_Y)
    x0, y0, x1, y1 = outlines[1].bounds
    pad = (x1 - x0) * 0.045
    axis.add_patch(Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fill=False, edgecolor=INK, lw=0.52, zorder=6))
    inset_width = 23.5
    inset_height = inset_width * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    inset = base.axes_mm(fig, 3.35, canvas.height - 14.5 - inset_height, inset_width, inset_height)
    national.draw_map(inset, london, colors, linewidth=0.32)
    inset.add_patch(patch_from_polygon(outlines[1], facecolor="none", edgecolor="#67757a", linewidth=0.36, zorder=4))
    inset.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad))
    canvas.text(3.5, 12.2, "Greater London", size=6.8, color=SOFT)
    width = 70.7 / len(DIVERGING)
    for k, color in enumerate(DIVERGING):
        canvas.rect(3.0 + k * width, 77.4, width - 0.35, 3.4, color)
        canvas.text(3.0 + k * width + (width - 0.35) / 2, 79.1, f"{int(counts[k])}", size=6.5, align="center",
                    color="white" if k in (0, 1, 5, 6) else INK)
    for k, edge in enumerate(EDGES):
        canvas.text(3.0 + (k + 1) * width - 0.17, 83.4, minus(f"{edge:+g}"), size=6.7, align="center")
    canvas.text(3.0, 87.2, "\u2190 shared model more accurate", size=6.7, color=SOFT)
    canvas.text(73.7, 87.2, "local model more accurate \u2192", size=6.7, color=SOFT, align="right")
    canvas.rect(3.0, 89.7, 4.2, 2.3, "#bdc1c4", edge="#626b71", lw=0.25, hatch="//////")
    canvas.text(8.6, 90.85, "No local model \u00b7 numbers in the bar: authorities", size=6.7, color=SOFT)

    bins = pd.read_csv(PANELS / "figure5a.csv")
    np.testing.assert_array_equal(bins.authorities, counts)
    np.testing.assert_allclose(bins.shared_minus_local_mae_from, [-np.inf, *EDGES])
    np.testing.assert_allclose(bins.to, [*EDGES, np.inf])
    sizes = entries.loc[entries.panel.eq("b")]
    canvas.line(81.0, 2.0, 81.0, 93.0, color=GRID)
    canvas.heading("b", 3.6, "Error reduction with sharing", x=84.5)
    canvas.text(84.8, 10.4, "Homes in the local\ndevelopment pool", size=6.9, color=SOFT)
    canvas.text(117.2, 11.3, "Authorities", size=6.9, color=SOFT, align="right")
    canvas.text(157.0, 11.3, "SAP points [95% interval]", size=6.9, color=SOFT, align="right")
    axis = canvas.rows(120.5, 137.5, 14.4, 59.0)
    axis.set_xlim(0, 0.72)
    value_ticks(axis, [0, 0.3, 0.6], ["0", "0.3", "0.6"])
    for number, (_, line) in enumerate(sizes.iterrows()):
        total = line["row"] == "All sizes"
        y = 17.6 + 4.55 * number + (1.6 if total else 0.0)
        if total:
            canvas.line(84.8, y - 3.05, 157.0, y - 3.05, color=GRID, width=0.43)
        label = line["row"]
        value, low, high = line["value"], line["low"], line["high"]
        canvas.text(84.8, y, label, size=7.15, bold=total)
        canvas.text(117.2, y, f"{int(line['authorities'])}", size=7.0, color=SOFT, align="right", bold=total)
        interval(axis, low, value, high, y, color=TEAL, size=3.4)
        canvas.text(157.0, y, f"{value:.2f} [{low:.2f}, {high:.2f}]", size=6.9, align="right", bold=total)
    canvas.text(84.8, 66.0, "Local minus shared model, mean absolute error", size=6.7, color=SOFT)

    primary = table.loc[~table.reported_separately]
    shared_lower = int((primary.catboost_mae_difference < 0).sum())
    below = int((primary.catboost_mae_hi < 0).sum())
    local_lower = int((primary.catboost_mae_difference > 0).sum())
    above = int((primary.catboost_mae_lo > 0).sum())
    summary = entries.loc[entries.panel.eq("c")].iloc[0]
    np.testing.assert_array_equal([shared_lower, below, local_lower, above],
                                  [summary.shared_model_lower, summary.interval_below_zero,
                                   summary.local_model_lower, summary.interval_above_zero])
    if shared_lower + local_lower != 307:
        raise ValueError("The primary authority counts do not add up")
    canvas.heading("c", 73.2, "Authorities by the more accurate model", x=84.5)
    span, left = 72.2, 84.8
    segments = ((below, DIVERGING[0]), (shared_lower - below, DIVERGING[2]), (local_lower - above, DIVERGING[4]), (above, DIVERGING[6]))
    for count, color in segments:
        w = span * count / (shared_lower + local_lower)
        canvas.rect(left, 78.2, max(w - 0.3, 0.3), 4.0, color)
        left += w
    canvas.text(84.8, 85.6, f"Shared model: {shared_lower} authorities", size=7.0, bold=True, color=TEAL)
    canvas.text(157.0, 85.6, f"Local model: {local_lower}", size=7.0, bold=True, color="#80412d", align="right")
    canvas.text(84.8, 89.4, f"{below} with intervals below zero", size=6.7, color=SOFT)
    canvas.text(157.0, 89.4, f"{above} above zero", size=6.7, color=SOFT, align="right")

    canvas.line(3.0, 95.6, 157.0, 95.6)
    canvas.heading("d", 99.8, "Local records, their number and regional models")
    canvas.note(99.8, "CatBoost \u00b7 SAP points \u00b7 95% intervals")
    regions = entries.loc[entries.panel.eq("d")].set_index("row", verify_integrity=True)
    if set(regions.index) != {*primary.region, "All 307"}:
        raise ValueError("The regions do not match the authority table")
    columns = ((49.0, 82.0, (-0.16, 0.40), [-0.1, 0, 0.1, 0.2, 0.3], "Value of local records", "equal-size national sample\n\u2212 local model"),
               (88.0, 119.0, (0.0, 0.52), [0, 0.2, 0.4], "Value of their number", "equal-size national sample\n\u2212 shared model"),
               (125.0, 157.0, (-0.21, 0.26), [-0.2, -0.1, 0, 0.1, 0.2], "Regional model", "regional \u2212 shared model;\nnegative: regional better"))
    axes = []
    for left, right, limits, ticks, title, subtitle in columns:
        canvas.text(left, 105.8, title, size=7.3, bold=True)
        canvas.text(left, 110.6, subtitle, size=6.3, color=SOFT)
        axis = canvas.rows(left, right, 114.4, 152.2)
        axis.set_xlim(*limits)
        value_ticks(axis, ticks, zero=True)
        axes.append(axis)
    canvas.text(3.5, 111.7, "Region", size=6.9, color=SOFT)
    canvas.text(45.0, 111.7, "Authorities", size=6.9, color=SOFT, align="right")
    for number, (region, line) in enumerate(regions.iterrows()):
        total = region == "All 307"
        y = 117.6 + 3.05 * number + (1.4 if total else 0.0)
        if total:
            canvas.line(3.5, y - 2.25, 157.0, y - 2.25, color=GRID, width=0.43)
        authorities = int(line.authorities)
        canvas.text(3.5, y, "All 307 authorities" if total else region, size=7.1, bold=total)
        canvas.text(45.0, y, f"{authorities}", size=6.9, color=SOFT, align="right", bold=total)
        values = ((line.value_of_local_records, line.local_low, line.local_high),
                  (line.value_of_their_number, line.number_low, line.number_high),
                  (line.regional_minus_shared, line.regional_low, line.regional_high))
        for axis, (value, low, high), colour in zip(axes, values, (RUST, TEAL, SECONDARY)):
            interval(axis, low, value, high, y, color=colour, size=3.0, caps=False)
    return fig


def pool_size():
    curve = pd.read_csv(PANELS / "figure6ab.csv")
    shares = pd.read_csv(PANELS / "figure6c.csv")
    timings = pd.read_csv(PANELS / "figure6d.csv")
    fit = pd.read_csv(PANELS / "figure6d_local.csv").set_index("family")
    if int(fit.at["catboost", "local_fits"]) != 315:
        raise ValueError("Expected timing for 315 local CatBoost fits")
    for _, line in curve.groupby("family"):
        np.testing.assert_array_equal(line.pool_homes, timings.pool_homes)
    np.testing.assert_allclose(timings.catboost_fit_minutes.iloc[-1] * 60, fit.at["catboost", "shared_seconds"])
    full = int(curve["pool_homes"].max())
    family = {"catboost": ("CatBoost", TEAL, "D"), "ridge": ("Ridge", RUST, "s")}
    shown = [500, 2_000, 8_000, 32_000, 128_000, 512_000, full]
    labels = ["500", "2k", "8k", "32k", "128k", "512k", "1.2M"]
    xlim = (np.log2(500) - 0.45, np.log2(full) + 0.45)

    canvas = Canvas(112.0)
    fig = canvas.fig

    def frame(left, top, title, letter, unit):
        canvas.heading(letter, top, title, x=left - 11.0)
        axis = canvas.chart(left, left + 60.5, top + 6.6, top + 40.5)
        axis.set_xlim(*xlim)
        axis.set_xticks(np.log2(np.array(shown, dtype=float)), labels)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        canvas.text(left - 9.6, top + 23.5, unit, size=6.75, color=SOFT, align="center", rotation=90)
        return axis

    specification = (("a", 14.0, 3.7, "Prediction error", "MAE (SAP points)", "mae", "mae_lowest_replicate", "mae_highest_replicate",
                      "mae_local", [4.8, 5.0, 5.2, 5.4, 5.6, 5.8], "{:.2f}"),
                     ("b", 94.5, 3.7, "Review-list coverage", "Later E\u2013G homes listed (%)", "coverage", "coverage_lowest_replicate",
                      "coverage_highest_replicate", "coverage_local", [40, 44, 48, 52], "{:.1f}"))
    for letter, left, top, title, unit, value, lowest, highest, local, ticks, template in specification:
        axis = frame(left, top, title, letter, unit)
        for tick in ticks:
            axis.axhline(tick, color=GRID, lw=0.43, zorder=0)
        axis.set_yticks(ticks, [f"{t:g}" if value == "coverage" else f"{t:.1f}" for t in ticks])
        levels = {}
        for key, (name, colour, shape) in family.items():
            part = curve.loc[curve["family"].eq(key)].sort_values("pool_homes")
            x = np.log2(part["pool_homes"].to_numpy(dtype=float))
            axis.fill_between(x, part[lowest], part[highest], color=colour, alpha=0.14, lw=0, zorder=1)
            axis.plot(x, part[value], color=colour, lw=1.2, marker=shape, ms=3.3, mfc=colour, mec="white", mew=0.55, zorder=4,
                      clip_on=False)
            axis.axhline(float(part[local].iloc[0]), color=colour, lw=0.65, ls=(0, (2.6, 2.0)), zorder=2)
            levels[name] = (float(part[local].iloc[0]), colour)
        above = value == "mae"
        for name, (level, colour) in levels.items():
            axis.annotate(f"Local {name} " + template.format(level), (xlim[1] - 0.15, level), xytext=(0, 1.7 if above else -1.9),
                          textcoords="offset points", ha="right", va="bottom" if above else "top", fontsize=6.4, color=colour)
        axis.set_ylim((4.76, 5.9) if value == "mae" else (37.9, 53.6))
    for x, (name, colour, shape) in zip((112.5, 133.5), family.values()):
        canvas.marker(x, 8.2, shape, face=colour, edge=colour, size=3.6)
        canvas.text(x + 2.4, 8.2, name, size=6.9)
    canvas.text(34.5, 8.2, "Pooled model at each size (band: range over replicate pools)", size=6.6, color=SOFT)

    axis = frame(14.0, 58.6, "Authorities better served by the pool", "c", "Authorities (%)")
    for tick in (0, 25, 50, 75, 100):
        axis.axhline(tick, color=GRID, lw=0.43, zorder=0)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_ylim(-2, 104)
    numeric = shares.loc[shares["pool_homes"].astype(str).str.isdigit()].copy()
    numeric["pool_homes"] = numeric["pool_homes"].astype(int)
    last = shares.loc[~shares["pool_homes"].astype(str).str.isdigit()]
    for key, (name, colour, shape) in family.items():
        part = numeric.loc[numeric["family"].eq(key)].sort_values("pool_homes")
        x = np.concatenate([np.log2(part["pool_homes"].to_numpy(dtype=float)), [np.log2(full)]])
        y = np.concatenate([part["pool_mae_lower_than_local_percent"].to_numpy(),
                            last.loc[last["family"].eq(key), "pool_mae_lower_than_local_percent"].to_numpy()])
        axis.plot(x, y, color=colour, lw=1.2, marker=shape, ms=3.3, mfc=colour, mec="white", mew=0.55, zorder=4, clip_on=False)
        axis.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), xytext=(0, 3.2 if key == "catboost" else -3.4), textcoords="offset points",
                      ha="center", va="bottom" if key == "catboost" else "top", fontsize=6.5, color=colour)

    axis = frame(94.5, 58.6, "Fitting time of the pooled CatBoost model", "d", "Minutes on 16 cores (log scale)")
    sizes = timings.pool_homes.to_numpy(dtype=float)
    minutes = timings.catboost_fit_minutes.to_numpy(dtype=float)
    axis.set_yscale("log")
    axis.set_ylim(0.17, 300)
    axis.set_yticks([0.25, 1, 5, 20, 60, 180], ["0.25", "1", "5", "20", "60", "180"])
    axis.minorticks_off()
    for tick in (1, 5, 20, 60, 180):
        axis.axhline(tick, color=GRID, lw=0.43, zorder=0)
    axis.plot(np.log2(sizes), minutes, color=TEAL, lw=1.2, marker="D", ms=3.3, mfc=TEAL, mec="white", mew=0.55, zorder=4, clip_on=False)
    local_minutes = float(fit.at["catboost", "local_seconds_total"]) / 60.0
    axis.axhline(local_minutes, color=STEEL, lw=0.65, ls=(0, (2.6, 2.0)), zorder=2)
    axis.annotate(f"315 local models together, {local_minutes:.0f} min", (xlim[0] + 0.2, local_minutes), xytext=(0, 1.7),
                  textcoords="offset points", ha="left", va="bottom", fontsize=6.4, color=STEEL)
    for size in (128_000.0, float(full)):
        k = int(np.flatnonzero(sizes == size)[0])
        axis.annotate(f"{minutes[k]:.0f} min", (np.log2(size), minutes[k]), xytext=(-3.5, 2.5), textcoords="offset points", ha="right",
                      va="bottom", fontsize=6.5, color=TEAL)
    for left in (14.0, 94.5):
        canvas.text(left + 30.25, 107.6, "Homes in the fitting pool (log scale; 1.2M is the shared model)", size=6.7, color=SOFT,
                    align="center")
    canvas.line(3.0, 54.4, 157.0, 54.4)
    return fig


def housing_type():
    terms = pd.read_csv(SUP / "pooled_terms.csv")
    families = list(base.PRIMARY)
    names = {"ridge": "Ridge", "random_forest": "Random Forest", "xgboost": "XGBoost", "catboost": "CatBoost"}
    value = lambda family, name: base.term(terms, "five_city", "SAP", family, "T", name)  # noqa: E731
    rows = {family: 22.0 + 8.2 * number for number, family in enumerate(families)}
    top, bottom = 15.0, 51.8

    canvas = Canvas(65.0)
    fig = canvas.fig
    canvas.heading("a", 3.7, "Separate minus stock-wide")
    canvas.heading("b", 3.7, "Three terms of the difference", x=66.0)
    canvas.heading("c", 3.7, "Partial pooling", x=121.0)
    plotted = []
    axis = canvas.rows(30.0, 62.0, top, bottom)
    axis.set_xlim(-0.165, 0.075)
    axis.fill_between([-0.05, 0.05], top, bottom, color=BAND, lw=0, zorder=0)
    value_ticks(axis, [-0.15, -0.1, -0.05, 0, 0.05], zero=True)
    for family, y in rows.items():
        estimate, low, high = value(family, "P_0 - G")
        canvas.text(3.5, y, names[family], size=7.3)
        interval(axis, low, estimate, high, y, shape=base.MARKERS[family], color=RUST if family == "ridge" else STEEL, size=3.7)
        plotted.append({"panel": "a", "family": family, "term": "separate minus stock-wide", "value": estimate, "low": low, "high": high})
    canvas.text(46.0, 58.7, "MAE difference (SAP points)", size=6.75, color=SOFT, align="center")
    canvas.text(46.0, 62.2, "negative: the separate fit is better", size=6.4, color=SOFT, align="center")

    axis = canvas.rows(70.0, 117.0, top, bottom)
    axis.set_xlim(-0.24, 0.21)
    value_ticks(axis, [-0.2, -0.1, 0, 0.1, 0.2], zero=True)
    parts = (("specialisation", base.TERM_COLORS["specialisation"], -2.1, "Specialisation"),
             ("quantity", base.TERM_COLORS["quantity"], 0.0, "Fewer homes"), ("tuning", base.TERM_COLORS["tuning"], 2.1, "Tuning"))
    for family, y in rows.items():
        for name, colour, shift, _ in parts:
            estimate, low, high = value(family, name)
            interval(axis, low, estimate, high, y + shift, shape="o", color=colour, size=3.0, caps=False)
            plotted.append({"panel": "b", "family": family, "term": name, "value": estimate, "low": low, "high": high})
    for x, (_, colour, _, label) in zip((71.0, 90.0, 107.5), parts):
        canvas.marker(x, 10.6, "o", face=colour, edge=colour, size=3.2)
        canvas.text(x + 1.9, 10.6, label, size=6.7)
    canvas.text(93.5, 58.7, "MAE difference (SAP points)", size=6.75, color=SOFT, align="center")
    canvas.text(93.5, 62.2, "negative: the term favours the separate fit", size=6.4, color=SOFT, align="center")

    axis = canvas.chart(131.0, 156.5, top, bottom)
    weights = ((0, "P_0 - G"), (1, "P_0.1 - G"), (2, "P_0.25 - G"), (3, "P_0.5 - G"), (4, "P_1 - G"))
    axis.axhspan(-0.05, 0.05, color=BAND, lw=0, zorder=0)
    axis.axhline(0, color="#788990", lw=0.67, zorder=1)
    for family in families:
        colour, shape = (RUST, "s") if family == "ridge" else (STEEL, base.MARKERS[family])
        series = [value(family, name)[0] for _, name in weights]
        axis.plot(range(5), series, color=colour, lw=0.9, marker=shape, ms=2.9, mfc=colour, mec="white", mew=0.45, zorder=3)
        estimate, low, high = value(family, "P_w* - G")
        position = 5.6 + (0.0 if family == "ridge" else 0.22 * (families.index(family) - 2))
        axis.plot([position, position], [low, high], color=colour, lw=0.95, zorder=3)
        axis.plot(position, estimate, marker=shape, ms=3.2, mfc="white", mec=colour, mew=0.8, ls="none", zorder=4)
        plotted += [{"panel": "c", "family": family, "term": name, "value": v} for (_, name), v in zip(weights, series)]
        plotted.append({"panel": "c", "family": family, "term": "chosen weights", "value": estimate, "low": low, "high": high})
    axis.annotate("Ridge", (1.0, value("ridge", "P_0.1 - G")[0]), xytext=(3.5, -3.5), textcoords="offset points", fontsize=6.6, color=RUST,
                  ha="left", va="top")
    axis.annotate("tree ensembles", (1.3, -0.026), xytext=(0, -1.0), textcoords="offset points", fontsize=6.6, color=STEEL, ha="center",
                  va="top")
    axis.set_xlim(-0.5, 6.3)
    axis.set_xticks([0, 1, 2, 3, 4, 5.6], ["0", "", "0.25", "", "1", "chosen"])
    axis.set_ylim(-0.165, 0.075)
    axis.set_yticks([-0.15, -0.1, -0.05, 0, 0.05], [minus(f"{t:g}") for t in (-0.15, -0.1, -0.05, 0, 0.05)])
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    canvas.text(156.5, 10.6, "MAE minus stock-wide (SAP points)", size=6.6, color=SOFT, align="right")
    canvas.text(143.75, 58.7, "Weight of the other homes", size=6.75, color=SOFT, align="center")
    canvas.text(143.75, 62.2, "0: separate fit; 1: stock-wide", size=6.4, color=SOFT, align="center")
    check_panel(plotted, "figure7.csv")
    return fig


def group_coverage():
    coverage = pd.read_csv(PANELS / "figure8.csv").set_index(["stratum", "group", "strategy"], verify_integrity=True)
    counts = pd.read_csv(SUP / "national_strata.csv")
    shown = counts.loc[counts["set"].eq("primary") & counts.capacity_percent.eq(10) & counts.sap_below.eq(55)
                       & counts.model.isin(layout.MODEL)].copy()
    shown["strategy"] = shown.model.map(layout.MODEL)
    shown["group"] = shown.level.replace(national.LEVEL_LABELS)
    shown = shown.set_index(["stratum", "group", "strategy"], verify_integrity=True)
    expected = (100 * shown.found / shown.low_total).loc[coverage.index]
    np.testing.assert_allclose(coverage.coverage_percent, expected)
    shift = 62.6
    canvas = Canvas(layout.HEIGHT - shift)
    fig = canvas.fig
    tile_w, tile_step = 13.25, 14.6
    block_left, tile_start = {"left": 3.1, "right": 81.6}, {"left": 33.9, "right": 113.6}
    canvas.heading("", 3.8, "Share of later E\u2013G homes in the 10% review list (%)", x=3.0)
    canvas.text(129.1, 3.8, "25%", size=6.8, color=SOFT, align="right")
    for i, level in enumerate(np.linspace(layout.VALUE_MIN, layout.VALUE_MAX, 5)):
        canvas.rect(130.5 + 3.95 * i, 2.5, 3.65, 2.6, layout.tile_colour(level))
    canvas.text(151.6, 3.8, "65%", size=6.8, color=SOFT)
    for block, left in block_left.items():
        start = tile_start[block]
        canvas.text(left, 11.6, "Housing type" if block == "left" else "Country", size=7.7, bold=True)
        for i, label in enumerate(("Earlier\nrating", "Local\nmodel", "Shared\nmodel")):
            canvas.text(start + i * tile_step + tile_w / 2, 11.3, label, size=7.0, align="center", bold=i == 2,
                        color=TEAL if i == 2 else SOFT)
        canvas.line(left, 14.6, start + 2 * tile_step + tile_w, 14.6)
    canvas.text(block_left["left"], 97.5 - shift, "Tenure at earlier assessment", size=7.55, bold=True)
    canvas.text(block_left["right"], 89.2 - shift, "English region", size=7.55, bold=True)
    canvas.line(78.9, 71.0 - shift, 78.9, 129.5 - shift, color=GRID)
    canvas.line(block_left["left"], 122.0 - shift, tile_start["left"] + 2 * tile_step + tile_w, 122.0 - shift)
    for (stratum, group), (block, y) in layout.row_layout(coverage).items():
        y -= shift
        canvas.text(block_left[block], y, "All later E\u2013G homes" if stratum == "all" else group, size=7.15, bold=stratum == "all")
        for i, strategy in enumerate(layout.MODEL.values()):
            x = tile_start[block] + i * tile_step
            level = coverage.loc[(stratum, group, strategy), "coverage_percent"]
            canvas.rect(x, y - layout.TILE_H / 2, tile_w, layout.TILE_H, layout.tile_colour(level))
            canvas.text(x + tile_w / 2, y, f"{level:.1f}", align="center", size=7.15, color="#172f38", bold=strategy == "shared")
    return fig


def build(output: Path):
    for number, render in enumerate((ways, borrowed, local_records, pool_size, housing_type, group_coverage), start=3):
        with mpl.rc_context({**base.STYLE, "text.color": INK, "svg.hashsalt": render.__name__}):
            base.export(render(), output / f"figure{number}")
        print(f"Figure {number}")
