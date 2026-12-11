"""Draw manuscript Figure 2 from its published aggregate data."""
from __future__ import annotations

from .paths import DATA

import json

from datetime import datetime

import matplotlib as mpl

import matplotlib.patheffects as pe

import numpy as np

import pandas as pd

from matplotlib.lines import Line2D

from matplotlib.patches import PathPatch, Rectangle

from shapely import union_all

from shapely.geometry import shape

from shapely.plotting import patch_from_polygon

from property_energy.modeling import paper4_figures as base

from property_energy.modeling import paper4_national_figures as national

STEM = "paper4_national_cohort_v2"

WIDTH, HEIGHT = 160.0, 149.5

INK, MUTED, RULE = "#20323c", "#51626b", "#c5cdd0"

POOL = ("#c7dfe9", "#84b7cd", "#4485a1", "#204e69")

SHARE = ("#f9e8c8", "#edc394", "#d89760", "#b66841", "#80412d")

MISSING = "#bdc1c4"

POOL_LABELS = ("<1,000", "1,000–3,999", "4,000–7,999", "≥8,000")

SHARE_LABELS = ("<3", "3–<5", "5–<7.5", "7.5–<10", "≥10")

def load_source():
    bounds_file = DATA / "geography/local_authority_districts.geojson"
    data = pd.read_csv(DATA / "figures/figure2.csv", dtype={"previously_read": "boolean", "reported": "boolean"})
    authorities = data.loc[data.panel.eq("a,b")].set_index("authority", verify_integrity=True)
    areas = national.read_boundaries(bounds_file)
    if len(authorities) != 318 or set(areas) != set(authorities.index):
        raise ValueError("The authority codes do not match all 318 boundaries.")
    sizes = pd.cut(authorities.pool_dwellings, [-np.inf, 1000, 4000, 8000, np.inf],
                   right=False, labels=national.SIZE_CLASSES)
    assert (sizes == authorities.size_class).all()
    eligible = authorities.test_dwellings.ge(national.MIN_REPORTED)
    assert (eligible == authorities.reported).all()
    fractions = authorities.later_below_55 / authorities.test_dwellings
    np.testing.assert_allclose(fractions, authorities.share_below_55, atol=1e-14)
    bins = fractions.map(national.share_class)
    expected = bins.map(dict(enumerate(national.SHARE_LABELS))).where(
        eligible, f"fewer than {national.MIN_REPORTED} test homes")
    assert (expected == authorities.share_class).all()
    authorities = authorities.assign(share_bin=bins)
    counts = authorities.groupby(["size_class", "previously_read"]).agg(
        authorities=("label", "size"), test_dwellings=("test_dwellings", "sum"))
    counts = counts.reindex(pd.MultiIndex.from_product([national.SIZE_CLASSES, (False, True)],
                            names=counts.index.names), fill_value=0).astype(int)
    for row in data[data.panel.eq("d")].itertuples():
        pair = counts.loc[row.size_class, row.quantity]
        np.testing.assert_allclose(pair.to_numpy(), [row.primary, row.read_in_earlier_studies], rtol=0, atol=1e-8)
    primary = authorities[~authorities.previously_read]
    assert len(primary) == 310 and primary.pool_dwellings.ge(1000).sum() == 307
    windows = data[data.panel.eq("c")].set_index("window", verify_integrity=True)
    assert int(windows.at["test", "dwellings"]) == counts.test_dwellings.sum()
    assert int(windows.at["development", "dwellings"]) == authorities.pool_dwellings.sum()
    geometries = {f["properties"]["LAD25CD"]: shape(f["geometry"])
                  for f in json.loads(bounds_file.read_bytes())["features"]}
    london = {code: area for code, area in areas.items() if code.startswith("E09")}
    assert len(london) == 33 and authorities.previously_read.sum() == 8 and (~eligible).sum() == 2
    outlines = (union_all(list(geometries.values())), union_all([geometries[c] for c in london]))
    return authorities, counts, windows, areas, london, outlines

def label(fig, x, y, value, *, size=7.1, color=INK, weight="normal", align="left"):
    return base.text_mm(fig, x, HEIGHT - y, value, fontsize=size, color=color, fontweight=weight,
                        ha=align, va="center")

def rule(fig, x1, x2, y, *, color=RULE, width=0.45):
    fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [1 - y / HEIGHT] * 2,
                          lw=width, color=color, solid_capstyle="butt", transform=fig.transFigure))

def rect(fig, x, y, w, h, *, fill, edge="none", lw=0, hatch=None):
    fig.add_artist(Rectangle((x / WIDTH, 1 - (y + h) / HEIGHT), w / WIDTH, h / HEIGHT,
                             transform=fig.transFigure, facecolor=fill, edgecolor=edge, lw=lw, hatch=hatch))

def heading(fig, x, y, letter, title):
    label(fig, x, y, letter, size=10.1, weight="bold")
    label(fig, x + 5.4, y, title, size=9.05, weight="bold")

def ring(axis, points, size):
    marks = axis.scatter(*np.asarray(points).T, s=size, facecolor="none", edgecolor=INK,
                         linewidths=0.7, zorder=8)
    marks.set_path_effects([pe.Stroke(linewidth=1.75, foreground="white"), pe.Normal()])

def paint_land(axis, areas, colors, outline, missing, rings, *, inset=False):
    national.draw_map(axis, areas, colors, linewidth=0.32 if inset else 0.20)
    for code in missing.intersection(areas):
        axis.add_patch(PathPatch(areas[code]["path"], facecolor=MISSING, edgecolor="#626b71",
                                 lw=0.25, hatch="//////", zorder=3))
    axis.add_patch(patch_from_polygon(outline, facecolor="none", edgecolor="#67757a",
                                      linewidth=0.36 if inset else 0.23, zorder=4))
    points = [areas[code]["centroid"] for code in rings if code in areas]
    if points:
        ring(axis, points, 14 if inset else 10.8)

def map_panel(fig, x, letter, title, areas, london, outlines, colors, missing, rings, swatches, labels):
    heading(fig, x, 3.6, letter, title)
    map_height = 67.7
    map_width = map_height * np.ptp(national.MAP_X) / np.ptp(national.MAP_Y)
    top = 8.0
    axis = base.axes_mm(fig, x + 9.1, HEIGHT - top - map_height, map_width, map_height)
    paint_land(axis, areas, colors, outlines[0], missing, rings)
    axis.set(xlim=national.MAP_X, ylim=national.MAP_Y)
    x0, y0, x1, y1 = outlines[1].bounds
    pad = (x1 - x0) * 0.045
    locator = Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad,
                        fill=False, edgecolor=INK, lw=0.52, zorder=6)
    locator.set_path_effects([pe.Stroke(linewidth=1.25, foreground="white"), pe.Normal()])
    axis.add_patch(locator)
    inset_width = 23.5
    inset_height = inset_width * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    inset = base.axes_mm(fig, x + 0.35, HEIGHT - 14.5 - inset_height, inset_width, inset_height)
    paint_land(inset, london, colors, outlines[1], missing, rings, inset=True)
    inset.set(xlim=(x0 - pad, x1 + pad), ylim=(y0 - pad, y1 + pad))
    label(fig, x + 0.5, 12.2, "Greater London", size=6.8, color=MUTED)
    width = 70.7 / len(labels)
    for i, (color, value) in enumerate(zip(swatches, labels)):
        left = x + i * width
        rect(fig, left, 77.6, width - 0.35, 1.85, fill=color)
        label(fig, left + (width - 0.35) / 2, 81.8, value, size=6.9, align="center")

def timeline(fig, windows):
    heading(fig, 3, 92.8, "c", "Reassessment windows")
    for x, color, value in [(98.7, "#c4ced2", "Earlier certificate"), (132.1, "#376d7c", "Reassessment")]:
        rect(fig, x, 92.0, 4.2, 1.55, fill=color)
        label(fig, x + 5.5, 92.8, value, size=6.85)
    start = datetime(2008, 1, 1)
    last = pd.Timestamp(windows.at["test", "reassessment_to"]).to_pydatetime() + pd.Timedelta(days=1)
    def position(date):
        return 53.5 + 98.0 * ((date - start) / (last - start))
    ticks = [(start, "2008")]
    for y, key, title in [(98.3, "development", "Development"), (103.6, "test", "Test")]:
        row = windows.loc[key]
        cut = pd.Timestamp(row.earlier_certificate_before).to_pydatetime()
        assert cut == pd.Timestamp(row.reassessment_from)
        stop = pd.Timestamp(row.reassessment_to).to_pydatetime() + pd.Timedelta(days=1)
        label(fig, 3.5, y, title, size=7.3)
        label(fig, 48.0, y, f"{int(row.dwellings):,} homes", size=7.1, align="right")
        rect(fig, position(start), y - 1.15, position(cut) - position(start), 2.3, fill="#c4ced2")
        rect(fig, position(cut), y - 1.15, position(stop) - position(cut), 2.3, fill="#376d7c")
        ticks.append((cut, cut.strftime("%b %Y")))
    ticks.append((last, pd.Timestamp(windows.at["test", "reassessment_to"]).strftime("%b %Y")))
    for date, word in ticks:
        x = position(date)
        rect(fig, x - 0.06, 105.6, 0.12, 1.25, fill="#829097")
        label(fig, x, 109.1, word, size=6.65, color=MUTED, align="center" if date != start else "left")

def count_panel(fig, counts):
    heading(fig, 3, 116.5, "d", "Test cohort")
    label(fig, 3.5, 121.5, "Homes in development pool", size=7.05, color=MUTED)
    groups = [(False, 40, "Primary set"), (True, 101, "Previously studied")]
    for previous, left, title in groups:
        label(fig, left, 116.5, title, size=7.65, weight="bold")
        rule(fig, left, left + 54.8, 118.8)
        label(fig, left + 21, 121.5, "Authorities", size=6.85, color=MUTED, align="right")
        label(fig, left + 54.5, 121.5, "Test homes", size=6.85, color=MUTED, align="right")
    for i, name in enumerate(national.SIZE_CLASSES):
        y = 125.9 + i * 4.8
        rect(fig, 3.55, y - 1.07, 2.1, 2.14, fill=POOL[i])
        label(fig, 7.4, y, POOL_LABELS[i], size=7.2)
        for previous, left, _ in groups:
            row = counts.loc[(name, previous)]
            for column, x, max_width, right in (("authorities", left, 12.4, left + 21),
                                                 ("test_dwellings", left + 26.4, 14.0, left + 54.5)):
                n = int(row[column])
                if n:
                    width = max_width * n / counts[column].max()
                    rect(fig, x, y - 0.85, width, 1.7, fill="#7ba0af" if not previous else "#8a989f")
                label(fig, right, y, f"{n:,}", size=7.2, align="right")
    rule(fig, 3.5, 155.8, 143.8, width=0.55)
    label(fig, 3.5, 146.7, "All sizes", size=7.2, weight="bold")
    for previous, left, _ in groups:
        totals = counts.xs(previous, level="previously_read").sum()
        label(fig, left + 21, 146.7, f"{totals.authorities:,}", size=7.25, weight="bold", align="right")
        label(fig, left + 54.5, 146.7, f"{totals.test_dwellings:,}", size=7.25, weight="bold", align="right")

def build(output):
    au, counts, windows, areas, london, outlines = load_source()
    marked = au.index[au.previously_read].tolist()
    hidden = set(au.index[~au.reported])
    pool_colors = au.size_class.map(dict(zip(national.SIZE_CLASSES, POOL))).to_dict()
    share_colors = au.share_bin.map(dict(enumerate(SHARE))).where(au.reported, MISSING).to_dict()
    with mpl.rc_context({**base.STYLE, "text.color": INK, "hatch.linewidth": 0.35,
                         "svg.hashsalt": STEM, "path.simplify": False}):
        fig = base.new_figure(HEIGHT)
        map_panel(fig, 3, "a", "Homes in the development pool", areas, london, outlines, pool_colors,
                  set(), marked, POOL, POOL_LABELS)
        map_panel(fig, 83.2, "b", "Test homes later rated E–G (%)", areas, london, outlines, share_colors,
                  hidden, [], SHARE, SHARE_LABELS)
        fig.add_artist(Line2D([4.5 / WIDTH], [1 - 86.4 / HEIGHT], marker="o", markersize=3.65,
                              markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.7,
                              lw=0, transform=fig.transFigure))
        label(fig, 7.5, 86.4, f"Previously studied ({len(marked)} authorities)", size=6.8)
        rect(fig, 83.3, 85.3, 2.9, 2.1, fill=MISSING, edge="#626b71", lw=0.25, hatch="//////")
        label(fig, 87.6, 86.4, f"Fewer than 200 test homes ({len(hidden)} authorities)", size=6.8)
        rule(fig, 3, 156, 89.7)
        timeline(fig, windows)
        rule(fig, 3, 156, 113.0)
        count_panel(fig, counts)
        base.export(fig, output / STEM)
    return output / f"{STEM}.pdf"
