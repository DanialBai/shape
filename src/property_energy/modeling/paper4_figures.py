"""Paper 4 figure and table previews (manuscript design §6, approved by the author on 2026-11-16).

Authority: ``../Writing/docs/superpowers/specs/2026-11-16-paper4-manuscript-design.md`` §6.

Every plotted value is read from a stored output of the Paper 4 study
(``outputs/paper4_segment_pooling_20261114/``), or is plain arithmetic on stored per-cell
values (ROC coordinates from the H6 cell table; dwelling-weighted pooling of the exploratory
rows exactly as the development report does). The confirmation-report and evaluation inputs
are hash-checked against ``confirmation_report/manifest.json`` before drawing. Nothing here
reads an outcome: no ledgered loader is called.

Families are identified by position (rows, columns or small multiples), with colour and marker
shape as secondary channels, because the companion-paper family palette is kept for
consistency with Papers 1–3.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

from property_energy.data_prep.reporting import sha256_file  # noqa: E402
from property_energy.modeling.wp5_figures import MODEL_COLORS, MODEL_LABELS  # noqa: E402

STUDY_DIR = Path("outputs/paper4_segment_pooling_20261114")
DEFAULT_OUTPUT = Path("outputs/figures/paper4_previews_20261116")
WIDTH_MM = 160.0
DELTA = 0.05
TOLERANCE = 1e-12

FAMILY_ORDER: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "catboost", "lightgbm")
PRIMARY: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "catboost")
WESTMINSTER = "E09000033_Westminster"
FIVE: tuple[str, ...] = ("E06000023_Bristol", "E08000003_Manchester", "E08000012_Liverpool", "E08000025_Birmingham",
                         "E08000029_Solihull")
CITY_ORDER: tuple[str, ...] = (WESTMINSTER, *FIVE)
T_ORDER: tuple[str, ...] = ("Flat", "House", "Maisonette", "Bungalow")
A_ORDER: tuple[str, ...] = ("Before 1900", "1900–1929", "1930–1949", "1950–1975", "1976–2002",
                            "2003 or later")
A_SHORT: dict[str, str] = {"Before 1900": "<1900", "1900–1929": "1900–29", "1930–1949": "1930–49",
                           "1950–1975": "1950–75", "1976–2002": "1976–2002",
                           "2003 or later": "2003+"}
SCHEME_GRANULARITY: tuple[str, ...] = ("F", "T", "A", "TA")

INK = "#202B36"
SOFT = "#596775"
MUTED = "#898781"
AXIS = "#9AA3AD"
GRID = "#E4EAF0"
BAND = "#EEF1F4"
EDGE = "#2E3640"
MISSING = "#F4F4F2"
TYPE_COLORS: dict[str, str] = {"Flat": "#2a78d6", "House": "#eb6834", "Maisonette": "#1baf7a", "Bungalow": "#eda100"}
OUTSIDE = "#C9C8C1"
TERM_COLORS: dict[str, str] = {"tuning": "#8C510A", "quantity": "#7B3294", "specialisation": "#1B7837", "net": "#000000"}
ROLE_COLORS: dict[str, str] = {"development": "#3B4A5A", "confirmation": "#A9B4C2"}
MARKERS: dict[str, str] = {"ridge": "s", "random_forest": "o", "xgboost": "^", "catboost": "D", "lightgbm": "v"}
SHORT: dict[str, str] = {"ridge": "Ri", "random_forest": "RF", "xgboost": "XG", "catboost": "CB", "lightgbm": "LG"}
DIVERGING = LinearSegmentedColormap.from_list(
    "paper4_diverging", ["#1c5cab", "#6da7ec", "#f0efec", "#ef9a8f", "#b8322f"])
SEQUENTIAL = LinearSegmentedColormap.from_list("paper4_sequential", ["#f3f7fd", "#9ec5f4", "#3987e5", "#184f95"])

STYLE: dict[str, Any] = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.unicode_minus": True,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial", "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
}

REPORT_FILES: tuple[str, ...] = ("segment_cells.csv", "h5_cells.csv", "h6_cells.csv", "small_segment_loss_share.csv",
                                 "confirmation_sets.csv", "pooled_accuracy.csv")
MANIFEST_INPUTS: tuple[str, ...] = ("evaluate/pooled_terms.csv", "evaluate/cells.csv", "evaluate/hypotheses.json",
                                    "freeze/confirmation_features.csv", "rule/rule.json", "develop/segment_features.csv",
                                    "develop/pooled_modelled.csv")
OTHER_INPUTS: tuple[str, ...] = ("develop/read_record.json", "develop/report.md", "explore/x1_data_size.csv",
                                 "explore/x2_learned_segments.csv", "explore/x3_city_pooling.csv")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_inputs(study: Path) -> dict[str, Any]:
    """Every input, after checking the confirmation-report and evaluation files against the report manifest."""
    study = Path(study)
    manifest = json.loads((study / "confirmation_report" / "manifest.json").read_text(encoding="utf-8"))
    hashes: dict[str, str] = {}
    for name in REPORT_FILES:
        digest = sha256_file(study / "confirmation_report" / name)
        if digest != manifest["outputs"][name]:
            raise ValueError(f"confirmation_report/{name} differs from the report manifest")
        hashes[f"confirmation_report/{name}"] = digest
    for name in MANIFEST_INPUTS:
        digest = sha256_file(study / name)
        if digest != manifest["inputs"][name]:
            raise ValueError(f"{name} differs from the report manifest")
        hashes[name] = digest
    for name in OTHER_INPUTS:
        hashes[name] = sha256_file(study / name)
    hashes["confirmation_report/manifest.json"] = sha256_file(study / "confirmation_report" / "manifest.json")
    read = lambda name, **kw: pd.read_csv(study / name, **kw)  # noqa: E731
    segment = {"segment": str}
    return {
        "hashes": hashes,
        "terms": read("evaluate/pooled_terms.csv"),
        "cells": read("evaluate/cells.csv", dtype=segment),
        "hypotheses": json.loads((study / "evaluate" / "hypotheses.json").read_text(encoding="utf-8")),
        "segments": read("confirmation_report/segment_cells.csv", dtype=segment),
        "h5": read("confirmation_report/h5_cells.csv", dtype=segment),
        "h6": read("confirmation_report/h6_cells.csv", dtype=segment),
        "small": read("confirmation_report/small_segment_loss_share.csv"),
        "sets": read("confirmation_report/confirmation_sets.csv"),
        "features": read("freeze/confirmation_features.csv", dtype=segment),
        "development_pooled": read("develop/pooled_modelled.csv"),
        "development_read": json.loads((study / "develop" / "read_record.json").read_text(encoding="utf-8")),
        "development_report": (study / "develop" / "report.md").read_text(encoding="utf-8"),
        "x1": read("explore/x1_data_size.csv"),
        "x2": read("explore/x2_learned_segments.csv"),
        "x3": read("explore/x3_city_pooling.csv"),
    }


# ---------------------------------------------------------------------------
# Arithmetic on stored values
# ---------------------------------------------------------------------------


def term(terms: pd.DataFrame, pool: str, target: str, family: str, scheme: str, name: str) -> tuple[float, float, float]:
    row = terms.loc[terms["pool"].eq(pool) & terms["target"].eq(target) & terms["family"].eq(family)
                    & terms["scheme"].eq(scheme) & terms["term"].eq(name)]
    if len(row) != 1:
        raise ValueError(f"no unique stored term {name} ({pool}, {target}, {family}, {scheme})")
    return float(row["estimate"].iloc[0]), float(row["low"].iloc[0]), float(row["high"].iloc[0])


def city_net(cells: pd.DataFrame, city: str, target: str, family: str, scheme: str = "T") -> tuple[float, int]:
    """MAE(P_0) − MAE(G) over one city's dwellings in modelled segments, and the dwellings, from the stored cells."""
    block = cells.loc[cells["city"].eq(city) & cells["target"].eq(target) & cells["family"].eq(family)
                      & cells["scheme"].eq(scheme) & cells["segment"].eq("__modelled__")].set_index("arm")
    return float(block.loc["P_0", "MAE"] - block.loc["G", "MAE"]), int(block.loc["G", "dwellings"])


def weighted_net(rows: pd.DataFrame, keys: Sequence[str], values: Sequence[str]) -> pd.DataFrame:
    """Dwelling-weighted pooling of per-city rows (``paper4_develop.write_development_report``)."""
    weighted = rows.assign(**{value: rows[value] * rows["dwellings"] for value in values})
    pooled = weighted.groupby(list(keys)).agg(**{value: (value, "sum") for value in values},
                                              dwellings=("dwellings", "sum")).reset_index()
    for value in values:
        pooled[value] = pooled[value] / pooled["dwellings"]
    return pooled


def development_net(pooled: pd.DataFrame, target: str, family: str, scheme: str = "T") -> float:
    block = pooled.loc[pooled["target"].eq(target) & pooled["family"].eq(family) & pooled["scheme"].eq(scheme)].set_index("arm")
    return float(block.loc["P_0", "MAE"] - block.loc["G", "MAE"])


def report_table(report: str, heading: str) -> list[list[str]]:
    """The rows of a Markdown table under ``heading`` in the development report."""
    lines = report.splitlines()
    start = next(number for number, line in enumerate(lines) if line.startswith("## ") and heading in line)
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("| ") and not line.startswith("| ---"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows[1:]


def composition(features: pd.DataFrame, scheme: str, order: Sequence[str]) -> pd.DataFrame:
    """Each modelled segment's share of its city's final fitting rows, and the remainder outside modelled segments."""
    labels = features.drop_duplicates(["city", "scheme", "segment"])
    block = labels.loc[labels["scheme"].eq(scheme)]
    unknown = set(block["segment"]) - set(order)
    if unknown:
        raise ValueError(f"unexpected {scheme} segments: {sorted(unknown)}")
    wide = block.pivot(index="city", columns="segment", values="share").reindex(index=list(CITY_ORDER), columns=list(order))
    wide = wide.fillna(0.0)
    wide["outside"] = 1.0 - wide.sum(axis=1)
    if (wide["outside"] < -1e-9).any():
        raise ValueError(f"{scheme} shares exceed one")
    wide["outside"] = wide["outside"].clip(lower=0.0)
    return wide


def roc_points(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    false_positive, true_positive, _ = roc_curve(frame["helps"].to_numpy(), frame["score"].to_numpy())
    return false_positive, true_positive, float(auc(false_positive, true_positive))


def repel(values: Sequence[float], gap: float) -> list[float]:
    """Label positions at least ``gap`` apart, as close to ``values`` as an ordered sweep allows."""
    order = np.argsort(values)
    placed = np.asarray(values, dtype=float)[order].copy()
    for number in range(1, len(placed)):
        placed[number] = max(placed[number], placed[number - 1] + gap)
    shift = (np.asarray(values, dtype=float)[order] - placed).mean()
    placed = placed + shift
    for number in range(1, len(placed)):
        placed[number] = max(placed[number], placed[number - 1] + gap)
    result = np.empty_like(placed)
    result[order] = placed
    return result.tolist()


def minus(text: str) -> str:
    return text.replace("-", "−")


def signed(value: float, digits: int = 3) -> str:
    return minus(f"{value:+.{digits}f}")


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def new_figure(height_mm: float):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4))


def axes_mm(fig, left: float, bottom: float, width: float, height: float):
    w, h = fig.get_size_inches() * 25.4
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def text_mm(fig, x: float, y: float, text: str, **kwargs):
    w, h = fig.get_size_inches() * 25.4
    return fig.text(x / w, y / h, text, **kwargs)


def panel(fig, x: float, y: float, letter: str, title: str = "") -> None:
    text_mm(fig, x, y, letter, fontsize=10, fontweight="bold", va="baseline")
    if title:
        text_mm(fig, x + 4.2, y, title, fontsize=8, va="baseline")


def zero_line(axis, orientation: str = "v") -> None:
    if orientation == "v":
        axis.axvline(0, color=AXIS, lw=0.7, zorder=1)
    else:
        axis.axhline(0, color=AXIS, lw=0.7, zorder=1)


def delta_band(axis, orientation: str = "v") -> None:
    if orientation == "v":
        axis.axvspan(-DELTA, DELTA, color=BAND, lw=0, zorder=0)
    else:
        axis.axhspan(-DELTA, DELTA, color=BAND, lw=0, zorder=0)


def grid(axis, which: str = "x") -> None:
    axis.grid(axis=which, color=GRID, lw=0.5, zorder=0)
    axis.set_axisbelow(True)


def family_marker(axis, x, y, family: str, size: float = 26, **kwargs) -> None:
    axis.scatter(x, y, s=size, marker=MARKERS[family], color=MODEL_COLORS[family], edgecolor=EDGE,
                 linewidths=0.6, zorder=kwargs.pop("zorder", 4), **kwargs)


def export(fig, destination: Path) -> dict[str, Any]:
    """PDF (TrueType fonts), SVG (editable text) and 300 dpi PNG, with the companion figures' checks."""
    import fitz

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.width and bounds.height and (bounds.x0 < -0.5 or bounds.y0 < -0.5
                                               or bounds.x1 > fig.bbox.width + 0.5 or bounds.y1 > fig.bbox.height + 0.5):
            outside.append(text.get_text())
    if outside:
        raise ValueError(f"text outside the figure: {outside}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(destination.with_suffix(f".{extension}"), dpi=300)
    with fitz.open(destination.with_suffix(".pdf")) as document:
        page = document[0]
        size = [float(page.rect.width) * 25.4 / 72, float(page.rect.height) * 25.4 / 72]
        np.testing.assert_allclose(size, fig.get_size_inches() * 25.4, atol=0.001)
        fonts = page.get_fonts(full=True)
        if any(font[2] == "Type3" for font in fonts) or not all(document.extract_font(font[0])[3] for font in fonts):
            raise ValueError(f"{destination.name}: fonts must be embedded TrueType")
        if page.get_images():
            raise ValueError(f"{destination.name}: quantitative graphics must stay vector")
        pdf_text = page.get_text()
    if "<text" not in destination.with_suffix(".svg").read_text(encoding="utf-8"):
        raise ValueError(f"{destination.name}: the SVG lost its editable text")
    plt.close(fig)
    return {"dimensions_mm": [round(value, 3) for value in size], "text_inside": True, "embedded_truetype_fonts": True,
            "vector_artwork": True, "editable_svg_text": True, "pdf_text_characters": len(pdf_text)}


# ---------------------------------------------------------------------------
# Figure 2: housing stocks and segments
# ---------------------------------------------------------------------------


def figure2(features: pd.DataFrame, sets: pd.DataFrame, development_read: Mapping[str, Any]):
    t_shares = composition(features, "T", T_ORDER)
    a_shares = composition(features, "A", A_ORDER)
    labels = features.drop_duplicates(["city", "scheme", "segment"])
    development = {city: int(value["rows"]) for city, value in development_read["cities"].items()}
    confirmation = sets.set_index("city")["dwellings"].astype(int).to_dict()
    names = [city.split("_", 1)[1] for city in CITY_ORDER]
    fig = new_figure(122)
    plotted: list[dict[str, Any]] = []

    ax = axes_mm(fig, 24, 70, 54, 38)
    y = np.arange(len(CITY_ORDER))[::-1]
    for row, city in zip(y, CITY_ORDER):
        start = 0.0
        for segment in [*T_ORDER, "outside"]:
            value = float(t_shares.loc[city, segment])
            if value <= 0:
                continue
            color = OUTSIDE if segment == "outside" else TYPE_COLORS[segment]
            ax.barh(row, value, left=start, height=0.62, color=color, edgecolor="white", linewidth=0.8, zorder=2)
            if value >= 0.09:
                ax.text(start + value / 2, row, f"{100 * value:.0f}", ha="center", va="center", fontsize=6.3,
                        color="#0b0b0b" if segment in ("Bungalow", "outside", "Maisonette") else "white", zorder=3)
            plotted.append({"panel": "a", "city": city, "segment": segment, "share": value})
            start += value
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(CITY_ORDER) - 0.4)
    ax.set_yticks(y, names)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share of final fitting rows (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [Patch(facecolor=TYPE_COLORS[s], edgecolor="none", label=s) for s in T_ORDER]
    handles.append(Patch(facecolor=OUTSIDE, edgecolor="none", label="Not modelled"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(24 / WIDTH_MM, 108.5 / 122), ncol=5, frameon=False,
               handlelength=0.9, handletextpad=0.35, columnspacing=0.75, fontsize=6.6)
    panel(fig, 2, 116, "a", "Property type")

    ax = axes_mm(fig, 102, 70, 56, 38)
    norm = mpl.colors.Normalize(vmin=0.0, vmax=0.4)
    for row, city in zip(y, CITY_ORDER):
        for column, segment in enumerate(A_ORDER):
            value = float(a_shares.loc[city, segment])
            modelled = bool(((labels["city"] == city) & (labels["scheme"] == "A") & (labels["segment"] == segment)).any())
            color = SEQUENTIAL(norm(value)) if modelled else MISSING
            ax.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=0.8))
            label = f"{100 * value:.0f}" if modelled else "–"
            ax.text(column, row, label, ha="center", va="center", fontsize=6.3,
                    color="white" if modelled and value > 0.24 else INK)
            plotted.append({"panel": "b", "city": city, "segment": segment, "share": value if modelled else np.nan})
    ax.set_xlim(-0.5, len(A_ORDER) - 0.5)
    ax.set_ylim(-0.5, len(CITY_ORDER) - 0.5)
    ax.set_xticks(range(len(A_ORDER)), [A_SHORT[s] for s in A_ORDER], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(y, names)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel(fig, 82, 116, "b", "Construction period (% of final fitting rows)")
    text_mm(fig, 102, 109.8, "– not a modelled segment", fontsize=6.3, color=SOFT)

    ax = axes_mm(fig, 24, 12, 54, 38)
    for row, scheme in enumerate(SCHEME_GRANULARITY):
        shares = labels.loc[labels["scheme"].eq(scheme)].sort_values(["city", "segment"])
        values = shares["share"].to_numpy(dtype=float)
        jitter = ((np.arange(len(values)) % 5) - 2) * 0.09
        small = values < 0.15
        ax.scatter(values[~small], row + jitter[~small], s=11, color="#AEB6BF", edgecolor="white", linewidths=0.4, zorder=3)
        ax.scatter(values[small], row + jitter[small], s=11, color=INK, edgecolor="white", linewidths=0.4, zorder=3)
        for (_, item), value in zip(shares.iterrows(), values):
            plotted.append({"panel": "c", "city": item["city"], "scheme": scheme, "segment": item["segment"], "share": value})
        ax.text(1.02, row, f"{len(values)}", fontsize=6.5, va="center", color=SOFT, transform=ax.get_yaxis_transform())
    ax.axvline(0.15, color=INK, lw=0.7, zorder=2)
    ax.text(0.15, len(SCHEME_GRANULARITY) - 0.35, " 15%", fontsize=6.5, va="bottom", color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.015, 1.15)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_ylim(-0.6, len(SCHEME_GRANULARITY) - 0.4)
    ax.set_yticks(range(len(SCHEME_GRANULARITY)), ["F, age format", "T, property type", "A, period", "TA, type × period"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Segment share of final fitting rows (%)")
    grid(ax, "x")
    text_mm(fig, 79.5, 51.5, "segments", fontsize=6.3, color=SOFT, ha="center")
    panel(fig, 2, 56, "c", "Segment sizes, six authorities (dark: under 15%)")

    ax = axes_mm(fig, 102, 12, 50, 38)
    height = 0.34
    for row, city in zip(y, CITY_ORDER):
        dev, conf = development[city], confirmation[city]
        ax.barh(row + height / 2 + 0.02, dev, height=height, color=ROLE_COLORS["development"], zorder=2)
        hatch = "////" if city == WESTMINSTER else None
        ax.barh(row - height / 2 - 0.02, conf, height=height, color=ROLE_COLORS["confirmation"], hatch=hatch,
                edgecolor="white" if hatch else None, linewidth=0, zorder=2)
        ax.text(dev + 1500, row + height / 2 + 0.02, f"{dev / 1000:.1f}k", va="center", fontsize=6.2, color=SOFT)
        note = ", test partition, previously read" if city == WESTMINSTER else ""
        ax.text(conf + 1500, row - height / 2 - 0.02, f"{conf / 1000:.1f}k{note}", va="center", fontsize=6.2, color=SOFT)
        plotted.append({"panel": "d", "city": city, "role": "development pool", "dwellings": dev})
        plotted.append({"panel": "d", "city": city, "role": "confirmation set", "dwellings": conf})
    ax.set_xlim(0, 105000)
    ax.set_ylim(-0.6, len(CITY_ORDER) - 0.4)
    ax.set_xticks([0, 25000, 50000, 75000, 100000], ["0", "25", "50", "75", "100"])
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Dwellings (thousands)")
    handles = [Patch(facecolor=ROLE_COLORS["development"], label="Development pool"),
               Patch(facecolor=ROLE_COLORS["confirmation"], label="Confirmation set")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(100 / WIDTH_MM, 50.2 / 122), ncol=2, frameon=False,
               handlelength=0.9, handletextpad=0.35, columnspacing=0.8, fontsize=6.3)
    panel(fig, 82, 56, "d", "Dwellings per role")
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Figure 3: net difference by family
# ---------------------------------------------------------------------------


def figure3(terms: pd.DataFrame, cells: pd.DataFrame):
    fig = new_figure(80)
    plotted: list[dict[str, Any]] = []
    rows = np.arange(len(FAMILY_ORDER))[::-1].astype(float)
    for k, target in enumerate(("SAP", "EI")):
        left = 31 + k * 64
        ax = axes_mm(fig, left, 20, 58, 47)
        delta_band(ax)
        zero_line(ax)
        for row, family in zip(rows, FAMILY_ORDER):
            estimate, low, high = term(terms, "five_city", target, family, "T", "P_0 - G")
            nets = [city_net(cells, city, target, family) for city in FIVE]
            pooled = sum(value * count for value, count in nets) / sum(count for _, count in nets)
            if abs(pooled - estimate) > TOLERANCE:
                raise ValueError(f"{target} {family}: per-city nets do not pool to the stored estimate")
            ax.plot([low, high], [row + 0.12, row + 0.12], color=INK, lw=1.1, solid_capstyle="butt", zorder=3)
            family_marker(ax, [estimate], [row + 0.12], family, size=30)
            ax.scatter([value for value, _ in nets], [row - 0.2] * len(nets), s=9, marker="o",
                       color=MODEL_COLORS[family], edgecolor=EDGE, linewidths=0.4, zorder=3)
            westminster, _ = city_net(cells, WESTMINSTER, target, family)
            ax.scatter([westminster], [row - 0.2], s=14, marker="o", facecolor="white", edgecolor=EDGE, linewidths=0.8,
                       zorder=4)
            plotted.append({"target": target, "family": family, "kind": "five-city estimate", "value": estimate,
                            "low": low, "high": high})
            plotted += [{"target": target, "family": family, "kind": city, "value": value} for city, (value, _) in zip(FIVE, nets)]
            plotted.append({"target": target, "family": family, "kind": WESTMINSTER + " (previously read)", "value": westminster})
        ax.set_xlim(-0.2, 0.16)
        ax.set_ylim(-0.6, len(FAMILY_ORDER) - 0.45)
        ax.set_xticks([-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15])
        ax.set_xticklabels([minus(f"{t:g}") for t in [-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15]])
        ax.set_yticks(rows, [MODEL_LABELS[f] + (" (secondary)" if f == "lightgbm" else "") for f in FAMILY_ORDER]
                      if k == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        panel(fig, left - (29 if k == 0 else 4), 72, "ab"[k], f"{target}, scheme T (property type)")
    text_mm(fig, 92.5, 9.5, "Separate minus stock-wide model, MAE (score points)", ha="center", fontsize=7.5)
    text_mm(fig, 31, 4.2, "← separate models more accurate", fontsize=6.6, color=SOFT)
    text_mm(fig, 153, 4.2, "stock-wide model more accurate →", fontsize=6.6, color=SOFT, ha="right")
    handles = [Line2D([0], [0], color=INK, lw=1.1, marker="o", markersize=5, markerfacecolor=MUTED, markeredgecolor=EDGE,
                      label="Five-city estimate, 95% interval"),
               Line2D([0], [0], lw=0, marker="o", markersize=3.2, markerfacecolor=MUTED, markeredgecolor=EDGE,
                      label="Each external authority"),
               Line2D([0], [0], lw=0, marker="o", markersize=3.8, markerfacecolor="white", markeredgecolor=EDGE,
                      label="Westminster test, previously read"),
               Patch(facecolor=BAND, edgecolor="none", label="±0.05, smallest effect of interest")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.0, fontsize=6.6)
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Figure 4: mechanism
# ---------------------------------------------------------------------------

TERMS: tuple[tuple[str, str], ...] = (("tuning", "tuning"), ("quantity", "quantity"), ("specialisation", "specialisation"),
                                      ("net", "P_0 - G"))


def figure4(terms: pd.DataFrame, x1: pd.DataFrame, development_pooled: pd.DataFrame, report: str):
    fig = new_figure(166)
    plotted: list[dict[str, Any]] = []
    offsets = {"tuning": 0.27, "quantity": 0.09, "specialisation": -0.09, "net": -0.27}
    rows = np.arange(len(FAMILY_ORDER))[::-1].astype(float)
    for k, target in enumerate(("SAP", "EI")):
        left = 31 + k * 64
        ax = axes_mm(fig, left, 112, 58, 40)
        zero_line(ax)
        for row, family in zip(rows, FAMILY_ORDER):
            values = {name: term(terms, "five_city", target, family, "T", stored) for name, stored in TERMS}
            identity = values["tuning"][0] + values["quantity"][0] + values["specialisation"][0] - values["net"][0]
            if abs(identity) > 1e-9:
                raise ValueError(f"{target} {family}: the stored terms do not add to the net difference")
            for name, (estimate, low, high) in values.items():
                y = row + offsets[name]
                ax.plot([low, high], [y, y], color=TERM_COLORS[name], lw=1.0, zorder=3)
                ax.scatter([estimate], [y], s=16, marker="D" if name == "net" else "o", color=TERM_COLORS[name],
                           edgecolor="white", linewidths=0.4, zorder=4)
                plotted.append({"panel": "a", "target": target, "family": family, "term": name, "estimate": estimate,
                                "low": low, "high": high})
        ax.set_xlim(-0.3, 0.3)
        ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
        ax.set_xticklabels([minus(f"{t:g}") for t in [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3]])
        ax.set_ylim(-0.55, len(FAMILY_ORDER) - 0.45)
        ax.set_yticks(rows, [MODEL_LABELS[f] for f in FAMILY_ORDER] if k == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        ax.set_xlabel("MAE difference (score points)")
        panel(fig, left - (29 if k == 0 else 4), 157, "a" if k == 0 else "", f"{target}, scheme T, five-city pool")
    handles = [Line2D([0], [0], color=TERM_COLORS[name], lw=1.0, marker="D" if name == "net" else "o", markersize=4,
                      markeredgecolor="white", label=label)
               for name, label in (("tuning", "Tuning: $P_1 - G$"), ("quantity", "Quantity: $N - P_1$"),
                                   ("specialisation", "Specialisation: $P_0 - N$"), ("net", "Net: $P_0 - G$"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.2, fontsize=6.8)

    width, gap, left0 = 23.5, 3.2, 20
    shared = []
    for family in FAMILY_ORDER:
        for scheme in SCHEME_GRANULARITY:
            for name in ("specialisation", "quantity", "net"):
                shared += list(term(terms, "five_city", "SAP", family, scheme, dict(TERMS)[name])[1:])
    low, high = min(shared), max(shared)
    for k, family in enumerate(FAMILY_ORDER):
        left = left0 + k * (width + gap)
        ax = axes_mm(fig, left, 60, width, 32)
        zero_line(ax, "h")
        for position, scheme in enumerate(SCHEME_GRANULARITY):
            for name, offset in (("specialisation", -0.22), ("quantity", 0.0), ("net", 0.22)):
                estimate, lo, hi = term(terms, "five_city", "SAP", family, scheme, dict(TERMS)[name])
                ax.plot([position + offset] * 2, [lo, hi], color=TERM_COLORS[name], lw=1.0, zorder=3)
                ax.scatter([position + offset], [estimate], s=12, marker="D" if name == "net" else "o",
                           color=TERM_COLORS[name], edgecolor="white", linewidths=0.4, zorder=4)
                plotted.append({"panel": "b", "target": "SAP", "family": family, "scheme": scheme, "term": name,
                                "estimate": estimate, "low": lo, "high": hi})
        ax.set_xlim(-0.6, len(SCHEME_GRANULARITY) - 0.4)
        ax.set_ylim(low - 0.04, high + 0.04)
        ax.set_xticks(range(len(SCHEME_GRANULARITY)), SCHEME_GRANULARITY)
        ax.set_title(MODEL_LABELS[family], fontsize=7.5, pad=3)
        grid(ax, "y")
        if k == 0:
            ax.set_ylabel("MAE difference\n(score points)", fontsize=7)
        else:
            ax.set_yticklabels([])
    panel(fig, 2, 100, "b", "SAP, five-city pool; schemes ordered by segments per authority: F (2), T (2–4), "
                            "A (4–6), TA (5–11)")

    x1_pooled = weighted_net(x1, ["target", "family", "level"], ["net"])
    stored = {(row[0], row[1], float(row[2])): float(row[3].replace("+", "")) for row in report_table(report, "X1, data size")}
    for row in x1_pooled.itertuples():
        if abs(round(row.net, 3) - stored[(row.target, row.family, float(row.level))]) > 5e-4 + 1e-12:
            raise ValueError(f"X1 pooling does not reproduce the development report ({row.target}, {row.family}, {row.level})")
    levels = [0.125, 0.25, 0.5, 1.0]
    for k, target in enumerate(("SAP", "EI")):
        left = 31 + k * 74
        ax = axes_mm(fig, left, 10, 38, 32)
        zero_line(ax, "h")
        ends, names = [], []
        for family in PRIMARY:
            block = x1_pooled.loc[x1_pooled["target"].eq(target) & x1_pooled["family"].eq(family)].sort_values("level")
            values = [*block["net"].tolist(), development_net(development_pooled, target, family)]
            ax.plot(levels, values, color=MODEL_COLORS[family], lw=1.1, zorder=3)
            family_marker(ax, levels, values, family, size=16)
            ends.append(values[-1])
            names.append(MODEL_LABELS[family])
            plotted += [{"panel": "c", "target": target, "family": family, "share_of_fitting_rows": level, "net": value,
                         "source": "explore/x1_data_size.csv" if level < 1 else "develop/pooled_modelled.csv"}
                        for level, value in zip(levels, values)]
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.11, 1.12)
        ax.set_xticks(levels, ["1/8", "1/4", "1/2", "all"])
        ax.minorticks_off()
        span = ax.get_ylim()
        for value, label in zip(repel(ends, (span[1] - span[0]) * 0.105), names):
            ax.text(1.2, value, label, fontsize=6.4, va="center", color=INK, clip_on=False)
        grid(ax, "y")
        ax.set_xlabel("Share of fitting rows")
        if k == 0:
            ax.set_ylabel("Separate minus stock-wide,\nMAE (score points)", fontsize=7)
        panel(fig, left - (29 if k == 0 else 14), 50.5, "c" if k == 0 else "",
              f"{target}, scheme T. Exploratory (development data)")
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Figure 5: partial pooling
# ---------------------------------------------------------------------------

GRIDS: dict[str, tuple[float, ...]] = {"T": (0.0, 0.1, 0.25, 0.5, 1.0), "A": (0.0, 0.25, 1.0)}
W_LEVELS: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0)


def _w_term(w: float) -> str:
    return "P_" + format(w, "g") + " - G"


def figure5(terms: pd.DataFrame, h5: pd.DataFrame, hypotheses: Mapping[str, Any], *, target: str = "SAP"):
    block_name = "primary" if target == "SAP" else "secondary_EI"
    fig = new_figure(160)
    plotted: list[dict[str, Any]] = []
    width, gap, left0 = 24.5, 3.0, 19
    for row_number, scheme in enumerate(("T", "A")):
        grid_w = GRIDS[scheme]
        bottom = 116 if scheme == "T" else 70
        values_all = []
        for family in FAMILY_ORDER:
            for name in [*(_w_term(w) for w in grid_w), "P_w* - G"]:
                values_all += list(term(terms, "five_city", target, family, scheme, name)[1:])
        low, high = min(values_all), max(values_all)
        for k, family in enumerate(FAMILY_ORDER):
            left = left0 + k * (width + gap)
            ax = axes_mm(fig, left, bottom, width, 30)
            delta_band(ax, "h")
            zero_line(ax, "h")
            positions = list(range(len(grid_w)))
            estimates = []
            for position, w in zip(positions, grid_w):
                estimate, lo, hi = term(terms, "five_city", target, family, scheme, _w_term(w))
                ax.plot([position] * 2, [lo, hi], color=INK, lw=0.8, zorder=3)
                estimates.append(estimate)
                plotted.append({"panel": "ab"[row_number], "scheme": scheme, "family": family, "w": w,
                                "estimate": estimate, "low": lo, "high": hi})
            ax.plot(positions, estimates, color=MODEL_COLORS[family], lw=1.0, zorder=3)
            family_marker(ax, positions, estimates, family, size=14)
            star = len(grid_w) + 0.45
            estimate, lo, hi = term(terms, "five_city", target, family, scheme, "P_w* - G")
            ax.axvline(len(grid_w) - 0.28, color=GRID, lw=0.8, zorder=1)
            ax.plot([star] * 2, [lo, hi], color=INK, lw=0.8, zorder=3)
            ax.scatter([star], [estimate], s=24, marker="*", color=INK, zorder=4)
            plotted.append({"panel": "ab"[row_number], "scheme": scheme, "family": family, "w": "w*", "estimate": estimate,
                            "low": lo, "high": hi})
            ax.set_xlim(-0.5, star + 0.6)
            ax.set_ylim(low - 0.02, high + 0.02)
            ax.set_xticks([*positions, star], [*(format(w, "g").replace("0.", ".") for w in grid_w), "w*"],
                          fontsize=6.2)
            ax.set_title(MODEL_LABELS[family], fontsize=7.5, pad=3)
            grid(ax, "y")
            if k == 0:
                ax.set_ylabel(f"$P_w - G$, {target}\n(score points)", fontsize=7)
            else:
                ax.set_yticklabels([])
        title = ("Scheme T (property type), five-city pool; w* is the per-segment weight fixed before confirmation"
                 if scheme == "T" else "Scheme A (construction period), five-city pool")
        panel(fig, 2, bottom + 38.5, "ab"[row_number], title)
    text_mm(fig, 92, 61, "Weight $w$ on other segments' dwellings (0: separate model; 1: all dwellings, tuned on the segment)",
            fontsize=6.6, color=SOFT, ha="center")

    width, gap = 31.0, 4.0
    block = h5.loc[h5["target"].eq(target)]
    stored = hypotheses[block_name]["H5"]["families"]
    for k, family in enumerate(PRIMARY):
        left = left0 + k * (width + gap)
        ax = axes_mm(fig, left, 12, width, 30)
        cells = block.loc[block["family"].eq(family)].sort_values(["scheme", "city", "segment"])
        if cells["n_s"].min() <= 700 or cells["n_s"].max() >= 70000:
            raise ValueError("an H5 cell falls outside the plotted size range")
        rho = float(spearmanr(cells["w_star"], cells["log_n_s"]).correlation)
        if abs(rho - float(stored[family]["spearman"])) > TOLERANCE:
            raise ValueError(f"H5 {family}: the stored w* table does not reproduce the stored correlation")
        level = cells["w_star"].map({w: n for n, w in enumerate(W_LEVELS)}).to_numpy(dtype=float)
        rank = cells.groupby("w_star").cumcount().to_numpy()
        jitter = ((rank % 5) - 2) * 0.08
        for scheme, marker in (("T", "o"), ("A", "^")):
            mask = cells["scheme"].eq(scheme).to_numpy()
            ax.scatter(cells.loc[mask, "n_s"], level[mask] + jitter[mask], s=12, marker=marker, color=MODEL_COLORS[family],
                       edgecolor=EDGE, linewidths=0.4, zorder=3)
        plotted += [{"panel": "c", "family": family, "city": item.city, "scheme": item.scheme, "segment": item.segment,
                     "n_s": item.n_s, "w_star": item.w_star} for item in cells.itertuples()]
        ax.set_xscale("log")
        ax.set_xlim(700, 70000)
        ax.set_xticks([1000, 3000, 10000, 30000], ["1k", "3k", "10k", "30k"])
        ax.minorticks_off()
        ax.set_ylim(-0.5, len(W_LEVELS) - 0.5)
        ax.set_yticks(range(len(W_LEVELS)), [format(w, "g") for w in W_LEVELS] if k == 0 else [""] * len(W_LEVELS))
        grid(ax, "y")
        verdict = "met" if stored[family]["met"] else "not met"
        upper = minus(format(float(stored[family]["upper_97_5"]), ".2f"))
        ax.set_title(f"{MODEL_LABELS[family]}, {verdict}\nρ {minus(f'{rho:.2f}')} (97.5th pct {upper})",
                     fontsize=6.6, pad=3, linespacing=1.25)
        if k == 0:
            ax.set_ylabel("Weight w* chosen\non development data", fontsize=6.6)
    text_mm(fig, 92, 3.0, "Fitting rows of the segment, $n_s$ (log scale)", ha="center", fontsize=7)
    handles = [Line2D([0], [0], lw=0, marker="o", markersize=4, markerfacecolor=MUTED, markeredgecolor=EDGE,
                      label="T segment"),
               Line2D([0], [0], lw=0, marker="^", markersize=4, markerfacecolor=MUTED, markeredgecolor=EDGE,
                      label="A segment")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 53.2 / 160), ncol=2, frameon=False,
               handlelength=0.8, handletextpad=0.3, columnspacing=0.8, fontsize=6.5)
    panel(fig, 2, 55, "c", f"H5: borrowing weight against segment size, {target} (51 development cells per family)")
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Figure 6: where separate models help
# ---------------------------------------------------------------------------


def figure6(segments: pd.DataFrame, h6: pd.DataFrame, hypotheses: Mapping[str, Any], *, target: str = "SAP"):
    fig = new_figure(142)
    plotted: list[dict[str, Any]] = []
    rows = [("T", segment) for segment in T_ORDER] + [("A", segment) for segment in A_ORDER]
    block = segments.loc[segments["target"].eq(target) & segments["scheme"].isin(["T", "A"])]
    lookup = block.set_index(["city", "scheme", "segment", "family"])
    clip = 0.5
    norm = TwoSlopeNorm(vmin=-clip, vcenter=0.0, vmax=clip)
    cell, group_gap, left, top = 4.05, 1.2, 27.0, 117.0
    ax = axes_mm(fig, left, top - len(rows) * cell, len(CITY_ORDER) * (5 * cell + group_gap) - group_gap, len(rows) * cell)
    ax.set_xlim(0, len(CITY_ORDER) * (5 * cell + group_gap) - group_gap)
    ax.set_ylim(0, len(rows) * cell)
    ax.axis("off")
    for city_number, city in enumerate(CITY_ORDER):
        x0 = city_number * (5 * cell + group_gap)
        ax.text(x0 + 2.5 * cell, len(rows) * cell + 6.4, city.split("_", 1)[1], ha="center", va="bottom", fontsize=7,
                clip_on=False)
        for family_number, family in enumerate(FAMILY_ORDER):
            ax.text(x0 + (family_number + 0.5) * cell, len(rows) * cell + 0.7, SHORT[family], ha="center", va="bottom",
                    fontsize=5.6, color=SOFT, clip_on=False)
            for row_number, (scheme, segment) in enumerate(rows):
                y0 = (len(rows) - 1 - row_number) * cell
                key = (city, scheme, segment, family)
                if key in lookup.index:
                    value = float(lookup.loc[key, "net"])
                    share = float(lookup.loc[key, "share"])
                    ax.add_patch(Rectangle((x0 + family_number * cell, y0), cell, cell,
                                           facecolor=DIVERGING(norm(float(np.clip(value, -clip, clip)))),
                                           edgecolor="white", linewidth=0.6))
                    if share < 0.15:
                        ax.scatter([x0 + (family_number + 0.5) * cell], [y0 + 0.5 * cell], s=2.2, color=INK, zorder=3,
                                   linewidths=0)
                    plotted.append({"panel": "a", "city": city, "scheme": scheme, "segment": segment, "family": family,
                                    "net": value, "share": share, "clipped": abs(value) > clip})
                else:
                    ax.add_patch(Rectangle((x0 + family_number * cell, y0), cell, cell, facecolor="white",
                                           edgecolor="white", linewidth=0.6))
                    ax.text(x0 + (family_number + 0.5) * cell, y0 + 0.5 * cell, "–", ha="center", va="center",
                            fontsize=6, color=MUTED)
    for row_number, (scheme, segment) in enumerate(rows):
        y0 = (len(rows) - 1 - row_number) * cell
        ax.text(-1.0, y0 + cell / 2, segment, ha="right", va="center", fontsize=6.6, clip_on=False)
    ax.plot([-20.5, -20.5], [len(A_ORDER) * cell + 0.6, len(rows) * cell - 0.6], color=AXIS, lw=0.7, clip_on=False)
    ax.plot([-20.5, -20.5], [0.6, len(A_ORDER) * cell - 0.6], color=AXIS, lw=0.7, clip_on=False)
    ax.text(-22.6, (len(A_ORDER) + len(T_ORDER) / 2) * cell, "Type", rotation=90, ha="center", va="center", fontsize=6.6,
            color=SOFT, clip_on=False)
    ax.text(-22.6, len(A_ORDER) * cell / 2, "Period", rotation=90, ha="center", va="center", fontsize=6.6, color=SOFT,
            clip_on=False)
    bottom = top - len(rows) * cell
    cax = axes_mm(fig, 100, bottom - 7.5, 52, 2.2)
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, orientation="horizontal", extend="both")
    bar.solids.set_rasterized(False)
    bar.set_ticks([-0.5, -0.25, 0, 0.25, 0.5])
    bar.set_ticklabels([minus(f"{t:g}") for t in [-0.5, -0.25, 0, 0.25, 0.5]])
    bar.ax.tick_params(labelsize=6.3, length=2)
    bar.outline.set_linewidth(0.4)
    text_mm(fig, 97, bottom - 6.4, "Separate minus stock-wide model, MAE (score points; clipped at ±0.5)", ha="right",
            va="center", fontsize=6.4)
    text_mm(fig, 27, 132.3,
            "Columns per authority: Ri Ridge, RF Random Forest, XG XGBoost, CB CatBoost, LG LightGBM",
            va="center", fontsize=6.2, color=SOFT)
    text_mm(fig, 27, 128.8,
            "Dot: segment under 15% of fitting rows. –: not a modelled segment. Westminster: test partition, previously read",
            va="center", fontsize=6.2, color=SOFT)
    panel(fig, 2, 137, "a", f"Segment cells, {target}: blue where the separate model is more accurate")

    ax = axes_mm(fig, 20, 11, 40, 40)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.7, zorder=1)
    for curve, color, style, block_name in (("SAP", "#202B36", "-", "primary"), ("EI", "#596775", "--", "secondary_EI")):
        frame = h6.loc[h6["target"].eq(curve)]
        false_positive, true_positive, area = roc_points(frame)
        stored = hypotheses[block_name]["H6"]
        if abs(area - float(stored["auc"])) > TOLERANCE or len(frame) != int(stored["cells"]):
            raise ValueError(f"H6 {curve}: the cell table does not reproduce the stored AUC")
        ax.step(false_positive, true_positive, where="post", color=color, linestyle=style, lw=1.2, zorder=3)
        plotted += [{"panel": "b", "target": curve, "false_positive_rate": a, "true_positive_rate": b}
                    for a, b in zip(false_positive, true_positive)]
        text = f"{curve}: AUC {stored['auc']:.3f}\n2.5th pct {stored['low_2_5']:.3f}"
        ax.text(0.97, 0.05 if curve == "SAP" else 0.27, text, ha="right", va="bottom", fontsize=6.4, color=color,
                transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    panel(fig, 2, 58, "b", "Rule fixed before testing, 392 confirmation cells")

    ax = axes_mm(fig, 82, 11, 74, 40)
    frame = h6.loc[h6["target"].eq(target)]
    zero_line(ax, "h")
    for family in PRIMARY:
        part = frame.loc[frame["family"].eq(family)]
        family_marker(ax, part["score"], part["net"], family, size=10, alpha=0.9)
        plotted += [{"panel": "c", "family": family, "city": item.city, "scheme": item.scheme, "segment": item.segment,
                     "score": item.score, "net": item.net} for item in part.itertuples()]
    ax.set_xlim(0, 1)
    ax.set_xlabel("Rule score (probability that the separate model helps)")
    ax.set_ylabel("Separate minus stock-wide,\nMAE (score points)", fontsize=7)
    grid(ax, "y")
    if target != "SAP":  # the approved SAP figure keeps matplotlib's automatic ticks
        low, high = ax.get_ylim()
        ax.set_yticks([tick for tick in np.arange(-2.0, 2.01, 0.5) if low <= tick <= high])
    handles = [Line2D([0], [0], lw=0, marker=MARKERS[f], markersize=4, markerfacecolor=MODEL_COLORS[f],
                      markeredgecolor=EDGE, label=MODEL_LABELS[f]) for f in PRIMARY]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(80 / WIDTH_MM, 51.2 / 142), ncol=4, frameon=False,
               fontsize=6.3, handletextpad=0.3, columnspacing=0.9)
    panel(fig, 70, 58, "c", f"Score against the cell's net difference, {target}")
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Figure 7: beyond property type
# ---------------------------------------------------------------------------


def figure7(small: pd.DataFrame, x2: pd.DataFrame, x3: pd.DataFrame, development_pooled: pd.DataFrame, report: str):
    fig = new_figure(118)
    plotted: list[dict[str, Any]] = []
    rows = np.arange(len(FAMILY_ORDER))[::-1].astype(float)
    columns = [("T", "SAP"), ("T", "EI"), ("A", "SAP"), ("A", "EI")]
    block = small.loc[small["pool"].eq("five_city")]
    width, gap, left0 = 29, 3.5, 27
    for k, (scheme, target) in enumerate(columns):
        left = left0 + k * (width + gap)
        ax = axes_mm(fig, left, 72, width, 28)
        zero_line(ax)
        part = block.loc[block["scheme"].eq(scheme) & block["target"].eq(target)].set_index("family")
        for row, family in zip(rows, FAMILY_ORDER):
            item = part.loc[family]
            ax.plot([item["low"], item["high"]], [row, row], color=INK, lw=0.9, zorder=3)
            family_marker(ax, [item["estimate"]], [row], family, size=18)
            plotted.append({"panel": "a", "scheme": scheme, "target": target, "family": family, "estimate": item["estimate"],
                            "low": item["low"], "high": item["high"], "dwellings": int(item["dwellings"]),
                            "segments": int(item["segments"])})
        first = part.iloc[0]
        ax.set_title(f"{scheme}, {target}\n{int(first['dwellings']):,} dwellings, {int(first['segments'])} segments",
                     fontsize=6.6, pad=3)
        ax.set_xlim(-0.36, 0.36)
        ax.set_xticks([-0.3, 0, 0.3], [minus("-0.3"), "0", "0.3"])
        ax.set_ylim(-0.6, len(FAMILY_ORDER) - 0.4)
        ax.set_yticks(rows, [MODEL_LABELS[f] for f in FAMILY_ORDER] if k == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
    text_mm(fig, left0 + 2 * width + 1.5 * gap, 63.2, "Loss-share model minus stock-wide model, B − G (score points)",
            ha="center", fontsize=7)
    panel(fig, 2, 112, "a", "Registered secondary contrast: segments under 15% of fitting rows, five-city pool")

    x2_pooled = weighted_net(x2, ["target", "family", "scheme"], ["net"])
    stored = {(row[0], row[1], row[2]): float(row[3].replace("+", "")) for row in report_table(report, "X2, learned")}
    for row in x2_pooled.itertuples():
        if abs(round(row.net, 3) - stored[(row.target, row.family, row.scheme)]) > 5e-4 + 1e-12:
            raise ValueError(f"X2 pooling does not reproduce the development report ({row.target}, {row.family}, {row.scheme})")
    for k, target in enumerate(("SAP", "EI")):
        left = 27 + k * 33
        ax = axes_mm(fig, left, 11, 29, 30)
        zero_line(ax)
        for row, family in zip(rows, FAMILY_ORDER):
            development = development_net(development_pooled, target, family)
            k_value = float(x2_pooled.loc[x2_pooled["target"].eq(target) & x2_pooled["family"].eq(family)
                                          & x2_pooled["scheme"].eq("K"), "net"].iloc[0])
            l_value = float(x2_pooled.loc[x2_pooled["target"].eq(target) & x2_pooled["family"].eq(family)
                                          & x2_pooled["scheme"].eq("L"), "net"].iloc[0])
            ax.plot([min(development, k_value, l_value), max(development, k_value, l_value)], [row, row], color=GRID, lw=2.4,
                    zorder=2, solid_capstyle="round")
            ax.scatter([development], [row], s=16, marker="o", facecolor="white", edgecolor=EDGE, linewidths=0.8, zorder=4)
            ax.scatter([k_value], [row], s=16, marker="s", color=MODEL_COLORS[family], edgecolor=EDGE, linewidths=0.5, zorder=4)
            ax.scatter([l_value], [row], s=20, marker="D", color=MODEL_COLORS[family], edgecolor=EDGE, linewidths=0.5,
                       zorder=4)
            plotted += [{"panel": "b", "target": target, "family": family, "scheme": scheme, "net": value}
                        for scheme, value in (("T", development), ("K", k_value), ("L", l_value))]
        ax.set_xlim(-0.52, 0.2)
        ax.set_xticks([-0.4, -0.2, 0, 0.2], [minus("-0.4"), minus("-0.2"), "0", "0.2"])
        ax.set_ylim(-0.6, len(FAMILY_ORDER) - 0.4)
        ax.set_yticks(rows, [MODEL_LABELS[f] for f in FAMILY_ORDER] if k == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(target, fontsize=7.2, pad=3)
        grid(ax, "x")
    handles = [Line2D([0], [0], lw=0, marker="o", markersize=4, markerfacecolor="white", markeredgecolor=EDGE,
                      label="T, property type"),
               Line2D([0], [0], lw=0, marker="s", markersize=4, markerfacecolor=MUTED, markeredgecolor=EDGE,
                      label="K, k-means clusters"),
               Line2D([0], [0], lw=0, marker="D", markersize=4, markerfacecolor=MUTED, markeredgecolor=EDGE,
                      label="L, tree leaves (outcome-defined)")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(25 / WIDTH_MM, 48.6 / 118), ncol=3, frameon=False,
               handlelength=0.8, handletextpad=0.3, columnspacing=0.7, fontsize=6.2)
    text_mm(fig, 57, 2.4, "Separate minus stock-wide, MAE (score points)", ha="center", fontsize=7)
    panel(fig, 2, 55.5, "b", "Learned segments. Exploratory (development data)")

    for k, target in enumerate(("SAP", "EI")):
        left = 110 + k * 25
        ax = axes_mm(fig, left, 11, 21, 30)
        zero_line(ax)
        primary_rows = np.arange(len(PRIMARY))[::-1].astype(float)
        for row, family in zip(primary_rows, PRIMARY):
            part = x3.loc[x3["target"].eq(target) & x3["family"].eq(family)].set_index("city").reindex(list(CITY_ORDER))
            others = part.drop(index=WESTMINSTER)
            ax.scatter(others["own_minus_pooled"], [row] * len(others), s=12, marker=MARKERS[family],
                       color=MODEL_COLORS[family], edgecolor=EDGE, linewidths=0.4, zorder=3)
            ax.scatter([part.loc[WESTMINSTER, "own_minus_pooled"]], [row], s=14, marker=MARKERS[family], facecolor="white",
                       edgecolor=EDGE, linewidths=0.7, zorder=4)
            plotted += [{"panel": "c", "target": target, "family": family, "city": city, "own_minus_pooled": value}
                        for city, value in part["own_minus_pooled"].items()]
        ax.set_xlim(-0.3, 0.4)
        ax.set_xticks([-0.2, 0, 0.2, 0.4], [minus("-0.2"), "0", "0.2", "0.4"])
        ax.set_ylim(-0.6, len(PRIMARY) - 0.4)
        ax.set_yticks(primary_rows, [MODEL_LABELS[f] for f in PRIMARY] if k == 0 else [""] * len(primary_rows))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(target, fontsize=7.2, pad=3)
        grid(ax, "x")
    text_mm(fig, 127, 2.4, "Own-city minus six-city model, MAE (score points)", ha="center", fontsize=7)
    panel(fig, 99, 55.5, "c", "City pooling")
    text_mm(fig, 103.2, 51.4, "Exploratory (development data); open: Westminster", fontsize=6.4, color=SOFT)
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Tables 1 and 2
# ---------------------------------------------------------------------------

ARMS: tuple[tuple[str, str, str, str, str], ...] = (
    ("$G$", "all fitting rows, weight 1", "all development rows", "global model, shared by all schemes", "all"),
    ("$P_0$", "fitting rows in $s$ only", "development rows in $s$", "segment model", "all"),
    ("$P_w$", "all fitting rows; weight 1 in $s$ and $w$ elsewhere", "development rows in $s$", "partial pooling",
     "T: $w \\in \\{0.1, 0.25, 0.5, 1\\}$; A: $w \\in \\{0.25, 1\\}$; TA, F: $w = 1$"),
    ("$N$", "a building-group subset of all fitting rows with as many rows as $s$ has", "development rows in $s$",
     "equal quantity at the stock's composition", "all"),
    ("$B$", "all fitting rows, weighted inversely to the fitting rows of their segment (rows outside modelled segments "
     "forming one segment), normalised to mean 1", "all development rows", "loss share", "T, A"),
    ("$E$", "fitting rows in $s$ only, with preprocessing fitted on all fitting rows", "development rows in $s$",
     "encoding (one-hot families only)", "T"),
)


def table1() -> str:
    lines = ["\\begin{tabular}{@{}p{0.07\\textwidth}p{0.33\\textwidth}p{0.15\\textwidth}p{0.18\\textwidth}p{0.19\\textwidth}@{}}",
             "  \\toprule",
             "  Arm & Fitting rows and weights & Development rows & Role & Schemes \\\\",
             "  \\midrule"]
    lines += [f"  {arm} & {rows} & {development} & {role} & {schemes} \\\\" for arm, rows, development, role, schemes in ARMS]
    lines += ["  \\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _tex_number(value: float, digits: int = 3) -> str:
    return f"${value:+.{digits}f}$".replace("+", "{+}") if value >= 0 else f"${value:.{digits}f}$"


def hypothesis_rows(hypotheses: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per hypothesis and family with the stored estimate, bound and result for SAP and EI."""
    delta = float(hypotheses["delta"])
    rows: list[dict[str, Any]] = []
    blocks = {"SAP": hypotheses["primary"], "EI": hypotheses["secondary_EI"]}

    def add(name: str, family: str, quantity: str, criterion: str, pick) -> None:
        row = {"hypothesis": name, "family": family, "quantity": quantity, "criterion": criterion}
        for target, block in blocks.items():
            estimate, bound, met = pick(block)
            row.update({f"{target}_estimate": estimate, f"{target}_bound": bound, f"{target}_met": bool(met)})
        rows.append(row)

    add("H1", "Ridge", "$P_0 - G$", "estimate $< -\\delta$, upper $< 0$",
        lambda b: (b["H1"]["ridge"]["estimate"], b["H1"]["ridge"]["high"], b["H1"]["met"]))
    for family in ("random_forest", "xgboost", "catboost"):
        add("H2", MODEL_LABELS[family], "$P_0 - G$", "lower $> -\\delta$",
            lambda b, f=family: (b["H2"]["families"][f]["estimate"], b["H2"]["families"][f]["low"],
                                 b["H2"]["families"][f]["low"] > -delta))
    for family in PRIMARY:
        add("H3", MODEL_LABELS[family], "specialisation", "upper $< 0$",
            lambda b, f=family: (b["H3"]["specialisation"][f]["estimate"], b["H3"]["specialisation"][f]["high"],
                                 b["H3"]["specialisation"][f]["high"] < 0))
    for family in ("random_forest", "xgboost", "catboost"):
        add("H3", MODEL_LABELS[family], "quantity", "lower $> 0$",
            lambda b, f=family: (b["H3"]["quantity"][f]["estimate"], b["H3"]["quantity"][f]["low"],
                                 b["H3"]["quantity"][f]["low"] > 0))
    for family in PRIMARY:
        add("H4", MODEL_LABELS[family], "$P_{w^*}$ gap", "upper $< \\delta$",
            lambda b, f=family: (b["H4"]["families"][f]["estimate"], b["H4"]["families"][f]["high"],
                                 b["H4"]["families"][f]["high"] < delta))
    for family in PRIMARY:
        add("H5", MODEL_LABELS[family], "Spearman $\\rho(w^*, \\log n_s)$", "97.5th percentile $< 0$",
            lambda b, f=family: (b["H5"]["families"][f]["spearman"], b["H5"]["families"][f]["upper_97_5"],
                                 b["H5"]["families"][f]["met"]))
    add("H6", "primary families", "AUC of the rule fixed before testing", "2.5th percentile $> 0.5$",
        lambda b: (b["H6"]["auc"], b["H6"]["low_2_5"], b["H6"]["met"]))
    for block, target in ((hypotheses["primary"], "SAP"), (hypotheses["secondary_EI"], "EI")):
        for name in ("H1", "H2", "H3", "H4", "H5", "H6"):
            per_row = [row[f"{target}_met"] for row in rows if row["hypothesis"] == name]
            if bool(block[name]["met"]) != all(per_row):
                raise ValueError(f"{name} ({target}): per-family results disagree with the stored verdict")
    return rows


PORTRAIT_QUANTITIES: dict[str, str] = {"Spearman $\\rho(w^*, \\log n_s)$": "$\\rho(w^*, \\log n_s)$",
                                       "AUC of the rule fixed before testing": "rule AUC"}
TABLE2_PORTRAIT_OUTPUT = Path("outputs/figures/paper4_table2_portrait_20261116")


def table2(hypotheses: Mapping[str, Any], *, criterion: bool = True) -> str:
    """Table 2. With ``criterion=False`` (portrait width) the criteria move to the caption and labels are shortened."""
    rows = hypothesis_rows(hypotheses)
    if criterion:
        lines = ["\\begin{tabular}{@{}llllrrlrrl@{}}",
                 "  \\toprule",
                 "  & & & & \\multicolumn{3}{c}{SAP (primary)} & \\multicolumn{3}{c}{EI (secondary)} \\\\",
                 "  \\cmidrule(lr){5-7} \\cmidrule(l){8-10}",
                 "  & Family & Quantity & Criterion & Estimate & Bound & Result & Estimate & Bound & Result \\\\",
                 "  \\midrule"]
    else:
        lines = ["\\begin{tabular}{@{}lllrrlrrl@{}}",
                 "  \\toprule",
                 "  & & & \\multicolumn{3}{c}{SAP (primary)} & \\multicolumn{3}{c}{EI (secondary)} \\\\",
                 "  \\cmidrule(lr){4-6} \\cmidrule(l){7-9}",
                 "  & Family & Quantity & Estimate & Bound & Result & Estimate & Bound & Result \\\\",
                 "  \\midrule"]
    previous: tuple[str, str] | None = None
    for row in rows:
        group = (row["hypothesis"], row["quantity"])
        if previous is not None and row["hypothesis"] != previous[0]:
            lines.append("  \\addlinespace")
        new_group = group != previous
        quantity = row["quantity"] if criterion else PORTRAIT_QUANTITIES.get(row["quantity"], row["quantity"])
        cells = [row["hypothesis"] if previous is None or row["hypothesis"] != previous[0] else "", row["family"],
                 quantity if new_group else ""]
        if criterion:
            cells.append(row["criterion"] if new_group else "")
        unsigned = row["hypothesis"] == "H6"
        for target in ("SAP", "EI"):
            cells += [f"${row[f'{target}_estimate']:.3f}$" if unsigned else _tex_number(row[f"{target}_estimate"]),
                      f"${row[f'{target}_bound']:.3f}$" if unsigned else _tex_number(row[f"{target}_bound"]),
                      "met" if row[f"{target}_met"] else "not met"]
        lines.append("  " + " & ".join(cells) + " \\\\")
        previous = group
    lines += ["  \\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def build_table2_portrait(repository: Path, output: Path = TABLE2_PORTRAIT_OUTPUT, *, writing: Path | None = None) -> Path:
    """Table 2 in portrait width (author, 2026-11-16), checked against the approved preview's generator.

    With ``writing`` (the Writing repository) the fragment is also published, byte-identically, as
    ``paper4/tables/hypotheses_v2.tex``. The approved ``hypotheses.tex`` stays unchanged.
    """
    import shutil
    from datetime import datetime, timezone

    repository = Path(repository)
    study = repository / STUDY_DIR
    output = output if output.is_absolute() else repository / output
    inputs = load_inputs(study)
    preview = repository / DEFAULT_OUTPUT / "paper4_table2_hypotheses.tex"
    if preview.read_text(encoding="utf-8") != table2(inputs["hypotheses"]):
        raise ValueError("the approved Table 2 preview differs from its generator")
    output.mkdir(parents=True, exist_ok=True)
    name = "paper4_table2_hypotheses_v2.tex"
    (output / name).write_text(table2(inputs["hypotheses"], criterion=False), encoding="utf-8")
    record: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "approval": "author, 2026-11-16: 同意，四个问题都按你的推荐执行 (Table 2 in portrait width)",
        "change": "the Criterion column moves to the caption; two quantity labels are shortened; values unchanged",
        "inputs": {"evaluate/hypotheses.json": sha256_file(study / "evaluate" / "hypotheses.json"),
                   "approved preview": sha256_file(preview)},
        "outputs": {name: sha256_file(output / name)},
    }
    if writing is not None:
        destination = Path(writing) / "paper4" / "tables" / "hypotheses_v2.tex"
        digest = record["outputs"][name]
        if destination.exists() and sha256_file(destination) != digest:
            raise FileExistsError(f"{destination} exists with other content; publish a new version instead")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output / name, destination)
        if sha256_file(destination) != digest:
            raise ValueError(f"{destination} is not byte-identical to {name}")
        record["published"] = {"Writing/paper4/tables/hypotheses_v2.tex": digest}
    (output / "manifest.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return output / name


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_previews(repository: Path, output: Path = DEFAULT_OUTPUT) -> Path:
    """Draw Figures 2–7, write Tables 1–2 and a manifest; reads no outcome."""
    from property_energy.modeling import paper4_confirm as confirm
    from property_energy.modeling import paper4_runner as runner

    repository = Path(repository)
    study = repository / STUDY_DIR
    output = output if output.is_absolute() else repository / output
    events_before = len(runner.read_ledger(study)["events"])
    registered_code = json.loads((study / "freeze" / "freeze.json").read_text(encoding="utf-8"))["code_sha256"]
    if confirm.code_hashes() != registered_code:
        raise RuntimeError("a hashed Paper 4 module differs from the freeze")
    inputs = load_inputs(study)
    output.mkdir(parents=True, exist_ok=True)
    verification: dict[str, Any] = {}
    builders = {
        "paper4_fig2_stocks_segments": lambda: figure2(inputs["features"], inputs["sets"], inputs["development_read"]),
        "paper4_fig3_net_difference": lambda: figure3(inputs["terms"], inputs["cells"]),
        "paper4_fig4_mechanism": lambda: figure4(inputs["terms"], inputs["x1"], inputs["development_pooled"],
                                                 inputs["development_report"]),
        "paper4_fig5_partial_pooling": lambda: figure5(inputs["terms"], inputs["h5"], inputs["hypotheses"]),
        "paper4_fig6_where_segments_help": lambda: figure6(inputs["segments"], inputs["h6"], inputs["hypotheses"]),
        "paper4_fig7_beyond_property_type": lambda: figure7(inputs["small"], inputs["x2"], inputs["x3"],
                                                            inputs["development_pooled"], inputs["development_report"]),
    }
    for name, build in builders.items():
        with mpl.rc_context(STYLE):
            fig, plotted = build()
            verification[name] = export(fig, output / name)
        plotted.to_csv(output / f"{name}_values.csv", index=False)
    (output / "paper4_table1_arms.tex").write_text(table1(), encoding="utf-8")
    (output / "paper4_table2_hypotheses.tex").write_text(table2(inputs["hypotheses"]), encoding="utf-8")
    pd.DataFrame(hypothesis_rows(inputs["hypotheses"])).to_csv(output / "paper4_table2_hypotheses_values.csv", index=False)
    events_after = len(runner.read_ledger(study)["events"])
    if events_after != events_before:
        raise RuntimeError("the access ledger changed while drawing")
    if confirm.code_hashes() != registered_code:
        raise RuntimeError("a hashed Paper 4 module changed while drawing")
    files = sorted(path.name for path in output.iterdir() if path.is_file() and path.name != "manifest.json")
    manifest = {
        "authority": "../Writing/docs/superpowers/specs/2026-11-16-paper4-manuscript-design.md §6",
        "status": "preview for the author; not published to Writing/figures",
        "code_sha256": {"paper4_figures": sha256_file(Path(__file__).resolve())},
        "inputs": {f"{STUDY_DIR.as_posix()}/{name}": digest for name, digest in sorted(inputs["hashes"].items())},
        "outputs": {name: sha256_file(output / name) for name in files},
        "verification": verification,
        "ledger_events": {"before": events_before, "after": events_after},
        "hashed_modules_unchanged": True,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return path
