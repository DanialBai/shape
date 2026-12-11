"""Westminster study area, registered stock and data use for Paper 1.

Registered by ``docs/superpowers/specs/2026-10-06-paper1-study-area-data-use-amendment.md``.

The main figure places Westminster within Greater London, describes the 103,414 registered
dwellings by property type, construction period and roof position, and shows how the
building-grouped partitions and validation allocations were used. The supplementary figure shows
the partitions' SAP and EI rating-band shares as a balance check.

Every source is checked against the record that wrote it. The descriptor portfolio carries no
score, cost or rating column. The band shares and score summaries are re-read as stored from the
preparation report written when the split was frozen, before any model was fitted. Nothing here
opens a model, reads an individual outcome or recomputes an estimate. The boundary file is drawn
only; it is never joined to dwellings.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd

from property_energy.data_prep.reporting import sha256_file

SPEC = "docs/superpowers/specs/2026-10-06-paper1-study-area-data-use-amendment.md"
COARSE = Path("outputs/scenarios/paper1_coarse_v1")
PREPARED = Path("outputs/prepared_data/building_grouped_v1")
PROTOCOL = Path("outputs/uncertainty_aware_v1/protocol")
EXTERNAL = Path("outputs/paper1_study_area_20261006/external")
BOUNDARY_FILE = "london_local_authorities.geojson"
PROVENANCE_FILE = "boundaries_provenance.json"
WESTMINSTER = "E09000033"
LONDON_PREFIX = "E09"
LONDON_AREAS = 33
FIGURE_STEM = "paper1_study_area_data_use"
BALANCE_STEM = "paper1_partition_balance"

PARTITIONS = ("train", "val", "test")
PARTITION_NAMES = {"train": "Training", "val": "Validation", "test": "Test"}
ROLES = ("model_knn_development", "per_model_interval_calibration", "selector_development",
         "post_selection_calibration", "gate_calibration")
ROLE_LINES = {
    "model_knn_development": ("Model and neighbourhood", "development"),
    "per_model_interval_calibration": ("Per-model interval", "calibration"),
    "selector_development": ("Selector", "development"),
    "post_selection_calibration": ("Post-selection", "calibration"),
    "gate_calibration": ("Gate", "calibration"),
}
PROPERTY_TYPES = ("Flat", "House", "Maisonette")
PERIODS = ("Before 1900", "1900–1929", "1930–1949", "1950–1975", "1976–2002",
           "2003 or later")
PERIOD_EDGES = (1900, 1930, 1950, 1976, 2003)
ROOF_POSITIONS = ("Dwelling or premises above", "Own roof")
ROOF_STATUSES = frozenset({"not_applicable", "candidate", "already_upgraded", "numerical_only",
                           "ambiguous", "unknown"})
ROOF_ABOVE = re.compile(r"\((?:another|other|same) (?:dwelling|premises) above\)")
GROUPS = ("Property type", "Construction period", "Roof position")
BANDS = ("A", "B", "C", "D", "E", "F", "G")
PORTFOLIO_COLUMNS = ("PROPERTY_TYPE", "CONSTRUCTION_AGE_BAND", "ROOF_DESCRIPTION", "roof_status",
                     "partition", "building_group_key")
OUTCOME_HINTS = ("energy_efficiency", "environment_impact", "rating", "cost", "co2", "potential")

INK, MUTED, GRID = "#1F2933", "#52606C", "#E1E5E8"
SHADES = {"test": "#2F4B66", "train": "#7393AD", "val": "#C6D4DF"}
TEXT_ON = {"test": "white", "train": INK, "val": INK}
LAND, ZOOM = "#DDE3E8", "#EEF2F5"

# Published values every run must reproduce before it writes anything.
PUBLISHED = {
    "certificates": 131_027, "eligible": 103_414, "building_groups": 39_929,
    "partitions": {"train": 72_390, "val": 15_512, "test": 15_512}, "test_groups": 5_989,
    "roles": dict(zip(ROLES, (4_654, 3_102, 3_103, 2_327, 2_326))),
    "roof_above": 73_616, "candidates": {"wall": 72_384, "window": 51_255, "roof": 14_882},
}


# --- sources ---------------------------------------------------------------------------------

def _check(path: Path, digest: str) -> str:
    actual = sha256_file(path)
    if actual != digest:
        raise ValueError(f"{path} does not match its recorded hash")
    return actual


def _checksums(path: Path) -> dict[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {name.lstrip("*"): digest for digest, name in (line.split(maxsplit=1) for line in lines if line.strip())}


def load_sources(root: Path) -> tuple[dict, dict[str, str]]:
    """Read every source after checking it against the record that wrote it."""
    root = Path(root)
    sources, hashes = {}, {}
    inventory = json.loads((root / COARSE / "scenario_inventory_manifest.json").read_text(encoding="utf-8"))
    for name in ("portfolio_descriptors.pkl", "eligibility_counts.csv"):
        hashes[str(COARSE / name)] = _check(root / COARSE / name, inventory["outputs"][name])
    portfolio = pd.read_pickle(root / COARSE / "portfolio_descriptors.pkl")
    leaked = [column for column in portfolio.columns
              if any(hint in column.lower() for hint in OUTCOME_HINTS)]
    if leaked:
        raise ValueError(f"Descriptor portfolio unexpectedly carries outcome-like columns: {leaked}")
    sources["portfolio"] = portfolio.loc[:, list(PORTFOLIO_COLUMNS)].copy()
    sources["eligibility"] = pd.read_csv(root / COARSE / "eligibility_counts.csv")
    prepared = _checksums(root / PREPARED / "checksums.sha256")
    for name in ("config.json", "distribution_report.xlsx"):
        hashes[str(PREPARED / name)] = _check(root / PREPARED / name, prepared[name])
    sources["config"] = json.loads((root / PREPARED / "config.json").read_text(encoding="utf-8"))
    sources["report"] = pd.read_excel(root / PREPARED / "distribution_report.xlsx",
                                      sheet_name=["Summary", "Target_Stats", "SAP_Bands", "EI_Bands"])
    protocol = _checksums(root / PROTOCOL / "checksums.sha256")
    hashes[str(PROTOCOL / "validation_allocation.csv")] = _check(
        root / PROTOCOL / "validation_allocation.csv", protocol["validation_allocation.csv"])
    sources["allocation"] = pd.read_csv(root / PROTOCOL / "validation_allocation.csv",
                                        usecols=["building_group_key", "allocation"])
    provenance = json.loads((root / EXTERNAL / PROVENANCE_FILE).read_text(encoding="utf-8"))
    hashes[str(EXTERNAL / BOUNDARY_FILE)] = _check(root / EXTERNAL / BOUNDARY_FILE, provenance["sha256"])
    sources["boundaries"] = read_boundaries(root / EXTERNAL / BOUNDARY_FILE)
    sources["boundary_provenance"] = provenance
    return sources, hashes


# --- descriptor mappings and counts ------------------------------------------------------------

def age_period(label) -> str | None:
    """Construction period of a register age band or a year-only record; None if unusable."""
    text = str(label).strip()
    if text == "England and Wales: before 1900":
        return PERIODS[0]
    banded = re.fullmatch(r"England and Wales: (\d{4})(?:-(\d{4})| onwards)", text)
    if banded:
        start = int(banded.group(1))
        end = int(banded.group(2)) if banded.group(2) else None
        period = PERIODS[int(np.searchsorted(PERIOD_EDGES, start, side="right"))]
        if end is not None and PERIODS[int(np.searchsorted(PERIOD_EDGES, end, side="right"))] != period:
            raise ValueError(f"Age band {text} straddles two construction periods")
        return period
    if re.fullmatch(r"\d{4}", text):
        return PERIODS[int(np.searchsorted(PERIOD_EDGES, int(text), side="right"))]
    return None


def roof_position(portfolio: pd.DataFrame) -> pd.Series:
    """Another dwelling or premises above, against the dwelling's own roof."""
    status = portfolio["roof_status"].astype(str)
    unexpected = set(status.unique()) - ROOF_STATUSES
    if unexpected:
        raise ValueError(f"Unexpected roof statuses: {sorted(unexpected)}")
    above = status.eq("not_applicable")
    descriptions = portfolio.loc[above, "ROOF_DESCRIPTION"].astype(str)
    if not descriptions.map(lambda text: bool(ROOF_ABOVE.fullmatch(text.strip()))).all():
        raise ValueError("A roof marked inapplicable does not describe a dwelling or premises above")
    return pd.Series(np.where(above, ROOF_POSITIONS[0], ROOF_POSITIONS[1]), index=portfolio.index)


def stock_composition(portfolio: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Counts and shares of the registered dwellings in the three descriptor groups."""
    n = len(portfolio)
    types = portfolio["PROPERTY_TYPE"].astype(str)
    periods = portfolio["CONSTRUCTION_AGE_BAND"].map(age_period)
    positions = roof_position(portfolio)
    rows = ([("Property type", category, int(types.eq(category).sum())) for category in PROPERTY_TYPES]
            + [("Construction period", category, int(periods.eq(category).sum())) for category in PERIODS]
            + [("Roof position", category, int(positions.eq(category).sum())) for category in ROOF_POSITIONS])
    frame = pd.DataFrame(rows, columns=["group", "category", "dwellings"])
    frame["share"] = frame["dwellings"] / n
    other_types = types.loc[~types.isin(PROPERTY_TYPES)]
    unknown_age = portfolio.loc[periods.isna(), "CONSTRUCTION_AGE_BAND"].astype(str)
    notes = {
        "dwellings": n,
        "other_property_types": int(len(other_types)),
        "other_property_type_counts": {k: int(v) for k, v in other_types.value_counts().sort_index().items()},
        "unknown_or_invalid_age": int(len(unknown_age)),
        "unknown_or_invalid_age_labels": {k: int(v) for k, v in unknown_age.value_counts().sort_index().items()},
    }
    expected = {"Property type": n - notes["other_property_types"],
                "Construction period": n - notes["unknown_or_invalid_age"], "Roof position": n}
    for group, total in frame.groupby("group")["dwellings"].sum().items():
        if total != expected[group]:
            raise ValueError(f"{group} counts do not account for every dwelling")
    return frame, notes


def partition_shares(portfolio: pd.DataFrame) -> pd.DataFrame:
    """Descriptor shares within each partition, for the balance statement."""
    frame = pd.DataFrame({"partition": portfolio["partition"].astype(str),
                          "Property type": portfolio["PROPERTY_TYPE"].astype(str),
                          "Construction period": portfolio["CONSTRUCTION_AGE_BAND"].map(age_period),
                          "Roof position": roof_position(portfolio)})
    rows = []
    for group, categories in (("Property type", PROPERTY_TYPES), ("Construction period", PERIODS),
                              ("Roof position", ROOF_POSITIONS)):
        for partition in PARTITIONS:
            block = frame.loc[frame["partition"].eq(partition), group]
            for category in categories:
                rows.append({"group": group, "category": category, "partition": partition,
                             "share": float(block.eq(category).mean())})
    return pd.DataFrame(rows)


def partition_summary(portfolio: pd.DataFrame, report_summary: pd.DataFrame) -> pd.DataFrame:
    """Dwellings and building groups per partition, matched to the preparation report."""
    if portfolio.groupby("building_group_key")["partition"].nunique().gt(1).any():
        raise ValueError("A building group spans more than one partition")
    grouped = portfolio.groupby("partition").agg(dwellings=("partition", "size"),
                                                 building_groups=("building_group_key", "nunique"))
    stored = report_summary.set_index("split")
    rows = []
    for partition in PARTITIONS:
        dwellings, groups = int(grouped.loc[partition, "dwellings"]), int(grouped.loc[partition, "building_groups"])
        if (dwellings, groups) != (int(stored.loc[partition, "rows"]), int(stored.loc[partition, "buildings"])):
            raise ValueError(f"{partition} counts disagree with the preparation report")
        rows.append({"partition": partition, "name": PARTITION_NAMES[partition], "dwellings": dwellings,
                     "building_groups": groups})
    return pd.DataFrame(rows)


def role_summary(allocation: pd.DataFrame) -> pd.DataFrame:
    """Dwellings and building groups in each validation allocation."""
    roles = set(allocation["allocation"].astype(str))
    if roles != set(ROLES):
        raise ValueError(f"Unexpected validation roles: {sorted(roles ^ set(ROLES))}")
    if allocation.groupby("building_group_key")["allocation"].nunique().gt(1).any():
        raise ValueError("A building group spans more than one validation allocation")
    grouped = allocation.groupby("allocation").agg(dwellings=("allocation", "size"),
                                                   building_groups=("building_group_key", "nunique"))
    return pd.DataFrame([{"role": role, "dwellings": int(grouped.loc[role, "dwellings"]),
                          "building_groups": int(grouped.loc[role, "building_groups"])} for role in ROLES])


def preparation_stages(config: dict) -> dict:
    """Certificate-to-dwelling counts recorded when the split was frozen."""
    counts = config["stage_counts"]
    stages = {"certificates": int(counts["raw_certificates"]),
              "superseded": int(counts["superseded_certificates"]),
              "dwellings": int(counts["selected_latest"]),
              "removed_invalid_latest": int(counts["removed_invalid_latest"]),
              "eligible": int(counts["eligible_latest"]),
              "building_groups": int(counts["building_groups"])}
    if (stages["certificates"] - stages["superseded"] != stages["dwellings"]
            or stages["dwellings"] - stages["removed_invalid_latest"] != stages["eligible"]):
        raise ValueError("Preparation stage counts do not telescope")
    return stages


def band_balance(report: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rating-band shares of the three partitions, as stored in the preparation report."""
    rows = []
    for target, sheet in (("SAP", "SAP_Bands"), ("EI", "EI_Bands")):
        stored = report[sheet].set_index("split")
        for partition in PARTITIONS:
            if not np.isclose(stored.loc[partition, list(BANDS)].sum(), 1.0, atol=1e-9):
                raise ValueError(f"{target} band shares of {partition} do not sum to one")
            for band in BANDS:
                rows.append({"target": target, "band": band, "partition": partition,
                             "share": float(stored.loc[partition, band])})
    return pd.DataFrame(rows)


def _spread(frame: pd.DataFrame, by: list[str]) -> float:
    """Largest across-partition range of a share, in percentage points."""
    ranges = frame.groupby(by)["share"].agg(lambda values: values.max() - values.min())
    return float(100 * ranges.max())


def balance_statistics(balance: pd.DataFrame, report: dict[str, pd.DataFrame],
                       descriptor_shares: pd.DataFrame) -> dict:
    stats = report["Target_Stats"].set_index("split")
    result = {}
    for target, column in (("SAP", "current_energy_efficiency_mean"), ("EI", "environment_impact_current_mean")):
        means = {partition: float(stats.loc[partition, column]) for partition in PARTITIONS}
        result[target] = {"band_share_range_pp": _spread(balance.loc[balance["target"].eq(target)], ["band"]),
                          "means": means,
                          "mean_range": float(max(means.values()) - min(means.values()))}
    for group in GROUPS:
        result[group] = {"share_range_pp": _spread(descriptor_shares.loc[descriptor_shares["group"].eq(group)],
                                                   ["category"])}
    return result


# --- published values ----------------------------------------------------------------------------

def verify_published(stages: dict, partitions: pd.DataFrame, roles: pd.DataFrame, composition: pd.DataFrame,
                     eligibility: pd.DataFrame) -> dict:
    """Stop unless the sources reproduce the counts already in the manuscript."""
    counts = partitions.set_index("partition")
    checks = {
        "certificates": stages["certificates"], "eligible": stages["eligible"],
        "building_groups": stages["building_groups"],
        "partitions": {p: int(counts.loc[p, "dwellings"]) for p in PARTITIONS},
        "test_groups": int(counts.loc["test", "building_groups"]),
        "roles": {row.role: int(row.dwellings) for row in roles.itertuples()},
        "roof_above": int(composition.loc[composition["category"].eq(ROOF_POSITIONS[0]), "dwellings"].iloc[0]),
        "candidates": {measure: int(eligibility.loc[eligibility["measure"].eq(measure)
                                                    & eligibility["status"].eq("candidate"), "dwellings"].iloc[0])
                       for measure in ("wall", "window", "roof")},
    }
    for key, expected in PUBLISHED.items():
        if checks[key] != expected:
            raise ValueError(f"{key} does not reproduce the published value: {checks[key]} != {expected}")
    if int(counts["building_groups"].sum()) != stages["building_groups"] or int(counts["dwellings"].sum()) != stages["eligible"]:
        raise ValueError("Partitions do not account for every eligible dwelling and building group")
    roof_inapplicable = int(eligibility.loc[eligibility["measure"].eq("roof")
                                            & eligibility["status"].eq("not_applicable"), "dwellings"].iloc[0])
    if roof_inapplicable != checks["roof_above"]:
        raise ValueError("Roof position disagrees with the stored eligibility counts")
    if int(roles["dwellings"].sum()) != checks["partitions"]["val"] or int(roles["building_groups"].sum()) != int(
            counts.loc["val", "building_groups"]):
        raise ValueError("Validation allocations do not account for the validation partition")
    return checks


# --- boundaries ------------------------------------------------------------------------------

def read_boundaries(path: Path) -> list[dict]:
    """London local authority polygons in British National Grid metres."""
    collection = json.loads(Path(path).read_text(encoding="utf-8"))
    areas = []
    for feature in collection["features"]:
        properties = feature["properties"]
        code = next(properties[k] for k in properties if re.fullmatch(r"LAD\d{2}CD", k, flags=re.IGNORECASE))
        name = next(properties[k] for k in properties if re.fullmatch(r"LAD\d{2}NM", k, flags=re.IGNORECASE))
        geometry = feature["geometry"]
        if geometry["type"] == "Polygon":
            polygons = [geometry["coordinates"]]
        elif geometry["type"] == "MultiPolygon":
            polygons = geometry["coordinates"]
        else:
            raise ValueError(f"Unsupported geometry type {geometry['type']}")
        rings = [[np.asarray(ring, dtype=float)[:, :2] for ring in polygon] for polygon in polygons]
        areas.append({"code": str(code), "name": str(name), "polygons": rings})
    london = [area for area in areas if area["code"].startswith(LONDON_PREFIX)]
    if len(london) != LONDON_AREAS or sum(area["code"] == WESTMINSTER for area in london) != 1:
        raise ValueError("Expected the 33 London local authority areas, including Westminster once")
    vertices = np.vstack([ring for area in london for polygon in area["polygons"] for ring in polygon])
    if not (vertices[:, 0].min() > 4e5 and vertices[:, 0].max() < 7e5
            and vertices[:, 1].min() > 1e5 and vertices[:, 1].max() < 3e5):
        raise ValueError("Boundary coordinates are not British National Grid metres for London")
    return london


def _path(polygons) -> MplPath:
    vertices, codes = [], []
    for polygon in polygons:
        for ring in polygon:
            if not np.allclose(ring[0], ring[-1]):
                ring = np.vstack([ring, ring[:1]])
            vertices.append(ring)
            codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(ring) - 2) + [MplPath.CLOSEPOLY]
    return MplPath(np.vstack(vertices), codes)


def ring_centroid(ring: np.ndarray) -> tuple[float, float, float]:
    """Area-weighted centroid and absolute area of a closed ring."""
    if not np.allclose(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[:1]])
    x, y = ring[:, 0], ring[:, 1]
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = cross.sum() / 2
    if area == 0:
        raise ValueError("Degenerate ring")
    return float(((x[:-1] + x[1:]) * cross).sum() / (6 * area)), float(((y[:-1] + y[1:]) * cross).sum() / (6 * area)), float(abs(area))


# --- figures ---------------------------------------------------------------------------------

def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "legend.frameon": False, "legend.fontsize": 7.2})


def _grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, linewidth=.5)
    ax.set_axisbelow(True)


def _letter(fig, x: float, y: float, letter: str, title: str):
    fig.text(x, y, letter, weight="bold", fontsize=10, va="baseline", ha="left", color=INK)
    fig.text(x + .022, y, title, fontsize=8.5, va="baseline", ha="left", color=INK)


def _locator(ax, boundaries: list[dict]):
    for area in boundaries:
        west = area["code"] == WESTMINSTER
        ax.add_patch(PathPatch(_path(area["polygons"]), facecolor=SHADES["test"] if west else LAND,
                               edgecolor="white", linewidth=.35, zorder=3 if west else 2))
    vertices = np.vstack([ring for area in boundaries for polygon in area["polygons"] for ring in polygon])
    (x0, y0), (x1, y1) = vertices.min(axis=0), vertices.max(axis=0)
    pad = .03 * (x1 - x0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.axis("off")
    # The coastline-clipped boundaries leave the tidal Thames as a gap; name it once, east of the centre.
    ax.text(x0 + .72 * (x1 - x0), y0 + .525 * (y1 - y0), "River Thames", fontsize=6.3, style="italic",
            color=MUTED, ha="center", va="top", zorder=5)
    westminster = next(area for area in boundaries if area["code"] == WESTMINSTER)
    cx, cy, _ = max((ring_centroid(polygon[0]) for polygon in westminster["polygons"]), key=lambda c: c[2])
    ax.annotate("Westminster", xy=(cx, cy), xytext=(x0 + .02 * (x1 - x0), y1 - .01 * (y1 - y0)),
                fontsize=7.5, color=INK, ha="left", va="top", zorder=5,
                arrowprops={"arrowstyle": "-", "color": INK, "lw": .6, "shrinkA": 1.5, "shrinkB": 0})
    bar = 10_000
    bx, by = x1 - bar - .01 * (x1 - x0), y0 + .02 * (y1 - y0)
    ax.plot([bx, bx + bar], [by, by], color=INK, lw=1.4, solid_capstyle="butt", zorder=5)
    ax.text(bx + bar / 2, by + .025 * (y1 - y0), "10 km", fontsize=6.6, ha="center", va="bottom", color=INK)
    nx, ny = x1 - .02 * (x1 - x0), y1 - .02 * (y1 - y0)
    ax.annotate("", xy=(nx, ny), xytext=(nx, ny - .12 * (y1 - y0)),
                arrowprops={"arrowstyle": "-|>,head_width=.18,head_length=.35", "color": INK, "lw": .8})
    ax.text(nx - .03 * (x1 - x0), ny - .02 * (y1 - y0), "N", fontsize=7, ha="right", va="top", color=INK)


def _composition(fig, cell, composition: pd.DataFrame):
    # Two-line roof labels need more room per bar than the single-line groups.
    sizes = [int(composition["group"].eq(group).sum()) * (1.45 if group == "Roof position" else 1.)
             for group in GROUPS]
    inner = cell.subgridspec(3, 1, height_ratios=sizes, hspace=.75)
    axes = []
    for index, group in enumerate(GROUPS):
        ax = fig.add_subplot(inner[index])
        block = composition.loc[composition["group"].eq(group)]
        y = np.arange(len(block))
        ax.barh(y, 100 * block["share"], height=.66, color=SHADES["train"])
        for yi, share in zip(y, block["share"]):
            ax.text(100 * share + 1.5, yi, f"{100 * share:.1f}%", va="center", ha="left", fontsize=6.6, color=INK)
        labels = [category.replace(" or premises", "\nor premises") for category in block["category"]]
        ax.set_yticks(y, labels)
        ax.set_ylim(len(block) - .4, -.6)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", length=0)
        if index < len(GROUPS) - 1:
            ax.tick_params(axis="x", labelbottom=False, length=0)
        else:
            ax.set_xlabel("Share of registered dwellings (%)")
        ax.set_title(group, loc="left", fontsize=7.5, pad=3, color=MUTED)
        _grid(ax, "x")
        axes.append(ax)
    return axes


def _box(ax, x, y, width, height, lines, *, face="white", edge="#9AA5B1", color=INK, bold_first=True, size=6.6):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=.012",
                                facecolor=face, edgecolor=edge, linewidth=.6, mutation_aspect=.35))
    _lines(ax, x + width / 2, y + height / 2, lines, color=color, bold_first=bold_first, size=size)


def _lines(ax, x, y, lines, *, color=INK, bold_first=True, size=6.6, leading=1.32):
    # Line spacing is set in points and converted to the axis' vertical data units.
    points_per_unit = ax.figure.get_figheight() * ax.get_position().height * 72 / np.ptp(ax.get_ylim())
    offsets = (np.arange(len(lines)) - (len(lines) - 1) / 2) * size * leading / points_per_unit
    for line, offset in zip(lines, offsets):
        ax.text(x, y - offset, line, ha="center", va="center", fontsize=size, color=color,
                weight="bold" if bold_first and line is lines[0] else "normal")


def _arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>,head_width=2.2,head_length=3.2",
                                 color=MUTED, linewidth=.7, shrinkA=0, shrinkB=0))


def _data_use(ax, stages: dict, partitions: pd.DataFrame, roles: pd.DataFrame) -> dict:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Preparation steps.
    top, height = .825, .17
    steps = ((0., .165, [f"{stages['certificates']:,}", "EPC certificates"]),
             (.215, .2, [f"{stages['dwellings']:,} dwellings", "latest certificate each"]),
             (.465, .535, [f"{stages['eligible']:,} eligible dwellings in {stages['building_groups']:,} building groups",
                           "All enter the scenario portfolio, descriptors only"]))
    for x, width, lines in steps:
        _box(ax, x, top, width, height, lines)
    for (x, width, _), (next_x, _, _) in zip(steps[:-1], steps[1:]):
        _arrow(ax, (x + width + .008, top + height / 2), (next_x - .008, top + height / 2))
    # Partition bar, proportional to dwellings.
    bar_y, bar_h, gap = .395, .25, .0025
    total = int(partitions["dwellings"].sum())
    spans, x = {}, 0.
    for row in partitions.itertuples():
        width = row.dwellings / total
        spans[row.partition] = (x, x + width)
        ax.add_patch(Rectangle((x + gap, bar_y), width - 2 * gap, bar_h, facecolor=SHADES[row.partition],
                               edgecolor=SHADES["train"] if row.partition == "val" else "none", linewidth=.5))
        x += width
    # One stem from the eligible dwellings splits along a rail into every partition.
    rail_y, stem_x = .745, steps[-1][0] + steps[-1][1] / 2
    centres = [(left + right) / 2 for left, right in spans.values()]
    ax.plot([stem_x, stem_x], [top, rail_y], color=MUTED, lw=.7, solid_capstyle="butt")
    ax.plot([min(centres + [stem_x]), max(centres + [stem_x])], [rail_y, rail_y], color=MUTED, lw=.7,
            solid_capstyle="butt")
    for centre in centres:
        _arrow(ax, (centre, rail_y), (centre, bar_y + bar_h + .006))
    ax.text(centres[0] + .012, rail_y - .014, "Balanced allocation of complete building groups", ha="left",
            va="top", fontsize=6.3, color=MUTED)
    uses = {"train": "Six families fitted; three-fold grouped residual bank",
            "val": "Five allocations below", "test": "Final evaluation"}
    for row in partitions.itertuples():
        left, right = spans[row.partition]
        counts = (f"{row.dwellings:,} dwellings · {row.building_groups:,} building groups"
                  if row.partition == "train" else f"{row.dwellings:,} · {row.building_groups:,}")
        _lines(ax, (left + right) / 2, bar_y + bar_h / 2, [row.name, counts, uses[row.partition]],
               color=TEXT_ON[row.partition])
    # Validation allocations, expanded from the validation segment.
    role_y, role_h, role_left = .02, .265, .30
    val_left, val_right = spans["val"]
    ax.add_patch(Polygon([(val_left + gap, bar_y), (val_right - gap, bar_y), (1., role_y + role_h),
                          (role_left, role_y + role_h)], closed=True, facecolor=ZOOM, edgecolor="none", zorder=0))
    val_total, x = int(roles["dwellings"].sum()), role_left
    for row in roles.itertuples():
        width = (1. - role_left) * row.dwellings / val_total
        ax.add_patch(Rectangle((x + gap, role_y), width - 2 * gap, role_h, facecolor=SHADES["val"],
                               edgecolor=SHADES["train"], linewidth=.5))
        first, second = ROLE_LINES[row.role]
        _lines(ax, x + width / 2, role_y + role_h / 2,
               [first, second, f"{row.dwellings:,} · {row.building_groups:,}"], bold_first=False, size=6.3)
        x += width
    ax.text(0., role_y + role_h / 2, "Bar lengths are proportional to dwellings;\n"
            "counts are dwellings · building groups", ha="left", va="center", fontsize=6.3, color=MUTED,
            linespacing=1.4)
    return {"partition_spans": spans, "split_arrows": centres, "stem_x": stem_x}


def study_area_figure(boundaries: list[dict], composition: pd.DataFrame, stages: dict,
                      partitions: pd.DataFrame, roles: pd.DataFrame):
    fig = plt.figure(figsize=(183 / 25.4, 132 / 25.4))
    grid = fig.add_gridspec(2, 2, left=.035, right=.965, top=.905, bottom=.025, width_ratios=[1., 1.12],
                            height_ratios=[1.32, 1.], wspace=.42, hspace=.30)
    locator = fig.add_subplot(grid[0, 0])
    _locator(locator, boundaries)
    bars = _composition(fig, grid[0, 1], composition)
    flow = fig.add_subplot(grid[1, :])
    _data_use(flow, stages, partitions, roles)
    fig.canvas.draw()
    top = .965
    _letter(fig, .012, top, "a", "Westminster in Greater London")
    label_left = min(text.get_window_extent().transformed(fig.transFigure.inverted()).x0
                     for ax in bars for text in ax.get_yticklabels())
    # Roof position classifies every dwelling, so its counts sum to the cohort.
    total = int(composition.loc[composition["group"].eq("Roof position"), "dwellings"].sum())
    _letter(fig, label_left - .02, top, "b", f"Registered dwellings ({total:,})")
    _letter(fig, .012, flow.get_position().y1 + .03, "c", "Data partitions and their uses")
    return fig


def balance_figure(balance: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 68 / 25.4), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, top=.80, bottom=.16, wspace=.12)
    width = .26
    for letter, ax, target in zip("ab", axes, ("SAP", "EI")):
        block = balance.loc[balance["target"].eq(target)]
        for offset, partition in zip((-width, 0., width), PARTITIONS):
            shares = block.loc[block["partition"].eq(partition)].set_index("band").loc[list(BANDS), "share"]
            ax.bar(np.arange(len(BANDS)) + offset, 100 * shares.to_numpy(), width=width * .92,
                   color=SHADES[partition], edgecolor=SHADES["train"] if partition == "val" else "none",
                   linewidth=.4, label=PARTITION_NAMES[partition])
        ax.set_xticks(range(len(BANDS)), BANDS)
        ax.set_xlabel(f"{target} rating band")
        ax.tick_params(axis="x", length=0)
        _grid(ax, "y")
        ax.set_title(target, loc="left", pad=6)
        ax.text(-.1 if letter == "a" else -.05, 1.035, letter, transform=ax.transAxes, weight="bold",
                fontsize=10, va="bottom", ha="right")
    axes[0].set_ylabel("Share of partition (%)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0., 1.12), ncol=3, borderaxespad=0, handlelength=1.1,
                   columnspacing=1.4)
    return fig


def _save(fig, destination: Path, stem: str) -> dict:
    outputs = {}
    for suffix in ("pdf", "svg", "png", "tiff"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if suffix == "tiff" else {}
        path = destination / f"{stem}.{suffix}"
        fig.savefig(path, dpi=600, facecolor="white", **options)
        outputs[path.name] = sha256_file(path)
    plt.close(fig)
    return outputs


# --- run -------------------------------------------------------------------------------------

def run(root: Path, destination: Path) -> dict:
    root, destination = Path(root), Path(destination)
    sources, inputs = load_sources(root)
    portfolio = sources["portfolio"]
    composition, composition_notes = stock_composition(portfolio)
    partitions = partition_summary(portfolio, sources["report"]["Summary"])
    roles = role_summary(sources["allocation"])
    stages = preparation_stages(sources["config"])
    checks = verify_published(stages, partitions, roles, composition, sources["eligibility"])
    balance = band_balance(sources["report"])
    descriptor_shares = partition_shares(portfolio)
    statistics = balance_statistics(balance, sources["report"], descriptor_shares)
    shares = composition.set_index("category")["share"]
    numbers = {
        "stages": stages, "partitions": partitions.to_dict(orient="records"),
        "roles": roles.to_dict(orient="records"),
        "composition": composition.to_dict(orient="records"), "composition_notes": composition_notes,
        "headline": {"flat_share": float(shares["Flat"]),
                     "before_1930_share": float(shares[PERIODS[0]] + shares[PERIODS[1]]),
                     "since_2003_share": float(shares[PERIODS[-1]]),
                     "roof_above_share": float(shares[ROOF_POSITIONS[0]])},
        "balance": statistics, "split_rules": sources["config"]["split_rules"],
        "boundaries": {key: sources["boundary_provenance"][key]
                       for key in ("dataset", "attribution", "licence", "retrieved_utc")
                       if key in sources["boundary_provenance"]},
    }
    destination.mkdir(parents=True, exist_ok=True)
    figures_dir = destination / "figures"
    figures_dir.mkdir(exist_ok=True)
    written = {}
    for name, frame in (("composition", composition), ("partitions", partitions), ("roles", roles),
                        ("partition_balance", balance), ("descriptor_partition_shares", descriptor_shares)):
        path = destination / f"{name}_source.csv"
        frame.to_csv(path, index=False)
        written[path.name] = sha256_file(path)
    numbers_path = destination / "study_area_numbers.json"
    numbers_path.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    written[numbers_path.name] = sha256_file(numbers_path)
    _style()
    figures = {
        FIGURE_STEM: {"dimensions_mm": [183, 132],
                      "source_data": ["composition_source.csv", "partitions_source.csv", "roles_source.csv"],
                      "outputs": _save(study_area_figure(sources["boundaries"], composition, stages, partitions,
                                                         roles), figures_dir, FIGURE_STEM)},
        BALANCE_STEM: {"dimensions_mm": [183, 68], "source_data": ["partition_balance_source.csv"],
                       "outputs": _save(balance_figure(balance), figures_dir, BALANCE_STEM)},
    }
    manifest = {
        "spec": SPEC, "inputs": inputs, "reproduced_published": checks, "outputs": written, "figures": figures,
        "generator_sha256": sha256_file(Path(__file__)),
        "outcomes_read": False, "models_opened": False, "estimates_recomputed": False,
        "preparation_report_reread": "band shares and score summaries stored on 2026-07-17, before model fitting",
        "boundaries_use": "drawn only; never joined to dwellings, used as a model input or used to filter records",
        "visual_review": "pending",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    return manifest
