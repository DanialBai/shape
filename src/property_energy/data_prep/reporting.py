from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

from property_energy.config import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    TARGETS,
    TEXT_FEATURES,
)
from property_energy.data_prep.cities import CitySpec
from property_energy.data_prep.config import (
    MODEL_OUTPUT_COLUMNS,
    RAW_TO_MODEL,
    CleaningRules,
    SplitRules,
)
from property_energy.data_prep.splitting import score_band


CITY_ARTIFACT_NAMES: tuple[str, ...] = (
    "train_set.xlsx",
    "val_set.xlsx",
    "test_set.xlsx",
    "split_manifest.csv",
    "cleaning_audit.csv",
    "removed_records.csv",
    "out_of_scope_records.csv",
    "superseded_certificates.csv",
    "ambiguous_identity_records.csv",
    "large_building_review.csv",
    "distribution_report.xlsx",
    "target_distributions.png",
    "config.json",
    "checksums.sha256",
)
MAJOR_CATEGORY_MIN_PROPORTION = 0.01


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum_manifest(output_dir: Path) -> dict[str, str]:
    output_dir = Path(output_dir)
    checksum_path = output_dir / "checksums.sha256"
    if not checksum_path.is_file():
        raise ValueError(f"Missing checksum manifest: {checksum_path}")

    expected: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or not digest or not name:
            raise ValueError(f"Invalid checksum line: {line!r}")
        expected[name] = digest

    actual_names = {
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("*")
        if path.is_file() and path.name != "checksums.sha256"
    }
    if actual_names != set(expected):
        raise ValueError(
            f"Checksum file set mismatch: expected={sorted(expected)}, "
            f"actual={sorted(actual_names)}"
        )

    for name, digest in expected.items():
        actual = sha256_file(output_dir / name)
        if actual != digest:
            raise ValueError(
                f"Checksum mismatch for {name}: "
                f"expected={digest}, actual={actual}"
            )
    return expected


def make_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(RAW_TO_MODEL) - set(frame.columns))
    if missing:
        raise ValueError("Missing raw model columns: " + ", ".join(missing))
    result = frame.loc[:, list(RAW_TO_MODEL)].rename(columns=RAW_TO_MODEL).copy()
    for column in (*CATEGORICAL_FEATURES, *TEXT_FEATURES):
        result[column] = (
            result[column]
            .where(result[column].notna(), "Unknown")
            .astype(str)
            .str.strip()
            .replace("", "Unknown")
        )
    for column in NUMERICAL_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["PHOTO_SUPPLY"] = result["PHOTO_SUPPLY"].fillna(0.0)
    for target in TARGETS:
        result[target] = pd.to_numeric(result[target], errors="raise")
    result = result.loc[:, list(MODEL_OUTPUT_COLUMNS)]
    if tuple(result.columns) != MODEL_OUTPUT_COLUMNS:
        raise ValueError("Model output columns do not match approved boundary")
    return result


def _pairwise_overlaps(
    frame: pd.DataFrame,
    *,
    key: str,
    split_names: tuple[str, ...],
) -> dict[str, int]:
    sets = {
        split: set(frame.loc[frame["split"].eq(split), key].astype(str))
        for split in split_names
    }
    overlaps: dict[str, int] = {}
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            overlaps[f"{left}__{right}"] = len(sets[left] & sets[right])
    return overlaps


def validate_prepared_data(
    assigned: pd.DataFrame,
    rules: SplitRules,
) -> dict[str, Any]:
    required = {
        "dwelling_key",
        "building_group_key",
        "split",
        "current_energy_efficiency",
        "environment_impact_current",
        "property_type",
        "construction_age_band",
    }
    missing = sorted(required - set(assigned.columns))
    if missing:
        raise ValueError("Missing validation columns: " + ", ".join(missing))
    if assigned["dwelling_key"].duplicated().any():
        raise ValueError("dwelling keys are not unique after latest selection")
    unknown_splits = sorted(set(assigned["split"]) - set(rules.split_names))
    if unknown_splits:
        raise ValueError("Unknown split labels: " + ", ".join(unknown_splits))

    dwelling_overlaps = _pairwise_overlaps(
        assigned,
        key="dwelling_key",
        split_names=rules.split_names,
    )
    building_overlaps = _pairwise_overlaps(
        assigned,
        key="building_group_key",
        split_names=rules.split_names,
    )
    if any(dwelling_overlaps.values()):
        raise ValueError("dwelling keys overlap across splits")
    if any(building_overlaps.values()):
        raise ValueError("building groups overlap across splits")

    total = len(assigned)
    actual_ratios = assigned["split"].value_counts(normalize=True)
    ratio_errors = {
        split: abs(float(actual_ratios.get(split, 0.0)) - ratio)
        for split, ratio in zip(rules.split_names, rules.ratios)
    }
    if any(error > rules.size_tolerance for error in ratio_errors.values()):
        raise ValueError(f"split ratio tolerance failed: {ratio_errors}")

    target_means = assigned.groupby("split")[[
        "current_energy_efficiency",
        "environment_impact_current",
    ]].mean()
    for column in target_means:
        if float(target_means[column].max() - target_means[column].min()) > (
            rules.target_mean_tolerance
        ):
            raise ValueError(f"target mean tolerance failed for {column}")

    category_failures: list[str] = []
    for column in ("property_type", "construction_age_band"):
        global_proportions = assigned[column].fillna("Unknown").value_counts(
            normalize=True
        )
        major = global_proportions[
            global_proportions >= MAJOR_CATEGORY_MIN_PROPORTION
        ].index
        split_proportions = pd.crosstab(
            assigned["split"],
            assigned[column].fillna("Unknown"),
            normalize="index",
        ).reindex(index=rules.split_names, columns=major, fill_value=0.0)
        for category in major:
            spread = float(
                split_proportions[category].max()
                - split_proportions[category].min()
            )
            if spread > rules.category_tolerance:
                category_failures.append(f"{column}:{category}:{spread:.6f}")
    if category_failures:
        raise ValueError(
            "category tolerance failed: " + ", ".join(category_failures)
        )

    return {
        "total_rows": total,
        "split_counts": {
            split: int(assigned["split"].eq(split).sum())
            for split in rules.split_names
        },
        "actual_ratios": {
            split: float(actual_ratios.get(split, 0.0))
            for split in rules.split_names
        },
        "ratio_errors": ratio_errors,
        "target_means": target_means.to_dict(orient="index"),
        "dwelling_overlaps": dwelling_overlaps,
        "building_overlaps": building_overlaps,
    }


def build_distribution_tables(
    assigned: pd.DataFrame,
    rules: SplitRules,
) -> dict[str, pd.DataFrame]:
    split_order = list(rules.split_names)
    summary = pd.DataFrame(
        {
            "split": split_order,
            "rows": [
                int(assigned["split"].eq(split).sum()) for split in split_order
            ],
            "buildings": [
                int(
                    assigned.loc[
                        assigned["split"].eq(split), "building_group_key"
                    ].nunique()
                )
                for split in split_order
            ],
        }
    )
    summary["row_ratio"] = summary["rows"] / max(len(assigned), 1)

    target_stats = assigned.groupby("split")[[
        "current_energy_efficiency",
        "environment_impact_current",
    ]].describe(percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]).reindex(split_order)
    target_stats.columns = [
        f"{target}_{statistic}"
        for target, statistic in target_stats.columns.to_flat_index()
    ]
    sap_bands = pd.crosstab(
        assigned["split"],
        score_band(assigned["current_energy_efficiency"]),
        normalize="index",
    ).reindex(index=split_order, columns=["A", "B", "C", "D", "E", "F", "G"])
    ei_bands = pd.crosstab(
        assigned["split"],
        score_band(assigned["environment_impact_current"]),
        normalize="index",
    ).reindex(index=split_order, columns=["A", "B", "C", "D", "E", "F", "G"])
    property_type = pd.crosstab(
        assigned["split"],
        assigned["property_type"].fillna("Unknown"),
        normalize="index",
    ).reindex(split_order)
    construction_age = pd.crosstab(
        assigned["split"],
        assigned["construction_age_band"].fillna("Unknown"),
        normalize="index",
    ).reindex(split_order)
    missingness = pd.DataFrame(
        {
            split: assigned.loc[assigned["split"].eq(split)].isna().mean()
            for split in split_order
        }
    )
    return {
        "Summary": summary,
        "Target_Stats": target_stats.reset_index(),
        "SAP_Bands": sap_bands.reset_index(),
        "EI_Bands": ei_bands.reset_index(),
        "Property_Type": property_type.reset_index(),
        "Construction_Age": construction_age.reset_index(),
        "Missingness": missingness.reset_index(names="column"),
    }


def runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "openpyxl": openpyxl.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _write_json(data: dict[str, Any], path: Path) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _write_target_distribution_plot(
    assigned: pd.DataFrame,
    split_rules: SplitRules,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    targets = (
        ("current_energy_efficiency", "SAP"),
        ("environment_impact_current", "EI"),
    )
    for axis, (column, label) in zip(axes, targets):
        for split in split_rules.split_names:
            values = assigned.loc[assigned["split"].eq(split), column]
            if not values.empty:
                axis.hist(
                    values,
                    bins=np.arange(0.5, 101.5, 2.0),
                    density=True,
                    histtype="step",
                    linewidth=1.5,
                    label=split,
                )
        axis.set_title(f"{label} distribution")
        axis.set_xlabel("Score")
        axis.set_ylabel("Density")
        axis.set_xlim(1, 100)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_prepared_artifacts(
    *,
    output_dir: Path,
    assigned: pd.DataFrame,
    model_splits: dict[str, pd.DataFrame],
    split_manifest: pd.DataFrame,
    cleaning_audit: pd.DataFrame,
    removed_records: pd.DataFrame,
    out_of_scope_records: pd.DataFrame,
    superseded_certificates: pd.DataFrame,
    ambiguous_records: pd.DataFrame,
    large_building_review: pd.DataFrame,
    cleaning_rules: CleaningRules,
    split_rules: SplitRules,
    source_path: Path,
    source_sha256: str,
    stage_counts: dict[str, int],
    split_objective: float,
    city_spec: CitySpec | None,
    rule_version: str,
) -> dict[str, str]:
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; choose a new version: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)

    for split_name, frame in model_splits.items():
        frame.to_excel(
            output_dir / f"{split_name}_set.xlsx",
            index=False,
            sheet_name="Sheet1",
        )
    split_manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    cleaning_audit.to_csv(output_dir / "cleaning_audit.csv", index=False)
    removed_records.to_csv(output_dir / "removed_records.csv", index=False)
    out_of_scope_records.to_csv(
        output_dir / "out_of_scope_records.csv",
        index=False,
    )
    superseded_certificates.to_csv(
        output_dir / "superseded_certificates.csv",
        index=False,
    )
    ambiguous_records.to_csv(
        output_dir / "ambiguous_identity_records.csv",
        index=False,
    )
    large_building_review.to_csv(
        output_dir / "large_building_review.csv",
        index=False,
    )

    tables = build_distribution_tables(assigned, split_rules)
    with pd.ExcelWriter(
        output_dir / "distribution_report.xlsx",
        engine="openpyxl",
    ) as writer:
        for sheet_name, table in tables.items():
            table.to_excel(writer, sheet_name=sheet_name, index=False)
    _write_target_distribution_plot(
        assigned,
        split_rules,
        output_dir / "target_distributions.png",
    )

    config = {
        "source_path": str(source_path.resolve()),
        "source_sha256": source_sha256,
        "rule_version": rule_version,
        "address_normalization_version": "address_v1",
        "city": (
            None
            if city_spec is None
            else {
                "code": city_spec.code,
                "name": city_spec.name,
                "label": city_spec.label,
                "role": city_spec.role,
                "slug": city_spec.slug,
            }
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cleaning_rules": asdict(cleaning_rules),
        "split_rules": asdict(split_rules),
        "stage_counts": stage_counts,
        "split_objective": split_objective,
        "runtime_versions": runtime_versions(),
    }
    _write_json(config, output_dir / "config.json")

    artifact_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "checksums.sha256"
    }
    checksum_lines = [
        f"{digest}  {name}" for name, digest in artifact_hashes.items()
    ]
    (output_dir / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return artifact_hashes
