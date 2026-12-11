from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import pandas as pd

from property_energy.data_prep.cities import CITY_SPECS, LOCAL_REVIEW, CitySpec
from property_energy.data_prep.config import MULTICITY_RULE_VERSION, SplitRules
from property_energy.data_prep.pipeline import (
    PreparationResult,
    prepare_epc_splits,
)
from property_energy.data_prep.reporting import (
    CITY_ARTIFACT_NAMES,
    sha256_file,
    verify_checksum_manifest,
)


EXPECTED_COMPLETE_TOTALS = {
    "raw_certificates": 1_349_920,
    "out_of_scope_certificates": 1,
    "in_scope_certificates": 1_349_919,
    "selected_latest": 1_029_500,
    "removed_invalid_latest": 819,
    "eligible_latest": 1_028_681,
}


@dataclass(frozen=True)
class MultiCityPreparationResult:
    output_root: Path
    summary: pd.DataFrame
    source_overlaps: dict[str, dict[str, int]]


def _read_identity_sets(source: Path) -> tuple[set[str], set[str]]:
    certificates: set[str] = set()
    uprns: set[str] = set()
    for chunk in pd.read_csv(
        source,
        usecols=["certificate_number", "uprn"],
        dtype="string",
        chunksize=100_000,
        low_memory=False,
    ):
        certificates.update(
            chunk["certificate_number"]
            .dropna()
            .str.strip()
            .loc[lambda values: values.ne("")]
        )
        uprns.update(
            chunk["uprn"]
            .dropna()
            .str.strip()
            .loc[lambda values: values.ne("")]
        )
    return certificates, uprns


def validate_cross_city_source_isolation(
    city_specs: tuple[CitySpec, ...],
    data_root: Path,
) -> dict[str, dict[str, int]]:
    identities = {
        city.slug: _read_identity_sets(city.source_path(data_root))
        for city in city_specs
    }
    certificate_overlaps: dict[str, int] = {}
    uprn_overlaps: dict[str, int] = {}
    for left_index, left in enumerate(city_specs):
        for right in city_specs[left_index + 1 :]:
            key = f"{left.slug}__{right.slug}"
            certificate_count = len(
                identities[left.slug][0] & identities[right.slug][0]
            )
            uprn_count = len(
                identities[left.slug][1] & identities[right.slug][1]
            )
            certificate_overlaps[key] = certificate_count
            uprn_overlaps[key] = uprn_count
            if certificate_count:
                raise ValueError(
                    f"Cross-city certificate overlap for {key}: "
                    f"{certificate_count}"
                )
            if uprn_count:
                raise ValueError(
                    f"Cross-city UPRN overlap for {key}: {uprn_count}"
                )
    return {
        "certificate": certificate_overlaps,
        "uprn": uprn_overlaps,
    }


def validate_city_output(
    output_dir: Path,
    city: CitySpec,
    source_path: Path,
    split_rules: SplitRules | None = None,
) -> dict[str, Any]:
    actual_names = {
        path.name for path in output_dir.iterdir() if path.is_file()
    }
    if actual_names != set(CITY_ARTIFACT_NAMES):
        raise ValueError(f"City artifact set mismatch for {city.slug}")
    verify_checksum_manifest(output_dir)

    config = json.loads(
        (output_dir / "config.json").read_text(encoding="utf-8")
    )
    if config["city"]["slug"] != city.slug:
        raise ValueError(f"City metadata mismatch for {city.slug}")
    if config["rule_version"] != MULTICITY_RULE_VERSION:
        raise ValueError(f"Rule version mismatch for {city.slug}")
    if split_rules is not None:
        expected_rules = json.loads(json.dumps(asdict(split_rules)))
        if config["split_rules"] != expected_rules:
            raise ValueError(f"Split rule mismatch for {city.slug}")

    current_source_hash = sha256_file(source_path)
    if config["source_sha256"] != current_source_hash:
        raise ValueError(f"Source hash mismatch for {city.slug}")
    return config


def _summary_row(city: CitySpec, config: dict[str, Any]) -> dict[str, Any]:
    counts = config["stage_counts"]
    return {
        "city_code": city.code,
        "city_name": city.name,
        "city_slug": city.slug,
        "role": city.role,
        **counts,
        "source_sha256": config["source_sha256"],
    }


def _remove_staging(
    staging: Path,
    output_root: Path,
    city: CitySpec,
) -> None:
    if not staging.exists():
        return

    resolved_root = output_root.resolve()
    resolved_staging = staging.resolve()
    if resolved_staging.parent != resolved_root:
        raise RuntimeError(
            f"Refusing staging cleanup outside output root: {staging}"
        )
    if resolved_staging.name != f".{city.slug}.staging":
        raise RuntimeError(f"Refusing unexpected staging cleanup: {staging}")
    shutil.rmtree(resolved_staging)


def _write_root_artifacts(
    output_root: Path,
    city_specs: tuple[CitySpec, ...],
    summary: pd.DataFrame,
    overlaps: dict[str, dict[str, int]],
) -> None:
    summary_path = output_root / "multicity_summary.csv"
    config_path = output_root / "multicity_config.json"
    summary.to_csv(summary_path, index=False)
    config = {
        "rule_version": MULTICITY_RULE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cities": [city.slug for city in city_specs],
        "source_hashes": dict(
            zip(summary["city_slug"], summary["source_sha256"])
        ),
        "aggregate_stage_counts": {
            column: int(summary[column].sum())
            for column in EXPECTED_COMPLETE_TOTALS
        },
        "cross_city_overlaps": overlaps,
        "approved_exceptions": {
            "out_of_scope_certificate": LOCAL_REVIEW.get("solihull_certificate"),
            "large_building": "Manchester, 514 dwellings" if LOCAL_REVIEW else None,
        },
    }
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    root_hashes = {
        "multicity_summary.csv": sha256_file(summary_path),
        "multicity_config.json": sha256_file(config_path),
        **{
            f"{city.slug}/checksums.sha256": sha256_file(
                output_root / city.slug / "checksums.sha256"
            )
            for city in city_specs
        },
    }
    (output_root / "checksums.sha256").write_text(
        "".join(
            f"{digest}  {name}\n" for name, digest in root_hashes.items()
        ),
        encoding="utf-8",
    )


def _validate_known_complete_exceptions(output_root: Path) -> None:
    if not LOCAL_REVIEW:
        raise ValueError("Set SHAPE_PRIVATE_REVIEW to the locally verified exception record for these authority extracts.")
    out_of_scope = []
    for city in CITY_SPECS:
        frame = pd.read_csv(
            output_root / city.slug / "out_of_scope_records.csv",
            dtype={"certificate_number": "string"},
        )
        if not frame.empty:
            out_of_scope.extend(
                zip(
                    frame["city_code"].astype(str),
                    frame["certificate_number"].astype(str),
                    frame["reason_codes"].astype(str),
                )
            )
    expected_scope = [
        (
            "E08000029",
            LOCAL_REVIEW.get("solihull_certificate"),
            "out_of_scope_local_authority",
        )
    ]
    if out_of_scope != expected_scope:
        raise ValueError(
            f"Known scope exception mismatch: expected={expected_scope}, "
            f"actual={out_of_scope}"
        )

    review = pd.read_csv(
        output_root
        / "E08000003_Manchester"
        / "large_building_review.csv"
    )
    observed_review = review.loc[
        :,
        ["group_size", "postcode_normalized", "review_status"],
    ].to_dict("records")
    expected_review = [
        {
            "group_size": 514,
            "postcode_normalized": LOCAL_REVIEW["manchester_postcode"],
            "review_status": "verified_coherent_large_building",
        }
    ]
    if observed_review != expected_review:
        raise ValueError(
            f"Known large-building review mismatch: "
            f"expected={expected_review}, actual={observed_review}"
        )


def prepare_multicity_epc(
    *,
    data_root: Path,
    output_root: Path,
    city_specs: tuple[CitySpec, ...] = CITY_SPECS,
    split_rules: SplitRules | None = None,
    resume: bool = False,
    enforce_expected_profile: bool = True,
) -> MultiCityPreparationResult:
    data_root = Path(data_root)
    output_root = Path(output_root)
    split_rules = split_rules or SplitRules()
    if output_root.exists() and not resume:
        raise FileExistsError(
            "Output root already exists; use --resume or choose a new "
            f"version: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    overlaps = validate_cross_city_source_isolation(city_specs, data_root)

    rows = []
    for city in city_specs:
        source = city.source_path(data_root)
        final = output_root / city.slug
        staging = output_root / f".{city.slug}.staging"
        if final.exists():
            if not resume:
                raise FileExistsError(f"City output already exists: {final}")
            config = validate_city_output(
                final,
                city,
                source,
                split_rules,
            )
            rows.append(_summary_row(city, config))
            continue

        if staging.exists():
            _remove_staging(staging, output_root, city)
        try:
            result: PreparationResult = prepare_epc_splits(
                source,
                staging,
                city_spec=city,
                split_rules=split_rules,
            )
            staging.replace(final)
            result = replace(result, output_dir=final)
            config = validate_city_output(
                final,
                city,
                source,
                split_rules,
            )
            rows.append(_summary_row(city, config))
        except Exception:
            if staging.exists():
                _remove_staging(staging, output_root, city)
            raise

    summary = pd.DataFrame(rows)
    if enforce_expected_profile and city_specs == CITY_SPECS:
        actual = {
            key: int(summary[key].sum())
            for key in EXPECTED_COMPLETE_TOTALS
        }
        if actual != EXPECTED_COMPLETE_TOTALS:
            raise ValueError(
                f"Complete source profile mismatch: "
                f"expected={EXPECTED_COMPLETE_TOTALS}, actual={actual}"
            )
        _validate_known_complete_exceptions(output_root)

    _write_root_artifacts(output_root, city_specs, summary, overlaps)
    return MultiCityPreparationResult(output_root, summary, overlaps)
