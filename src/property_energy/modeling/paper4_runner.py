"""Paper 4 segment pooling study: stages, outcome loader and access ledger.

Registered in
``docs/superpowers/specs/2026-11-14-paper4-segment-pooling-registration.md``
(§10). The author's approval of 2026-11-14 covers ``preflight`` (outcome-blind),
``reproduce`` and ``pilot`` only. Every SAP or EI read goes through
:func:`read_outcomes`, which admits only the rows, targets and stage of the
access plan written by the preflight, and appends each read to this study's
hash-chained ledger. Later stages refuse to run until the registration records
the author's decision after the pilot report.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES
from property_energy.data_prep.cities import CITY_BY_SLUG, CitySpec
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_training as training
from property_energy.modeling.provenance import canonical_json_sha256
from property_energy.modeling.wp5_execution import city_workbook_path
from property_energy.modeling.wp5_protocol import WP5_REGISTRY_COLUMNS
from property_energy.modeling.wp5_runner import feature_frame_sha256, read_feature_only_workbook

LEDGER_NAME = "access_ledger.json"
ZERO_HASH = "0" * 64
# "develop" was added by the author's gate decision of 2026-11-15 (registration §16), which
# authorises §10 steps 4-9. Later stages join this tuple as they are implemented.
AUTHORISED_STAGES: tuple[str, ...] = ("preflight", "reproduce", "pilot", "develop")
# The one-time unsealing (§10 step 8) is authorised by data, not code: the author's confirmation,
# recorded after the freeze in this access-plan file, so that no frozen module changes.
UNSEAL_AUTHORISATION = "unseal_authorisation.json"
LATER_STAGES: tuple[str, ...] = ()
REPRODUCTION_TOLERANCE = 1e-9
MULTICITY_WESTMINSTER = (
    design.REPOSITORY_ROOT / "outputs" / "prepared_data" / "multicity_building_grouped_v1" / "E09000033_Westminster"
)
WP1_MODELS_DIR = design.FOUNDATION_OUTPUT_ROOT / "models"
WP5_POINT_DIR = design.FOUNDATION_OUTPUT_ROOT / "final_evaluation" / "point_predictions"
ROW_COLUMNS: tuple[str, ...] = (*WP5_REGISTRY_COLUMNS, "role", "fold", "tuning", *design.SCHEMES)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _log(root: Path, stage: str, message: str) -> None:
    line = f"{_now()} [{stage}] {message}"
    print(line, flush=True)
    log = Path(root) / "logs" / f"{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def ids_sha256(ids: Iterable[str]) -> str:
    return sha256("\n".join(str(value) for value in ids).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Hash-checked inputs
# ---------------------------------------------------------------------------


def _checksums(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            entries[name.lstrip("*").strip()] = digest
    return entries


def checked(path: Path, checksum_file: Path) -> str:
    """SHA-256 of ``path`` after matching it to its entry in ``checksum_file``."""
    path = Path(path)
    relative = path.relative_to(Path(checksum_file).parent).as_posix()
    expected = _checksums(checksum_file).get(relative)
    actual = sha256_file(path)
    if expected is None or actual != expected:
        raise ValueError(f"{path} does not match its recorded checksum")
    return actual


def protocol_registry(city: CitySpec, split: str) -> tuple[pd.DataFrame, str]:
    path = design.WP5_PROTOCOL_DIR / "city_registries" / city.slug / f"{split}.csv"
    digest = checked(path, design.WP5_PROTOCOL_DIR / "checksums.sha256")
    frame = pd.read_csv(path, dtype={"certificate_number": str, "split_row_id": str, "building_group_key": str})
    frame = frame.loc[:, list(WP5_REGISTRY_COLUMNS)]
    if frame["workbook_row"].astype(int).tolist() != list(range(len(frame))):
        raise ValueError(f"{city.slug} {split} registry does not preserve workbook order")
    return frame, digest


def previously_read_groups(city: CitySpec) -> tuple[frozenset[str], dict[str, Any]]:
    """Building groups of the WP5 few-shot manifest and of Paper 2 sets C and D."""
    manifest_path = design.WP5_PROTOCOL_DIR / "fewshot_manifest.csv"
    manifest_hash = checked(manifest_path, design.WP5_PROTOCOL_DIR / "checksums.sha256")
    manifest = pd.read_csv(manifest_path, dtype={"building_group_key": str, "city_slug": str})
    fewshot = frozenset(manifest.loc[manifest["city_slug"].eq(city.slug), "building_group_key"].astype(str))
    record = _read_json(design.SEAM_PREPARE_DIR / "prepare_record.json")["cities"][city.slug]["files"]
    groups: dict[str, frozenset[str]] = {}
    hashes = {"wp5_fewshot_manifest": manifest_hash}
    for name in ("confirmation_registry.csv", "directed_manifest.csv"):
        path = design.SEAM_PREPARE_DIR / city.slug / name
        digest = sha256_file(path)
        if digest != record[name]:
            raise ValueError(f"{path} does not match the Paper 2 prepare record")
        hashes[f"paper2_{name}"] = digest
        groups[name] = frozenset(pd.read_csv(path, dtype={"building_group_key": str})["building_group_key"].astype(str))
    excluded = fewshot | groups["confirmation_registry.csv"] | groups["directed_manifest.csv"]
    summary = {
        "hashes": hashes,
        "wp5_fewshot_groups": len(fewshot),
        "paper2_confirmation_groups": len(groups["confirmation_registry.csv"]),
        "paper2_directed_groups": len(groups["directed_manifest.csv"]),
        "excluded_groups": len(excluded),
    }
    return excluded, summary


# ---------------------------------------------------------------------------
# Preflight (outcome-blind)
# ---------------------------------------------------------------------------


def _city_dir(root: Path, city: CitySpec) -> Path:
    return Path(root) / "preflight" / city.slug


def _feature_rows(city: CitySpec, split: str, registry: pd.DataFrame, wanted: pd.DataFrame) -> pd.DataFrame:
    workbook = city_workbook_path(city, split)
    frame = read_feature_only_workbook(workbook)
    if len(frame) != len(registry):
        raise ValueError(f"{city.slug} {split} workbook and registry differ in length")
    frame.index = pd.Index(registry["split_row_id"].astype(str), name="split_row_id")
    return frame.loc[wanted["split_row_id"].astype(str)]


def stage_preflight(root: Path = design.STUDY_ROOT) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    record: dict[str, Any] = {
        "schema_version": design.SCHEMA_VERSION,
        "registration": design.REGISTRATION,
        "created_at_utc": _now(),
        "outcome_columns_read": False,
        "cities": {},
        "inputs": {},
        "outputs": {},
    }
    if not (root / LEDGER_NAME).exists():
        _write_json(root / LEDGER_NAME, {"schema_version": design.SCHEMA_VERSION, "registration": design.REGISTRATION, "events": []})
    for city in design.ALL_CITIES:
        _log(root, "preflight", f"{city.slug}: registries and allocation")
        splits = ("train", "val", "test") if city.role == "source" else ("train", "val")
        registries: dict[str, pd.DataFrame] = {}
        for split in splits:
            registries[split], record["inputs"][f"{city.slug}/{split}_registry"] = protocol_registry(city, split)
        summary: dict[str, Any] = {}
        if city.role == "source":
            development = pd.concat([registries["train"], registries["val"]], ignore_index=True)
            confirmation = registries["test"].copy()
            if len(development) != design.WESTMINSTER_DEVELOPMENT_ROWS:
                raise ValueError("Westminster development pool size differs from the registration")
            if len(confirmation) != design.WESTMINSTER_TEST_ROWS or confirmation["building_group_key"].nunique() != design.WESTMINSTER_TEST_GROUPS:
                raise ValueError("Westminster test partition differs from the registration")
            confirmation_role = design.CONFIRMATION_SECONDARY
        else:
            excluded, exclusion = previously_read_groups(city)
            summary["exclusions"] = exclusion
            record["inputs"].update({f"{city.slug}/{name}": value for name, value in exclusion["hashes"].items()})
            pool = design.never_read_pool(pd.concat([registries["train"], registries["val"]], ignore_index=True), excluded)
            pool_groups = int(pool["building_group_key"].nunique())
            if len(pool) != design.EXPECTED_POOL_ROWS[city.slug] or pool_groups != design.EXPECTED_POOL_GROUPS[city.slug]:
                raise ValueError(f"{city.slug} never-read pool differs from registration §3.3")
            confirmation, development = design.allocate_external(pool, city_code=city.code)
            confirmation_role = design.CONFIRMATION
            summary["pool_rows"] = len(pool)
            summary["pool_groups"] = pool_groups
            summary["confirmation_target"] = design.confirmation_target(len(pool))
            summary["reserve_rows"] = len(pool) - len(confirmation) - len(development)
        development = design.assign_folds(development, city_code=city.code).assign(role=design.DEVELOPMENT)
        confirmation = confirmation.assign(role=confirmation_role, fold=-1, tuning=False)
        rows = pd.concat([development, confirmation], ignore_index=True)
        if rows["split_row_id"].duplicated().any():
            raise ValueError(f"{city.slug} roles overlap")
        if rows.groupby("building_group_key")["role"].nunique().gt(1).any():
            raise ValueError(f"{city.slug} a building group spans two roles")
        _log(root, "preflight", f"{city.slug}: feature-only workbook reads")
        features = pd.concat(
            [
                _feature_rows(city, split, registries[split], rows.loc[rows["split"].eq(split)])
                for split in splits
                if rows["split"].eq(split).any()
            ]
        )
        features = features.loc[rows["split_row_id"].astype(str)]
        segments = design.segment_frame(features.loc[:, ["PROPERTY_TYPE", "CONSTRUCTION_AGE_BAND"]])
        rows = pd.concat([rows.reset_index(drop=True), segments.reset_index(drop=True)], axis=1).loc[:, list(ROW_COLUMNS)]
        directory = _city_dir(root, city)
        directory.mkdir(parents=True, exist_ok=True)
        rows.to_csv(directory / "rows.csv", index=False)
        features.to_pickle(directory / "features.pkl")
        development_rows = rows.loc[rows["role"].eq(design.DEVELOPMENT)]
        tables = []
        for scheme in design.SCHEMES:
            table = design.segment_table(development_rows[scheme], development_rows["building_group_key"])
            table.insert(0, "scheme", scheme)
            tables.append(table)
            modelled = set(design.modelled_segments(table))
            fallback = ~development_rows[scheme].isin(modelled)
            summary[f"{scheme}_modelled_segments"] = sorted(modelled)
            summary[f"{scheme}_fallback_share"] = float(fallback.mean())
        pd.concat(tables, ignore_index=True).to_csv(directory / "segments.csv", index=False)
        summary.update(
            {
                "development_rows": int(len(development_rows)),
                "development_groups": int(development_rows["building_group_key"].nunique()),
                "confirmation_role": confirmation_role,
                "confirmation_rows": int(rows["role"].eq(confirmation_role).sum()),
                "confirmation_groups": int(rows.loc[rows["role"].eq(confirmation_role), "building_group_key"].nunique()),
                "fold_rows": development_rows["fold"].value_counts().sort_index().astype(int).to_dict(),
                "tuning_rows": int(development_rows["tuning"].sum()),
                "feature_frame_sha256": feature_frame_sha256(features.reset_index(drop=True)),
            }
        )
        record["cities"][city.slug] = summary
        for name in ("rows.csv", "features.pkl", "segments.csv"):
            record["outputs"][f"{city.slug}/{name}"] = sha256_file(directory / name)
    _log(root, "preflight", "Westminster canonical against multicity copy")
    record["westminster_identity"] = westminster_identity()
    record["access_plan"] = access_plan(root)
    record["seconds"] = perf_counter() - started
    _write_json(root / "preflight" / "preflight_record.json", record)
    _log(root, "preflight", f"complete in {record['seconds']:.0f} s")
    return root / "preflight" / "preflight_record.json"


def westminster_identity() -> dict[str, Any]:
    """Canonical and multicity Westminster workbooks hold the same ordered model inputs (as WP5 verified)."""
    result: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        canonical = feature_frame_sha256(read_feature_only_workbook(city_workbook_path(design.SOURCE_CITY, split)))
        multicity = feature_frame_sha256(read_feature_only_workbook(MULTICITY_WESTMINSTER / f"{split}_set.xlsx"))
        if canonical != multicity:
            raise ValueError(f"Westminster {split} canonical and multicity feature frames differ")
        result[split] = canonical
    return result


def access_plan(root: Path) -> dict[str, Any]:
    """The only outcome reads later stages may make (registration §10)."""
    allocation_hash = checked(design.WP1_ALLOCATION, design.WP1_ALLOCATION.parent / "checksums.sha256")
    allocation = pd.read_csv(design.WP1_ALLOCATION, dtype={"split_row_id": str})
    westminster = load_rows(root, design.SOURCE_CITY, verify=False)
    train_ids = westminster.loc[westminster["split"].eq("train"), "split_row_id"].astype(str)
    development_ids = set(allocation.loc[allocation["allocation"].eq(design.WP1_DEVELOPMENT_ROLE), "split_row_id"].astype(str))
    val_ids = westminster.loc[westminster["split"].eq("val") & westminster["split_row_id"].isin(development_ids), "split_row_id"].astype(str)
    plan: dict[str, Any] = {
        "wp1_validation_allocation_sha256": allocation_hash,
        "reproduce": {
            design.SOURCE_CITY.slug: {
                "targets": list(design.TARGETS),
                "rows_sha256": ids_sha256(sorted([*train_ids, *val_ids])),
                "rows": int(len(train_ids) + len(val_ids)),
            }
        },
        "pilot": {},
    }
    for slug in design.PILOT_CITY_SLUGS:
        rows = load_rows(root, CITY_BY_SLUG[slug], verify=False)
        ids = rows.loc[rows["role"].eq(design.DEVELOPMENT), "split_row_id"].astype(str)
        plan["pilot"][slug] = {"targets": list(design.PILOT_TARGETS), "rows_sha256": ids_sha256(sorted(ids)), "rows": int(len(ids))}
    return plan


ACCESS_PLANS_DIR = "access_plans"


def development_access_plan(root: Path) -> dict[str, Any]:
    """Registration §10 step 4: SAP and EI of every city's development pool (row hashes only, outcome-blind)."""
    root = Path(root)
    preflight_record(root)
    plan: dict[str, Any] = {
        "stage": "develop",
        "registration_step": "§10 step 4",
        "created_at_utc": _now(),
        "preflight_record_sha256": sha256_file(root / "preflight" / "preflight_record.json"),
        "cities": {},
    }
    for city in design.ALL_CITIES:
        rows = load_rows(root, city)
        ids = rows.loc[rows["role"].eq(design.DEVELOPMENT), "split_row_id"].astype(str)
        plan["cities"][city.slug] = {"targets": list(design.TARGETS), "rows_sha256": ids_sha256(sorted(ids)), "rows": int(len(ids))}
    return plan


def write_access_plan(root: Path, stage: str) -> Path:
    """Write a later stage's access plan once (at the author's gate); never overwrite it."""
    if stage != "develop":
        raise ValueError(f"no access-plan builder for stage {stage!r}")
    path = Path(root) / ACCESS_PLANS_DIR / f"{stage}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    _write_json(path, development_access_plan(root))
    return path


def stage_access_plan(root: Path, stage: str, city: CitySpec) -> dict[str, Any] | None:
    """A stage's grant for ``city``: from the preflight record, or from the stage's access-plan addendum."""
    root = Path(root)
    record = preflight_record(root)
    if stage in record["access_plan"]:
        return record["access_plan"][stage].get(city.slug)
    path = root / ACCESS_PLANS_DIR / f"{stage}.json"
    if not path.exists():
        return None
    plan = _read_json(path)
    if plan.get("stage") != stage or plan.get("preflight_record_sha256") != sha256_file(root / "preflight" / "preflight_record.json"):
        raise ValueError(f"the {stage} access plan does not match the preflight record")
    return plan["cities"].get(city.slug)


def preflight_record(root: Path, *, verify: bool = True) -> dict[str, Any]:
    record = _read_json(Path(root) / "preflight" / "preflight_record.json")
    if verify:
        for name, digest in record["outputs"].items():
            slug, filename = name.split("/", 1)
            if sha256_file(Path(root) / "preflight" / slug / filename) != digest:
                raise ValueError(f"preflight output {name} changed since the preflight")
    return record


def load_rows(root: Path, city: CitySpec, *, verify: bool = True) -> pd.DataFrame:
    directory = _city_dir(root, city)
    if verify:
        record = preflight_record(root, verify=False)
        if sha256_file(directory / "rows.csv") != record["outputs"][f"{city.slug}/rows.csv"]:
            raise ValueError(f"{city.slug} preflight rows changed")
    return pd.read_csv(
        directory / "rows.csv",
        dtype={"split_row_id": str, "certificate_number": str, "building_group_key": str, "dwelling_key": str,
               **{scheme: str for scheme in design.SCHEMES}},
        keep_default_na=False,
    )


def load_features(root: Path, city: CitySpec) -> pd.DataFrame:
    directory = _city_dir(root, city)
    record = preflight_record(root, verify=False)
    if sha256_file(directory / "features.pkl") != record["outputs"][f"{city.slug}/features.pkl"]:
        raise ValueError(f"{city.slug} preflight features changed")
    features = pd.read_pickle(directory / "features.pkl")
    if tuple(features.columns) != tuple(MODEL_FEATURES):
        raise ValueError("preflight features must hold exactly MODEL_FEATURES")
    return features


def load_segments(root: Path, city: CitySpec) -> pd.DataFrame:
    return pd.read_csv(_city_dir(root, city) / "segments.csv", keep_default_na=False)


# ---------------------------------------------------------------------------
# Access ledger and the authorised outcome loader
# ---------------------------------------------------------------------------


def verify_ledger(ledger: Mapping[str, Any]) -> None:
    prior = ZERO_HASH
    for sequence, event in enumerate(ledger.get("events", []), start=1):
        body = {key: value for key, value in event.items() if key != "event_sha256"}
        if (
            event.get("sequence") != sequence
            or event.get("prior_event_sha256") != prior
            or canonical_json_sha256(body) != event.get("event_sha256")
        ):
            raise ValueError("paper 4 access ledger chain is broken")
        prior = event["event_sha256"]


def read_ledger(root: Path) -> dict[str, Any]:
    path = Path(root) / LEDGER_NAME
    if not path.exists():
        return {"schema_version": design.SCHEMA_VERSION, "registration": design.REGISTRATION, "events": []}
    ledger = _read_json(path)
    verify_ledger(ledger)
    return ledger


def append_ledger_event(root: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    ledger = read_ledger(root)
    events = ledger["events"]
    full = {
        **dict(body),
        "sequence": len(events) + 1,
        "accessed_at_utc": _now(),
        "prior_event_sha256": events[-1]["event_sha256"] if events else ZERO_HASH,
    }
    event = {**full, "event_sha256": canonical_json_sha256(full)}
    events.append(event)
    _write_json(Path(root) / LEDGER_NAME, ledger)
    return event


def _read_targets(workbook: Path, workbook_rows: np.ndarray, targets: Sequence[str]) -> pd.DataFrame:
    if len(workbook_rows) == 0 or (np.diff(workbook_rows) <= 0).any():
        raise ValueError("outcome rows must be unique and ordered")
    wanted = set(int(value) for value in workbook_rows)
    frame = pd.read_excel(workbook, usecols=list(targets), skiprows=lambda row: row > 0 and (row - 1) not in wanted)
    if len(frame) != len(workbook_rows):
        raise ValueError("authorised outcome row count is invalid")
    values = frame.loc[:, list(targets)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 1.0).any() or (values > 100.0).any():
        raise ValueError("authorised outcomes are non-finite or out of range")
    return frame.loc[:, list(targets)].astype(float)


def _outcome_cache(root: Path, stage: str, city: CitySpec) -> Path:
    return Path(root) / "outcomes" / stage / f"{city.slug}.pkl"


def stage_authorised(root: Path, stage: str) -> bool:
    """The stages the code authorises, and the unsealing once the author's confirmation is on record."""
    if stage in AUTHORISED_STAGES:
        return True
    return stage == "unseal" and (Path(root) / ACCESS_PLANS_DIR / UNSEAL_AUTHORISATION).exists()


def read_outcomes(root: Path, *, stage: str, city: CitySpec, rows: pd.DataFrame) -> pd.DataFrame:
    """The only reader of SAP and EI in this study.

    ``rows`` must equal, as a set, the rows the preflight's access plan grants
    ``stage`` for ``city``. Each workbook read is ledgered; the stage's copy is
    cached and reused only when its hash matches the ledgered read.
    """
    if stage == "preflight" or not stage_authorised(root, stage):
        raise PermissionError(f"stage {stage!r} may not read outcomes")
    plan = stage_access_plan(root, stage, city)
    if plan is None:
        raise PermissionError(f"stage {stage!r} has no outcome role in {city.slug}")
    ids = rows["split_row_id"].astype(str)
    if ids.duplicated().any() or ids_sha256(sorted(ids)) != plan["rows_sha256"]:
        raise PermissionError("requested rows differ from the registered access plan")
    targets = tuple(plan["targets"])
    cache = _outcome_cache(root, stage, city)
    ledger = read_ledger(root)
    previous = [event for event in ledger["events"] if event["stage"] == stage and event["city_slug"] == city.slug]
    if cache.exists() and previous:
        outcomes = pd.read_pickle(cache)
        digest = canonical_json_sha256(outcomes.reset_index().astype(str).to_dict(orient="records"))
        if digest != previous[-1]["stage_outcome_sha256"]:
            raise ValueError("cached outcomes do not match the ledgered read")
        return outcomes.loc[ids]
    frames = []
    for split, block in rows.groupby("split", sort=True):
        block = block.sort_values("workbook_row", kind="stable")
        workbook = city_workbook_path(city, str(split))
        values = _read_targets(workbook, block["workbook_row"].astype(int).to_numpy(), targets)
        values.index = pd.Index(block["split_row_id"].astype(str), name="split_row_id")
        frames.append((str(split), block, workbook, values))
    outcomes = pd.concat([values for _, _, _, values in frames]).loc[ids]
    stage_digest = canonical_json_sha256(outcomes.reset_index().astype(str).to_dict(orient="records"))
    for split, block, workbook, values in frames:
        append_ledger_event(
            root,
            {
                "stage": stage,
                "city_slug": city.slug,
                "split": split,
                "targets": list(targets),
                "rows": int(len(block)),
                "rows_sha256": ids_sha256(block["split_row_id"].astype(str)),
                "workbook_sha256": sha256_file(workbook),
                "outcome_sha256": canonical_json_sha256(values.reset_index().astype(str).to_dict(orient="records")),
                "stage_outcome_sha256": stage_digest,
            },
        )
    cache.parent.mkdir(parents=True, exist_ok=True)
    outcomes.to_pickle(cache)
    return outcomes


# ---------------------------------------------------------------------------
# Reproduce (registration §4)
# ---------------------------------------------------------------------------


def _stored_predictions(path: Path, checksum_file: Path) -> pd.Series:
    checked(path, checksum_file)
    frame = pd.read_csv(path, dtype={"split_row_id": str})
    return pd.Series(frame["raw_prediction"].to_numpy(dtype=float), index=frame["split_row_id"].astype(str))


def stage_reproduce(root: Path = design.STUDY_ROOT, *, families: Sequence[str] = design.FAMILIES) -> Path:
    root = Path(root)
    preflight_record(root)
    city = design.SOURCE_CITY
    rows = load_rows(root, city)
    features = load_features(root, city)
    allocation = pd.read_csv(design.WP1_ALLOCATION, dtype={"split_row_id": str})
    development_ids = set(allocation.loc[allocation["allocation"].eq(design.WP1_DEVELOPMENT_ROLE), "split_row_id"].astype(str))
    train = rows.loc[rows["split"].eq("train")].sort_values("workbook_row", kind="stable")
    validation = rows.loc[rows["split"].eq("val")].sort_values("workbook_row", kind="stable")
    development = validation.loc[validation["split_row_id"].isin(development_ids)]
    test = rows.loc[rows["split"].eq("test")].sort_values("workbook_row", kind="stable")
    outcomes = read_outcomes(root, stage="reproduce", city=city, rows=pd.concat([train, development]))
    results: list[dict[str, Any]] = []
    for target in design.TARGETS:
        for family in families:
            started = perf_counter()
            request = training.FitRequest(
                family=family,
                target=target,
                fitting=features.loc[train["split_row_id"]],
                fitting_y=outcomes.loc[train["split_row_id"], target].to_numpy(),
                development=features.loc[development["split_row_id"]],
                development_y=outcomes.loc[development["split_row_id"], target].to_numpy(),
                predict={"validation": features.loc[validation["split_row_id"]], "test": features.loc[test["split_row_id"]]},
            )
            result, from_cache = training.cached_fit(root / "cache", request)
            model_dir = WP1_MODELS_DIR / family / target
            summary = _read_json(model_dir / "fit_summary.json")
            checked(model_dir / "fit_summary.json", model_dir / "checksums.sha256")
            stored_validation = _stored_predictions(model_dir / "validation_predictions.csv", model_dir / "checksums.sha256")
            point_dir = WP5_POINT_DIR / city.slug / "test" / family / target
            stored_test = _stored_predictions(point_dir / "predictions.csv", point_dir / "checksums.sha256")
            mine_validation = pd.Series(result.raw("validation"), index=result.row_ids["validation"])
            mine_test = pd.Series(result.raw("test"), index=result.row_ids["test"])
            if set(stored_validation.index) != set(mine_validation.index) or set(stored_test.index) != set(mine_test.index):
                raise ValueError(f"{family} {target}: reproduction rows differ from the stored rows")
            validation_gap = float(np.max(np.abs(mine_validation.loc[stored_validation.index].to_numpy() - stored_validation.to_numpy())))
            test_gap = float(np.max(np.abs(mine_test.loc[stored_test.index].to_numpy() - stored_test.to_numpy())))
            mae_gap = abs(result.chosen.development_mae - float(summary["development_mae"]))
            passed = (
                result.chosen.params == summary["selected_params"]
                and validation_gap <= REPRODUCTION_TOLERANCE
                and test_gap <= REPRODUCTION_TOLERANCE
                and mae_gap <= REPRODUCTION_TOLERANCE
            )
            item = {
                "family": family,
                "target": target,
                "selected_params": result.chosen.params,
                "stored_params": summary["selected_params"],
                "development_mae": result.chosen.development_mae,
                "stored_development_mae": summary["development_mae"],
                "development_mae_gap": mae_gap,
                "validation_max_abs_gap": validation_gap,
                "test_max_abs_gap": test_gap,
                "fit_seconds": result.seconds,
                "from_cache": from_cache,
                "cache_key": result.key,
                "passed": bool(passed),
            }
            results.append(item)
            _log(root, "reproduce", f"{family} {target}: passed={passed} validation_gap={validation_gap:.2e} test_gap={test_gap:.2e} ({perf_counter() - started:.0f} s)")
    record = {
        "created_at_utc": _now(),
        "tolerance": REPRODUCTION_TOLERANCE,
        "results": results,
        "passed": all(item["passed"] for item in results) and set(families) == set(design.FAMILIES),
        "versions": training.library_versions(),
        "training_code_sha256": training.code_sha256(),
    }
    path = root / "reproduce" / "record.json"
    _write_json(path, record)
    if not record["passed"]:
        raise RuntimeError("the reproduce stage failed; see reproduce/record.json")
    return path


def require_reproduced(root: Path) -> None:
    path = Path(root) / "reproduce" / "record.json"
    if not path.exists() or not _read_json(path).get("passed"):
        raise PermissionError("the pilot requires a passed reproduce stage")


# ---------------------------------------------------------------------------
# Pilot (registration §10 step 2; plan Tasks 7-8)
# ---------------------------------------------------------------------------


class StopAfter(Exception):
    """Raised to interrupt a run deliberately after a number of new fits."""


def _w_label(w: float) -> str:
    return "P_" + format(w, "g")


ENTRY_FIELDS: tuple[str, ...] = ("city", "target", "fold", "family", "scheme", "segment", "arm")


def stage_pilot(
    root: Path = design.STUDY_ROOT,
    *,
    cities: Sequence[str] = design.PILOT_CITY_SLUGS,
    folds: Sequence[int] = tuple(range(design.FOLDS)),
    schemes: Sequence[str] = design.PILOT_SCHEMES,
    arms: Sequence[str] | None = None,
    families: Sequence[str] = design.FAMILIES,
    stop_after: int | None = None,
    refit: Sequence[str] | None = None,
    refit_device: str | None = None,
) -> Path:
    """Run the pilot fits.

    ``refit`` names one arm entry to refit without the cache and compare bit for
    bit; with ``refit_device`` the entry is instead fitted twice on that device
    and compared with itself and with the cached fit. A refit pass fits nothing
    else, needs every other entry it passes in the cache, and leaves the arm
    index unchanged.
    """
    root = Path(root)
    require_reproduced(root)
    refit_key = None if refit is None else tuple(str(value) for value in refit)
    target = design.PRIMARY_TARGET
    cache = root / "cache"
    index_path = root / "pilot" / "arm_index.csv"
    index = pd.read_csv(index_path, dtype=str, keep_default_na=False) if index_path.exists() else pd.DataFrame()
    entries: dict[tuple[str, ...], dict[str, Any]] = {
        tuple(row[name] for name in ("city", "target", "fold", "family", "scheme", "segment", "arm")): dict(row)
        for _, row in index.iterrows()
    }
    new_fits = 0

    def record(entry: dict[str, Any]) -> None:
        if refit_key is not None:
            return
        key = tuple(str(entry[name]) for name in ("city", "target", "fold", "family", "scheme", "segment", "arm"))
        entries[key] = {name: ("" if value is None else str(value)) for name, value in entry.items()}

    def flush() -> None:
        if entries and refit_key is None:
            frame = pd.DataFrame(list(entries.values()))
            index_path.parent.mkdir(parents=True, exist_ok=True)
            frame.sort_values(["city", "fold", "family", "scheme", "segment", "arm"], kind="stable").to_csv(index_path, index=False)

    def run(request: training.FitRequest, entry: dict[str, Any]) -> training.FitResult:
        nonlocal new_fits
        if refit_key is not None:
            cached = training.load_result(cache, request.cache_key())
            if tuple(str(entry[name]) for name in ENTRY_FIELDS) != refit_key:
                if cached is None:
                    raise ValueError(f"a refit pass needs the cached fit of {entry}")
                return cached
            if cached is None:
                raise ValueError("the refit entry has no cached fit to compare with")
            if refit_device is not None:
                _device_repeat(root, request, cached, refit_key, refit_device)
                raise StopAfter()
            fresh = training.fit_family(request)
            identical = len(fresh.candidates) == len(cached.candidates) and all(
                np.array_equal(new.predictions[name], old.predictions[name])
                for new, old in zip(fresh.candidates, cached.candidates)
                for name in old.predictions
            )
            _write_json(root / "pilot" / "determinism.json", {
                "entry": dict(zip(ENTRY_FIELDS, refit_key)), "key": cached.key, "identical": bool(identical),
                "fresh_seconds": fresh.seconds, "checked_at_utc": _now(),
            })
            _log(root, "pilot", f"refit check {refit_key}: identical={identical}")
            raise StopAfter()
        result, from_cache = training.cached_fit(cache, request)
        if not from_cache:
            new_fits += 1
        entry.update(_entry_fields(result, request, from_cache))
        record(entry)
        if not from_cache:
            _log(root, "pilot", f"{entry['city']} fold {entry['fold']} {entry['family']} {entry['scheme']}/{entry['segment']} {entry['arm']}: {result.seconds:.1f} s on {len(request.fitting)} rows")
            flush()
            if stop_after is not None and new_fits >= stop_after:
                raise StopAfter()
        return result

    try:
        for slug in cities:
            city = CITY_BY_SLUG[slug]
            rows = load_rows(root, city)
            rows = rows.loc[rows["role"].eq(design.DEVELOPMENT)].reset_index(drop=True)
            rows["tuning"] = rows["tuning"].astype(str).str.casefold().eq("true")
            rows["fold"] = rows["fold"].astype(int)
            features = load_features(root, city)
            outcomes = read_outcomes(root, stage="pilot", city=city, rows=rows)[target]
            segment_tables = load_segments(root, city)
            for fold in folds:
                roles = design.fold_roles(rows, fold)
                fit_rows = rows.loc[roles["fitting"]].reset_index(drop=True)
                dev_rows = rows.loc[roles["development"]].reset_index(drop=True)
                eval_rows = rows.loc[roles["evaluation"]].reset_index(drop=True)
                fit_x = features.loc[fit_rows["split_row_id"]]
                fit_y = outcomes.loc[fit_rows["split_row_id"]].to_numpy()
                dev_x = features.loc[dev_rows["split_row_id"]]
                dev_y = outcomes.loc[dev_rows["split_row_id"]].to_numpy()
                eval_x = features.loc[eval_rows["split_row_id"]]
                for family in families:
                    base = {"city": slug, "target": target, "fold": fold, "family": family}
                    global_request = training.FitRequest(
                        family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                        development=dev_x, development_y=dev_y, predict={"evaluation": eval_x},
                    )
                    global_result = run(global_request, {**base, "scheme": "*", "segment": "*", "arm": "G", "w": ""})
                    for scheme in schemes:
                        allowed = [arm for arm in design.PILOT_ARMS[scheme] if arms is None or arm in arms]
                        table = segment_tables.loc[segment_tables["scheme"].eq(scheme)]
                        modelled = design.modelled_segments(table)
                        fit_segments = fit_rows[scheme].to_numpy(dtype=object)
                        if "B" in allowed:
                            run(
                                training.FitRequest(
                                    family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                    weights=design.balanced_weights(fit_segments, modelled),
                                    development=dev_x, development_y=dev_y, predict={"evaluation": eval_x},
                                ),
                                {**base, "scheme": scheme, "segment": "*", "arm": "B", "w": ""},
                            )
                        for segment in modelled:
                            in_fit = fit_rows[scheme].eq(segment).to_numpy()
                            in_dev = dev_rows[scheme].eq(segment).to_numpy()
                            in_eval = eval_rows[scheme].eq(segment).to_numpy()
                            if in_dev.sum() == 0 or in_eval.sum() == 0:
                                raise ValueError(f"{slug} fold {fold} {scheme}/{segment} has no development or evaluation rows")
                            seg_dev_x, seg_dev_y = dev_x.loc[in_dev], dev_y[in_dev]
                            seg_eval = {"evaluation": eval_x.loc[in_eval]}
                            entry = {**base, "scheme": scheme, "segment": segment}
                            if "P_0" in allowed:
                                run(
                                    training.FitRequest(
                                        family=family, target=target, fitting=fit_x.loc[in_fit], fitting_y=fit_y[in_fit],
                                        development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                    ),
                                    {**entry, "arm": "P_0", "w": 0.0},
                                )
                            for w in design.W_GRIDS.get(scheme, ()):
                                label = _w_label(w)
                                if w in (0.0, 1.0) or label not in allowed:
                                    continue
                                run(
                                    training.FitRequest(
                                        family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                        weights=design.pooling_weights(fit_segments, segment, w),
                                        development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                    ),
                                    {**entry, "arm": label, "w": w},
                                )
                            if "P_1" in allowed:
                                if family in ("ridge", "random_forest"):
                                    derived = training.reselect(
                                        global_result, seg_dev_x.index, seg_dev_y,
                                        {"evaluation": ("evaluation", seg_eval["evaluation"].index)},
                                    )
                                    key = sha256(f"{global_result.key}|reselect|{ids_sha256(seg_dev_x.index)}|{ids_sha256(seg_eval['evaluation'].index)}".encode("utf-8")).hexdigest()
                                    derived.key = key
                                    training.save_result(cache, key, derived, {"derived_from": global_result.key, "rule": "reselect"})
                                    entry_p1 = {**entry, "arm": "P_1", "w": 1.0}
                                    entry_p1.update(_entry_fields(derived, None, True))
                                    entry_p1.update({"fitting_rows": len(fit_x), "derived_from": global_result.key})
                                    record(entry_p1)
                                else:
                                    run(
                                        training.FitRequest(
                                            family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                            development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                        ),
                                        {**entry, "arm": "P_1", "w": 1.0},
                                    )
                            if "N" in allowed:
                                chosen = design.closest_greedy_groups(
                                    fit_rows, city_code=city.code, purpose=design.size_purpose(scheme, segment, fold),
                                    target_rows=int(in_fit.sum()),
                                )
                                in_subset = fit_rows["building_group_key"].astype(str).isin(chosen).to_numpy()
                                run(
                                    training.FitRequest(
                                        family=family, target=target, fitting=fit_x.loc[in_subset], fitting_y=fit_y[in_subset],
                                        development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                    ),
                                    {**entry, "arm": "N", "w": ""},
                                )
                            if "E" in allowed and family in design.ONE_HOT_FAMILIES:
                                run(
                                    training.FitRequest(
                                        family=family, target=target, fitting=fit_x.loc[in_fit], fitting_y=fit_y[in_fit],
                                        preprocess_on=fit_x, development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                    ),
                                    {**entry, "arm": "E", "w": ""},
                                )
                    flush()
    except StopAfter:
        flush()
        if refit_key is None:
            _log(root, "pilot", f"stopped deliberately after {new_fits} new fits")
        return index_path
    if refit_key is not None:
        raise ValueError(f"the refit entry {refit_key} is not among the requested fits")
    flush()
    _log(root, "pilot", f"pass complete ({new_fits} new fits)")
    return index_path


def _device_repeat(root: Path, request: training.FitRequest, cached: training.FitResult,
                   entry_key: Sequence[str], device: str) -> None:
    """Registration §4 condition 2: two fits of one pilot arm on ``device``, compared bit for bit.

    The arm is also refitted once on its own device, so that the time ratio is
    measured under the same machine conditions as the two device fits.
    """

    def same(first: training.FitResult, second: training.FitResult) -> bool:
        return len(first.candidates) == len(second.candidates) and all(
            np.array_equal(new.predictions[name], old.predictions[name])
            for new, old in zip(first.candidates, second.candidates)
            for name in old.predictions
        )

    baseline = training.fit_family(request)
    repeats = [training.fit_family(replace(request, device=device)) for _ in range(2)]
    identical = same(repeats[0], repeats[1])
    gap = np.abs(repeats[0].operational("evaluation") - cached.operational("evaluation"))
    path = Path(root) / "pilot" / "device_arm.json"
    payload = _read_json(path) if path.exists() else {"families": {}}
    payload.update({
        "entry": {name: value for name, value in zip(ENTRY_FIELDS, entry_key) if name != "family"},
        "device": device, "checked_at_utc": _now(), "versions": training.library_versions(),
    })

    def iteration(result: training.FitResult) -> int | None:
        return None if result.chosen.best_iteration is None else int(result.chosen.best_iteration)

    payload["families"][request.family] = {
        "identical": bool(identical),
        "devices": [result.device for result in repeats],
        "device_seconds": [round(float(result.seconds), 3) for result in repeats],
        "cached_device": cached.device,
        "cached_seconds": round(float(cached.seconds), 3),
        "refit_seconds": round(float(baseline.seconds), 3),
        "refit_identical_to_cached": bool(same(baseline, cached)),
        "gpu_to_cpu_seconds": (float(np.mean([result.seconds for result in repeats]) / baseline.seconds)
                               if baseline.seconds > 0 else None),
        "params_equal_to_cached": repeats[0].chosen.params == cached.chosen.params,
        "best_iteration": iteration(repeats[0]),
        "cached_best_iteration": iteration(cached),
        "max_abs_gap_to_cached": float(gap.max()),
        "mean_abs_gap_to_cached": float(gap.mean()),
    }
    _write_json(path, payload)
    _log(root, "pilot", f"device repeat {tuple(entry_key)} on {device}: identical={identical}")


def _entry_fields(result: training.FitResult, request: training.FitRequest | None, from_cache: bool) -> dict[str, Any]:
    fields = {
        "key": result.key,
        "from_cache": from_cache,
        "seconds": f"{result.seconds:.3f}",
        "selected_params": json.dumps(result.chosen.params, sort_keys=True),
        "best_iteration": "" if result.chosen.best_iteration is None else result.chosen.best_iteration,
        "development_mae": f"{result.chosen.development_mae:.12g}",
        "development_rows": len(result.row_ids["development"]),
        "evaluation_rows": len(result.row_ids.get("evaluation", ())),
        "device": result.device,
    }
    if request is not None:
        fields["fitting_rows"] = len(request.fitting)
    return fields


def determinism_check(root: Path = design.STUDY_ROOT) -> Path:
    """Refit the hash-chosen pilot fit without the cache and compare bit for bit (plan Task 8)."""
    root = Path(root)
    index = pd.read_csv(root / "pilot" / "arm_index.csv", dtype=str, keep_default_na=False)
    candidates = index.loc[~index.get("derived_from", pd.Series("", index=index.index)).astype(bool)]
    chosen = candidates.loc[candidates["key"].map(lambda key: sha256(key.encode("utf-8")).hexdigest()).idxmin()]
    entry = tuple(str(chosen[name]) for name in ENTRY_FIELDS)
    stage_pilot(
        root,
        cities=[chosen["city"]],
        folds=[int(chosen["fold"])],
        families=[chosen["family"]],
        schemes=[] if chosen["scheme"] == "*" else [chosen["scheme"]],
        arms=[chosen["arm"]],
        refit=entry,
    )
    return root / "pilot" / "determinism.json"


def device_check(root: Path = design.STUDY_ROOT) -> Path:
    """GPU availability and repeat-fit determinism of XGBoost and CatBoost on synthetic data (registration §4)."""
    root = Path(root)
    fitting, fitting_y = training.synthetic_frame(400, 1, "f")
    development, development_y = training.synthetic_frame(120, 2, "d")
    evaluation, _ = training.synthetic_frame(100, 3, "e")
    report: dict[str, Any] = {"checked_at_utc": _now(), "versions": training.library_versions()}
    for family in ("xgboost", "catboost"):
        try:
            results = []
            for _ in range(2):
                request = training.FitRequest(
                    family=family, target="SAP", fitting=fitting, fitting_y=fitting_y, development=development,
                    development_y=development_y, predict={"evaluation": evaluation}, grid=training.TRADITIONAL_GRIDS[family][:1],
                    max_rounds=200, device="cuda",
                )
                results.append(training.fit_family(request))
            report[family] = {"available": True, "identical": bool(np.array_equal(results[0].raw("evaluation"), results[1].raw("evaluation")))}
        except Exception as error:  # noqa: BLE001 - availability is what is recorded
            report[family] = {"available": False, "error": f"{type(error).__name__}: {error}"[:400]}
    path = root / "pilot" / "device.json"
    _write_json(path, report)
    return path


# A weighted full-row arm of the largest segment: such fits dominate the projected compute.
DEVICE_ARM: Mapping[str, Any] = {"city": design.SOURCE_CITY.slug, "fold": 0, "scheme": "T", "segment": "Flat", "arm": "P_0.25"}


def device_check_arm(root: Path = design.STUDY_ROOT, *, device: str = "cuda", arm: Mapping[str, Any] = DEVICE_ARM) -> Path:
    """Two GPU fits of a real, weighted pilot arm for XGBoost and CatBoost (registration §4, condition 2).

    Uses the cached pilot inputs and outcomes only; nothing enters the cache or the arm index.
    """
    root = Path(root)
    for family in ("xgboost", "catboost"):
        stage_pilot(
            root, cities=[arm["city"]], folds=[int(arm["fold"])], families=[family], schemes=[arm["scheme"]], arms=[arm["arm"]],
            refit=(arm["city"], design.PRIMARY_TARGET, str(arm["fold"]), family, arm["scheme"], arm["segment"], arm["arm"]),
            refit_device=device,
        )
    return root / "pilot" / "device_arm.json"


def refuse_later_stage(stage: str) -> None:
    if stage in LATER_STAGES:
        raise NotImplementedError(
            f"stage {stage!r} is authorised by the gate decision of 2026-11-15 (registration §16) but not implemented yet"
        )


# ---------------------------------------------------------------------------
# Development read (registration §10 step 4; gate decision §16)
# ---------------------------------------------------------------------------


def stage_develop_read(root: Path = design.STUDY_ROOT) -> Path:
    """The ledgered read of SAP and EI of every city's development pool, made once on the coordinator.

    The cluster workers reuse the extracts this writes; they never read a workbook.
    """
    root = Path(root)
    require_reproduced(root)
    plan_path = root / ACCESS_PLANS_DIR / "develop.json"
    if not plan_path.exists():
        write_access_plan(root, "develop")
    record: dict[str, Any] = {
        "stage": "develop",
        "decision": "registration §16 (2026-11-15)",
        "created_at_utc": _now(),
        "access_plan_sha256": sha256_file(plan_path),
        "cities": {},
    }
    for city in design.ALL_CITIES:
        started = perf_counter()
        rows = load_rows(root, city)
        rows = rows.loc[rows["role"].eq(design.DEVELOPMENT)].reset_index(drop=True)
        outcomes = read_outcomes(root, stage="develop", city=city, rows=rows)
        record["cities"][city.slug] = {
            "rows": int(len(outcomes)),
            "targets": list(outcomes.columns),
            "extract_sha256": sha256_file(_outcome_cache(root, "develop", city)),
            "seconds": round(perf_counter() - started, 1),
        }
        _log(root, "develop", f"read {city.slug}: {len(outcomes)} rows of {list(outcomes.columns)}")
    events = read_ledger(root)["events"]
    record["ledger_events"] = len(events)
    record["ledger_head_sha256"] = events[-1]["event_sha256"] if events else ZERO_HASH
    path = root / "develop" / "read_record.json"
    _write_json(path, record)
    return path
