"""Freeze, one-time unsealing and evaluation of the national study on the laptop
(registration of 2026-11-21, §6 and §7 steps 7-9).

The forecasts are frozen before the sealed ratings are decrypted. The decrypted tables stay in
memory; only the registered follow-up certificates of test dwellings are kept.
"""

from __future__ import annotations

import io
import json
import subprocess
import zlib
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from property_energy.data_prep.cleaning import apply_cleaning_rules
from property_energy.data_prep.config import CleaningRules
from property_energy.external_validation.evaluation import selections
from property_energy.external_validation.fitting import FAMILIES
from property_energy.external_validation.pairs import PERIODS
from property_energy.external_validation.prepare import ID, QUALITY_FIELDS, SAP, digest, write_json, write_once, write_table
from property_energy.national_validation.pairs import PREVIOUSLY_READ, SIZE_CLASSES


CAPACITIES = (5, 10, 20)
THRESHOLDS = (55, 69)
DRAWS, SEED = 1000, 42
PRIMARY = {"family": "catboost", "capacity": 10, "threshold": 55}
MARGIN_PER_NOMINATION = 0.01
MIN_REPORTED = 200
CARRY = "carry_sap"
ARMS = ("global", "separate", "partial", "shared")
COLUMNS = [f"{family}_{arm}" for family in FAMILIES for arm in ARMS]
PROTOCOLS = ("2026-11-21-paper4-national-census-registration.md", "2026-11-21-paper4-national-execution.md")
EXPORTS = ("forecasts.parquet", "test_map.parquet", "authorities.csv", "model_selection.json")
CONTRASTS = {"N1": ("global", CARRY), "N2": ("partial", "global"), "N3": ("shared", "global")}
SMALL_CLASS = SIZE_CLASSES[1][1]

Decrypt = Callable[[Path], bytes]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows) -> None:
    write_once(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode())


def gpg_decrypt(home: Path) -> Decrypt:
    def decrypt(path: Path) -> bytes:
        return subprocess.run(["gpg", "--homedir", str(home), "--batch", "--quiet", "--decrypt", str(path)],
                              check=True, capture_output=True).stdout
    return decrypt


def analysis_sets(authorities: pd.DataFrame) -> dict[str, list[str]]:
    """Authority lists of registration §6, fixed from the cleaned development pools."""
    table = authorities.set_index("authority")
    primary = ~table.index.isin(PREVIOUSLY_READ)
    local = table["local_model"].astype(bool)
    typed = table["modelled_types"].fillna("").ne("")
    base = {"N1": local, "N2": local & typed, "N3": local & table["size_class"].eq(SMALL_CLASS)}
    sets = {"primary": primary, "previously_read": ~primary, "no_local_model": primary & ~local}
    for name, mask in base.items():
        sets[name] = primary & mask
        sets[f"previously_read {name}"] = ~primary & mask
    for _, label in SIZE_CLASSES[2:]:
        sets[f"local {label}"] = primary & local & table["size_class"].eq(label)
    return {name: sorted(table.index[np.asarray(mask, dtype=bool)]) for name, mask in sets.items()}


def freeze(root: Path, repo: Path) -> dict:
    """Record every forecast and rule of the evaluation before any later rating is decrypted."""
    exports = root / "exports"
    manifest = read_json(exports / "manifest.json")
    if set(manifest) != set(EXPORTS) or any(digest(exports / name) != checksum for name, checksum in manifest.items()):
        raise ValueError("The national export is incomplete")
    authorities = pd.read_csv(exports / "authorities.csv", keep_default_na=False)
    forecasts = pd.read_parquet(exports / "forecasts.parquet")
    test_map = pd.read_parquet(exports / "test_map.parquet")
    keys = ["authority", "row_id"]
    if list(forecasts) != [*keys, *COLUMNS] or forecasts.duplicated(keys).any() or test_map.duplicated(keys).any():
        raise ValueError("Unexpected forecast table")
    if set(map(tuple, forecasts[keys].to_numpy())) != set(map(tuple, test_map[keys].to_numpy())):
        raise ValueError("Forecasts and the test map cover different dwellings")
    if test_map["followup_id"].duplicated().any() or not test_map["carry_sap"].between(1, 100).all():
        raise ValueError("Unexpected test map")
    local = forecasts["authority"].map(authorities.set_index("authority")["local_model"].astype(bool))
    shared = [c for c in COLUMNS if c.endswith("_shared")]
    others = [c for c in COLUMNS if not c.endswith("_shared")]
    if not np.isfinite(forecasts[shared].to_numpy()).all() or not np.isfinite(forecasts.loc[local, others].to_numpy()).all() \
            or forecasts.loc[~local, others].notna().any().any():
        raise ValueError("A required forecast is missing before freezing")
    selection = read_json(exports / "model_selection.json")
    adapter = digest(repo / "src/property_energy/modeling/paper4_training.py")
    receipts = [*selection["jobs"], *selection["shared"].values()]
    if any(job["training_sha256"] != adapter for job in receipts):
        raise ValueError("Unexpected training adapter in a fit receipt")
    sealed = read_json(root / "sealed_manifest.json")
    result = {"exports": manifest, "sealed": sealed, "analysis_sets": analysis_sets(authorities),
              "protocols": {name: digest(repo / "docs/superpowers/specs" / name) for name in PROTOCOLS},
              "evaluation_code_sha256": digest(Path(__file__)), "training_adapter_sha256": adapter,
              "fit_receipts": len(receipts), "test_dwellings": len(test_map),
              "capacities_percent": list(CAPACITIES), "sap_below": list(THRESHOLDS), "primary": PRIMARY,
              "equivalence_margin_per_nomination": MARGIN_PER_NOMINATION, "resamples": DRAWS, "seed": SEED,
              "resampling": "whole building groups within authority; generator default_rng([seed, crc32(authority)])",
              "previously_read": list(PREVIOUSLY_READ), "minimum_reported_test_dwellings": MIN_REPORTED}
    path = root / "freeze.json"
    if path.exists():
        existing = read_json(path)
        if result != {k: v for k, v in existing.items() if k != "frozen_at_utc"}:
            raise ValueError("An incompatible freeze already exists")
        return existing
    result["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, result)
    return result


def unseal(root: Path, decrypt: Decrypt) -> pd.DataFrame:
    """Read the later ratings of the registered follow-up certificates once."""
    frozen = read_json(root / "freeze.json")
    if digest(Path(__file__)) != frozen["evaluation_code_sha256"] or \
            any(digest(root / "exports" / name) != checksum for name, checksum in frozen["exports"].items()):
        raise ValueError("Frozen forecasts or evaluation code changed before access")
    private = root / "private"
    path, receipt_path = private / "test_quality.parquet", root / "test_access.json"
    test_map = pd.read_parquet(root / "exports" / "test_map.parquet")
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if digest(path) != receipt["cache_sha256"] or receipt["freeze_sha256"] != digest(root / "freeze.json"):
            raise ValueError("Held-out rating cache differs from the recorded access")
        return pd.read_parquet(path)
    private.mkdir(parents=True, exist_ok=True)
    intent = {"freeze_sha256": digest(root / "freeze.json"), "requested_rows": len(test_map),
              "started_utc": datetime.now(timezone.utc).isoformat()}
    # An incomplete read requires inspection before any second access.
    with (private / "test_access_started.json").open("x", encoding="utf-8") as stream:
        json.dump(intent, stream, sort_keys=True)
    wanted = set(test_map["followup_id"])
    parts = []
    for name, checksum in sorted(frozen["sealed"].items()):
        source = root / name
        if digest(source) != checksum:
            raise ValueError(f"Sealed file differs from the freeze: {name}")
        table = pq.read_table(io.BytesIO(decrypt(source)), columns=[ID, "lodgement_datetime", *QUALITY_FIELDS])
        keep = pc.is_in(table.column(ID), value_set=pa.array(sorted(wanted), type=table.schema.field(ID).type))
        parts.append(table.filter(keep).to_pandas().astype("string"))
        del table
    data = pd.concat(parts, ignore_index=True)
    if len(data) != len(wanted) or set(data[ID]) != wanted:
        raise ValueError("A registered follow-up certificate is missing or duplicated in the sealed tables")
    start, end = PERIODS["confirmation"]
    lodged = pd.to_datetime(data["lodgement_datetime"], format="mixed", utc=True)
    if lodged.isna().any() or lodged.lt(pd.Timestamp(start, tz="UTC")).any() or lodged.ge(pd.Timestamp(end, tz="UTC")).any():
        raise ValueError("A follow-up certificate lies outside the test window")
    data = data.loc[:, [ID, *QUALITY_FIELDS]]
    data["source_row_number"] = range(len(data))
    data["dwelling_key"] = data[ID]
    quality = apply_cleaning_rules(data, CleaningRules())
    audited = quality.audit.set_index(ID).reindex(test_map["followup_id"])
    valid = quality.eligible.set_index(ID)[SAP]
    cached = pd.DataFrame({"authority": test_map["authority"].to_numpy(), "row_id": test_map["row_id"].to_numpy(),
                           "eligible": audited["eligible"].to_numpy(dtype=bool),
                           "reason": audited["reason_codes"].to_numpy(),
                           "later_sap": test_map["followup_id"].map(valid).to_numpy(dtype=float)})
    if not cached.loc[cached["eligible"], "later_sap"].between(1, 100).all():
        raise ValueError("Incomplete held-out outcome cache")
    write_table(path, cached)
    write_json(receipt_path, {"rows_requested": len(test_map), "accepted": int(cached["eligible"].sum()),
                              "exclusions": cached.loc[~cached["eligible"], "reason"].value_counts().to_dict(),
                              "cache_sha256": digest(path), "freeze_sha256": digest(root / "freeze.json"),
                              "sealed_files_read": sorted(frozen["sealed"]),
                              "read_completed_utc": datetime.now(timezone.utc).isoformat()})
    return cached


def evaluate_authority(authority: str, rows: pd.DataFrame, table: pd.DataFrame, *, draws: int = DRAWS) -> dict:
    """Point counts and paired bootstrap draws of one authority for every available arm."""
    ids = rows.index.to_numpy()
    y = rows["later_sap"].to_numpy(dtype=float)
    arms = [name for name in table if np.isfinite(table[name].to_numpy(dtype=float)).all()]
    pred = table[arms].to_numpy(dtype=float)
    low = np.stack([y < threshold for threshold in THRESHOLDS], axis=1)
    _, group_number = np.unique(rows["group"].to_numpy(), return_inverse=True)
    groups = int(group_number.max()) + 1
    n = len(y)
    ranks = [np.lexsort((ids, pred[:, j])) for j in range(len(arms))]
    unit = np.ones(n, dtype=int)
    point = np.zeros((len(arms), len(CAPACITIES), len(THRESHOLDS)), dtype=int)
    chosen = np.zeros((len(arms), len(CAPACITIES), n), dtype=bool)
    for j, rank in enumerate(ranks):
        for c, capacity in enumerate(CAPACITIES):
            selected = selections(rank, unit, capacity).astype(bool)
            chosen[j, c, rank[selected]] = True
            point[j, c] = low[chosen[j, c]].sum(axis=0)
    errors = pred - y[:, None]
    found = np.zeros((draws, *point.shape), dtype=np.int32)
    nominated = np.zeros((draws, len(CAPACITIES)), dtype=np.int32)
    error_draw = np.zeros((draws, len(arms)))
    weight_draw = np.zeros(draws)
    rng = np.random.default_rng([SEED, zlib.crc32(authority.encode())])
    ranked_low = [low[rank] for rank in ranks]
    for b in range(draws):
        multiplicity = np.bincount(rng.integers(groups, size=groups), minlength=groups)[group_number]
        weight_draw[b] = multiplicity.sum()
        error_draw[b] = (np.abs(errors) * multiplicity[:, None]).sum(axis=0)
        nominated[b] = [int(multiplicity.sum()) * capacity // 100 for capacity in CAPACITIES]
        for j, rank in enumerate(ranks):
            for c, capacity in enumerate(CAPACITIES):
                found[b, j, c] = (selections(rank, multiplicity, capacity)[:, None] * ranked_low[j]).sum(axis=0)
    return {"authority": authority, "arms": arms, "n": n, "buildings": groups, "low": low.sum(axis=0),
            "nominations": np.array([n * capacity // 100 for capacity in CAPACITIES]), "point": point,
            "chosen": chosen, "found": found, "nominated": nominated, "abs_error": np.abs(errors).sum(axis=0),
            "sq_error": np.square(errors).sum(axis=0), "y_sum": y.sum(), "y_sq": np.square(y).sum(),
            "error_draw": error_draw, "weight_draw": weight_draw, "low_mask": low}


def _contrast(results: list[dict], a: str, b: str, c: int, t: int) -> dict | None:
    """National difference in hits between two arms over the authorities that carry both."""
    use = [r for r in results if a in r["arms"] and b in r["arms"]]
    if not use:
        return None
    hits = {name: sum(int(r["point"][r["arms"].index(name), c, t]) for r in use) for name in (a, b)}
    draws = sum(r["found"][:, r["arms"].index(a), c, t].astype(np.int64) - r["found"][:, r["arms"].index(b), c, t]
                for r in use)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    mae = {name: sum(r["abs_error"][r["arms"].index(name)] for r in use) / sum(r["n"] for r in use) for name in (a, b)}
    mae_draws = (sum(r["error_draw"][:, r["arms"].index(a)] - r["error_draw"][:, r["arms"].index(b)] for r in use)
                 / sum(r["weight_draw"] for r in use))
    mae_lo, mae_hi = np.quantile(mae_draws, [0.025, 0.975])
    nominations = sum(int(r["nominations"][c]) for r in use)
    return {"authorities": len(use), "dwellings": sum(r["n"] for r in use), "nominations": nominations,
            "low_total": sum(int(r["low"][t]) for r in use), "found_a": hits[a], "found_b": hits[b],
            "found_difference": hits[a] - hits[b], "found_lo": float(lo), "found_hi": float(hi),
            "difference_per_100_nominations": 100 * (hits[a] - hits[b]) / nominations if nominations else np.nan,
            "mae_a": mae[a], "mae_b": mae[b], "mae_difference": mae[a] - mae[b],
            "mae_lo": float(mae_lo), "mae_hi": float(mae_hi)}


def _arm(family: str, name: str) -> str:
    return CARRY if name == CARRY else f"{family}_{name}"


def evaluate(root: Path, *, draws: int | None = None) -> dict:
    frozen = read_json(root / "freeze.json")
    receipt = read_json(root / "test_access.json")
    outcomes = pd.read_parquet(root / "private" / "test_quality.parquet")
    if digest(root / "private" / "test_quality.parquet") != receipt["cache_sha256"] or \
            receipt["freeze_sha256"] != digest(root / "freeze.json") or \
            any(digest(root / "exports" / name) != checksum for name, checksum in frozen["exports"].items()):
        raise ValueError("Outcomes or forecasts differ from the freeze")
    draws = frozen["resamples"] if draws is None else draws
    keys = ["authority", "row_id"]
    rows = pd.read_parquet(root / "exports" / "test_map.parquet").merge(outcomes, on=keys, validate="one_to_one")
    rows = rows.loc[rows["eligible"]].merge(pd.read_parquet(root / "exports" / "forecasts.parquet"), on=keys,
                                            validate="one_to_one")
    authorities = pd.read_csv(root / "exports" / "authorities.csv", keep_default_na=False).set_index("authority")
    sets = frozen["analysis_sets"]
    results, screening, strata = {}, [], defaultdict(lambda: np.zeros(4, dtype=int))
    primary = set(sets["primary"])
    for authority, part in rows.groupby("authority", sort=True):
        part = part.set_index("row_id").sort_index()
        result = evaluate_authority(authority, part, part[[CARRY, *COLUMNS]], draws=draws)
        results[authority] = result
        group = "primary" if authority in primary else "previously_read"
        levels = [("all", "All", np.ones(len(part), dtype=bool))]
        levels += [("housing_type", v, part["form"].eq(v).to_numpy()) for v in sorted(part["form"].unique())]
        levels += [("tenure", v, part["tenure_class"].eq(v).to_numpy()) for v in sorted(part["tenure_class"].unique())]
        levels += [("lodgement_period", v, part["regime"].eq(v).to_numpy()) for v in sorted(part["regime"].unique())]
        levels += [(name, authorities.loc[authority, name], np.ones(len(part), dtype=bool))
                   for name in ("size_class", "region", "country")]
        for j, arm in enumerate(result["arms"]):
            for c, capacity in enumerate(CAPACITIES):
                for t, threshold in enumerate(THRESHOLDS):
                    low = result["low_mask"][:, t]
                    picked = result["chosen"][j, c]
                    screening.append({"authority": authority, "model": arm, "capacity_percent": capacity,
                                      "sap_below": threshold, "dwellings": result["n"], "low_total": int(low.sum()),
                                      "nominated": int(picked.sum()), "found": int((picked & low).sum())})
                    for category, level, mask in levels:
                        strata[(group, arm, capacity, threshold, category, level)] += (
                            int(mask.sum()), int((low & mask).sum()), int((picked & mask).sum()),
                            int((picked & low & mask).sum()))
    contrasts = []
    for name, members in sets.items():
        use = [results[a] for a in members if a in results]
        pairs = dict(CONTRASTS)
        pairs.update({"separate_vs_global": ("separate", "global"), "shared_vs_register": ("shared", CARRY),
                      "weights_vs_register": ("partial", CARRY)})
        for family in FAMILIES:
            for label, (a, b) in pairs.items():
                for c, capacity in enumerate(CAPACITIES):
                    for t, threshold in enumerate(THRESHOLDS):
                        row = _contrast(use, _arm(family, a), _arm(family, b), c, t)
                        if row:
                            contrasts.append({"set": name, "family": family, "contrast": label, "arm": a,
                                              "reference": b, "capacity_percent": capacity, "sap_below": threshold,
                                              **row})
    table = pd.DataFrame(contrasts)

    def primary_row(name: str) -> dict:
        a, b = CONTRASTS[name]
        match = table.loc[table["set"].eq(name) & table["family"].eq(PRIMARY["family"]) & table["contrast"].eq(name)
                          & table["capacity_percent"].eq(PRIMARY["capacity"]) & table["sap_below"].eq(PRIMARY["threshold"])]
        return json.loads(match.iloc[[0]].to_json(orient="records"))[0]

    hypotheses = {}
    for name in CONTRASTS:
        row = primary_row(name)
        if name == "N2":
            margin = MARGIN_PER_NOMINATION * row["nominations"]
            met = bool(row["found_lo"] >= -margin and row["found_hi"] <= margin)
            row["margin_hits"] = margin
        else:
            met = bool(row["found_lo"] > 0)
        hypotheses[name] = {"met": met, **row}
    accuracy = []
    for name in ("primary", "N1", "N2", "N3", "previously_read"):
        use = [results[a] for a in sets[name] if a in results]
        for arm in (CARRY, *COLUMNS):
            have = [r for r in use if arm in r["arms"]]
            if not have:
                continue
            n = sum(r["n"] for r in have)
            index = [r["arms"].index(arm) for r in have]
            squares = sum(r["sq_error"][i] for r, i in zip(have, index))
            total = sum(r["y_sq"] for r in have) - sum(r["y_sum"] for r in have) ** 2 / n
            accuracy.append({"set": name, "model": arm, "authorities": len(have), "n": n,
                             "mae": sum(r["abs_error"][i] for r, i in zip(have, index)) / n,
                             "rmse": float(np.sqrt(squares / n)), "r2": 1 - squares / total if total else np.nan})
    per_authority = []
    c, t = CAPACITIES.index(PRIMARY["capacity"]), THRESHOLDS.index(PRIMARY["threshold"])
    for authority, result in results.items():
        line = {"authority": authority, "label": authorities.loc[authority, "label"],
                "previously_read": authority not in primary, "size_class": authorities.loc[authority, "size_class"],
                "dwellings": result["n"], "nominations": int(result["nominations"][c]), "low_total": int(result["low"][t]),
                "reported": result["n"] >= MIN_REPORTED}
        for name, (a, b) in CONTRASTS.items():
            row = _contrast([result], _arm(PRIMARY["family"], a), _arm(PRIMARY["family"], b), c, t)
            if row:
                line.update({f"{name}_difference": row["found_difference"], f"{name}_lo": row["found_lo"],
                             f"{name}_hi": row["found_hi"]})
        per_authority.append(line)
    folder = root / "results"
    write_csv(folder / "contrasts.csv", contrasts)
    write_csv(folder / "accuracy.csv", accuracy)
    write_csv(folder / "screening_by_authority.csv", screening)
    write_csv(folder / "authority_differences.csv", per_authority)
    write_csv(folder / "strata.csv", [
        {"set": k[0], "model": k[1], "capacity_percent": k[2], "sap_below": k[3], "stratum": k[4], "level": k[5],
         "dwellings": int(v[0]), "low_total": int(v[1]), "nominated": int(v[2]), "found": int(v[3]),
         "missed": int(v[1] - v[3])} for k, v in sorted(strata.items())])
    summary = {"hypotheses": hypotheses, "eligible_test_dwellings": int(len(rows)),
               "authorities_evaluated": len(results), "resamples": draws,
               "freeze_sha256": digest(root / "freeze.json"),
               "files": {path.name: digest(path) for path in sorted(folder.glob("*.csv"))}}
    write_json(folder / "summary.json", summary)
    return summary
