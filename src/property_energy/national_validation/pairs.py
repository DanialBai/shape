"""Label-free pair inventory of one local authority (registration of 2026-11-21, §3 and §4).

The pairing follows the two-authority design of 19 November 2026 step for step, so that the
national reader reproduces the Leeds and Brighton and Hove inventories. It adds the exclusion of
building groups above 500 dwellings and the tenure of the earlier certificate. It reads identity,
dates, assessment type, tenure and the descriptor columns, and no rating, cost or grade.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from property_energy.data_prep.buildings import _UnionFind, _component_key, build_building_groups
from property_energy.data_prep.identity import build_dwelling_identity
from property_energy.external_validation.pairs import (
    HOUSING_TYPES, METADATA, PERIODS, RAW_FIELDS, _role, _snapshot,
)
from property_energy.external_validation.prepare import digest, write_json, write_table


MAX_GROUP = 500
LOCAL_MODEL = {"dwellings": 1000, "buildings": 150}
TYPE_MODEL = {"dwellings": 2000, "buildings": 300}
SIZE_CLASSES = ((0, "below 1,000"), (1000, "1,000-3,999"), (4000, "4,000-7,999"), (8000, "8,000 and above"))
PREVIOUSLY_READ = ("E09000033", "E06000023", "E08000003", "E08000012", "E08000025", "E08000029",
                   "E08000035", "E06000043")
TENURES = ("Owner-occupied", "Private rented", "Social rented", "Unknown")
TWO_CITY_KEYS = ("historical_dwellings", "reassessed", "latest_followup_rdsap", "pairs_before_quality_checks",
                 "paired_buildings")


def tenure_class(value) -> str:
    text = "" if pd.isna(value) else str(value).strip().lower()
    if "owner" in text:
        return TENURES[0]
    if "private" in text:
        return TENURES[1]
    if "social" in text:
        return TENURES[2]
    return TENURES[3]


def size_class(dwellings: int) -> str:
    return [label for floor, label in SIZE_CLASSES if dwellings >= floor][-1]


def read_partitions(folder: Path, codes: list[str], authority: str) -> tuple[pd.DataFrame, dict]:
    """Read every yearly metadata file of the given codes and relabel them as one authority."""
    paths = sorted(path for code in codes for path in folder.glob(f"*/{code}.parquet"))
    if not paths:
        raise ValueError(f"No certificate metadata for {authority}")
    strings = {pa.string(): pd.StringDtype(), pa.large_string(): pd.StringDtype()}
    data = pd.concat([pq.read_table(path).to_pandas(types_mapper=strings.get) for path in paths],
                     ignore_index=True)
    audit = {"codes": sorted(codes), "certificate_files": len(paths), "records_scanned": len(data)}
    if data["certificate_number"].isna().any() or data["certificate_number"].str.strip().eq("").any():
        raise ValueError("Missing certificate identifier")
    names = {"label": "local_authority_label", "region": "region", "country": "country"}
    for key, column in names.items():
        values = data[column].dropna().str.strip()
        audit[key] = values.mode().iloc[0] if len(values) else ""
    data["local_authority"] = authority
    before = len(data)
    data = data.drop(columns=list(names.values())).drop_duplicates().reset_index(drop=True)
    if data["certificate_number"].duplicated().any():
        raise ValueError("Conflicting metadata copies of one certificate")
    audit["duplicate_copies"] = before - len(data)
    return data, audit


def pair_inventory(metadata: pd.DataFrame, authority: str, *, max_group: int = MAX_GROUP):
    """Return the non-identifying inventory and the row-level links of one authority."""
    if not metadata["local_authority"].eq(authority).all():
        raise ValueError("Unexpected authority in metadata")
    meta = metadata.loc[:, [*METADATA, "tenure"]].copy()
    for col in ("inspection_date", "lodgement_datetime"):
        meta[col] = pd.to_datetime(meta[col], format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
    valid_date = meta["inspection_date"].notna() & meta["lodgement_datetime"].notna()
    valid_date &= meta["inspection_date"].dt.normalize() <= meta["lodgement_datetime"].dt.normalize()
    through_study = meta["lodgement_datetime"] < pd.Timestamp(PERIODS["confirmation"][1])
    eligible = meta.loc[valid_date & through_study].reset_index(drop=True)
    eligible.insert(0, "source_row_number", range(len(eligible)))
    if eligible.empty:
        raise ValueError("No certificates with usable dates through the study end")
    identified = build_dwelling_identity(eligible)
    cuts = sorted({date for period in PERIODS.values() for date in period})
    snapshots = {cut: _snapshot(identified, cut) for cut in cuts}
    all_keys = snapshots[cuts[-1]].index.tolist()
    linked = _UnionFind(all_keys)
    for snap in snapshots.values():
        if snap.empty:
            continue
        buildings = build_building_groups(snap.reset_index(drop=True))
        for _, members in buildings.groupby("building_group_key", sort=False)["dwelling_key"]:
            keys = members.tolist()
            for key in keys[1:]:
                linked.union(keys[0], key)
    components = defaultdict(list)
    for key in all_keys:
        components[linked.find(key)].append(key)
    by_dwelling = {}
    for component in components.values():
        group = _component_key(component)
        by_dwelling.update(dict.fromkeys(component, group))
    group_ids = pd.Series(by_dwelling, dtype="object")
    sizes = group_ids.value_counts()
    large = set(sizes.index[sizes > max_group])
    roles = group_ids.map({g: _role(authority, g) for g in sizes.index})
    report = {"authority": authority, "invalid_date_rows": int((~valid_date).sum()),
              "after_study_end": int((valid_date & ~through_study).sum()),
              "groups_over_500": len(large), "dwellings_in_groups_over_500": int(sizes[sizes > max_group].sum()),
              "periods": {}}
    links = {}
    for period, (start, end) in PERIODS.items():
        old, new = snapshots[start], snapshots[end]
        old = old.loc[old.index.intersection(new.index)]
        new = new.loc[old.index]
        reassessed = new["inspection_date"].ge(pd.Timestamp(start))
        reassessed &= new["certificate_number"].ne(old["certificate_number"])
        existing = pd.to_numeric(new["report_type"], errors="coerce").eq(2).fillna(False)
        evidence = old["address_normalized"].ne("") & old["postcode_normalized"].ne("")
        evidence &= old["address_normalized"].eq(new["address_normalized"])
        evidence &= old["postcode_normalized"].eq(new["postcode_normalized"])
        matched = old.loc[reassessed & existing & evidence].copy()
        matched["form"] = matched["property_type"].str.strip().str.lower().map(HOUSING_TYPES).fillna("Other")
        matched["group"] = group_ids.reindex(matched.index)
        matched["role"] = roles.reindex(matched.index)
        matched["tenure_class"] = matched["tenure"].map(tenure_class)
        paired = matched.loc[~matched["group"].isin(large)]
        links[period] = paired[["certificate_number", "group", "role", "form", "tenure_class"]].rename(
            columns={"certificate_number": "historical_id"}).assign(
                followup_id=new.loc[paired.index, "certificate_number"],
                followup_lodged=new.loc[paired.index, "lodgement_datetime"])
        pool = paired.loc[paired["role"].ne("test")]
        held = paired.loc[paired["role"].eq("test")]
        report["periods"][period] = {
            "historical_dwellings": len(old), "reassessed": int(reassessed.sum()),
            "latest_followup_rdsap": int((reassessed & existing).sum()),
            "pairs_before_quality_checks": len(matched), "paired_buildings": int(matched["group"].nunique()),
            "pairs_in_groups_over_500": len(matched) - len(paired),
            "historical_missing_fields": {field: int((matched[field].isna() | matched[field].str.strip().eq("")).sum())
                                          for field in RAW_FIELDS},
            "role_and_type": [{"role": role, "housing_type": form, "dwellings": len(part),
                               "buildings": int(part["group"].nunique())}
                              for (role, form), part in matched.groupby(["role", "form"], sort=True)],
            "pool": {"dwellings": len(pool), "buildings": int(pool["group"].nunique())},
            "pool_by_type": {form: {"dwellings": len(part), "buildings": int(part["group"].nunique())}
                             for form, part in pool.groupby("form", sort=True)},
            "test": {"dwellings": len(held), "buildings": int(held["group"].nunique())},
            "test_by_type": held["form"].value_counts().sort_index().to_dict(),
            "test_by_tenure": held["tenure_class"].value_counts().reindex(TENURES, fill_value=0).to_dict(),
        }
    return report, links


def run_authority(root: Path, authority: str, codes: list[str]) -> dict:
    """Write one authority's inventory and its row-level links inside the cluster namespace."""
    frame, audit = read_partitions(root / "metadata", codes, authority)
    report, links = pair_inventory(frame, authority)
    table = pd.concat([part.rename_axis("dwelling_key").reset_index().assign(period=period)
                       for period, part in links.items()], ignore_index=True)
    path = root / "linkage" / f"{authority}.parquet"
    write_table(path, table)
    result = {"authority": authority, "scope": audit, "pairs": report, "linkage_sha256": digest(path)}
    write_json(root / "preflight" / "authorities" / f"{authority}.json", result)
    return result


def catalogue(receipts: list[dict], merges: dict[str, str]) -> list[dict]:
    """List the authorities of the archive, largest first, after merging superseded codes."""
    rows: dict[str, int] = defaultdict(int)
    codes: dict[str, set[str]] = defaultdict(set)
    for receipt in receipts:
        for code, count in receipt["authority_rows"].items():
            target = merges.get(code, code)
            rows[target] += count
            codes[target].add(code)
    return [{"authority": authority, "codes": sorted(codes[authority]), "records": rows[authority]}
            for authority in sorted(rows, key=lambda name: (-rows[name], name))]


def inventory_row(result: dict) -> dict:
    """One line of the authority table, with the provisional classes of registration §4."""
    scope, pairs = result["scope"], result["pairs"]
    dev, test = pairs["periods"]["development"], pairs["periods"]["confirmation"]
    pool = dev["pool"]
    types = sorted(form for form in ("House", "Flat")
                   if dev["pool_by_type"].get(form, {}).get("dwellings", 0) >= TYPE_MODEL["dwellings"]
                   and dev["pool_by_type"][form]["buildings"] >= TYPE_MODEL["buildings"])
    return {
        "authority": result["authority"], "label": scope["label"], "region": scope["region"],
        "country": scope["country"], "codes": "+".join(scope["codes"]), "records": scope["records_scanned"],
        "previously_read": result["authority"] in PREVIOUSLY_READ,
        "development_pairs": dev["pairs_before_quality_checks"], "pool_dwellings": pool["dwellings"],
        "pool_buildings": pool["buildings"], "size_class": size_class(pool["dwellings"]),
        "local_model": pool["dwellings"] >= LOCAL_MODEL["dwellings"] and pool["buildings"] >= LOCAL_MODEL["buildings"],
        "eligible_types": "+".join(types),
        "test_window_pairs": test["pairs_before_quality_checks"], "test_dwellings": test["test"]["dwellings"],
        "test_buildings": test["test"]["buildings"],
        **{f"test_{form.lower()}": test["test_by_type"].get(form, 0)
           for form in ("House", "Flat", "Bungalow", "Maisonette", "Other")},
        **{"test_" + name.lower().replace("-", "_").replace(" ", "_"): test["test_by_tenure"][name]
           for name in TENURES},
        "groups_over_500": pairs["groups_over_500"],
        "pairs_in_groups_over_500": dev["pairs_in_groups_over_500"] + test["pairs_in_groups_over_500"],
    }


def reproduction(national: dict, earlier: dict) -> dict:
    """Compare a national inventory with the 19 November inventory of the same authority."""
    differences = {}
    worst = 0.0
    for period, old in earlier["periods"].items():
        new = national["periods"][period]
        for key in TWO_CITY_KEYS:
            if new[key] != old[key]:
                differences[f"{period}.{key}"] = [old[key], new[key]]
        was = {(r["role"], r["housing_type"]): r["dwellings"] for r in old["role_and_type"]}
        now = {(r["role"], r["housing_type"]): r["dwellings"] for r in new["role_and_type"]}
        for role in sorted({role for role, _ in was} | {role for role, _ in now}):
            before = sum(count for (r, _), count in was.items() if r == role)
            after = sum(count for (r, _), count in now.items() if r == role)
            if before != after:
                differences[f"{period}.{role}"] = [before, after]
            worst = max(worst, abs(after - before) / before if before else float(after > 0))
        if was != now:
            differences[f"{period}.role_and_type_cells_changed"] = sum(was.get(k) != now.get(k) for k in set(was) | set(now))
    return {"authority": national["authority"], "differences": differences, "largest_role_change": worst,
            "within_one_percent": worst <= 0.01}


def load_results(folder: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
