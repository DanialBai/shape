from __future__ import annotations

from collections import defaultdict
import hashlib
import re

import pandas as pd

from property_energy.data_prep.identity import normalize_address


_UNIT_PREFIX = re.compile(
    r"^(?:FLAT|ROOM|MAISONETTE|STUDIO)\s+"
    r"(?:[A-Z]\s+\d+(?:\s+\d+)*|\d+[A-Z]?)\s*"
)
_FLOOR_PREFIX = re.compile(
    r"^(?:BASEMENT|LOWER GROUND|GROUND FLOOR|FIRST FLOOR|SECOND FLOOR|THIRD FLOOR)\s*"
)
_GENERIC_CORES = {"", "UNKNOWN", "N A", "NOT KNOWN", "WESTMINSTER", "LONDON"}


class _UnionFind:
    def __init__(self, keys: list[str]):
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        parent = self.parent[key]
        if parent != key:
            self.parent[key] = self.find(parent)
        return self.parent[key]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        smaller, larger = sorted((root_left, root_right))
        self.parent[larger] = smaller


def _building_core(row) -> str:
    address2 = row.address2_normalized
    address3 = row.address3_normalized
    if row.unit_token and (address2 or address3):
        candidate = " ".join(part for part in (address2, address3) if part)
    else:
        candidate = row.address_normalized
        candidate = _UNIT_PREFIX.sub("", candidate)
        candidate = _FLOOR_PREFIX.sub("", candidate)
    return normalize_address(candidate)


def _high_confidence_core(core: str) -> bool:
    return core not in _GENERIC_CORES and len(core.split()) >= 2


def _component_key(dwelling_keys: list[str]) -> str:
    payload = "\n".join(sorted(dwelling_keys)).encode("utf-8")
    return "BUILDING:" + hashlib.sha256(payload).hexdigest()[:20]


def build_building_groups(
    frame: pd.DataFrame,
    *,
    large_group_threshold: int = 500,
) -> pd.DataFrame:
    required = {
        "dwelling_key",
        "uprn_normalized",
        "postcode_normalized",
        "address_normalized",
        "address2_normalized",
        "address3_normalized",
        "unit_token",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Missing building columns: " + ", ".join(missing))
    if frame["dwelling_key"].duplicated().any():
        raise ValueError("building grouping requires one latest row per dwelling_key")

    result = frame.copy()
    result["building_core"] = [
        _building_core(row) for row in result.itertuples(index=False)
    ]
    result["building_core_key"] = [
        f"{postcode}|{core}" if postcode and _high_confidence_core(core) else ""
        for postcode, core in zip(
            result["postcode_normalized"],
            result["building_core"],
        )
    ]

    dwelling_keys = result["dwelling_key"].astype(str).tolist()
    union_find = _UnionFind(dwelling_keys)

    core_groups = result.loc[result["building_core_key"].ne("")].groupby(
        "building_core_key", sort=True
    )
    for _, group in core_groups:
        members = sorted(group["dwelling_key"].astype(str))
        for member in members[1:]:
            union_find.union(members[0], member)

    uprn_groups = result.loc[result["uprn_normalized"].ne("")].groupby(
        ["postcode_normalized", "uprn_normalized"],
        sort=True,
    )
    shared_uprn_keys: set[tuple[str, str]] = set()
    for group_key, group in uprn_groups:
        members = sorted(group["dwelling_key"].astype(str).unique())
        if len(members) > 1:
            shared_uprn_keys.add(group_key)
            for member in members[1:]:
                union_find.union(members[0], member)

    components: dict[str, list[str]] = defaultdict(list)
    for key in dwelling_keys:
        components[union_find.find(key)].append(key)
    component_names = {
        member: _component_key(members)
        for members in components.values()
        for member in members
    }
    component_sizes = {
        member: len(members)
        for members in components.values()
        for member in members
    }

    result["building_group_key"] = result["dwelling_key"].map(component_names)
    shared_link = [
        (postcode, uprn) in shared_uprn_keys
        for postcode, uprn in zip(
            result["postcode_normalized"],
            result["uprn_normalized"],
        )
    ]
    result["low_confidence_building_group"] = (
        result["building_core_key"].eq("") & ~pd.Series(shared_link, index=result.index)
    )
    result["building_group_review_required"] = [
        component_sizes[key] > large_group_threshold
        for key in result["dwelling_key"]
    ]
    return result
