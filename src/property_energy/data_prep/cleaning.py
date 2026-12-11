from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from property_energy.data_prep.config import COST_FIELDS, CleaningRules


@dataclass(frozen=True)
class CleaningResult:
    eligible: pd.DataFrame
    removed: pd.DataFrame
    audit: pd.DataFrame


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        raise ValueError(f"Missing cleaning column: {column}")
    return pd.to_numeric(frame[column], errors="coerce")


def apply_cleaning_rules(
    frame: pd.DataFrame,
    rules: CleaningRules,
) -> CleaningResult:
    result = frame.copy()
    reasons: dict[int, list[str]] = {index: [] for index in result.index}

    def add_reason(mask: pd.Series, code: str) -> None:
        for index in result.index[mask.fillna(False)]:
            reasons[index].append(code)

    sap = _numeric(result, "current_energy_efficiency")
    ei = _numeric(result, "environment_impact_current")
    floor_area = _numeric(result, "total_floor_area")
    habitable = _numeric(result, "number_habitable_rooms")
    heated = _numeric(result, "number_heated_rooms")
    photo = _numeric(result, "photo_supply")

    add_reason(sap.isna() | ~sap.between(rules.sap_min, rules.sap_max), "invalid_sap")
    add_reason(ei.isna() | ~ei.between(rules.ei_min, rules.ei_max), "invalid_ei")
    add_reason(
        floor_area.isna()
        | ~floor_area.between(rules.floor_area_min, rules.floor_area_max),
        "invalid_total_floor_area",
    )
    add_reason(
        habitable.notna()
        & ~habitable.between(
            rules.habitable_rooms_min,
            rules.habitable_rooms_max,
        ),
        "invalid_number_habitable_rooms",
    )
    add_reason(
        heated.notna()
        & ~heated.between(rules.heated_rooms_min, rules.heated_rooms_max),
        "invalid_number_heated_rooms",
    )
    add_reason(
        photo.notna()
        & ~photo.between(rules.photo_supply_min, rules.photo_supply_max),
        "invalid_photo_supply",
    )

    cost_parse_issue = pd.Series(False, index=result.index)
    for field in COST_FIELDS:
        values = _numeric(result, field)
        raw_nonempty = result[field].notna() & result[field].astype(str).str.strip().ne("")
        cost_parse_issue |= raw_nonempty & values.isna()
        add_reason(values < 0, f"negative_cost:{field}")
        result[field] = values

    result["current_energy_efficiency"] = sap
    result["environment_impact_current"] = ei
    result["total_floor_area"] = floor_area
    result["number_habitable_rooms"] = habitable
    result["number_heated_rooms"] = heated
    result["photo_supply"] = photo
    result["habitable_rooms_missing"] = habitable.isna()
    result["heated_rooms_missing"] = heated.isna()
    result["photo_supply_missing"] = photo.isna()
    result["cost_parse_issue"] = cost_parse_issue
    result["reason_codes"] = ["|".join(reasons[index]) for index in result.index]
    result["eligible"] = result["reason_codes"].eq("")

    audit_columns = [
        "source_row_number",
        "certificate_number",
        "dwelling_key",
        "eligible",
        "reason_codes",
        "habitable_rooms_missing",
        "heated_rooms_missing",
        "photo_supply_missing",
        "cost_parse_issue",
    ]
    audit = result.loc[:, audit_columns].copy()
    eligible = result.loc[result["eligible"]].copy()
    removed = result.loc[~result["eligible"]].copy()
    return CleaningResult(
        eligible=eligible.reset_index(drop=True),
        removed=removed.reset_index(drop=True),
        audit=audit.reset_index(drop=True),
    )
