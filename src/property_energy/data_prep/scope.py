from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from property_energy.data_prep.cities import CitySpec
from property_energy.data_prep.identity import (
    normalize_address,
    normalize_postcode,
    normalize_uprn,
)


@dataclass(frozen=True)
class ScopeResult:
    in_scope: pd.DataFrame
    out_of_scope: pd.DataFrame


def filter_city_scope(frame: pd.DataFrame, city: CitySpec) -> ScopeResult:
    required = {
        "source_row_number",
        "certificate_number",
        "local_authority",
        "local_authority_label",
        "uprn",
        "postcode",
        "address",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Missing scope columns: " + ", ".join(missing))

    code = frame["local_authority"].fillna("").astype(str).str.strip()
    in_scope_mask = code.eq(city.code)
    in_scope = frame.loc[in_scope_mask].copy().reset_index(drop=True)
    out_of_scope = frame.loc[~in_scope_mask].copy()
    out_of_scope["uprn_normalized"] = out_of_scope["uprn"].map(normalize_uprn)
    out_of_scope["postcode_normalized"] = out_of_scope["postcode"].map(
        normalize_postcode
    )
    out_of_scope["address_normalized"] = out_of_scope["address"].map(
        normalize_address
    )
    out_of_scope["reason_codes"] = "out_of_scope_local_authority"
    out_of_scope["city_code"] = city.code
    out_of_scope["city_name"] = city.name
    return ScopeResult(
        in_scope=in_scope,
        out_of_scope=out_of_scope.reset_index(drop=True),
    )
