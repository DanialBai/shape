from __future__ import annotations

import pandas as pd

from property_energy.data_prep.cities import CitySpec


REVIEW_COLUMNS = (
    "city_code",
    "city_name",
    "building_group_key",
    "group_size",
    "postcode_normalized",
    "building_core",
    "unique_dwelling_keys",
    "unique_uprns",
    "unit_token_coverage",
    "ambiguous_rows",
    "review_status",
)


def build_large_building_review(
    frame: pd.DataFrame,
    city: CitySpec,
    *,
    threshold: int = 500,
) -> pd.DataFrame:
    required = {
        "building_group_key",
        "postcode_normalized",
        "building_core",
        "dwelling_key",
        "uprn_normalized",
        "unit_token",
        "ambiguous_dwelling_key",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            "Missing large-building review columns: " + ", ".join(missing)
        )

    sizes = frame.groupby("building_group_key", sort=True).size()
    rows = []
    for group_key, size in sizes.loc[sizes.gt(threshold)].items():
        group = frame.loc[frame["building_group_key"].eq(group_key)]
        postcodes = sorted(group["postcode_normalized"].astype(str).unique())
        cores = sorted(group["building_core"].astype(str).unique())
        approved = next(
            (
                item
                for item in city.approved_large_buildings
                if len(postcodes) == 1
                and len(cores) == 1
                and item.postcode_normalized == postcodes[0]
                and item.building_core == cores[0]
                and item.expected_size == int(size)
            ),
            None,
        )
        if approved is None:
            raise ValueError(
                f"Unresolved large building group {group_key} in {city.slug}: "
                f"size={size}, postcodes={postcodes}, cores={cores}"
            )

        nonempty_uprn = group.loc[group["uprn_normalized"].ne("")]
        rows.append(
            {
                "city_code": city.code,
                "city_name": city.name,
                "building_group_key": group_key,
                "group_size": int(size),
                "postcode_normalized": postcodes[0],
                "building_core": cores[0],
                "unique_dwelling_keys": int(group["dwelling_key"].nunique()),
                "unique_uprns": int(
                    nonempty_uprn["uprn_normalized"].nunique()
                ),
                "unit_token_coverage": float(group["unit_token"].ne("").mean()),
                "ambiguous_rows": int(
                    group["ambiguous_dwelling_key"].sum()
                ),
                "review_status": approved.resolution,
            }
        )

    return pd.DataFrame(rows, columns=REVIEW_COLUMNS)
