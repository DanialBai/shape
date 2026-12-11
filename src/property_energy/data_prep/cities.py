from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import json
import os


@dataclass(frozen=True)
class ApprovedLargeBuilding:
    postcode_normalized: str
    building_core: str
    expected_size: int
    resolution: str


@dataclass(frozen=True)
class CitySpec:
    code: str
    name: str
    label: str
    role: str
    approved_large_buildings: tuple[ApprovedLargeBuilding, ...] = ()

    @property
    def slug(self) -> str:
        return f"{self.code}_{self.name}"

    def source_path(self, data_root: Path) -> Path:
        return Path(data_root) / self.slug / "certificates.csv"


def _local_review():
    path = os.environ.get("SHAPE_PRIVATE_REVIEW")
    if not path:
        return {}
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in ("manchester_postcode", "manchester_building_core", "solihull_certificate"):
        if not isinstance(review.get(field), str) or not review[field].strip():
            raise ValueError(f"Missing private review field: {field}")
    return review


LOCAL_REVIEW = _local_review()


CITY_SPECS: tuple[CitySpec, ...] = (
    CitySpec("E09000033", "Westminster", "Westminster", "source"),
    CitySpec("E06000023", "Bristol", "Bristol, City of", "external"),
    CitySpec(
        "E08000003",
        "Manchester",
        "Manchester",
        "external",
        (
            ApprovedLargeBuilding(
                postcode_normalized=LOCAL_REVIEW["manchester_postcode"],
                building_core=LOCAL_REVIEW["manchester_building_core"],
                expected_size=514,
                resolution="verified_coherent_large_building",
            ),
        ) if LOCAL_REVIEW else (),
    ),
    CitySpec("E08000012", "Liverpool", "Liverpool", "external"),
    CitySpec("E08000025", "Birmingham", "Birmingham", "external"),
    CitySpec("E08000029", "Solihull", "Solihull", "external"),
)

CITY_BY_SLUG = {city.slug: city for city in CITY_SPECS}


def select_city_specs(slugs: Sequence[str] | None = None) -> tuple[CitySpec, ...]:
    if slugs is None:
        return CITY_SPECS

    unknown = sorted(set(slugs) - set(CITY_BY_SLUG))
    if unknown:
        raise ValueError("Unknown city slug: " + ", ".join(unknown))

    requested = set(slugs)
    return tuple(city for city in CITY_SPECS if city.slug in requested)
