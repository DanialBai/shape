from __future__ import annotations

from dataclasses import dataclass

from property_energy.config import MODEL_FEATURES, TARGETS


RAW_TO_MODEL: dict[str, str] = {
    "construction_age_band": "CONSTRUCTION_AGE_BAND",
    "property_type": "PROPERTY_TYPE",
    "built_form": "BUILT_FORM",
    "energy_tariff": "ENERGY_TARIFF",
    "main_fuel": "MAIN_FUEL",
    "total_floor_area": "TOTAL_FLOOR_AREA",
    "number_habitable_rooms": "NUMBER_HABITABLE_ROOMS",
    "number_heated_rooms": "NUMBER_HEATED_ROOMS",
    "photo_supply": "PHOTO_SUPPLY",
    "walls_description": "WALLS_DESCRIPTION",
    "windows_description": "WINDOWS_DESCRIPTION",
    "floor_description": "FLOOR_DESCRIPTION",
    "roof_description": "ROOF_DESCRIPTION",
    "mainheat_description": "MAINHEAT_DESCRIPTION",
    "mainheatcont_description": "MAINHEATCONT_DESCRIPTION",
    "hotwater_description": "HOTWATER_DESCRIPTION",
    "lighting_description": "LIGHTING_DESCRIPTION",
    "current_energy_efficiency": "SAP",
    "environment_impact_current": "EI",
}

MODEL_OUTPUT_COLUMNS: tuple[str, ...] = (*MODEL_FEATURES, *TARGETS)

COST_FIELDS: tuple[str, ...] = (
    "heating_cost_current",
    "heating_cost_potential",
    "hot_water_cost_current",
    "hot_water_cost_potential",
    "lighting_cost_current",
    "lighting_cost_potential",
)

MULTICITY_RULE_VERSION = "multicity_building_grouped_v1"

IDENTITY_SOURCE_COLUMNS: tuple[str, ...] = (
    "certificate_number",
    "address1",
    "address2",
    "address3",
    "address",
    "postcode",
    "uprn",
    "inspection_date",
    "lodgement_datetime",
)

SCOPE_SOURCE_COLUMNS: tuple[str, ...] = (
    "local_authority",
    "local_authority_label",
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *SCOPE_SOURCE_COLUMNS,
            *IDENTITY_SOURCE_COLUMNS,
            *RAW_TO_MODEL.keys(),
            *COST_FIELDS,
        )
    )
)

IDENTITY_AUDIT_COLUMNS: frozenset[str] = frozenset(
    {
        "source_row_number",
        "certificate_number",
        "uprn_normalized",
        "postcode_normalized",
        "address_normalized",
        "unit_token",
        "dwelling_key",
        "building_core_key",
        "building_group_key",
        "inspection_date",
        "lodgement_datetime",
        "ambiguous_dwelling_key",
        "low_confidence_building_group",
    }
)


@dataclass(frozen=True)
class CleaningRules:
    sap_min: float = 1.0
    sap_max: float = 100.0
    ei_min: float = 1.0
    ei_max: float = 100.0
    floor_area_min: float = 10.0
    floor_area_max: float = 1000.0
    habitable_rooms_min: float = 1.0
    habitable_rooms_max: float = 30.0
    heated_rooms_min: float = 0.0
    heated_rooms_max: float = 30.0
    photo_supply_min: float = 0.0
    photo_supply_max: float = 100.0


@dataclass(frozen=True)
class SplitRules:
    ratios: tuple[float, ...] = (0.70, 0.15, 0.15)
    split_names: tuple[str, ...] = ("train", "val", "test")
    seed: int = 42
    size_tolerance: float = 0.005
    target_mean_tolerance: float = 0.5
    category_tolerance: float = 0.01
    max_improvement_passes: int = 10
    swap_candidate_limit: int = 64

    def __post_init__(self) -> None:
        if len(self.ratios) != len(self.split_names):
            raise ValueError("ratios and split_names must have equal lengths")
        if abs(sum(self.ratios) - 1.0) > 1e-12:
            raise ValueError("split ratios must sum to 1")
        if any(ratio <= 0 for ratio in self.ratios):
            raise ValueError("split ratios must be positive")
