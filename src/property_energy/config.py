from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RANDOM_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "CONSTRUCTION_AGE_BAND",
    "PROPERTY_TYPE",
    "BUILT_FORM",
    "ENERGY_TARIFF",
    "MAIN_FUEL",
)

NUMERICAL_FEATURES: tuple[str, ...] = (
    "TOTAL_FLOOR_AREA",
    "NUMBER_HABITABLE_ROOMS",
    "NUMBER_HEATED_ROOMS",
    "PHOTO_SUPPLY",
)

TEXT_FEATURES: tuple[str, ...] = (
    "WALLS_DESCRIPTION",
    "WINDOWS_DESCRIPTION",
    "FLOOR_DESCRIPTION",
    "ROOF_DESCRIPTION",
    "MAINHEAT_DESCRIPTION",
    "MAINHEATCONT_DESCRIPTION",
    "HOTWATER_DESCRIPTION",
    "LIGHTING_DESCRIPTION",
)

TARGETS: tuple[str, ...] = ("SAP", "EI")

EXCLUDED_FEATURES: tuple[str, ...] = (
    "ADDRESS",
    "POSTCODE",
    "UPRN",
    "TOID",
    "WINDOWS_ENERGY_EFF",
    "WALLS_ENERGY_EFF",
    "FOOTPRINT_AREA",
    "HEIGHT",
    "ORIENTATION",
    "BOUNDARY",
    "X",
    "Y",
    "SAP_grade",
    "EI_grade",
    "HEATING_COST",
)

MODEL_FEATURES: tuple[str, ...] = (
    *CATEGORICAL_FEATURES,
    *NUMERICAL_FEATURES,
    *TEXT_FEATURES,
)
REQUIRED_COLUMNS: tuple[str, ...] = (*MODEL_FEATURES, *TARGETS)


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def canonical_data_dir(self) -> Path:
        return self.outputs_dir / "prepared_data" / "building_grouped_v1"

    @property
    def uncertainty_aware_dir(self) -> Path:
        return self.outputs_dir / "uncertainty_aware_v1"

    @property
    def metrics_dir(self) -> Path:
        return self.outputs_dir / "metrics"

    @property
    def predictions_dir(self) -> Path:
        return self.outputs_dir / "predictions"

    @property
    def models_dir(self) -> Path:
        return self.outputs_dir / "models"

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures"

    def ensure_output_dirs(self) -> None:
        for path in [
            self.metrics_dir,
            self.predictions_dir,
            self.models_dir,
            self.figures_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def default_paths(root: Path | None = None) -> ProjectPaths:
    return ProjectPaths(root=(root or PROJECT_ROOT).resolve())
