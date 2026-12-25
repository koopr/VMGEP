"""Training settings and data paths."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# Trait order in the phenotype panel.
TRAITS = (
    "Days_to_Full_Flowering",
    "Plant_Height",
    "Effective_Panicles",
    "Growth_Period",
    "Filled_Grains_per_Panicle",
    "Total_Grains_per_Panicle",
    "Thousand-Grain_Weight",
    "Panicle_Length",
    "Yield",
)

# Fraction of training locations held out for early stopping.
INNER_VALIDATION_FRACTION = 0.15


def data_path(relative: str) -> Path:
    """Resolve an input path under VMGEP_DATA_DIR."""
    root = Path(os.environ.get("VMGEP_DATA_DIR", PACKAGE_ROOT / "data"))
    return root / relative


@dataclass(frozen=True)
class Settings:
    """Settings used by training and inference."""

    traits: tuple[str, ...]
    inner_validation_fraction: float


SETTINGS = Settings(traits=TRAITS,
                    inner_validation_fraction=INNER_VALIDATION_FRACTION)
