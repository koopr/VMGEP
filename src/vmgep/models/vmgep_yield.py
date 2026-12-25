"""Single-trait VMGEP variant trained on Yield only."""
from __future__ import annotations

import numpy as np

from ..settings import SETTINGS
from .vmgep import VMGEPAdapter

__all__ = ["VMGEPYieldAdapter", "YIELD_TRAIT"]

YIELD_TRAIT = "Yield"


class VMGEPYieldAdapter(VMGEPAdapter):
    """VMGEP network with only the Yield loss enabled."""

    name = "VMGEP-Yield"
    description = (
        "Single-trait VMGEP trained on Yield; the other traits are "
        "masked out and are not predicted.")
    # Traits scored by this adapter.
    target_traits = (YIELD_TRAIT,)

    def target_columns(self, panel) -> np.ndarray:
        if YIELD_TRAIT not in panel.traits:
            raise ValueError("the panel does not contain the Yield trait")
        columns = np.zeros(panel.n_traits, dtype=bool)
        columns[panel.traits.index(YIELD_TRAIT)] = True
        return columns

    def configuration(self) -> dict:
        payload = super().configuration()
        payload.update({
            "reference": "Single-trait VMGEP trained on Yield",
            "single_trait": True,
            "training_targets": [YIELD_TRAIT],
            "scored_traits": list(self.target_traits),
            "trait_count_in_loss": 1,
            "network_trait_count": len(SETTINGS.traits),
            "structure": list(payload["structure"]) + [
                "nine-trait output head retained; only Yield is supervised",
            ],
            "loss": ("masked MSE on Yield plus genotype reconstruction, KL, "
                     "zone, population and Yield ListNet terms"),
        })
        return payload
