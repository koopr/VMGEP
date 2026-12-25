"""Interface for model adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..data import Panel
from ..splits import Unit


@dataclass(frozen=True)
class ModelInput:
    """One panel split passed to a model adapter."""

    unit: Unit
    panel: Panel

    @property
    def seed(self) -> int:
        return self.unit.seed

    @property
    def G_tr(self) -> np.ndarray:
        return self.panel.G[self.unit.tr]

    @property
    def E_tr(self) -> np.ndarray:
        return self.panel.E[self.unit.tr]

    @property
    def Y_tr(self) -> np.ndarray:
        return self.panel.Y[self.unit.tr]

    @property
    def M_tr(self) -> np.ndarray:
        return self.panel.mask[self.unit.tr]

    @property
    def G_va(self) -> np.ndarray:
        return self.panel.G[self.unit.va]

    @property
    def E_va(self) -> np.ndarray:
        return self.panel.E[self.unit.va]

    @property
    def Y_va(self) -> np.ndarray:
        return self.panel.Y[self.unit.va]

    @property
    def M_va(self) -> np.ndarray:
        return self.panel.mask[self.unit.va]

    @property
    def G_te(self) -> np.ndarray:
        return self.panel.G[self.unit.te]

    @property
    def E_te(self) -> np.ndarray:
        return self.panel.E[self.unit.te]

    @property
    def n_test(self) -> int:
        return len(self.unit.te)

    @property
    def n_traits(self) -> int:
        return self.panel.n_traits

    @property
    def n_markers(self) -> int:
        return int(self.panel.G.shape[1])


class MethodAdapter:
    """Base adapter class with a batch fallback."""

    name = "unnamed_method"
    description = ""

    def fit_predict(self, item: ModelInput) -> np.ndarray:
        raise NotImplementedError

    def fit_predict_batch(self, items: Sequence[ModelInput]):
        """Run items one by one."""
        return [self.fit_predict(item) for item in items]

    def configuration(self) -> dict:
        """Configuration recorded with predictions."""
        return {"method": self.name, "description": self.description}
