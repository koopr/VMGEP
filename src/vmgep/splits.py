"""Train, validation and test splits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Unit:
    """Train, validation and test rows of one split."""

    task: str
    fold: str
    seed: int
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray
    arm: str = ""
    fraction: str = ""
    qu_tr: np.ndarray | None = None
    qu_va: np.ndarray | None = None
    lp_tr: np.ndarray | None = None
    lp_va: np.ndarray | None = None

    @property
    def uid(self) -> str:
        return "{}/{}/s{}".format(self.task, self.fold, self.seed)

    @property
    def meta(self) -> dict:
        return {
            "task": self.task,
            "fold": self.fold,
            "seed": self.seed,
            "arm": self.arm,
            "fraction": self.fraction,
            "n_train": len(self.tr),
            "n_val": len(self.va),
            "n_test": len(self.te),
        }


def inner_location_val(train_idx, loc, fraction: float, seed: int):
    """Hold out a seeded fraction of training locations for early stopping."""
    train_idx = np.asarray(train_idx)
    loc = np.asarray(loc)
    rng = np.random.default_rng(seed)
    locations = np.unique(loc[train_idx])
    n_val = max(1, int(round(len(locations) * fraction)))
    held = set(rng.choice(locations, n_val, replace=False).tolist())
    mask = np.array([value in held for value in loc[train_idx]])
    return train_idx[~mask], train_idx[mask]
