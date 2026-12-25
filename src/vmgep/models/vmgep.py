"""VMGEP adapter."""
from __future__ import annotations

import os

import numpy as np

from .base import MethodAdapter
from .vmgep_core import (ABLATION_COMPONENTS, DEFAULT_CONFIG,
                         fit_predict_core, fit_predict_core_ft,
                         N_POPS)

__all__ = ["VMGEPAdapter", "POPULATION_ZONE_GROUPS"]

# Six population classes, in a fixed order.
POPULATION_ZONE_GROUPS = (
    "Mid_Japonica", "North_Japonica", "South_Indica",
    "YangtzeML_Indica", "YangtzeML_Japonica", "YangtzeU_Indica",
)
LP_ZONE = "Yangtze_LP"
POPULATION_IGNORE = -100

if len(POPULATION_ZONE_GROUPS) != N_POPS:
    raise RuntimeError("population vocabulary disagrees with N_POPS")


class VMGEPAdapter(MethodAdapter):
    """VMGEP adapter: 4+4 dense experts with gate heads."""

    name = "VMGEP"
    description = ("Final VMGEP model: genotype VAE, daily-weather patch "
                   "encoder, per-trait independent GxE, and a dense 4+4 "
                   "expert mixture with population and zone gates.")

    def __init__(self, config=None, ablate=(), device="auto", threads=None):
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(dict(config))
        if isinstance(ablate, str):
            ablate = tuple(part.strip() for part in ablate.split(",")
                           if part.strip())
        self.ablate = tuple(ablate)
        unknown = set(self.ablate) - set(ABLATION_COMPONENTS)
        if unknown:
            raise ValueError("unknown ablation components: {}".format(
                sorted(unknown)))
        self.device = os.environ.get("VMGEP_DEVICE", device)
        self.threads = int(threads if threads is not None
                           else self.config["threads"])
        self.last_fit_seconds_ = []

    def configuration(self) -> dict:
        payload = super().configuration()
        payload.update({
            "reference": "VMGEP with a 4+4 dense expert pool",
            "input": ("SNP dosages, daily weather (366 days x 11 variables), "
                      "seven-class zone labels and six-class population labels"),
            "population_target": {
                "name": "standard_zone_group",
                "classes": list(POPULATION_ZONE_GROUPS),
                "n_classes": N_POPS,
                "label_scope": ("MZ rows only; other rows use "
                                "the -100 ignore value"),
            },
            "structure": [
                "genotype VAE encoder with reconstruction loss",
                "12 monthly weather patches, d_model 128, dual attention pool",
                "per-trait independent GxE heads with qk positional encoding",
                "4 genotype experts plus 4 environment experts, dense softmax",
                "population prototype gate (standard zone-group target) and "
                "seven-class zone gate",
                "zone and population classification heads",
                "ListNet rank loss on Yield, temperature 1.0",
            ],
            "loss": "masked MSE plus weighted auxiliary terms",
            "target_scaling": "inner training partition only",
            "optimizer": "AdamW with linear warmup and gradient clipping",
            "early_stopping_monitor": "inner validation masked loss",
            "defaults": dict(self.config),
            "ablation_components": list(ABLATION_COMPONENTS),
            "active_ablations": list(self.ablate),
            "device": self.device,
            "threads": self.threads,
        })
        return payload

    @staticmethod
    def population_code(name) -> int:
        """Standard zone group to population class index."""
        text = str(name)
        if text == LP_ZONE or text not in POPULATION_ZONE_GROUPS:
            return POPULATION_IGNORE
        return POPULATION_ZONE_GROUPS.index(text)

    def _labels(self, panel):
        """Zone and population labels for one panel."""
        names = sorted({str(value) for value in panel.zone})
        lookup = {name: index for index, name in enumerate(names)}
        zone = np.asarray([lookup[str(value)] for value in panel.zone],
                          dtype=np.int64)
        pop = np.full(panel.n, POPULATION_IGNORE, dtype=np.int64)
        for index, source in enumerate(panel.src):
            if source == "MZ":
                pop[index] = self.population_code(panel.zone[index])
        if int(pop.max()) >= N_POPS:
            raise ValueError("population label outside the six-class target")
        return zone, pop

    def target_columns(self, panel) -> np.ndarray:
        """Boolean mask of traits included in the loss."""
        return np.ones(panel.n_traits, dtype=bool)

    def fit_predict(self, item) -> np.ndarray:
        return self.fit_predict_batch([item])[0]

    def fit_predict_batch(self, items):
        items = list(items)
        if not items:
            return []
        panel = items[0].panel
        if any(entry.panel is not panel for entry in items):
            raise ValueError("a VMGEP batch must share one panel")
        columns = np.asarray(self.target_columns(panel), dtype=bool)
        if columns.shape != (panel.n_traits,) or not columns.any():
            raise ValueError("target_columns must select at least one trait")
        genotypes = np.ascontiguousarray(panel.G, dtype=np.float32)
        weather = np.ascontiguousarray(panel.E, dtype=np.float32)
        targets = np.ascontiguousarray(
            np.nan_to_num(panel.Y, nan=0.0), dtype=np.float32)
        mask = np.ascontiguousarray(panel.mask, dtype=np.float32)
        if not columns.all():
            mask = np.ascontiguousarray(
                mask * columns[None, :].astype(np.float32), dtype=np.float32)
        zone, pop = self._labels(panel)
        predictions = []
        for entry in items:
            unit = entry.unit
            if unit.arm == "F":
                # Two-stage fit: MZ warm start, then LP rows.
                if any(value is None for value in
                       (unit.qu_tr, unit.qu_va, unit.lp_tr, unit.lp_va)):
                    raise ValueError("{}: F arm needs four index sets".format(
                        unit.uid))
                prediction = fit_predict_core_ft(
                    genotypes, weather, targets, mask, zone, pop,
                    np.asarray(unit.qu_tr, dtype=np.int64),
                    np.asarray(unit.qu_va, dtype=np.int64),
                    np.asarray(unit.lp_tr, dtype=np.int64),
                    np.asarray(unit.lp_va, dtype=np.int64),
                    np.asarray(unit.te, dtype=np.int64),
                    int(entry.seed), config=self.config, ablate=self.ablate,
                    device=self.device, threads=self.threads)
            else:
                # Single-stage fit on the rows in unit.tr / unit.va.
                prediction = fit_predict_core(
                    genotypes, weather, targets, mask, zone, pop,
                    np.asarray(unit.tr, dtype=np.int64),
                    np.asarray(unit.va, dtype=np.int64),
                    np.asarray(unit.te, dtype=np.int64),
                    int(entry.seed), config=self.config, ablate=self.ablate,
                    device=self.device, threads=self.threads)
            predictions.append(np.asarray(prediction, dtype=np.float64))
        return predictions
