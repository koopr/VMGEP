"""Load the phenotype, genotype and weather panels."""
from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .settings import SETTINGS, data_path

# Original column names from the phenotype sheets.
COL_SOURCE = "\u6570\u636e\u6765\u6e90"
COL_ID = "\u6750\u6599ID"
COL_MOM = "\u6bcd\u672c\u6d4b\u5e8fID"
COL_DAD = "\u7236\u672c\u6d4b\u5e8fID"
COL_ZONE = "\u751f\u6001\u533a\u6807\u51c6\u5206\u7ec4"
SOURCE_MZ = "\u533a\u8bd5"
ZONE_LP = "Yangtze_LP"


@dataclass
class Panel:
    """Genotypes, environment, targets and row keys."""

    G: np.ndarray
    E: np.ndarray
    Y: np.ndarray
    key: np.ndarray
    loc: np.ndarray
    zone: np.ndarray
    src: np.ndarray
    traits: tuple[str, ...]
    name: str = "panel"

    @property
    def n(self) -> int:
        return int(self.Y.shape[0])

    @property
    def n_traits(self) -> int:
        return int(self.Y.shape[1])

    @property
    def mask(self) -> np.ndarray:
        return (~np.isnan(self.Y)).astype(np.float32)

    def flatten_env(self) -> np.ndarray:
        return self.E.reshape(self.n, -1)

    def rows(self, index) -> "Panel":
        index = np.asarray(index, dtype=int)
        return Panel(self.G[index], self.E[index], self.Y[index],
                     self.key[index], self.loc[index], self.zone[index],
                     self.src[index], self.traits, self.name)


@dataclass
class Bundle:
    """Panels for the MZ and LP data."""

    qu: Panel
    lp: Panel
    combined: Panel


def _load_snp(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as handle:
        ncol = len(handle.readline().rstrip("\n").split("\t")) - 1
    return pd.read_csv(path, sep="\t", header=None, index_col=0,
                       dtype={i: np.int8 for i in range(1, ncol + 1)})


def _alias_map(path: Path) -> tuple[dict, dict]:
    forward: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            left, right = line.split("\t")[:2]
            forward[left.strip()] = right.strip()
    reverse: dict[str, str] = {}
    for key, value in forward.items():
        reverse.setdefault(value, key)
    return forward, reverse


def _daily_environment(path: Path):
    """Load daily weather and align it to the calendar."""
    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline().rstrip("\n")
    parsed = re.findall(r"\('([^']+)',\s*Timestamp\('([^']+)'\)\)", header)
    variables = list(OrderedDict.fromkeys(name for name, _ in parsed))
    if len(variables) != 11:
        raise ValueError("unexpected number of daily environmental variables")
    raw = pd.read_csv(path, header=None, skiprows=1, encoding="utf-8-sig")
    raw = raw.set_index(1)
    raw.index = raw.index.astype(str)
    raw = raw.drop(columns=[0])
    if len(parsed) != raw.shape[1]:
        raise ValueError("environment header and data width disagree")
    dates = [stamp.split(" ")[0] for _, stamp in parsed]
    raw.columns = ["{}_{}".format(name, date)
                   for (name, _), date in zip(parsed, dates)]
    ids = list(raw.index.astype(str))
    matrix = raw.to_numpy(dtype=np.float32)
    seq = matrix.reshape(len(ids), 11, 366).transpose(0, 2, 1)
    leap = seq[:, 59, :]
    bad = np.isnan(leap)
    if bad.any():
        leap[bad] = (seq[:, 58, :][bad] + seq[:, 60, :][bad]) / 2.0
    if np.isnan(seq).any():
        fill = np.nanmean(seq.reshape(-1, seq.shape[2]), axis=0)
        missing = np.isnan(seq)
        seq[missing] = np.take(fill, np.where(missing)[2])
    return ids, np.ascontiguousarray(seq, dtype=np.float32)


def load_bundle(verbose: bool = True) -> Bundle:
    """Build MZ, LP and combined panels."""
    pheno = pd.read_csv(data_path("pheno/merged_phenotype_panel.csv"),
                        encoding="utf-8-sig")
    pheno[COL_ID] = pheno[COL_ID].astype(str)
    snp_qu = _load_snp(data_path("raw/mz_snp_matrix.txt"))
    snp_lp = _load_snp(data_path("raw/lp_snp_matrix.txt"))
    forward, reverse = _alias_map(data_path("raw/sample_alias_map.txt"))
    env_ids, env_seq = _daily_environment(
        data_path("processed/environment_daily_byvar_standardized.csv"))
    env_pos = {str(key): i for i, key in enumerate(env_ids)}
    traits = tuple(SETTINGS.traits)
    yield_index = traits.index("Yield")

    mz = _mz_panel(pheno, snp_qu, env_pos, env_seq, traits,
                               yield_index)
    lp = _lp_panel(pheno, snp_lp, forward, reverse, env_pos, env_seq, traits,
                   yield_index)
    combined = _combine(mz, lp)
    if verbose:
        for panel in (mz, lp, combined):
            print("[data] {}: {} rows, {} markers, {} traits".format(
                panel.name, panel.n, panel.G.shape[1], panel.n_traits),
                flush=True)
    return Bundle(mz, lp, combined)


def _targets(frame: pd.DataFrame, traits: Iterable[str]) -> np.ndarray:
    return np.stack([frame[name].to_numpy(dtype=np.float64)
                     for name in traits], axis=1)


def _mz_panel(pheno, snp, env_pos, env_seq, traits,
                    yield_index) -> Panel:
    frame = pheno[pheno[COL_SOURCE] == SOURCE_MZ].copy()
    markers = snp.to_numpy(dtype=np.float32)
    ids = list(snp.index.astype(str))
    id_set = set(ids)
    position = {key: i for i, key in enumerate(ids)}

    def marker_row(key: str):
        if key in id_set:
            return position[key]
        if "-" in key and key.split("-")[0] in id_set:
            return position[key.split("-")[0]]
        return None

    values = _targets(frame, traits)
    locs = frame["Year_Location"].astype(str).to_numpy()
    keys = frame[COL_ID].to_numpy()
    gi, ei, rows = [], [], []
    for i in range(len(frame)):
        g = marker_row(str(keys[i]))
        e = env_pos.get(str(locs[i]))
        if g is None or e is None:
            continue
        gi.append(g)
        ei.append(e)
        rows.append(i)
    rows = np.asarray(rows, dtype=int)
    return Panel(
        G=markers[np.asarray(gi, dtype=int)],
        E=env_seq[np.asarray(ei, dtype=int)],
        Y=values[rows],
        key=keys[rows],
        loc=locs[rows],
        zone=frame[COL_ZONE].astype(str).to_numpy()[rows],
        src=np.full(len(rows), "MZ", dtype=object),
        traits=traits,
        name="MZ",
    )


def _lp_panel(pheno, snp, forward, reverse, env_pos, env_seq, traits,
              yield_index) -> Panel:
    frame = pheno[pheno[COL_ZONE] == ZONE_LP].copy()
    markers = snp.to_numpy(dtype=np.float32)
    ids = list(snp.index.astype(str))
    id_set = set(ids)
    index_of = {key: i for i, key in enumerate(ids)}

    def canonical(key: str) -> str:
        return key if key in forward else reverse.get(key, key)

    alias_index = {canonical(key): i for i, key in enumerate(ids)}

    def marker_row(key: str):
        if key in id_set:
            return index_of[key]
        return alias_index.get(canonical(key), None)

    values = _targets(frame, traits)
    keep = ~np.isnan(values[:, yield_index])
    mom = frame[COL_MOM].astype(str).to_numpy()
    dad = frame[COL_DAD].astype(str).to_numpy()
    locs = frame["Year_Location"].astype(str).to_numpy()
    mi, di, ei, rows = [], [], [], []
    for i in np.where(keep)[0]:
        a, b = marker_row(mom[i]), marker_row(dad[i])
        e = env_pos.get(str(locs[i]))
        if a is None or b is None or e is None:
            continue
        mi.append(a)
        di.append(b)
        ei.append(e)
        rows.append(i)
    rows = np.asarray(rows, dtype=int)
    f1 = (markers[np.asarray(mi, dtype=int)]
          + markers[np.asarray(di, dtype=int)]) / 2.0
    key = np.asarray(["{}|{}".format(mom[i], dad[i]) for i in rows])
    return Panel(
        G=np.ascontiguousarray(f1, dtype=np.float32),
        E=env_seq[np.asarray(ei, dtype=int)],
        Y=values[rows],
        key=key,
        loc=locs[rows],
        zone=np.full(len(rows), ZONE_LP, dtype=object),
        src=np.full(len(rows), "lp", dtype=object),
        traits=traits,
        name="lp",
    )


def _combine(qu: Panel, lp: Panel) -> Panel:
    if qu.G.shape[1] != lp.G.shape[1]:
        raise ValueError("marker counts disagree between panels")
    return Panel(
        G=np.concatenate([qu.G, lp.G]),
        E=np.concatenate([qu.E, lp.E]),
        Y=np.concatenate([qu.Y, lp.Y]),
        key=np.concatenate([qu.key, lp.key]),
        loc=np.concatenate([qu.loc, lp.loc]),
        zone=np.concatenate([qu.zone, lp.zone]),
        src=np.concatenate([qu.src, lp.src]),
        traits=qu.traits,
        name="MZ_plus_LP",
    )
