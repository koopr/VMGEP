"""Load the VMGEP-RMZ checkpoint and predict nine traits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vmgep.models.vmgep_core import VMGEPCore, _adapt_env


def load_rmz(path, device="cpu"):
    """Load a checkpoint and build the network."""
    dev = torch.device(device)
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    con = ckpt["constructor"]
    core = VMGEPCore(
        con["n_markers"], con["n_traits"], con["n_zones"], con["n_pops"],
        con["config"], tuple(con.get("ablate", ())),
    ).to(dev)
    core.load_state_dict(ckpt["state_dict"], strict=True)
    core.eval()
    inf = ckpt["inference"]
    return {
        "core": core,
        "tgt_mean": np.asarray(inf["tgt_mean"], dtype=np.float64),
        "tgt_std": np.asarray(inf["tgt_std"], dtype=np.float64),
        "fit_mask": np.asarray(inf["fit_mask"], dtype=bool),
        "config": con["config"],
        "device": dev,
    }


def predict(model, G, E, rows):
    """Predict traits for selected panel rows.

        G has shape (n, n_markers), E has shape (n, env_days, env_vars),
        and rows holds row indices. Returns float64 (len(rows), n_traits),
        with NaN where a trait was not fitted."""
    dev = model["device"]
    core = model["core"]
    Gt = torch.from_numpy(np.ascontiguousarray(np.asarray(G, dtype=np.float32))).to(dev)
    Et = torch.from_numpy(_adapt_env(np.asarray(E))).to(dev)
    rows = np.asarray(rows, dtype=np.int64)
    te_t = torch.from_numpy(rows).to(dev)
    chunks = []
    with torch.no_grad():
        for s in range(0, len(rows), 512):
            sel = te_t[s:s + 512]
            chunks.append(core(Gt[sel], Et[sel])["pred"].cpu().numpy())
    scaled = np.concatenate(chunks, axis=0) if chunks else np.empty((0, model["tgt_mean"].size), dtype=np.float32)
    out = scaled * model["tgt_std"][None, :] + model["tgt_mean"][None, :]
    out[:, ~model["fit_mask"]] = np.nan
    return np.asarray(out, dtype=np.float64)
