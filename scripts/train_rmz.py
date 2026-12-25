"""Fit the VMGEP-RMZ model and save its weights."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from vmgep.data import load_bundle
from vmgep.models.vmgep_core import (
    DEFAULT_CONFIG, VMGEPCore, _adapt_env, _n_classes, _sanitise_labels,
    N_ZONES, N_POPS,
)
from vmgep.settings import SETTINGS
from vmgep.splits import inner_location_val


def fit_full_mz(G, E, Y, mask, zone, pop, tr, va, seed, cfg, ablate, device, threads):
    """Train on tr with early stopping on va; return weights and inference metadata."""
    sd = int(seed)
    torch.manual_seed(sd)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sd)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError):
        pass
    torch.set_num_threads(max(1, int(threads)))

    G = np.ascontiguousarray(np.asarray(G, dtype=np.float32))
    E = _adapt_env(E)
    Y = np.asarray(Y, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float32)
    zone = np.asarray(zone, dtype=np.int64)
    pop = np.asarray(pop, dtype=np.int64)
    tr = np.asarray(tr, dtype=np.int64)
    va = np.asarray(va, dtype=np.int64)

    n_markers = G.shape[1]
    t_all = Y.shape[1]
    n_zones = _n_classes(zone, N_ZONES)
    n_pops = _n_classes(pop, N_POPS)
    zone = _sanitise_labels(zone, n_zones)
    pop = _sanitise_labels(pop, n_pops)

    Ytr = Y[tr]
    Mtr = mask[tr]
    tgt_mean = np.zeros(t_all, dtype=np.float64)
    tgt_std = np.ones(t_all, dtype=np.float64)
    for t in range(t_all):
        m = (Mtr[:, t] > 0) & np.isfinite(Ytr[:, t])
        if int(m.sum()) >= 2:
            vals = Ytr[m, t]
            mu = float(np.mean(vals))
            s = float(np.std(vals))
            tgt_mean[t] = mu
            tgt_std[t] = s if s >= 1e-8 else 1.0
    Y_s = (Y - tgt_mean[None, :]) / tgt_std[None, :]
    Y_s = np.nan_to_num(Y_s, nan=0.0, posinf=0.0, neginf=0.0)
    Y_s = np.ascontiguousarray(Y_s, dtype=np.float32)

    min_n = int(cfg["min_n"])
    min_va = int(cfg["min_va"])
    tr_ok = (Mtr > 0).sum(axis=0) >= min_n
    va_ok = (mask[va] > 0).sum(axis=0) >= min_va
    fit_mask = tr_ok & va_ok
    if not fit_mask.any():
        raise RuntimeError("no admissible traits")

    M = mask.copy()
    M[:, ~fit_mask] = 0.0
    M = np.ascontiguousarray(M, dtype=np.float32)

    Gt = torch.from_numpy(G).to(device)
    Et = torch.from_numpy(E).to(device)
    Yt = torch.from_numpy(Y_s).to(device)
    Mt = torch.from_numpy(M).to(device)
    Zt = torch.from_numpy(zone).to(device)
    Pt = torch.from_numpy(pop).to(device)
    tr_t = torch.from_numpy(tr).to(device)
    va_t = torch.from_numpy(va).to(device)

    core = VMGEPCore(n_markers, t_all, n_zones, n_pops, cfg, ablate).to(device)
    opt = torch.optim.AdamW(core.parameters(), lr=float(cfg["lr"]),
                            weight_decay=float(cfg["weight_decay"]))
    epochs = int(cfg["epochs"])
    patience = int(cfg["patience"])
    bs = int(cfg["batch_size"])
    warm_steps = int(cfg["lr_warmup_steps"])
    clip = float(cfg["grad_clip"])
    beta_kl = float(cfg["beta_kl"])
    kl_warmup = int(cfg["kl_warmup"])
    lr = float(cfg["lr"])

    n_tr, n_va = len(tr), len(va)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(sd)
    step = 0
    best_val = float("inf")
    best_state = None
    stale = 0
    history = []

    for ep in range(1, epochs + 1):
        beta_now = beta_kl * min(1.0, (ep - 1) / max(kl_warmup, 1))
        core.train()
        order = torch.randperm(n_tr, generator=generator)
        for s in range(0, n_tr, bs):
            warm = min(1.0, (step + 1) / max(warm_steps, 1))
            for pg in opt.param_groups:
                pg["lr"] = lr * warm
            rows = tr_t[order[s:s + bs].to(device)]
            opt.zero_grad(set_to_none=True)
            out = core(Gt[rows], Et[rows])
            loss = core.compute_loss(out, Gt[rows], Yt[rows],
                                     Zt[rows], Pt[rows], Mt[rows],
                                     beta=beta_now)
            if not bool(torch.isfinite(loss)):
                step += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(core.parameters(), clip)
            opt.step()
            step += 1

        core.eval()
        tot = 0.0
        wsum = 0.0
        with torch.no_grad():
            for s in range(0, n_va, 512):
                rows = va_t[s:s + 512]
                pred = core(Gt[rows], Et[rows])["pred"]
                err = (pred - Yt[rows]) ** 2
                m = Mt[rows]
                tot += float((m * err).sum())
                wsum += float(m.sum())
        vloss = tot / max(wsum, 1.0)
        history.append({"epoch": ep, "inner_val_loss": round(vloss, 8)})
        if vloss < best_val - 1e-9:
            best_val = vloss
            best_state = {k: v.detach().clone()
                          for k, v in core.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        best_state = {k: v.detach().clone()
                      for k, v in core.state_dict().items()}
    return {
        "state_dict": best_state,
        "n_markers": int(n_markers),
        "n_traits": int(t_all),
        "n_zones": int(n_zones),
        "n_pops": int(n_pops),
        "tgt_mean": tgt_mean.tolist(),
        "tgt_std": tgt_std.tolist(),
        "fit_mask": fit_mask.astype(bool).tolist(),
        "best_val_loss": float(best_val),
        "epochs_run": len(history),
        "history": history,
        "n_train": int(n_tr),
        "n_inner_val": int(n_va),
        "n_parameters": int(sum(p.numel() for p in core.parameters())),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="vmgep_rmz_s42")
    ap.add_argument("--min-n", type=int, default=None,
                    help="minimum training rows per trait")
    ap.add_argument("--min-va", type=int, default=None,
                    help="minimum validation rows per trait")
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    cfg["epochs"] = int(args.epochs)
    cfg["threads"] = int(args.threads)
    if args.min_n is not None:
        cfg["min_n"] = int(args.min_n)
    if args.min_va is not None:
        cfg["min_va"] = int(args.min_va)
    dev = torch.device(args.device)

    bundle = load_bundle(verbose=True)
    panel = bundle.combined
    qu_rows = np.where(panel.src == "MZ")[0]
    lp_rows = np.where(panel.src == "lp")[0]
    qu_tr, qu_va = inner_location_val(
        qu_rows, panel.loc, SETTINGS.inner_validation_fraction, int(args.seed))
    print("[rmz] MZ rows={} LP rows={} tr={} va={}".format(
        len(qu_rows), len(lp_rows), len(qu_tr), len(qu_va)), flush=True)

    # Use the same zone and population labels as the adapter.
    from vmgep.models.vmgep import VMGEPAdapter
    adapter = VMGEPAdapter(config=cfg, device="cpu", threads=int(args.threads))
    zone_raw, pop_raw = adapter._labels(panel)
    zone_raw = np.asarray(zone_raw, dtype=np.int64)
    pop_raw = np.asarray(pop_raw, dtype=np.int64)

    started = time.time()
    fitted = fit_full_mz(
        panel.G, panel.E, panel.Y, panel.mask, zone_raw, pop_raw,
        qu_tr, qu_va, int(args.seed), cfg, (), dev, int(args.threads))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": "VMGEP-RMZ",
        "training": "full MZ training, single fit",
        "seed": int(args.seed),
        "config": cfg,
        "ablate": [],
        "inner_validation_fraction": float(SETTINGS.inner_validation_fraction),
        "state_dict": fitted["state_dict"],
        "constructor": {
            "n_markers": fitted["n_markers"],
            "n_traits": fitted["n_traits"],
            "n_zones": fitted["n_zones"],
            "n_pops": fitted["n_pops"],
            "config": cfg,
            "ablate": [],
        },
        "inference": {
            "tgt_mean": fitted["tgt_mean"],
            "tgt_std": fitted["tgt_std"],
            "fit_mask": fitted["fit_mask"],
        },
        "fit_info": {
            k: fitted[k] for k in ("best_val_loss", "epochs_run", "history",
                                   "n_train", "n_inner_val", "n_parameters")
        },
        "train_seconds": round(time.time() - started, 2),
    }
    path = out_dir / "{}.pt".format(args.tag)
    torch.save(ckpt, path)
    print("[rmz] saved {} ({:.1f} MB) in {:.1f}s; best_val={:.6f} epochs={}".format(
        path, path.stat().st_size / 1e6, time.time() - started,
        fitted["best_val_loss"], fitted["epochs_run"]), flush=True)

    meta_path = out_dir / "{}_meta.json".format(args.tag)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="ascii")
    print("[rmz] meta -> {}".format(meta_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
