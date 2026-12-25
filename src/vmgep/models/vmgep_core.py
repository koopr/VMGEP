"""VMGEP network and training loop."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DEFAULT_CONFIG", "ABLATION_COMPONENTS", "VMGEPCore",
           "fit_predict_core", "fit_predict_core_ft"]


DEFAULT_CONFIG = {
    "lr": 2e-4,
    "weight_decay": 1e-4,
    "lr_warmup_steps": 200,
    "grad_clip": 1.0,
    "epochs": 40,
    "patience": 10,
    "batch_size": 512,
    "dropout": 0.3,
    "hidden_size": 512,
    "n_proto": 8,
    "n_patch": 12,
    "env_d_model": 128,
    "experts_g": 4,
    "experts_e": 4,
    "beta_kl": 1e-3,
    "kl_warmup": 3,
    "w_geno": 0.3,
    "w_env": 0.0,
    "w_zone_env": 0.1,
    "w_zone_geno": 0.1,
    "w_rank": 0.1,
    "rank_mode": "listnet",
    "rank_temp": 1.0,
    "y_loss_scale": 1.0,
    "gxe_mode": "indep",
    "gxe_pe_mode": "qk",
    "gxe_pe_dim": 64,
    "min_n": 50,
    "min_va": 5,
    "threads": 8,
}

# Ablation tokens toggle forward paths and loss weights.
ABLATION_COMPONENTS = ("w_geno", "w_zone_env", "w_zone_geno", "gxe",
                       "env_gate", "geno_gate", "w_rank")

# Model constants.
ENV_DAYS = 366
ENV_VARS = 11
N_ZONES = 7
# Six population classes; LP rows are not assigned a class.
N_POPS = 6
YIELD_IDX = 8


class _CrossAttention(nn.Module):
    """Multi-head cross attention with optional positional encoding."""

    def __init__(self, query_dim, key_dim, value_dim, output_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.query_proj = nn.Linear(query_dim, output_dim)
        self.key_proj = nn.Linear(key_dim, output_dim)
        self.value_proj = nn.Linear(value_dim, output_dim)
        self.out_proj = nn.Linear(output_dim, output_dim)

    def forward(self, query, key_value, pe_q=None, pe_k=None, pe_v=None):
        batch = query.size(0)
        if query.dim() == 2:
            query = query.unsqueeze(1)
        if key_value.dim() == 2:
            key_value = key_value.unsqueeze(1)
        q = self.query_proj(query)
        k = self.key_proj(key_value)
        v = self.value_proj(key_value)
        if pe_q is not None:
            q = q + pe_q.unsqueeze(1)
        if pe_k is not None:
            k = k + pe_k.unsqueeze(1)
        if pe_v is not None:
            v = v + pe_v.unsqueeze(1)
        q = q.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(
            batch, -1, self.num_heads * self.head_dim)
        out = self.out_proj(context)
        if query.size(1) == 1:
            out = out.squeeze(1)
        return out


class _PatchEmbedEnv(nn.Module):
    """Monthly mean pooling of daily weather into patch embeddings."""

    def __init__(self, n_var, n_patch, d_model, dropout):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(n_patch)
        self.proj = nn.Sequential(
            nn.Linear(n_var, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model))

    def forward(self, x):
        xt = x.transpose(1, 2)                 # (B, 11, 366)
        m = self.pool(xt).transpose(1, 2)     # (B, 12, 11)
        return self.proj(m)


class _ZeroLinear(nn.Linear):
    """Linear layer initialised to zero."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class VMGEPCore(nn.Module):
    """VMGEP network with optional ablations."""

    def __init__(self, n_markers, n_traits, n_zones, n_pops,
                 config=DEFAULT_CONFIG, ablate=()):
        super().__init__()
        cfg = dict(DEFAULT_CONFIG)
        if config:
            cfg.update(config)
        self.cfg = cfg
        if isinstance(ablate, str):
            parts = [c.strip() for c in ablate.split(",") if c.strip()]
        else:
            parts = [str(c).strip() for c in ablate if str(c).strip()]
        self.ablate = frozenset(parts)
        unknown = set(self.ablate) - set(ABLATION_COMPONENTS)
        if unknown:
            raise ValueError("unknown ablation components: " +
                             ", ".join(sorted(unknown)))

        # Loss weights.
        self.w_geno = 0.0 if "w_geno" in self.ablate else float(cfg["w_geno"])
        self.w_zone_env = (
            0.0 if "w_zone_env" in self.ablate else float(cfg["w_zone_env"]))
        self.w_zone_geno = (
            0.0 if "w_zone_geno" in self.ablate
            else float(cfg["w_zone_geno"]))
        self.w_rank = 0.0 if "w_rank" in self.ablate else float(cfg["w_rank"])
        self.w_env = 0.0                       # env decoder removed (structure)
        self.y_loss_scale = float(cfg["y_loss_scale"])
        self.beta_kl = float(cfg["beta_kl"])
        self.kl_warmup = int(cfg["kl_warmup"])
        self.rank_mode = str(cfg["rank_mode"])
        self.rank_temp = float(cfg["rank_temp"])

        h = int(cfg["hidden_size"])
        d = int(cfg["env_d_model"])
        p = int(cfg["n_patch"])
        n_proto = int(cfg["n_proto"])
        eg = int(cfg["experts_g"])
        ee = int(cfg["experts_e"])
        drop = float(cfg["dropout"])
        pe_dim = int(cfg["gxe_pe_dim"])
        self.hidden_size = h
        self.n_traits = int(n_traits)
        self.n_zones = int(n_zones)
        self.n_pops = int(n_pops)
        self.ego = eg
        self.ezo = ee
        self.expert_in_dim = 2 * h            # concat[geno_enc, env_feat] = 1024
        t = self.n_traits

        # Genotype VAE encoder.
        self.genotype_encoder = nn.Sequential(
            nn.Linear(n_markers, h), nn.ReLU(), nn.Dropout(drop))
        self.fc_mus = nn.Linear(h, h)
        self.fc_vars = nn.Linear(h, h)
        self.genotype_decoder = nn.Sequential(
            nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(h, n_markers))

        # Environment patch encoder and attention pooling.
        self.patch_embed = _PatchEmbedEnv(ENV_VARS, p, d, drop)
        self.env_fuse = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Dropout(drop))
        self.env_attn = nn.Sequential(
            nn.Linear(d, 1), nn.Tanh(), nn.Softmax(dim=1))
        self.env_feature_extractor = nn.Sequential(
            nn.Linear(d, 128), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(128, h))

        # Genotype prototype gate and population classifier.
        self.geno_gate = nn.Sequential(
            nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop))
        self.pop_proto = nn.Linear(h, n_proto)
        self.pop_bias = nn.Parameter(torch.empty(n_proto, eg))
        nn.init.normal_(self.pop_bias, std=0.5)
        # Classify the raw prototype logits; softmax is only used for routing.
        self.proto2pop = nn.Linear(n_proto, self.n_pops, bias=True)

        # Environment zone gate, classifier and positional encoding.
        self.env_gate = nn.Sequential(
            nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop))
        self.zone_cls = nn.Linear(h, self.n_zones)
        self.zone_bias = nn.Parameter(torch.empty(self.n_zones, ee))
        nn.init.normal_(self.zone_bias, std=0.5)
        self.zone_pe = nn.Parameter(torch.empty(self.n_zones, pe_dim))
        nn.init.normal_(self.zone_pe, std=0.02)
        self.pe_proj = nn.Linear(pe_dim, h)

        # Nine independent GxE cross-attention heads.
        self.GxE_t = nn.ModuleList([
            _CrossAttention(h, d, d, h, num_heads=8) for _ in range(t)])
        self.gxe_heads = nn.ModuleList([
            _ZeroLinear(h, 1) for _ in range(t)])

        # Dense genotype and environment expert pools.
        self.experts_g = nn.ModuleList(
            [self._mk_expert(drop) for _ in range(eg)])
        self.experts_e = nn.ModuleList(
            [self._mk_expert(drop) for _ in range(ee)])

    def _mk_expert(self, dropout):
        return nn.Sequential(
            nn.Linear(self.expert_in_dim, self.hidden_size), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, self.n_traits))

    @staticmethod
    def _dense_route(x, logits, experts):
        """Softmax mixture over all experts."""
        probs = F.softmax(logits, dim=-1)
        out = None
        for i, expert in enumerate(experts):
            term = probs[:, i:i + 1] * expert(x)
            out = term if out is None else out + term
        return out

    def _rank_loss(self, pred, Y, mask):
        """ListNet ranking loss on Yield."""
        t = YIELD_IDX
        if t >= pred.shape[1]:
            return pred.new_zeros(())
        m = mask[:, t] > 0
        s = pred[m, t]
        y = Y[m, t]
        if s.numel() < 2:
            return pred.new_zeros(())
        temp = max(self.rank_temp, 1e-3)
        py = F.softmax(y / temp, dim=0)
        ps = F.softmax(s / temp, dim=0)
        return -torch.sum(py * torch.log(ps + 1e-8))

    def compute_loss(self, out, G, Y, zone, pop, mask, beta=None):
        """Total training loss."""
        if beta is None:
            beta = self.beta_kl
        pred = out["pred"]
        zero = pred.new_zeros(())
        if mask is None:
            mask = torch.ones_like(Y)

        # Masked MSE on standardised targets.
        err = (pred - Y) ** 2
        l_y = torch.sum(mask * err) / torch.clamp(torch.sum(mask), min=1e-6)

        # Genotype reconstruction loss.
        if self.w_geno > 0:
            l_g = F.mse_loss(out["geno_dec"], G.reshape(G.shape[0], -1))
        else:
            l_g = zero

        # VAE KL term.
        mu, logvar = out["mu"], out["logvar"]
        l_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Zone and population cross entropy.
        if self.w_zone_env > 0 and zone is not None and bool((zone >= 0).any()):
            l_z = F.cross_entropy(out["zone_logits"], zone, ignore_index=-100)
        else:
            l_z = zero
        if self.w_zone_geno > 0 and pop is not None and bool((pop >= 0).any()):
            l_p = F.cross_entropy(out["pop_logits"], pop, ignore_index=-100)
        else:
            l_p = zero

        # Yield ranking loss during training.
        if self.w_rank > 0 and self.training:
            l_rank = self._rank_loss(pred, Y, mask)
        else:
            l_rank = zero

        return (self.y_loss_scale * l_y
                + self.w_geno * l_g
                + self.w_zone_env * l_z
                + self.w_zone_geno * l_p
                + float(beta) * l_kl
                + self.w_rank * l_rank)

    def forward(self, G, E, Y=None, zone=None, pop=None, mask=None):
        """Forward pass; returns predictions and loss when Y is given."""
        b = G.shape[0]
        g = G.reshape(b, -1)

        # Genotype branch.
        gh = self.genotype_encoder(g)
        mu = self.fc_mus(gh)
        logvar = self.fc_vars(gh)
        if self.training:
            z = torch.distributions.Normal(
                mu, torch.exp(logvar / 2) + 1e-7).rsample()
        else:
            z = mu
        geno_dec = self.genotype_decoder(z)

        tokens = self.patch_embed(E)
        tokens = self.env_fuse(tokens)
        attn_w = self.env_attn(tokens)
        pooled = torch.sum(tokens * attn_w, dim=1)
        env_feat = self.env_feature_extractor(pooled)

        # Zone logits feed the gate, GxE positional encoding and classifier.
        zone_logits = self.zone_cls(self.env_gate(env_feat))
        with torch.no_grad():
            p_zone = F.softmax(zone_logits, dim=-1)
        pe = self.pe_proj(p_zone @ self.zone_pe)   # qk: added to Q and K

        # Per-trait GxE residual channel.
        if "gxe" in self.ablate:
            gxe_out = z.new_zeros(b, self.n_traits)
        else:
            cols = [self.gxe_heads[t](
                        self.GxE_t[t](z, tokens, pe_q=pe, pe_k=pe))
                    for t in range(self.n_traits)]
            gxe_out = torch.cat(cols, dim=1)

        # Genotype prototype gate and classifier.
        proto_logits = self.pop_proto(self.geno_gate(z))
        p_proto = F.softmax(proto_logits, dim=-1)
        pop_logits = self.proto2pop(proto_logits)              # raw logits
        gate_g = p_proto @ self.pop_bias                        # (B, 4)
        gate_e = F.softmax(zone_logits, dim=-1) @ self.zone_bias  # (B, 4)

        # Dense mixture over all four experts per pool.
        if "geno_gate" in self.ablate:
            gate_g = torch.zeros_like(gate_g)
        if "env_gate" in self.ablate:
            gate_e = torch.zeros_like(gate_e)
        combined = torch.cat([z, env_feat], dim=1)
        out_g = self._dense_route(combined, gate_g, self.experts_g)
        out_e = self._dense_route(combined, gate_e, self.experts_e)

        # Joint nine-trait head: expert outputs plus GxE residual.
        pred = out_g + out_e + gxe_out

        out = {
            "pred": pred,
            "geno_dec": geno_dec,
            "mu": mu,
            "logvar": logvar,
            "zone_logits": zone_logits,
            "pop_logits": pop_logits,
        }
        if Y is not None:
            out["loss"] = self.compute_loss(out, G, Y, zone, pop, mask)
        return out


def _adapt_env(E):
    """Reshape environment input to (n, 366, 11) float32."""
    arr = np.asarray(E, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == ENV_DAYS * ENV_VARS:
            arr = arr.reshape(arr.shape[0], ENV_DAYS, ENV_VARS)
        else:
            raise ValueError("2D environment must have 4026 columns")
    if arr.ndim != 3:
        raise ValueError("environment must be 2D or 3D")
    # Variable-major (n, 11, 366) to day-major (n, 366, 11).
    if arr.shape[1] == ENV_VARS and arr.shape[2] == ENV_DAYS:
        arr = arr.transpose(0, 2, 1)
    if arr.shape[1] != ENV_DAYS or arr.shape[2] != ENV_VARS:
        raise ValueError("environment must be (n, 366, 11)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _n_classes(labels, floor):
    """Number of label classes, with a minimum."""
    arr = np.asarray(labels).ravel()
    valid = arr[arr >= 0]
    if valid.size == 0:
        return int(floor)
    return max(int(floor), int(valid.max()) + 1)


def _sanitise_labels(labels, n_classes):
    """Map invalid labels to the ignore value -100."""
    arr = np.asarray(labels, dtype=np.int64).copy()
    bad = (arr < 0) | (arr >= n_classes)
    arr[bad] = -100
    return arr


def fit_predict_core(G, E, Y, mask, zone, pop, tr, va, te, seed,
                     config=None, ablate=(), device=None, threads=8):
    """Fit VMGEPCore and predict on test rows."""
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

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

    if device is None or device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")

    G = np.ascontiguousarray(np.asarray(G, dtype=np.float32))
    E = _adapt_env(E)
    Y = np.asarray(Y, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float32)
    zone = np.asarray(zone, dtype=np.int64)
    pop = np.asarray(pop, dtype=np.int64)
    tr = np.asarray(tr, dtype=np.int64)
    va = np.asarray(va, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)

    n, n_markers = G.shape
    t_all = Y.shape[1]
    n_te = len(te)

    n_zones = _n_classes(zone, N_ZONES)
    n_pops = _n_classes(pop, N_POPS)
    zone = _sanitise_labels(zone, n_zones)
    pop = _sanitise_labels(pop, n_pops)

    Ytr = Y[tr]
    Mtr_raw = mask[tr]
    tgt_mean = np.zeros(t_all, dtype=np.float64)
    tgt_std = np.ones(t_all, dtype=np.float64)
    for t in range(t_all):
        m = (Mtr_raw[:, t] > 0) & np.isfinite(Ytr[:, t])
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
    tr_ok = (Mtr_raw > 0).sum(axis=0) >= min_n
    va_ok = (mask[va] > 0).sum(axis=0) >= min_va
    fit_mask = tr_ok & va_ok
    fit_cols = np.where(fit_mask)[0]
    preds = np.full((n_te, t_all), np.nan, dtype=np.float64)
    if fit_cols.size == 0:
        return preds

    # Zero the loss masks for traits with too few rows.
    M = mask.copy()
    M[:, ~fit_mask] = 0.0
    M = np.ascontiguousarray(M, dtype=np.float32)

    Gt = torch.from_numpy(G).to(dev)
    Et = torch.from_numpy(E).to(dev)
    Yt = torch.from_numpy(Y_s).to(dev)
    Mt = torch.from_numpy(M).to(dev)
    Zt = torch.from_numpy(zone).to(dev)
    Pt = torch.from_numpy(pop).to(dev)
    tr_t = torch.from_numpy(tr).to(dev)
    va_t = torch.from_numpy(va).to(dev)
    te_t = torch.from_numpy(te).to(dev)

    core = VMGEPCore(n_markers, t_all, n_zones, n_pops, cfg, ablate).to(dev)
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

    n_tr = len(tr)
    n_va = len(va)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(sd)
    step = 0
    best_val = float("inf")
    best_state = None
    stale = 0

    for ep in range(1, epochs + 1):
        beta_now = beta_kl * min(1.0, (ep - 1) / max(kl_warmup, 1))
        core.train()
        order = torch.randperm(n_tr, generator=generator)
        for s in range(0, n_tr, bs):
            warm = min(1.0, (step + 1) / max(warm_steps, 1))
            for pg in opt.param_groups:
                pg["lr"] = lr * warm
            rows = tr_t[order[s:s + bs].to(dev)]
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
    core.load_state_dict(best_state)

    core.eval()
    chunks = []
    with torch.no_grad():
        for s in range(0, n_te, 512):
            rows = te_t[s:s + 512]
            chunks.append(core(Gt[rows], Et[rows])["pred"].cpu().numpy())
    scaled = (np.concatenate(chunks, axis=0) if chunks
              else np.empty((0, t_all), dtype=np.float32))
    result = scaled * tgt_std[None, :] + tgt_mean[None, :]
    result[:, ~fit_mask] = np.nan
    return np.asarray(result, dtype=np.float64)


def _fit_stage(core, opt, Gt, Et, Yt, Mt, Zt, Pt, tr_t, va_t, cfg,
               seed, lr, dev):
    """Run a training stage on the given network and optimizer."""
    epochs = int(cfg["epochs"])
    patience = int(cfg["patience"])
    bs = int(cfg["batch_size"])
    warm_steps = int(cfg["lr_warmup_steps"])
    clip = float(cfg["grad_clip"])
    beta_kl = float(cfg["beta_kl"])
    kl_warmup = int(cfg["kl_warmup"])
    n_tr = len(tr_t)
    n_va = len(va_t)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    step = 0
    best_val = float("inf")
    best_state = None
    stale = 0
    for ep in range(1, epochs + 1):
        beta_now = beta_kl * min(1.0, (ep - 1) / max(kl_warmup, 1))
        core.train()
        order = torch.randperm(n_tr, generator=generator)
        for s in range(0, n_tr, bs):
            warm = min(1.0, (step + 1) / max(warm_steps, 1))
            for pg in opt.param_groups:
                pg["lr"] = lr * warm
            rows = tr_t[order[s:s + bs].to(dev)]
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
    return best_state


def fit_predict_core_ft(G, E, Y, mask, zone, pop,
                        qu_tr, qu_va, lp_tr, lp_va, te, seed,
                        config=None, ablate=(), device=None, threads=8):
    """Two-stage fit: MZ pretraining followed by LP fine-tuning."""
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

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

    if device is None or device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")

    G = np.ascontiguousarray(np.asarray(G, dtype=np.float32))
    E = _adapt_env(E)
    Y = np.asarray(Y, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float32)
    zone = np.asarray(zone, dtype=np.int64)
    pop = np.asarray(pop, dtype=np.int64)
    qu_tr = np.asarray(qu_tr, dtype=np.int64)
    qu_va = np.asarray(qu_va, dtype=np.int64)
    lp_tr = np.asarray(lp_tr, dtype=np.int64)
    lp_va = np.asarray(lp_va, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)

    n, n_markers = G.shape
    t_all = Y.shape[1]
    n_te = len(te)

    n_zones = _n_classes(zone, N_ZONES)
    n_pops = _n_classes(pop, N_POPS)
    zone = _sanitise_labels(zone, n_zones)
    pop = _sanitise_labels(pop, n_pops)

    # One target scale shared by both stages.
    Yft = Y[lp_tr]
    Mft = mask[lp_tr]
    tgt_mean = np.zeros(t_all, dtype=np.float64)
    tgt_std = np.ones(t_all, dtype=np.float64)
    for t in range(t_all):
        m = (Mft[:, t] > 0) & np.isfinite(Yft[:, t])
        if int(m.sum()) >= 2:
            vals = Yft[m, t]
            mu = float(np.mean(vals))
            s = float(np.std(vals))
            tgt_mean[t] = mu
            tgt_std[t] = s if s >= 1e-8 else 1.0
    Y_s = (Y - tgt_mean[None, :]) / tgt_std[None, :]
    Y_s = np.nan_to_num(Y_s, nan=0.0, posinf=0.0, neginf=0.0)
    Y_s = np.ascontiguousarray(Y_s, dtype=np.float32)

    min_n = int(cfg["min_n"])
    min_va = int(cfg["min_va"])
    ft_ok = (((Mft > 0).sum(axis=0) >= min_n)
             & ((mask[lp_va] > 0).sum(axis=0) >= min_va))
    # Too few LP rows: skip the second stage and use stage-1 weights.
    anchor_ok = (((mask[qu_tr] > 0).sum(axis=0) >= min_n)
                 & ((mask[qu_va] > 0).sum(axis=0) >= min_va))
    run_ft = bool(ft_ok.any())
    fit_mask = ft_ok if run_ft else anchor_ok
    preds = np.full((n_te, t_all), np.nan, dtype=np.float64)
    if not fit_mask.any():
        return preds

    M = mask.copy()
    M[:, ~fit_mask] = 0.0
    M = np.ascontiguousarray(M, dtype=np.float32)

    Gt = torch.from_numpy(G).to(dev)
    Et = torch.from_numpy(E).to(dev)
    Yt = torch.from_numpy(Y_s).to(dev)
    Mt = torch.from_numpy(M).to(dev)
    Zt = torch.from_numpy(zone).to(dev)
    Pt = torch.from_numpy(pop).to(dev)
    qu_tr_t = torch.from_numpy(qu_tr).to(dev)
    qu_va_t = torch.from_numpy(qu_va).to(dev)
    lp_tr_t = torch.from_numpy(lp_tr).to(dev)
    lp_va_t = torch.from_numpy(lp_va).to(dev)
    te_t = torch.from_numpy(te).to(dev)

    core = VMGEPCore(n_markers, t_all, n_zones, n_pops, cfg, ablate).to(dev)
    lr = float(cfg["lr"])
    wd = float(cfg["weight_decay"])
    opt1 = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=wd)
    best1 = _fit_stage(core, opt1, Gt, Et, Yt, Mt, Zt, Pt,
                       qu_tr_t, qu_va_t, cfg, sd, lr, dev)
    core.load_state_dict(best1)
    if run_ft:
        ft_lr = lr / 10.0
        opt2 = torch.optim.AdamW(core.parameters(), lr=ft_lr,
                                 weight_decay=wd)
        best2 = _fit_stage(core, opt2, Gt, Et, Yt, Mt, Zt, Pt,
                           lp_tr_t, lp_va_t, cfg, sd, ft_lr, dev)
        core.load_state_dict(best2)

    core.eval()
    chunks = []
    with torch.no_grad():
        for s in range(0, n_te, 512):
            rows = te_t[s:s + 512]
            chunks.append(core(Gt[rows], Et[rows])["pred"].cpu().numpy())
    scaled = (np.concatenate(chunks, axis=0) if chunks
              else np.empty((0, t_all), dtype=np.float32))
    result = scaled * tgt_std[None, :] + tgt_mean[None, :]
    result[:, ~fit_mask] = np.nan
    return np.asarray(result, dtype=np.float64)
