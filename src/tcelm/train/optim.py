"""AdamW parameter groups and the WSD learning-rate schedule."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _layer_idx(name: str) -> int | None:
    """Return 0-based layer index if parameter name belongs to `layers.<idx>.*`, else None."""
    if not name.startswith("layers."):
        return None
    parts = name.split(".", 2)
    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None


def param_groups(model: nn.Module, weight_decay: float, staging=None) -> list[dict]:
    """Weight decay on 2D weight matrices only; none on norms, embeddings (tied output; swellm R4 metadata tables),
    1D/3D tensors (A_log, dt_bias, conv kernels) and any logit-prior scalar.

    When `staging` (SoftStagingConfig) is enabled, parameters are partitioned into top (`decay`, `no_decay`),
    optional bottom (`bot_decay`, `bot_no_decay`, scaled by `bottom_lr_scale`), and optional `stage_adapter`
    (`adapter_decay`, scaled by `adapter_lr_scale`). When `staging` is None or disabled, returns the exact
    legacy 2-group list (`decay`, `no_decay`)."""
    emb = {id(p) for n, p in model.named_parameters()
           if n.endswith(("embed_tokens.weight", "genre_emb.weight", "era_emb.weight", "gap_emb.weight", ".offset_in", ".offset_out", ".span_emb"))
           or n.startswith(("lz_pre.ephn.hash_tables.", "lz_pre.ephn.len_emb.", "lz_pre.ephn.len_logit_bias"))}
    if staging is None or not staging.enabled:
        decay, no_decay = [], []
        names_decay, names_no = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and id(p) not in emb:
                decay.append(p)
                names_decay.append(n)
            else:
                no_decay.append(p)
                names_no.append(n)
        return [
            {"params": decay, "weight_decay": weight_decay, "name": "decay", "param_names": names_decay},
            {"params": no_decay, "weight_decay": 0.0, "name": "no_decay", "param_names": names_no},
        ]

    buckets = {
        "decay": ([], [], weight_decay, 1.0),
        "no_decay": ([], [], 0.0, 1.0),
        "bot_decay": ([], [], weight_decay, float(staging.bottom_lr_scale)),
        "bot_no_decay": ([], [], 0.0, float(staging.bottom_lr_scale)),
        "adapter_decay": ([], [], weight_decay, float(staging.adapter_lr_scale)),
    }
    freeze_n = int(staging.freeze_layers)
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_decay = p.ndim == 2 and id(p) not in emb
        li = _layer_idx(n)
        if n.startswith("stage_adapter.") and is_decay:
            key = "adapter_decay"
        elif li is not None and li < freeze_n:
            key = "bot_decay" if is_decay else "bot_no_decay"
        else:
            key = "decay" if is_decay else "no_decay"
        buckets[key][0].append(p)
        buckets[key][1].append(n)
    out = []
    for k, (ps, ns, wd, lrs) in buckets.items():
        if ps:
            out.append({"params": ps, "weight_decay": wd, "name": k, "param_names": ns, "lr_scale": lrs})
    return out


def build_optimizer(model: nn.Module, tcfg) -> torch.optim.Optimizer:
    staging = getattr(tcfg, "soft_staging", None)
    groups = param_groups(model, tcfg.weight_decay, staging=staging if (staging and staging.enabled) else None)
    fused = torch.cuda.is_available() and all(p.is_cuda for g in groups for p in g["params"])
    return torch.optim.AdamW([{k: v for k, v in g.items() if k != "param_names"} for g in groups],
                             lr=tcfg.peak_lr, betas=(tcfg.beta1, tcfg.beta2), eps=tcfg.eps, fused=fused)


def load_optimizer_state_remapped(optimizer: torch.optim.Optimizer, saved_sd: dict, model: nn.Module,
                                  tcfg) -> tuple[bool, int]:
    """Load `saved_sd` into `optimizer`. If group count & per-group sizes already match (same run / resume),
    loads directly (`remapped=False`). Otherwise remaps a standard 2-group (`decay`, `no_decay`) parent
    optimizer state onto the current staged parameter groups by exact parameter name (`remapped=True`).
    Returns `(remapped, n_transferred)`."""
    saved_groups = saved_sd.get("param_groups", [])
    cur_groups = optimizer.param_groups
    if len(saved_groups) == len(cur_groups) and all(
            len(sg["params"]) == len(cg["params"]) for sg, cg in zip(saved_groups, cur_groups)):
        optimizer.load_state_dict(saved_sd)
        return False, sum(len(cg["params"]) for cg in cur_groups)

    # Reconstruct parent 2-group param names (excluding new stage_adapter.* params, including currently frozen layers)
    emb = {id(p) for n, p in model.named_parameters()
           if n.endswith(("embed_tokens.weight", "genre_emb.weight", "era_emb.weight", "gap_emb.weight", ".offset_in", ".offset_out", ".span_emb"))
           or n.startswith(("lz_pre.ephn.hash_tables.", "lz_pre.ephn.len_emb.", "lz_pre.ephn.len_logit_bias"))}
    p_decay, p_no = [], []
    for n, p in model.named_parameters():
        if n.startswith("stage_adapter."):
            continue
        if p.ndim == 2 and id(p) not in emb:
            p_decay.append((n, p.shape))
        else:
            p_no.append((n, p.shape))
    if len(saved_groups) != 2 or len(saved_groups[0]["params"]) != len(p_decay) \
            or len(saved_groups[1]["params"]) != len(p_no):
        raise RuntimeError(
            f"cannot remap optimizer state: saved groups {[len(g['params']) for g in saved_groups]} "
            f"!= expected parent 2-group [{len(p_decay)}, {len(p_no)}]")

    saved_state = saved_sd.get("state", {})
    by_name: dict[str, tuple[torch.Size, dict]] = {}
    for (n, shp), pid in zip(p_decay, saved_groups[0]["params"]):
        if pid in saved_state:
            by_name[n] = (shp, saved_state[pid])
    for (n, shp), pid in zip(p_no, saved_groups[1]["params"]):
        if pid in saved_state:
            by_name[n] = (shp, saved_state[pid])

    staging = getattr(tcfg, "soft_staging", None)
    cur_spec = param_groups(model, tcfg.weight_decay, staging=staging if (staging and staging.enabled) else None)
    new_groups = []
    new_state = {}
    idx = 0
    transferred = 0
    for cg, spec in zip(cur_groups, cur_spec):
        g_entry = {k: v for k, v in cg.items() if k != "params"}
        ids = []
        for n, p in zip(spec["param_names"], spec["params"]):
            ids.append(idx)
            if n in by_name:
                shp, st = by_name[n]
                if shp != p.shape:
                    raise RuntimeError(f"optimizer remap shape mismatch on {n}: {shp} vs {p.shape}")
                new_state[idx] = {sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in st.items()}
                transferred += 1
            idx += 1
        g_entry["params"] = ids
        new_groups.append(g_entry)
    optimizer.load_state_dict({"state": new_state, "param_groups": new_groups})
    return True, transferred


def apply_hard_freeze(model: nn.Module, freeze_layers: int) -> list[str]:
    """Freeze `model.layers[0:freeze_layers]` (requires_grad=False) and enable TCELM no_grad fast-path.
    Leaves `embed_tokens` trainable (tied with `lm_head`). Returns frozen parameter names."""
    frozen = []
    for li in range(int(freeze_layers)):
        for n, p in model.layers[li].named_parameters():
            p.requires_grad_(False)
            frozen.append(f"layers.{li}.{n}")
    model._frozen_bottom_layers = int(freeze_layers)
    return frozen


def staged_wsd_lr(update: int, peak: float, warmup: int, decay_start: int, total: int, min_lr: float = 0.0,
                  shape: str = "1-sqrt", branch_step: int = 0, rewarm_steps: int = 0) -> float:
    """WSD LR with optional short linear re-warmup over `(branch_step, branch_step + rewarm_steps]`
    when branching from a weights-only checkpoint with fresh AdamW state (D-092)."""
    if rewarm_steps > 0 and branch_step > 0:
        if update <= branch_step + rewarm_steps:
            return peak * max(1, update - branch_step) / rewarm_steps
        eff_decay_start = max(decay_start, branch_step + rewarm_steps)
        return wsd_lr(update, peak, 0, eff_decay_start, total, min_lr, shape)
    return wsd_lr(update, peak, warmup, decay_start, total, min_lr, shape)


def slow_head_rows(model: nn.Module) -> list:
    """(in_proj_a weight, masked row indices) of every Gated DeltaNet layer with H6's slow heads on (audit item 4)."""
    out = []
    for m in model.modules():
        if getattr(m, "slow", None) is not None and hasattr(m, "slow_mask") and hasattr(m, "in_proj_a"):
            out.append((m.in_proj_a.weight, m.slow_mask.nonzero().squeeze(1)))
    return out


def snapshot_rows(rows: list) -> list:
    return [(w, idx, w.detach()[idx].clone()) for w, idx in rows]


@torch.no_grad()
def restore_rows(snap: list) -> None:
    """Put the snapshot rows back after an optimizer step: rows with no gradient then also skip AdamW's decay."""
    for w, idx, v in snap:
        w[idx] = v


def wsd_lr(update: int, peak: float, warmup: int, decay_start: int, total: int, min_lr: float = 0.0,
           shape: str = "1-sqrt") -> float:
    """LR for the `update`-th optimizer update (1-based).

    warmup: linear 0 -> peak over updates 1..warmup; stable: peak; decay: updates
    decay_start+1 .. total follow peak * (1 - sqrt(frac)) with frac = (update - decay_start) / (total - decay_start),
    reaching min_lr (0) at the final update. A decay branch from checkpoint step S over D steps is
    the same function with decay_start=S, total=S+D.
    """
    if update <= warmup:
        return peak * update / max(1, warmup)
    if update <= decay_start:
        return peak
    frac = min(1.0, (update - decay_start) / max(1, total - decay_start))
    if shape == "1-sqrt":
        f = 1.0 - math.sqrt(frac)
    elif shape == "linear":
        f = 1.0 - frac
    elif shape == "cosine":
        f = 0.5 * (1 + math.cos(math.pi * frac))
    else:
        raise ValueError(shape)
    return min_lr + (peak - min_lr) * f
