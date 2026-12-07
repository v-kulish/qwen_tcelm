"""AdamW parameter groups and the WSD learning-rate schedule."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on 2D weight matrices only; none on norms, embeddings (tied output; swellm R4 metadata tables),
    1D/3D tensors (A_log, dt_bias, conv kernels) and any logit-prior scalar."""
    decay, no_decay = [], []
    names_decay, names_no = [], []
    emb = {id(p) for n, p in model.named_parameters()
           if n.endswith(("embed_tokens.weight", "genre_emb.weight", "era_emb.weight"))}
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


def build_optimizer(model: nn.Module, tcfg) -> torch.optim.Optimizer:
    groups = param_groups(model, tcfg.weight_decay)
    fused = torch.cuda.is_available() and all(p.is_cuda for g in groups for p in g["params"])
    return torch.optim.AdamW([{k: v for k, v in g.items() if k != "param_names"} for g in groups],
                             lr=tcfg.peak_lr, betas=(tcfg.beta1, tcfg.beta2), eps=tcfg.eps, fused=fused)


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
