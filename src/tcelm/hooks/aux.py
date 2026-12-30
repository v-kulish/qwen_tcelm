"""Extension hooks for E2+ (TASK section 10). All disabled / empty for the baseline.

1. Hidden-state access      -> TCELM.forward(return_hidden_layers=[...])         (model.py, T11)
2. Auxiliary loss registry  -> AuxLossRegistry (this file)                         (test_hooks.py)
3. Document-boundary masks  -> tcelm.model.kernels.same_doc(cu_seqlens, n, k)      (test_hooks.py)
4. Target providers         -> tcelm.hooks.targets.{SelfTarget, EMATarget}         (test_hooks.py)
5. Param/FLOP accounting    -> tcelm.hooks.flops.accounting_report                 (test_hooks.py)
6. Per-loss grad dashboard  -> AuxLossRegistry.grad_dashboard (used by the trainer every diag step)
7. Logit-prior hook (E5)    -> ModelConfig.logit_prior (model.py)                  (test_hooks.py)
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass

import torch
import torch.nn as nn


class AuxLoss(nn.Module):
    """Base class for auxiliary objectives. Subclasses declare which residual-stream layers they need
    and return a scalar loss from the model output and the micro-batch."""

    name: str = "aux"
    hidden_layers: tuple = ()

    def forward(self, out, batch, step: int) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def flops_per_token(self) -> float:
        """Training FLOPs per token added by this objective (heads + any teacher forwards)."""
        return 6.0 * sum(p.numel() for p in self.parameters())


def wsd_cooldown_scale(
    step: int,
    decay_start: int,
    total_steps: int,
    peak_lr: float,
    min_lr: float = 0.0,
    decay_shape: str = "1-sqrt",
    cooldown_floor: float = 0.0,
) -> float:
    """Normalized [cooldown_floor, 1.0] multiplier following the WSD LR decay curve for step > decay_start.
    Returns 1.0 during warmup and stable plateau (step <= decay_start), then decays smoothly in lockstep
    with the WSD LR schedule down to `cooldown_floor` at `total_steps`."""
    if total_steps <= 0 or step <= decay_start:
        return 1.0
    floor = min(1.0, max(0.0, float(cooldown_floor)))
    if peak_lr <= 0.0:
        return floor
    from tcelm.train.optim import wsd_lr

    lr = wsd_lr(step, peak_lr, 0, decay_start, total_steps, min_lr, decay_shape)
    lr_frac = min(1.0, max(0.0, lr / peak_lr))
    return floor + (1.0 - floor) * lr_frac


@dataclass
class CoefSchedule:
    weight: float
    warmup_steps: int = 0
    cap: float = 0.0
    cooldown_decay: bool = False
    cooldown_floor: float = 0.0
    decay_start: int = 0
    total_steps: int = 0
    peak_lr: float = 1.0
    min_lr: float = 0.0
    decay_shape: str = "1-sqrt"

    def bind_wsd(
        self,
        decay_start: int,
        total_steps: int,
        peak_lr: float,
        min_lr: float = 0.0,
        decay_shape: str = "1-sqrt",
    ) -> None:
        self.decay_start = int(decay_start)
        self.total_steps = int(total_steps)
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.decay_shape = str(decay_shape)

    def cooldown_scale(self, step: int) -> float:
        if not self.cooldown_decay or self.total_steps <= 0:
            return 1.0
        return wsd_cooldown_scale(
            step, self.decay_start, self.total_steps, self.peak_lr, self.min_lr, self.decay_shape, self.cooldown_floor
        )

    def __call__(self, step: int) -> float:
        w = self.weight if self.warmup_steps <= 0 else self.weight * min(1.0, step / self.warmup_steps)
        w = min(w, self.cap) if self.cap > 0 else w
        return w * self.cooldown_scale(step)


def _import(path: str):
    mod, _, cls = path.partition(":")
    return getattr(importlib.import_module(mod), cls)


class AuxLossRegistry(nn.Module):
    """Holds the registered auxiliary losses; total = CE + sum_i lambda_i(step) * L_i."""

    def __init__(self, specs: list | None = None, model_cfg=None):
        super().__init__()
        self.losses = nn.ModuleDict()
        self.schedules: dict[str, CoefSchedule] = {}
        for s in specs or []:
            cls = _import(s.module)
            mod = cls(model_cfg=model_cfg, **(s.kwargs or {}))
            name = s.name or getattr(mod, "name", cls.__name__)
            self.register(
                name,
                mod,
                CoefSchedule(
                    s.weight,
                    s.warmup_steps,
                    s.cap,
                    cooldown_decay=bool(getattr(s, "cooldown_decay", False)),
                    cooldown_floor=float(getattr(s, "cooldown_floor", 0.0)),
                ),
            )

    def register(self, name: str, module: AuxLoss, schedule: CoefSchedule):
        self.losses[name] = module
        self.schedules[name] = schedule

    def __len__(self):
        return len(self.losses)

    @property
    def hidden_layers(self) -> list[int]:
        return sorted({l for m in self.losses.values() for l in getattr(m, "hidden_layers", ())})

    def compute(self, out, batch, step: int) -> tuple[torch.Tensor | None, dict]:
        """Returns (weighted sum, {name: (raw loss tensor, coefficient)})."""
        total, parts = None, {}
        for name, mod in self.losses.items():
            lam = self.schedules[name](step)
            li = mod(out, batch, step)
            parts[name] = (li, lam)
            if lam != 0.0:
                total = lam * li if total is None else total + lam * li
        return total, parts

    def flops_per_token(self) -> float:
        return float(sum(m.flops_per_token() for m in self.losses.values()))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def grad_dashboard(ce_loss: torch.Tensor, parts: dict, shared_params: list[torch.Tensor]) -> dict:
        """Per-loss gradient norms at the shared (backbone) parameters and their ratio to CE's.
        Uses autograd.grad with retain_graph (diagnostic steps only)."""
        def gnorm(loss):
            gs = torch.autograd.grad(loss, shared_params, retain_graph=True, allow_unused=True)
            sq = sum((g.float().pow(2).sum() for g in gs if g is not None), torch.zeros((), device=loss.device))
            return sq.sqrt().item()

        out = {"ce_grad_norm": gnorm(ce_loss)}
        for name, (li, lam) in parts.items():
            g = gnorm(li) * abs(lam)
            out[f"{name}_grad_norm"] = g
            out[f"{name}_grad_ratio_to_ce"] = g / max(out["ce_grad_norm"], 1e-30)
        return out
