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


@dataclass
class CoefSchedule:
    weight: float
    warmup_steps: int = 0
    cap: float = 0.0

    def __call__(self, step: int) -> float:
        w = self.weight if self.warmup_steps <= 0 else self.weight * min(1.0, step / self.warmup_steps)
        return min(w, self.cap) if self.cap > 0 else w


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
            self.register(name, mod, CoefSchedule(s.weight, s.warmup_steps, s.cap))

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
