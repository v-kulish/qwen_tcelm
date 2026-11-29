"""Target providers for future-state prediction (E2). Implemented and tested; unused by the baseline."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn


class TargetProvider:
    def get(self, hidden_states: dict, step: int, batch=None) -> dict:
        raise NotImplementedError

    # checkpointing (stateless by default)
    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, sd: dict) -> None:
        pass

    def after_optimizer_step(self, model: nn.Module, step: int) -> None:
        pass

    def flops_per_token(self) -> float:
        return 0.0


class SelfTarget(TargetProvider):
    """Stop-gradient targets from the same forward pass."""

    def get(self, hidden_states: dict, step: int, batch=None) -> dict:
        return {k: v.detach() for k, v in hidden_states.items()}


class EMATarget(TargetProvider):
    """Keeps an EMA copy of selected modules of the model (by name prefix, e.g. ["embed_tokens",
    "layers"]). The copy is a plain attribute (not a registered submodule of the model), so it is
    excluded from model.parameters(), the optimizer and weight decay. Updated in fp32 after each
    optimizer step: ema = d * ema + (1 - d) * param.

    `get` runs a teacher forward through the EMA copy when a `forward_fn(ema_model, batch)` is given;
    otherwise it returns stop-gradient hidden states (useful before the teacher is warm)."""

    def __init__(self, model: nn.Module, decay: float = 0.999, prefixes: list[str] | None = None,
                 forward_fn=None, teacher_flops_per_token: float = 0.0):
        self.decay = decay
        self.prefixes = tuple(prefixes) if prefixes else None
        self.ema = copy.deepcopy(model).float()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ema.eval()
        self.forward_fn = forward_fn
        self._flops = teacher_flops_per_token
        self.n_updates = 0

    def _selected(self, name: str) -> bool:
        return self.prefixes is None or name.startswith(self.prefixes)

    @torch.no_grad()
    def after_optimizer_step(self, model: nn.Module, step: int) -> None:
        src = dict(model.named_parameters())
        for n, p in self.ema.named_parameters():
            if self._selected(n) and n in src:
                p.mul_(self.decay).add_(src[n].detach().float(), alpha=1.0 - self.decay)
        self.n_updates += 1

    @torch.no_grad()
    def get(self, hidden_states: dict, step: int, batch=None) -> dict:
        if self.forward_fn is None or batch is None:
            return {k: v.detach() for k, v in hidden_states.items()}
        return self.forward_fn(self.ema, batch)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "n_updates": self.n_updates,
                "ema": {n: p.detach().clone() for n, p in self.ema.named_parameters() if self._selected(n)}}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = sd["decay"]
        self.n_updates = sd["n_updates"]
        params = dict(self.ema.named_parameters())
        with torch.no_grad():
            for n, t in sd["ema"].items():
                params[n].copy_(t)

    def flops_per_token(self) -> float:
        return self._flops
