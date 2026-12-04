"""Round-2 realized-dose controller (docs/prereg/E2_round2.md, amendment 2026-12-04 16:55; D-054).

At each monitor step the trainer measures the realized dose D_hat = lambda * |grad aux| / |grad CE| (backbone group,
global-batch mean gradients, lambda included; D-053). The controller smooths it and moves lambda toward the target dose
D* = 0.07 * k_cal (D-053 Amendment 1):
  r_bar <- 0.7 * r_bar + 0.3 * D_hat / lambda   (the dose per unit lambda; r_bar starts at the first measurement)
  D_bar = lambda * r_bar
  lambda <- lambda * clip((D* / D_bar) ** 0.5, 0.8, 1.25), kept within [lambda_ref / 32, lambda_ref]
Start: lambda_0 = lambda_ref / 4. This ratio-smoothing form is the adopted specification (master plan v2 §2.3, round-2
prereg amendment 2026-12-04 18:00). smooth_ratio=False is the earlier rule (smoothing D_hat itself), which missed the unit
test's criteria and is kept for the record only.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DoseController:
    lambda_ref: float
    target: float = 0.07
    smooth: float = 0.7
    step_lo: float = 0.8
    step_hi: float = 1.25
    lam: float | None = None
    d_bar: float | None = None
    smooth_ratio: bool = True
    r_bar: float | None = None
    history: list = field(default_factory=list)

    def __post_init__(self):
        if self.lam is None:
            self.lam = self.lambda_ref / 4

    @property
    def bounds(self) -> tuple[float, float]:
        return self.lambda_ref / 32, self.lambda_ref

    def update(self, d_hat: float) -> float:
        """One monitor step: the measured dose at the current lambda -> the lambda for the next interval."""
        if self.smooth_ratio:
            r = d_hat / self.lam
            self.r_bar = r if self.r_bar is None else self.smooth * self.r_bar + (1 - self.smooth) * r
            self.d_bar = self.lam * self.r_bar
        else:
            self.d_bar = d_hat if self.d_bar is None else self.smooth * self.d_bar + (1 - self.smooth) * d_hat
        f = min(max((self.target / max(self.d_bar, 1e-12)) ** 0.5, self.step_lo), self.step_hi)
        lo, hi = self.bounds
        self.lam = min(max(self.lam * f, lo), hi)
        self.history.append({"d_hat": d_hat, "d_bar": self.d_bar, "lambda": self.lam})
        return self.lam

    def state_dict(self) -> dict:
        return {"lam": self.lam, "d_bar": self.d_bar, "r_bar": self.r_bar}

    def load_state_dict(self, sd: dict) -> None:
        self.lam, self.d_bar, self.r_bar = sd["lam"], sd["d_bar"], sd.get("r_bar")
