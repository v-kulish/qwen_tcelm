"""E2 multi-horizon future-state prediction (docs/TASK_E1_addons_E2_prep.md §4.1). Disabled unless configured in `aux`.

  aux:
    - name: future_state
      module: tcelm.e2.future_state:FutureStateLoss
      weight: 0.1            # lambda cap; warmup_steps for the schedule from 0 (AuxLossRegistry / CoefSchedule)
      warmup_steps: 500
      kwargs: {source_layer: 22, proj_dim: 256, l2norm: true, horizons: [1, 2, 4, 8, 16], predictor_width: 1024,
               target: self, ema_decay: 0.999, vicreg_var: 0.04, vicreg_cov: 0.04}

- Trajectory projection P: Linear(d_model -> k) on the source layer's residual state, then L2 normalization (switch).
- Predictor heads, one per horizon h: 2-layer MLP (d -> width -> k, SiLU) from the final hidden state (or a given layer).
- Targets: "self" = stop-gradient P(h^src_{t+h}) from the same forward pass; "ema" = an EMA teacher (EMA copy of the
  backbone up to the source layer and of P, excluded from the optimizer; teacher forward under no_grad).
- Loss per horizon: 1 - cos(prediction_t, stopgrad(target_{t+h})), over positions t where t and t+h are in the same
  document (kernels.same_doc); mean over horizons. Plus VICReg-style variance / covariance terms on P(h^src).
- Monitor values and per-horizon losses are exposed in `log_items` (logged as aux/<name>/<key>).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.hooks.aux import AuxLoss
from tcelm.model.kernels import same_doc


def mlp(d_in: int, width: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, width), nn.SiLU(), nn.Linear(width, d_out))


def vicreg_terms(z: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance hinge (target std 1) and off-diagonal covariance penalty (Bardes et al. 2022), z [n, k]."""
    z = z if z.dtype == torch.float64 else z.float()
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + eps)
    var = F.relu(1.0 - std).mean()
    n, k = z.shape
    cov = (z.T @ z) / max(n - 1, 1)
    off = cov - torch.diag(torch.diagonal(cov))
    return var, off.pow(2).sum() / k


def roll_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    """Shuffled-target control: t [rows * T, k] -> the same layout with row i's entries taken from row (i+1) % rows
    (same within-row offset), so no position gets a target from its own sequence."""
    n = t.shape[0]
    return t.view(rows, n // rows, -1).roll(shifts=-1, dims=0).reshape(n, -1)


class FutureStateLoss(AuxLoss):
    name = "future_state"

    def __init__(self, model_cfg=None, source_layer: int = -1, proj_dim: int = 256, l2norm: bool = True,
                 horizons=(1, 2, 4, 8, 16), predictor_width: int = 1024, predictor_input="final", target: str = "self",
                 ema_decay: float = 0.999, vicreg_var: float = 0.0, vicreg_cov: float = 0.0, horizon_weights=None,
                 source_norm: bool = False, vicreg_backbone_grad: bool = True, proj_trainable: bool = True,
                 center: bool = False, center_decay: float = 0.99, proj_init: str = "normal", proj_seed: int = 0,
                 weight_sum_norm: bool = True, shuffle_targets: bool = False):
        super().__init__()
        if source_layer is None or int(source_layer) < 0:
            raise ValueError("future_state.source_layer is a placeholder: set it from the accepted E2 recommendation")
        d = model_cfg.d_model
        self.d, self.k, self.n_layers = d, proj_dim, model_cfg.n_layers
        self.source_layer, self.l2norm = int(source_layer), bool(l2norm)
        self.horizons = [int(h) for h in horizons]
        self.hw = [float(w) for w in (horizon_weights or [1.0] * len(self.horizons))]
        self.predictor_input = predictor_input
        self.hidden_layers = (self.source_layer,) + ((int(predictor_input),) if predictor_input != "final" else ())
        self.proj = nn.Linear(d, proj_dim, bias=False)
        self.heads = nn.ModuleDict({str(h): mlp(d, predictor_width, proj_dim) for h in self.horizons})
        self.target_kind = target
        self.ema_decay = ema_decay
        self.vicreg_var, self.vicreg_cov = vicreg_var, vicreg_cov
        # options from the E2 pre-launch calibration (reports/e2_prep.md §6); defaults keep the original design:
        #   source_norm          parameter-free RMS normalization of h^src before P (targets and VICReg then do not
        #                        scale with the residual stream, whose norm grows to the thousands during training)
        #   vicreg_backbone_grad False: VICReg shapes P only (h^src detached in the VICReg term)
        #   proj_trainable       False: P stays at its random initialization (a fixed random projection)
        self.source_norm, self.vicreg_backbone_grad = bool(source_norm), bool(vicreg_backbone_grad)
        # E2 screen design (docs/prereg/E2_screen.md, amendment of 2026-12-03, planning-agent decisions §2, §4):
        #   center           c_t = RMSNorm(h^src_t) - mu, mu a running mean of RMSNorm(h^src) updated once per optimizer
        #                    step from the global-batch mean (all-reduced; accumulated over micro-batches), EMA decay
        #                    center_decay, bias-corrected (mu / (1 - decay^n)), no gradient, in checkpoints; used at its
        #                    value from the previous step (fixed within a step; no centering before the first update)
        #   proj_init        "orthonormal": P has orthonormal rows from a QR of a seeded Gaussian (proj_seed); combined
        #                    with proj_trainable=False P is fixed, never trained, saved in checkpoints
        #   weight_sum_norm  False: loss = sum_k w_k * mean(1 - cos) (not divided by sum_k w_k)
        #   shuffle_targets  control: the targets of each position come from the next sequence (row) of the same
        #                    micro-batch (rows rolled by one, same offset k, same valid-position mask)
        self.center, self.center_decay = bool(center), float(center_decay)
        self.weight_sum_norm, self.shuffle_targets = bool(weight_sum_norm), bool(shuffle_targets)
        if self.center and not self.source_norm:
            raise ValueError("future_state.center requires source_norm (c_t = RMSNorm(h^src_t) - mu)")
        if self.center:
            self.register_buffer("mu", torch.zeros(d, dtype=torch.float32))
            self.register_buffer("mu_updates", torch.zeros((), dtype=torch.int64))
        self._acc_sum, self._acc_n = None, 0
        self._teacher = None  # (ema backbone, ema projection): plain attributes, not registered (not optimized)
        self.log_items: dict = {}
        for m in [self.proj, *self.heads.values()]:
            for p in m.parameters():
                nn.init.normal_(p, std=0.02) if p.dim() > 1 else nn.init.zeros_(p)
        if proj_init == "orthonormal":
            g = torch.Generator().manual_seed(int(proj_seed))
            q, _ = torch.linalg.qr(torch.randn(d, proj_dim, generator=g, dtype=torch.float64))
            with torch.no_grad():
                self.proj.weight.copy_(q.T.float())  # rows orthonormal
        elif proj_init != "normal":
            raise ValueError(f"unknown proj_init {proj_init}")
        self.proj_seed = int(proj_seed)
        if not proj_trainable:
            self.proj.weight.requires_grad_(False)

    def _norm(self, h: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(h.float(), (h.shape[-1],)) if self.source_norm else h

    def _center(self, u: torch.Tensor) -> torch.Tensor:
        if not self.center or int(self.mu_updates) == 0:
            return u
        mu_hat = self.mu / (1.0 - self.center_decay ** int(self.mu_updates))
        return u - mu_hat.to(u.dtype)

    def _src(self, h: torch.Tensor) -> torch.Tensor:
        """The target space's input: RMSNorm (if source_norm), then centering (if center). Used identically for the
        student's targets, the EMA teacher and the monitor."""
        if not self.source_norm:
            return h
        out = self._center(self._norm(h))
        return out if self.center else out.to(h.dtype)

    @torch.no_grad()
    def _accumulate(self, u: torch.Tensor) -> None:
        s = u.detach().double().sum(0)
        self._acc_sum = s if self._acc_sum is None else self._acc_sum + s
        self._acc_n += u.shape[0]

    @torch.no_grad()
    def update_center(self) -> None:
        """Once per optimizer step: mu <- decay * mu + (1 - decay) * (global-batch mean of RMSNorm(h^src))."""
        if not self.center or self._acc_sum is None:
            return
        s, n = self._acc_sum, torch.tensor(float(self._acc_n), dtype=torch.float64, device=self._acc_sum.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(s), torch.distributed.all_reduce(n)
        mean = (s / n).to(self.mu.device)
        self.mu.mul_(self.center_decay).add_(mean.float(), alpha=1.0 - self.center_decay)
        self.mu_updates += 1
        self._acc_sum, self._acc_n = None, 0

    # ------------------------------------------------------------------ teacher (EMA)
    def bind(self, model: nn.Module) -> None:
        if self.target_kind != "ema":
            return
        backbone = copy.deepcopy(model).float()
        backbone.layers = backbone.layers[: self.source_layer]  # the teacher only needs the layers up to the source
        backbone.mtp = None
        for p in backbone.parameters():
            p.requires_grad_(False)
        proj = copy.deepcopy(self.proj).float()
        for p in proj.parameters():
            p.requires_grad_(False)
        self._teacher = [backbone.eval(), proj]

    @torch.no_grad()
    def after_optimizer_step(self, model: nn.Module, step: int) -> None:
        self.update_center()
        if self._teacher is None:
            return
        backbone, proj = self._teacher
        src = dict(model.named_parameters())
        dcy = self.ema_decay
        for n, p in backbone.named_parameters():
            if n in src:
                p.mul_(dcy).add_(src[n].detach().float(), alpha=1 - dcy)
        for p, q in zip(proj.parameters(), self.proj.parameters()):
            p.mul_(dcy).add_(q.detach().float(), alpha=1 - dcy)

    def extra_state(self) -> dict:
        if self._teacher is None:
            return {}
        return {"backbone": {n: p.detach().clone() for n, p in self._teacher[0].named_parameters()},
                "proj": {n: p.detach().clone() for n, p in self._teacher[1].named_parameters()}}

    def load_extra_state(self, sd: dict) -> None:
        if self._teacher is None or not sd:
            return
        with torch.no_grad():
            for part, mod in (("backbone", self._teacher[0]), ("proj", self._teacher[1])):
                params = dict(mod.named_parameters())
                for n, t in sd[part].items():
                    params[n].copy_(t)

    @torch.no_grad()
    def _teacher_targets(self, batch) -> torch.Tensor:
        backbone, proj = self._teacher
        backbone.to(batch.input_ids.device), proj.to(batch.input_ids.device)
        ids = batch.input_ids.reshape(-1)
        ctx = backbone.make_context(batch.cu_seqlens, ids.shape[0], None, batch.max_seqlen)
        x = backbone.embed_tokens(ids)
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        pending = None
        for layer in backbone.layers:
            x, pending = layer(x, ctx, None, pending)
        h = x if pending is None else x + pending
        return proj(self._src(h))

    # ------------------------------------------------------------------ loss
    def forward(self, out, batch, step: int) -> torch.Tensor:
        h_raw = out.hidden_layers[self.source_layer]
        if self.center:
            u = self._norm(h_raw)
            self._accumulate(u)
            hs = self._center(u)
        else:
            hs = self._src(h_raw)
        z = self.proj(hs)
        inp = out.hidden if self.predictor_input == "final" else out.hidden_layers[int(self.predictor_input)]
        tgt = self._teacher_targets(batch) if self._teacher is not None else z.detach()
        tgt = tgt.float()
        if self.l2norm:
            tgt = F.normalize(tgt, dim=-1)
        n = hs.shape[0]
        if self.shuffle_targets:
            rows = len(batch.seq_ids)
            if rows < 2 or n % rows:
                raise ValueError("shuffle_targets needs >= 2 equal-length sequences per micro-batch")
            tgt = roll_rows(tgt, rows)
        total, items = None, {}
        for h, w in zip(self.horizons, self.hw):
            m = same_doc(batch.cu_seqlens, n, h)
            idx = m.nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            items[f"mask_frac_h{h}"] = torch.tensor(idx.numel() / n)  # share of positions with t+h in the same document
            pred = self.heads[str(h)](inp[idx]).float()
            lh = (1 - F.cosine_similarity(pred, tgt[idx + h], dim=-1)).mean()
            items[f"h{h}"] = lh.detach()
            total = w * lh if total is None else total + w * lh
        if self.weight_sum_norm:
            total = total / sum(self.hw)
        if self.vicreg_var or self.vicreg_cov:
            v, c = vicreg_terms(z if self.vicreg_backbone_grad else self.proj(hs.detach()))
            items["vicreg_var"], items["vicreg_cov"] = v.detach(), c.detach()
            total = total + self.vicreg_var * v + self.vicreg_cov * c
        if self.center and int(self.mu_updates) > 0:  # pilot check: the running mean moves fast early, then settles
            items["mu_norm"] = (self.mu / (1.0 - self.center_decay ** int(self.mu_updates))).norm().detach()
        self.log_items = items
        return total

    # ------------------------------------------------------------------ accounting
    def flops_per_token(self) -> float:
        f = 6.0 * self.proj.weight.numel() + sum(6.0 * sum(p.numel() for p in h.parameters()) for h in self.heads.values())
        if self.target_kind == "ema":  # teacher forward (no grad) through embedding + source-layer prefix and P
            per_layer = 2.0 * self._backbone_matmul_params_per_layer
            f += self.source_layer * per_layer + 2.0 * self.proj.weight.numel()
        return f

    _backbone_matmul_params_per_layer = 15.2e6  # set by bind_accounting from the real model (average over layers)

    def bind_accounting(self, model: nn.Module) -> None:
        mats = [p.numel() for n, p in model.named_parameters() if n.startswith("layers.") and p.dim() == 2]
        self._backbone_matmul_params_per_layer = sum(mats) / max(1, len(model.layers))

    def added_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
