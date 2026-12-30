"""Phase 1B Items 3 & 4: Next-Chunk Latent World Model + Conditional Flow-Matching Head on TC-C1.

Operates directly on `out.chunk_latents` (unit-RMS isotropic Gaussian manifold shaped by SIGRegCurvLoss):
  - Head A (Item 4 — Conditional Flow Matching):
      Learns conditional velocity field v_theta(z_tau, tau | ctx_m) transporting z_0 ~ N(0, I)
      to next chunk z_1 = rms_norm(c_{m+1}).detach() along linear OT path z_tau = (1 - tau) z_0 + tau z_1.
      Supports multi-step Heun ODE sampling (`sample_next_chunk_fm`) for iterative coarse-to-fine
      latent refinement & multimodal continuation rollouts.
  - Head B (Item 3 — Deterministic Multi-Step Latent World Model):
      Predicts h=1 and h=2 future chunk latents from causal context ctx_m = [z_m, z_{m-1}],
      supporting H-step autoregressive latent rollouts (`rollout_latent_world_model`) in cheap
      chunk space (L/K).

Collapse prevention:
  - Target future latents z_{m+1}, z_{m+2} are strictly detached (`stop-grad`), while causal
    context `ctx_m` passes a gentle configurable gradient scale (`backbone_grad_scale`, default 0.25)
    into the backbone so chunk latents are gently shaped for predictability without ever collapsing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.hooks.aux import AuxLoss
from tcelm.model.kernels import same_doc


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        return g * ctx.scale, None


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0.0:
        return x.detach()
    if scale == 1.0:
        return x
    return _GradScale.apply(x, scale)


class LatentWorldFMLoss(AuxLoss):
    """AuxLoss unifying Item 3 (next-chunk world model) and Item 4 (conditional flow matching)."""

    name = "latent_fm"
    hidden_layers = ()

    def __init__(
        self,
        model_cfg=None,
        hidden_dim: int = 512,
        time_dim: int = 64,
        fm_weight: float = 1.0,
        dyn_weight: float = 0.5,
        backbone_grad_scale: float = 0.25,
        noise_seed: int = 20261229,
    ):
        super().__init__()
        self.d_model = int(model_cfg.d_model) if model_cfg is not None else 768
        self.stride = int(model_cfg.two_clock.stride) if (model_cfg is not None and model_cfg.two_clock.enabled) else 4
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)
        self.fm_weight = float(fm_weight)
        self.dyn_weight = float(dyn_weight)
        self.backbone_grad_scale = float(backbone_grad_scale)
        self.noise_seed = int(noise_seed)
        self._call_count = 0
        self.log_items: dict = {}

        d = self.d_model
        h = self.hidden_dim
        td = self.time_dim

        # Shared causal context encoder: [z_m, z_{m-1}] -> ctx_m [d]
        self.ctx_enc = nn.Sequential(
            nn.Linear(2 * d, h, bias=False),
            nn.SiLU(),
            nn.Linear(h, d, bias=False),
        )

        # Head A (Item 4): Conditional Flow-Matching velocity field v(z_tau, tau | ctx_m) -> [d]
        half = td // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("time_freqs", freqs, persistent=False)
        self.fm_in = nn.Linear(2 * d + td, h, bias=True)
        self.fm_mid = nn.Linear(h, h, bias=True)
        self.fm_out = nn.Linear(h, d, bias=True)

        # Head B (Item 3): Deterministic multi-step residual world model (h=1 and h=2 chunk lookahead)
        self.dyn_h1 = nn.Sequential(nn.Linear(d, h, bias=True), nn.SiLU(), nn.Linear(h, d, bias=True))
        self.dyn_h2 = nn.Sequential(nn.Linear(d, h, bias=True), nn.SiLU(), nn.Linear(h, d, bias=True))

        # Clean small/zero output init so step-0 loss is bounded and stable
        nn.init.zeros_(self.fm_out.weight)
        nn.init.zeros_(self.fm_out.bias)
        nn.init.zeros_(self.dyn_h1[2].weight)
        nn.init.zeros_(self.dyn_h1[2].bias)
        nn.init.zeros_(self.dyn_h2[2].weight)
        nn.init.zeros_(self.dyn_h2[2].bias)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau[:, None] * self.time_freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def velocity(self, z_tau: torch.Tensor, tau: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        te = self._time_embed(tau)
        h = F.silu(self.fm_in(torch.cat([z_tau, ctx, te], dim=-1)))
        h = h + F.silu(self.fm_mid(h))
        return self.fm_out(h)

    def encode_ctx(self, z_m: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        return z_m + self.ctx_enc(torch.cat([z_m, z_prev], dim=-1))

    def predict_det(self, z_m: torch.Tensor, z_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic (z_hat_{m+1}, z_hat_{m+2}) in unit-RMS space."""
        ctx = self.encode_ctx(z_m, z_prev)
        p1 = z_m + self.dyn_h1(ctx)
        p2 = z_m + self.dyn_h2(ctx)
        return p1, p2

    @torch.no_grad()
    def sample_next_chunk_fm(
        self,
        z_m: torch.Tensor,
        z_prev: torch.Tensor,
        n_steps: int = 5,
        n_samples: int = 1,
        seed: int = 0,
    ) -> torch.Tensor:
        """Item 4: Sample candidate next-chunk latents via `n_steps`-step Heun ODE solver.
        Input: z_m, z_prev [B, d] (unit-RMS). Returns [B, n_samples, d]."""
        dev = z_m.device
        B, d = z_m.shape
        ctx = self.encode_ctx(z_m.float(), z_prev.float())
        ctx_rep = ctx[:, None, :].expand(B, n_samples, d).reshape(B * n_samples, d)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        z = torch.randn((B * n_samples, d), generator=gen, device=dev, dtype=torch.float32)
        dt = 1.0 / max(1, int(n_steps))
        for k in range(int(n_steps)):
            t0 = torch.full((B * n_samples,), k * dt, device=dev, dtype=torch.float32)
            v0 = self.velocity(z, t0, ctx_rep)
            z_eu = z + dt * v0
            if k < int(n_steps) - 1:
                t1 = torch.full((B * n_samples,), (k + 1) * dt, device=dev, dtype=torch.float32)
                v1 = self.velocity(z_eu, t1, ctx_rep)
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z_eu
        return F.rms_norm(z, (d,)).view(B, n_samples, d)

    @torch.no_grad()
    def rollout_latent_world_model(
        self,
        z_m: torch.Tensor,
        z_prev: torch.Tensor,
        horizon: int = 4,
        use_fm: bool = True,
        n_steps: int = 5,
        seed: int = 0,
    ) -> torch.Tensor:
        """Item 3+4: Autoregressively roll out `horizon` future chunks purely in latent space.
        Returns [B, horizon, d]."""
        cur = F.rms_norm(z_m.float(), (self.d_model,))
        prev = F.rms_norm(z_prev.float(), (self.d_model,))
        traj = []
        for h in range(int(horizon)):
            if use_fm:
                nxt = self.sample_next_chunk_fm(cur, prev, n_steps=n_steps, n_samples=1, seed=seed + h)[:, 0, :]
            else:
                p1, _ = self.predict_det(cur, prev)
                nxt = F.rms_norm(p1, (self.d_model,))
            traj.append(nxt)
            prev, cur = cur, nxt
        return torch.stack(traj, dim=1)

    def flops_per_token(self) -> float:
        # Runs once per chunk (1/stride of tokens); train = 3x forward
        mat_params = sum(p.numel() for p in self.parameters())
        return 6.0 * mat_params / max(1, self.stride)

    def forward(self, out, batch, step: int) -> torch.Tensor:
        z_raw = getattr(out, "chunk_latents", None)
        cu_c = getattr(out, "chunk_cu_seqlens", None)
        if z_raw is None or cu_c is None or z_raw.shape[0] < 4:
            self.log_items = {"fm_mse": 0.0, "dyn_h1_mse": 0.0, "dyn_h1_cos": 0.0, "n_pairs": 0.0}
            return out.hidden.sum() * 0.0 + sum(p.sum() for p in self.parameters()) * 0.0

        m, d = z_raw.shape
        with torch.amp.autocast(z_raw.device.type, enabled=False):
            z_live = F.rms_norm(z_raw.float(), (d,))
            # Pairs (m-1, m) -> m+1 strictly within the same document
            v1 = same_doc(cu_c, m, 2).nonzero().squeeze(1)  # index of m-1
            if v1.numel() < 2:
                self.log_items = {"fm_mse": 0.0, "dyn_h1_mse": 0.0, "dyn_h1_cos": 0.0, "n_pairs": 0.0}
                return out.hidden.sum() * 0.0 + sum(p.sum() for p in self.parameters()) * 0.0

            m_idx = v1 + 1
            z_prev = _scale_grad(z_live[v1], self.backbone_grad_scale)
            z_cur = _scale_grad(z_live[m_idx], self.backbone_grad_scale)
            z_t1 = z_live[m_idx + 1].detach()

            ctx = self.encode_ctx(z_cur, z_prev)

            # Head A: Conditional Flow Matching loss
            self._call_count += 1
            gen = torch.Generator(device=z_raw.device).manual_seed(self.noise_seed + int(step) * 997 + self._call_count)
            z0 = torch.randn(z_t1.shape, generator=gen, device=z_raw.device, dtype=torch.float32)
            tau = torch.rand((z_t1.shape[0],), generator=gen, device=z_raw.device, dtype=torch.float32)
            z_tau = (1.0 - tau[:, None]) * z0 + tau[:, None] * z_t1
            target_v = z_t1 - z0
            pred_v = self.velocity(z_tau, tau, ctx)
            l_fm = F.mse_loss(pred_v, target_v)

            # Head B: Deterministic h=1 (and h=2 where same_doc holds) dynamics loss
            p1 = z_cur + self.dyn_h1(ctx)
            l_h1 = F.mse_loss(p1, z_t1)
            cos_h1 = F.cosine_similarity(p1.detach(), z_t1, dim=-1).mean()

            v2 = same_doc(cu_c, m, 3).nonzero().squeeze(1)
            if v2.numel() >= 2:
                m2 = v2 + 1
                ctx2 = self.encode_ctx(
                    _scale_grad(z_live[m2], self.backbone_grad_scale),
                    _scale_grad(z_live[v2], self.backbone_grad_scale),
                )
                p2 = _scale_grad(z_live[m2], self.backbone_grad_scale) + self.dyn_h2(ctx2)
                z_t2 = z_live[m2 + 2].detach()
                l_h2 = F.mse_loss(p2, z_t2)
                cos_h2 = F.cosine_similarity(p2.detach(), z_t2, dim=-1).mean()
            else:
                l_h2 = sum(p.sum() for p in self.dyn_h2.parameters()) * 0.0
                cos_h2 = cos_h1.new_zeros(())

            l_dyn = 0.5 * (l_h1 + l_h2)
            total = self.fm_weight * l_fm + self.dyn_weight * l_dyn
            self.log_items = {
                "fm_mse": l_fm.detach(),
                "dyn_h1_mse": l_h1.detach(),
                "dyn_h2_mse": l_h2.detach(),
                "dyn_h1_cos": cos_h1.detach(),
                "dyn_h2_cos": cos_h2.detach(),
                "n_pairs": float(v1.numel()),
            }
            return total
