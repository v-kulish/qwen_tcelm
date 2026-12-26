"""Track 2 Option C-i (TC-C1): Gentle SIGReg + 2nd-Order Curvature Regularizer on Two-Clock Chunk Latents.

Validated by Phase 0 P0.7 + P0.7b:
  - Continuous bottleneck + gentle SIGReg (Balestriero & LeCun 2025) beats discrete VQ/FSQ/OMP
    and improves both downstream Δbpb (-0.0238 bpb) and population RSA (0.304 -> 0.324) over
    unregularized continuous chunks when λ is gentle (1e-4 .. 1e-3, governed by D-062 DoseController).
  - Applies per-chunk RMSNorm before SIGReg & L_curv so neither loss can cheat by shrinking norms,
    and respects document boundaries (`chunk_cu_seqlens`) strictly so curvature never crosses docs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from tcelm.hooks.aux import AuxLoss
from tcelm.model.kernels import same_doc


def sigreg_epps_pulley(z: torch.Tensor, n_slices: int = 64, n_t: int = 17, seed: int | None = None) -> torch.Tensor:
    """Sliced Epps-Pulley isotropic Gaussian regularizer on unit-RMS latents z [M, d] (fp32)."""
    m, d = z.shape
    if m < 4:
        return z.new_zeros((), dtype=torch.float32)
    with torch.amp.autocast(z.device.type, enabled=False):
        z_f = F.rms_norm(z.float(), (d,))
        if seed is not None:
            gen = torch.Generator(device=z.device).manual_seed(int(seed))
            proj = torch.randn((d, n_slices), generator=gen, device=z.device, dtype=torch.float32)
        else:
            proj = torch.randn((d, n_slices), device=z.device, dtype=torch.float32)
        proj = F.normalize(proj, dim=0)
        s = z_f @ proj  # [M, S]
        t = torch.linspace(-3.0, 3.0, n_t, device=z.device, dtype=torch.float32)
        ang = s.unsqueeze(-1) * t[None, None, :]  # [M, S, T]
        ecf_re = torch.cos(ang).mean(dim=0)
        ecf_im = torch.sin(ang).mean(dim=0)
        target_re = torch.exp(-0.5 * (t ** 2))[None, :]
        w = torch.exp(-0.5 * (t ** 2))[None, :]
        return (((ecf_re - target_re) ** 2 + ecf_im ** 2) * w).mean()


def doc_curvature_loss(z: torch.Tensor, chunk_cu_seqlens: torch.Tensor) -> torch.Tensor:
    """2nd-order temporal straightening penalty ||z_{m+2} - 2 z_{m+1} + z_m||^2 / d within documents."""
    m, d = z.shape
    if m < 3:
        return z.new_zeros((), dtype=torch.float32)
    with torch.amp.autocast(z.device.type, enabled=False):
        z_f = F.rms_norm(z.float(), (d,))
        valid = same_doc(chunk_cu_seqlens, m, 2)
        idx = valid.nonzero().squeeze(1)
        if idx.numel() == 0:
            return z.new_zeros((), dtype=torch.float32)
        d2 = z_f[idx + 2] - 2.0 * z_f[idx + 1] + z_f[idx]
        return (d2 ** 2).mean()


class SIGRegCurvLoss(AuxLoss):
    """AuxLoss for TC-C1: L = L_sigreg(c) + curv_ratio * L_curv(c), with optional D-062 DoseController."""

    name = "sigreg_curv"
    hidden_layers = ()

    def __init__(
        self,
        model_cfg=None,
        n_slices: int = 64,
        n_t: int = 17,
        curv_ratio: float = 0.25,
        slice_seed: int = 20261226,
        controller: dict | None = None,
    ):
        super().__init__()
        self.d_model = int(model_cfg.d_model) if model_cfg is not None else 1024
        self.stride = int(model_cfg.two_clock.stride) if (model_cfg is not None and model_cfg.two_clock.enabled) else 4
        self.n_slices = int(n_slices)
        self.n_t = int(n_t)
        self.curv_ratio = float(curv_ratio)
        self.slice_seed = int(slice_seed)
        self._call_count = 0
        self.log_items: dict = {}
        self.controller = dict(controller) if controller else None
        if self.controller:
            lref = float(self.controller["lambda_ref"])
            self.register_buffer("ctrl_lam", torch.tensor(lref / 4.0, dtype=torch.float64))
            self.register_buffer("ctrl_rbar", torch.tensor(float("nan"), dtype=torch.float64))

    def dose_update(self, d_hat: float) -> dict:
        from tcelm.e2.dose_controller import DoseController

        c = DoseController(
            float(self.controller["lambda_ref"]),
            target=float(self.controller["target"]),
            lam=float(self.ctrl_lam),
            smooth_ratio=True,
        )
        rb = float(self.ctrl_rbar)
        c.r_bar = None if rb != rb else rb
        lam = c.update(float(d_hat))
        self.ctrl_lam.fill_(lam)
        self.ctrl_rbar.fill_(c.r_bar)
        lo, hi = 0.7 * c.target, 1.4 * c.target
        return {
            "ctrl/lambda": lam,
            "ctrl/d_bar": c.d_bar,
            "ctrl/d_hat": float(d_hat),
            "ctrl/outside_band": float(not lo <= d_hat <= hi),
        }

    def flops_per_token(self) -> float:
        # Forward: [M, d] @ [d, n_slices] -> 2 * d * n_slices / stride FLOPs per token; train = 3x
        fwd = 2.0 * self.d_model * self.n_slices / max(1, self.stride)
        return 3.0 * fwd

    def forward(self, out, batch, step: int) -> torch.Tensor:
        z = getattr(out, "chunk_latents", None)
        cu_c = getattr(out, "chunk_cu_seqlens", None)
        if z is None or z.shape[0] < 4:
            self.log_items = {"sigreg": 0.0, "curv": 0.0, "n_chunks": 0.0}
            return out.hidden.sum() * 0.0
        self._call_count += 1
        seed = self.slice_seed + int(step) * 1009 + self._call_count
        l_sig = sigreg_epps_pulley(z, self.n_slices, self.n_t, seed=seed)
        l_curv = doc_curvature_loss(z, cu_c) if (self.curv_ratio > 0.0 and cu_c is not None) else z.new_zeros((), dtype=torch.float32)
        total = l_sig + self.curv_ratio * l_curv
        self.log_items = {
            "sigreg": l_sig.detach(),
            "curv": l_curv.detach(),
            "chunk_rms": z.detach().float().pow(2).mean().sqrt(),
            "n_chunks": float(z.shape[0]),
        }
        return total
