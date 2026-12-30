"""Track 2 Option C-i (TC-C1): Gentle SIGReg + 2nd-Order Curvature Regularizer on Two-Clock Chunk Latents.

Validated by Phase 0 P0.7 + P0.7b:
  - Continuous bottleneck + gentle SIGReg (Balestriero & LeCun 2025) beats discrete VQ/FSQ/OMP
    and improves both downstream Δbpb (-0.0238 bpb) and population RSA (0.304 -> 0.324) over
    unregularized continuous chunks when λ is gentle (1e-4 .. 1e-3, governed by D-062 DoseController).
  - Applies per-chunk RMSNorm before SIGReg & L_curv so neither loss can cheat by shrinking norms,
    and respects document boundaries (`chunk_cu_seqlens`) strictly so curvature never crosses docs.
"""
from __future__ import annotations

import math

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


def doc_curvature_loss(z: torch.Tensor, chunk_cu_seqlens: torch.Tensor, already_normed: bool = False) -> torch.Tensor:
    """2nd-order temporal straightening penalty ||z_{m+2} - 2 z_{m+1} + z_m||^2 / d within documents."""
    m, d = z.shape
    if m < 3:
        return z.new_zeros((), dtype=torch.float32)
    with torch.amp.autocast(z.device.type, enabled=False):
        z_f = z.float() if already_normed else F.rms_norm(z.float(), (d,))
        valid = same_doc(chunk_cu_seqlens, m, 2)
        idx = valid.nonzero().squeeze(1)
        if idx.numel() == 0:
            return z.new_zeros((), dtype=torch.float32)
        d2 = z_f[idx + 2] - 2.0 * z_f[idx + 1] + z_f[idx]
        return (d2 ** 2).mean()


def fullrank_isotropy_loss(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Phase 0A fix: prevent low-rank carrier collapse (e.g. 4-D Gaussian sphere passing 1D sliced Epps-Pulley).
    Returns (l_var, l_iso, z_ch, pr_detached):
      - l_var: per-channel zero-mean + unit-std floor on RMSNorm(z) (blocks axis-aligned collapse)
      - l_iso: log1p(off-diagonal squared correlation sum / d) on standardized z_ch (blocks rotated collapse)
      - z_ch: per-channel standardized [M, d] tensor (curvature computed here cannot be gamed by inflating few channels)
      - pr_detached: empirical participation ratio tr(C)^2 / tr(C^2) of RMSNorm(z) for live monitoring
    """
    m, d = z.shape
    with torch.amp.autocast(z.device.type, enabled=False):
        z_f = F.rms_norm(z.float(), (d,))
        mu = z_f.mean(dim=0)
        zc = z_f - mu
        var = zc.pow(2).mean(dim=0)
        std = (var + 1e-4).sqrt()
        l_var = mu.pow(2).mean() + F.relu(1.0 - std).pow(2).mean() + 0.1 * (std - 1.0).pow(2).mean()
        z_ch = zc / std
        R = (z_ch.t() @ z_ch) / float(m)
        l_cov = (R.pow(2).sum() - R.diagonal().pow(2).sum()).clamp(min=0.0) / float(d)
        l_iso = torch.log1p(l_cov)
        with torch.no_grad():
            C = (zc.detach().t() @ zc.detach()) / float(m)
            tr = C.diagonal().sum()
            pr = (tr * tr) / (C.pow(2).sum() + 1e-12)
        return l_var, l_iso, z_ch, pr


class SIGRegCurvLoss(AuxLoss):
    """AuxLoss for TC-C1: L = L_sigreg(c) + curv_ratio * L_curv(c) [+ var_weight * L_var + iso_weight * L_iso],
    with optional D-062 DoseController. Backwards-compatible when var_weight=0, iso_weight=0, channel_norm_curv=False."""

    name = "sigreg_curv"
    hidden_layers = ()

    def __init__(
        self,
        model_cfg=None,
        n_slices: int = 64,
        n_t: int = 17,
        curv_ratio: float = 0.25,
        var_weight: float = 0.0,
        iso_weight: float = 0.0,
        channel_norm_curv: bool = False,
        slice_seed: int = 20261226,
        rms_cap: float = 0.0,
        rms_cap_weight: float = 0.05,
        controller: dict | None = None,
    ):
        super().__init__()
        self.d_model = int(model_cfg.d_model) if model_cfg is not None else 1024
        self.stride = int(model_cfg.two_clock.stride) if (model_cfg is not None and model_cfg.two_clock.enabled) else 4
        self.n_slices = int(n_slices)
        self.n_t = int(n_t)
        self.curv_ratio = float(curv_ratio)
        self.var_weight = float(var_weight)
        self.iso_weight = float(iso_weight)
        self.channel_norm_curv = bool(channel_norm_curv)
        self.slice_seed = int(slice_seed)
        self.rms_cap = float(rms_cap)
        self.rms_cap_weight = float(rms_cap_weight)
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
        # Forward: [M, d] @ [d, n_slices] (+ optional [d, M] @ [M, d] covariance) / stride; train = 3x
        fwd = 2.0 * self.d_model * self.n_slices / max(1, self.stride)
        if self.iso_weight > 0.0:
            fwd += 2.0 * self.d_model * self.d_model / max(1, self.stride)
        return 3.0 * fwd

    def forward(self, out, batch, step: int) -> torch.Tensor:
        z = getattr(out, "chunk_latents", None)
        cu_c = getattr(out, "chunk_cu_seqlens", None)
        if z is None or z.shape[0] < 4:
            self.log_items = {"sigreg": 0.0, "curv": 0.0, "pr": 0.0, "n_chunks": 0.0}
            return out.hidden.sum() * 0.0
        self._call_count += 1
        seed = self.slice_seed + int(step) * 1009 + self._call_count
        l_sig = sigreg_epps_pulley(z, self.n_slices, self.n_t, seed=seed)
        chunk_rms = z.float().pow(2).mean().add(1e-12).sqrt()
        if self.rms_cap > 0.0 and self.rms_cap_weight > 0.0:
            l_rms = F.relu(chunk_rms.log() - math.log(self.rms_cap)).pow(2)
        else:
            l_rms = z.new_zeros((), dtype=torch.float32)
        use_v2 = (self.var_weight > 0.0) or (self.iso_weight > 0.0) or self.channel_norm_curv
        if use_v2:
            l_var, l_iso, z_ch, pr = fullrank_isotropy_loss(z)
            z_for_curv = z_ch if self.channel_norm_curv else z
            l_curv = (
                doc_curvature_loss(z_for_curv, cu_c, already_normed=self.channel_norm_curv)
                if (self.curv_ratio > 0.0 and cu_c is not None)
                else z.new_zeros((), dtype=torch.float32)
            )
            total = l_sig + self.curv_ratio * l_curv + self.var_weight * l_var + self.iso_weight * l_iso
            if self.rms_cap > 0.0 and self.rms_cap_weight > 0.0:
                total = total + self.rms_cap_weight * l_rms
            self.log_items = {
                "sigreg": l_sig.detach(),
                "curv": l_curv.detach(),
                "var": l_var.detach(),
                "iso": l_iso.detach(),
                "pr": pr.detach(),
                "chunk_rms": chunk_rms.detach(),
                "n_chunks": float(z.shape[0]),
                **({"rms_pen": l_rms.detach()} if self.rms_cap > 0.0 else {}),
            }
            return total

        l_curv = doc_curvature_loss(z, cu_c) if (self.curv_ratio > 0.0 and cu_c is not None) else z.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            zf = F.rms_norm(z.detach().float(), (z.shape[-1],))
            zc = zf - zf.mean(dim=0)
            C = (zc.t() @ zc) / float(z.shape[0])
            tr = C.diagonal().sum()
            pr = (tr * tr) / (C.pow(2).sum() + 1e-12)
        total = l_sig + self.curv_ratio * l_curv
        if self.rms_cap > 0.0 and self.rms_cap_weight > 0.0:
            total = total + self.rms_cap_weight * l_rms
        self.log_items = {
            "sigreg": l_sig.detach(),
            "curv": l_curv.detach(),
            "pr": pr.detach(),
            "chunk_rms": chunk_rms.detach(),
            "n_chunks": float(z.shape[0]),
            **({"rms_pen": l_rms.detach()} if self.rms_cap > 0.0 else {}),
        }
        return total
