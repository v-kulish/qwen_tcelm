"""Phase 1B Items 3 & 4: Next-Chunk Latent World Model + Conditional Flow-Matching Head on TC-C1.

Operates directly on `out.chunk_latents` (unit-RMS isotropic Gaussian manifold shaped by SIGRegCurvLoss):
  - Head A (Item 4 — Conditional Flow Matching):
      * v2 (legacy, `fm_version='v2'`): velocity-space MLP v_theta(z_tau, tau | ctx_m) on uniform tau ~ U[0, 1].
      * v3 (`fm_version='v3'`, Fixes 1-5):
          1. `x_1`-prediction reparameterization with exact full-rank per-channel skip from `z_tau`:
               x1_hat = anchor + g_z(tau, ctx) * (z_tau - anchor) + f_theta_AdaLN(z_tau, tau, ctx)
             Eliminates v2's rank-512 noise annihilation (where fm_mse stalled at 1.590 > pi/2 = 1.571).
             Exact OT velocity at ODE sampling: v(z_tau, tau) = (x1_hat - z_tau) / (1 - tau), with
             final step landing directly on x1_hat (zero trapped noise, zero division by 0).
          2. Learned `z_bos` document-start latent (`same_doc(cu_c, m, 1)` includes m=0 & short clauses!)
             + detached noisy stochastic `l_fm` path (keeps random-noise grads off backbone R, reserving
             gentle `backbone_grad_scale` for clean deterministic `det_h1 / det_h2`).
          3. Logit-normal `tau = sigmoid(N(tau_mean, tau_std^2))` sampling (SD3/Flux standard).
          4. Multi-chunk causal trajectory context `[z_m, z_m - z_{m-1}, z_hist]` (4-lag same-doc
             causal exponential history) + 2-block AdaLN-Zero `(tau, ctx)` modulation.
          5. Inference-time `K`-sample ODE evaluation + latent lookahead continuation reranker
             (`rerank_candidates_latent_fm`).
  - Head B (Item 3 — Deterministic Multi-Step Latent World Model):
      Predicts h=1 and h=2 future chunk latents from causal context, supporting H-step autoregressive
      latent rollouts (`rollout_latent_world_model`) in cheap chunk space (L/K).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.hooks.aux import AuxLoss
from tcelm.model.kernels import same_doc, segment_ids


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
        fm_version: str = "v2",
        tau_schedule: str = "logit_normal",
        tau_mean: float = 0.0,
        tau_std: float = 1.0,
        detach_fm_backbone: bool = True,
        hist_lags: int = 4,
        only_max_loop_t: bool = False,
        normalize_active_frac: bool = True,
    ):
        super().__init__()
        self.d_model = int(model_cfg.d_model) if model_cfg is not None else 768
        if model_cfg is not None and model_cfg.two_clock.enabled:
            tc = model_cfg.two_clock
            self.stride = int(round(tc.dyn_target_stride)) if tc.mode == "h3_dynamic" else int(tc.stride)
        else:
            self.stride = 4
        self.hidden_dim = int(hidden_dim)
        self.time_dim = int(time_dim)
        self.fm_weight = float(fm_weight)
        self.dyn_weight = float(dyn_weight)
        self.backbone_grad_scale = float(backbone_grad_scale)
        self.noise_seed = int(noise_seed)
        self.fm_version = str(fm_version)
        self.tau_schedule = str(tau_schedule)
        self.tau_mean = float(tau_mean)
        self.tau_std = float(tau_std)
        self.detach_fm_backbone = bool(detach_fm_backbone)
        self.hist_lags = max(1, int(hist_lags))
        self.only_max_loop_t = bool(only_max_loop_t)
        self.normalize_active_frac = bool(normalize_active_frac)
        self._flops_active_frac = 1.0
        if (
            self.only_max_loop_t
            and model_cfg is not None
            and model_cfg.two_clock.enabled
            and int(getattr(model_cfg.two_clock, "loop_max_steps", 1)) > 1
        ):
            s_opts = [int(v) for v in (getattr(model_cfg.two_clock, "loop_train_steps", [1]) or [1])]
            m_t = max(s_opts)
            f_un = float(s_opts.count(m_t)) / float(max(1, len(s_opts)))
            wf = min(1.0, max(0.0, float(getattr(model_cfg.two_clock, "loop_t1_warmup_frac", 0.0))))
            self._flops_active_frac = wf * 1.0 + (1.0 - wf) * f_un
        self._call_count = 0
        self.log_items: dict = {}

        d = self.d_model
        h = self.hidden_dim
        td = self.time_dim

        half = td // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("time_freqs", freqs, persistent=False)

        if self.fm_version == "v3":
            # FM-2 & FM-4: learned document-start latent + 4-lag causal same-doc trajectory context
            self.z_bos = nn.Parameter(torch.zeros(d))
            init_hl = torch.linspace(0.0, -0.5 * (self.hist_lags - 1), self.hist_lags, dtype=torch.float32)
            self.hist_logits = nn.Parameter(init_hl)
            self.ctx_enc = nn.Sequential(
                nn.Linear(3 * d, h, bias=False),
                nn.SiLU(),
                nn.Linear(h, d, bias=False),
            )
            nn.init.zeros_(self.ctx_enc[2].weight)

            # FM-1 & FM-4: x_1-prediction with full-rank per-channel z_tau skip + 2-block AdaLN-Zero
            self.cond_mlp = nn.Sequential(
                nn.Linear(d + td, h, bias=True),
                nn.SiLU(),
                nn.Linear(h, h, bias=True),
                nn.SiLU(),
            )
            # Produces [s1, b1, g1, s2, b2, g2] in width h for 2 AdaLN-Zero residual blocks
            self.adaln_proj = nn.Linear(h, 6 * h, bias=True)
            # Full-rank d-dim per-channel residual skip coefficient g_z(tau, ctx) on (z_tau - anchor)
            self.skip_gate_proj = nn.Linear(h, d, bias=True)
            self.fm_in = nn.Linear(d, h, bias=True)
            self.fm_block1 = nn.Linear(h, h, bias=True)
            self.fm_block2 = nn.Linear(h, h, bias=True)
            self.fm_out = nn.Linear(h, d, bias=True)

            nn.init.zeros_(self.adaln_proj.weight)
            nn.init.zeros_(self.adaln_proj.bias)
            # Small non-zero initial residual gates (0.05) + tiny fm_out std (1e-3) keep every
            # v3 param actively receiving non-zero grads on step 1 while starting ~exact at anchor.
            with torch.no_grad():
                self.adaln_proj.bias[2 * h : 3 * h].fill_(0.05)
                self.adaln_proj.bias[5 * h : 6 * h].fill_(0.05)
            nn.init.zeros_(self.skip_gate_proj.weight)
            nn.init.zeros_(self.skip_gate_proj.bias)
            nn.init.normal_(self.fm_out.weight, std=1e-3)
            nn.init.zeros_(self.fm_out.bias)
        else:
            # Legacy v2 layout (bit-identical to Wave 3 checkpoints)
            self.ctx_enc = nn.Sequential(
                nn.Linear(2 * d, h, bias=False),
                nn.SiLU(),
                nn.Linear(h, d, bias=False),
            )
            self.fm_in = nn.Linear(2 * d + td, h, bias=True)
            self.fm_mid = nn.Linear(h, h, bias=True)
            self.fm_out = nn.Linear(h, d, bias=True)
            nn.init.zeros_(self.fm_out.weight)
            nn.init.zeros_(self.fm_out.bias)

        # Head B (Item 3): Deterministic multi-step residual world model (h=1 and h=2 chunk lookahead)
        self.dyn_h1 = nn.Sequential(nn.Linear(d, h, bias=True), nn.SiLU(), nn.Linear(h, d, bias=True))
        self.dyn_h2 = nn.Sequential(nn.Linear(d, h, bias=True), nn.SiLU(), nn.Linear(h, d, bias=True))
        nn.init.zeros_(self.dyn_h1[2].weight)
        nn.init.zeros_(self.dyn_h1[2].bias)
        nn.init.zeros_(self.dyn_h2[2].weight)
        nn.init.zeros_(self.dyn_h2[2].bias)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau[:, None] * self.time_freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def _sample_tau(self, n: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
        if self.fm_version == "v3" and self.tau_schedule == "logit_normal":
            u = torch.randn((n,), generator=gen, device=device, dtype=torch.float32)
            return torch.sigmoid(u * self.tau_std + self.tau_mean).clamp(min=1e-3, max=1.0 - 1e-3)
        return torch.rand((n,), generator=gen, device=device, dtype=torch.float32)

    def _build_v3_lag_features(
        self,
        z_live: torch.Tensor,
        cu_c: torch.Tensor,
        idx: torch.Tensor,
        grad_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized strictly causal same-document (z_cur, z_prev, z_hist) at chunk indices `idx`,
        filling doc-start boundary crossings with learned `z_bos` (zero cross-doc leak)."""
        m = int(z_live.shape[0])
        seg = segment_ids(cu_c, m)
        seg_cur = seg[idx]
        z_cur = _scale_grad(z_live[idx], grad_scale)
        bos = self.z_bos.float()[None, :]
        w_hist = F.softmax(self.hist_logits.float(), dim=0)
        z_prev = None
        z_hist = None
        for k in range(1, self.hist_lags + 1):
            src = (idx - k).clamp(min=0)
            valid = (idx >= k) & (seg[src] == seg_cur)
            z_src = _scale_grad(z_live[src], grad_scale)
            z_k = torch.where(valid[:, None], z_src, bos)
            if k == 1:
                z_prev = z_k
            term = w_hist[k - 1] * z_k
            z_hist = term if z_hist is None else (z_hist + term)
        assert z_prev is not None and z_hist is not None
        return z_cur, z_prev, z_hist

    def encode_ctx(
        self,
        z_m: torch.Tensor,
        z_prev: torch.Tensor,
        z_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.fm_version == "v3":
            zh = z_prev if z_hist is None else z_hist
            vel = z_m - z_prev
            return z_m + self.ctx_enc(torch.cat([z_m, vel, zh], dim=-1))
        return z_m + self.ctx_enc(torch.cat([z_m, z_prev], dim=-1))

    def predict_det(
        self,
        z_m: torch.Tensor,
        z_prev: torch.Tensor,
        z_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic (z_hat_{m+1}, z_hat_{m+2}) in unit-RMS space."""
        ctx = self.encode_ctx(z_m, z_prev, z_hist=z_hist)
        p1 = z_m + self.dyn_h1(ctx)
        p2 = z_m + self.dyn_h2(ctx)
        return p1, p2

    def predict_x1(
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
        anchor: torch.Tensor,
    ) -> torch.Tensor:
        """v3 x_1-prediction with full-rank per-channel skip from `z_tau` + 2-block AdaLN-Zero."""
        h_dim = self.hidden_dim
        te = self._time_embed(tau)
        cond = self.cond_mlp(torch.cat([ctx, te], dim=-1))
        s1, b1, g1, s2, b2, g2 = self.adaln_proj(cond).chunk(6, dim=-1)
        g_z = self.skip_gate_proj(cond)

        diff = z_tau - anchor
        h = self.fm_in(diff)
        h1 = F.rms_norm(h, (h_dim,), eps=1e-6) * (1.0 + s1) + b1
        h = h + g1 * F.silu(self.fm_block1(h1))
        h2 = F.rms_norm(h, (h_dim,), eps=1e-6) * (1.0 + s2) + b2
        h = h + g2 * F.silu(self.fm_block2(h2))
        return anchor + g_z * diff + self.fm_out(h)

    def velocity(
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
        anchor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.fm_version == "v3":
            anc = ctx if anchor is None else anchor
            x1_hat = self.predict_x1(z_tau, tau, ctx, anchor=anc)
            return (x1_hat - z_tau) / (1.0 - tau[:, None]).clamp(min=1e-4)
        te = self._time_embed(tau)
        h = F.silu(self.fm_in(torch.cat([z_tau, ctx, te], dim=-1)))
        h = h + F.silu(self.fm_mid(h))
        return self.fm_out(h)

    @torch.no_grad()
    def sample_next_chunk_fm(
        self,
        z_m: torch.Tensor,
        z_prev: torch.Tensor,
        n_steps: int = 5,
        n_samples: int = 1,
        seed: int = 0,
        z_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Item 4: Sample candidate next-chunk latents via `n_steps`-step Heun ODE solver.
        Input: z_m, z_prev [B, d] (unit-RMS). Returns [B, n_samples, d]."""
        dev = z_m.device
        B, d = z_m.shape
        zm_f = z_m.float()
        zp_f = z_prev.float()
        zh_f = z_hist.float() if z_hist is not None else None
        ctx = self.encode_ctx(zm_f, zp_f, z_hist=zh_f)
        ctx_rep = ctx[:, None, :].expand(B, n_samples, d).reshape(B * n_samples, d)
        anc_rep = None
        if self.fm_version == "v3":
            p1_anc = zm_f + self.dyn_h1(ctx)
            anc_rep = p1_anc[:, None, :].expand(B, n_samples, d).reshape(B * n_samples, d)
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        z = torch.randn((B * n_samples, d), generator=gen, device=dev, dtype=torch.float32)
        ns = max(1, int(n_steps))
        dt = 1.0 / ns
        for k in range(ns):
            t0 = torch.full((B * n_samples,), k * dt, device=dev, dtype=torch.float32)
            if self.fm_version == "v3" and k == ns - 1:
                # Exact final step on x_1-pred: z + dt * (x1_hat - z) / dt == x1_hat (zero div-by-0 at t=1)
                z = self.predict_x1(z, t0, ctx_rep, anchor=anc_rep)
            else:
                v0 = self.velocity(z, t0, ctx_rep, anchor=anc_rep)
                z_eu = z + dt * v0
                if k < ns - 1:
                    t1 = torch.full((B * n_samples,), (k + 1) * dt, device=dev, dtype=torch.float32)
                    v1 = self.velocity(z_eu, t1, ctx_rep, anchor=anc_rep)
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
        n_samples: int = 1,
    ) -> torch.Tensor:
        """Item 3+4: Autoregressively roll out `horizon` future chunks purely in latent space.
        Returns [B, horizon, d]. When `n_samples > 1` with `use_fm=True`, uses normalized ensemble mean."""
        cur = F.rms_norm(z_m.float(), (self.d_model,))
        prev = F.rms_norm(z_prev.float(), (self.d_model,))
        hist_buf = [prev]
        if self.fm_version == "v3":
            bos = self.z_bos.float()[None, :].expand_as(cur)
            while len(hist_buf) < self.hist_lags:
                hist_buf.append(bos)
            w_hist = F.softmax(self.hist_logits.float(), dim=0)
        else:
            w_hist = None

        traj = []
        for h_i in range(int(horizon)):
            z_hist = None
            if w_hist is not None:
                z_hist = sum(w_hist[k] * hist_buf[k] for k in range(self.hist_lags))
            if use_fm:
                samps = self.sample_next_chunk_fm(
                    cur, prev, n_steps=n_steps, n_samples=max(1, int(n_samples)), seed=seed + h_i, z_hist=z_hist
                )
                nxt = F.rms_norm(samps.mean(dim=1), (self.d_model,)) if samps.shape[1] > 1 else samps[:, 0, :]
            else:
                p1, _ = self.predict_det(cur, prev, z_hist=z_hist)
                nxt = F.rms_norm(p1, (self.d_model,))
            traj.append(nxt)
            if self.fm_version == "v3":
                hist_buf = [cur] + hist_buf[: self.hist_lags - 1]
            prev, cur = cur, nxt
        return torch.stack(traj, dim=1)

    @torch.no_grad()
    def eval_pairs_audit(
        self,
        z_all: torch.Tensor,
        cu_c: torch.Tensor,
        max_pairs: int = 2048,
        n_steps: int = 5,
        k_samples: int = 8,
        seed: int = 0,
    ) -> dict:
        """Comprehensive held-out world-model + multi-sample FM ODE audit (FM-5).
        Works identically for both v2 and v3 checkpoints."""
        d = self.d_model
        Z = F.rms_norm(z_all.float(), (d,))
        m_tot = int(Z.shape[0])
        if self.fm_version == "v3":
            v = same_doc(cu_c, m_tot, 2).nonzero().squeeze(1)  # m -> m+1, m+2 (includes doc starts m=0!)
            if v.numel() < 4:
                return {}
            sel = v[: min(int(max_pairs), int(v.numel()))]
            z_cur, z_prev, z_hist = self._build_v3_lag_features(Z, cu_c, sel, grad_scale=0.0)
            z_t1 = Z[sel + 1]
            z_t2 = Z[sel + 2]
        else:
            v = same_doc(cu_c, m_tot, 3).nonzero().squeeze(1)
            if v.numel() < 4:
                return {}
            sel = v[: min(int(max_pairs), int(v.numel()))]
            z_prev = Z[sel]
            z_cur = Z[sel + 1]
            z_t1 = Z[sel + 2]
            z_t2 = Z[sel + 3]
            z_hist = None

        p1, p2 = self.predict_det(z_cur, z_prev, z_hist=z_hist)
        p1n = F.rms_norm(p1, (d,))
        p2n = F.rms_norm(p2, (d,))

        k_s = max(2, int(k_samples))
        samps = self.sample_next_chunk_fm(
            z_cur, z_prev, n_steps=n_steps, n_samples=k_s, seed=seed, z_hist=z_hist
        )  # [B, K, d]
        fm1 = samps[:, 0, :]
        fm_mean = F.rms_norm(samps.mean(dim=1), (d,))
        per_s_cos = F.cosine_similarity(samps, z_t1[:, None, :], dim=-1)  # [B, K]
        best_cos = per_s_cos.max(dim=1).values.mean()

        # Mean off-diagonal pairwise cosine across K samples (measures multimodal diversity; < 1.0 = diverse)
        s_norm = F.normalize(samps, dim=-1)
        gram = torch.bmm(s_norm, s_norm.transpose(1, 2))  # [B, K, K]
        eye = torch.eye(k_s, device=gram.device, dtype=gram.dtype)[None, :, :]
        pair_cos = ((gram * (1.0 - eye)).sum(dim=(1, 2)) / (k_s * (k_s - 1))).mean()

        return {
            "fm_version": self.fm_version,
            "n_pairs": int(sel.numel()),
            "hidden_dim": self.hidden_dim,
            "time_dim": self.time_dim,
            "persistence_h1_cos": float(F.cosine_similarity(z_cur, z_t1, dim=-1).mean().item()),
            "persistence_h1_mse": float(F.mse_loss(z_cur, z_t1).item()),
            "det_h1_cos": float(F.cosine_similarity(p1n, z_t1, dim=-1).mean().item()),
            "det_h1_mse": float(F.mse_loss(p1n, z_t1).item()),
            "det_h1_mse_raw": float(F.mse_loss(p1, z_t1).item()),
            "det_h2_cos": float(F.cosine_similarity(p2n, z_t2, dim=-1).mean().item()),
            "det_h2_mse": float(F.mse_loss(p2n, z_t2).item()),
            "det_h2_mse_raw": float(F.mse_loss(p2, z_t2).item()),
            "fm_ode5_h1_cos": float(F.cosine_similarity(fm1, z_t1, dim=-1).mean().item()),
            "fm_ode5_h1_mse": float(F.mse_loss(fm1, z_t1).item()),
            f"fm_ode5_k{k_s}_mean_cos": float(F.cosine_similarity(fm_mean, z_t1, dim=-1).mean().item()),
            f"fm_ode5_k{k_s}_mean_mse": float(F.mse_loss(fm_mean, z_t1).item()),
            f"fm_ode5_k{k_s}_best_cos": float(best_cos.item()),
            f"fm_ode5_k{k_s}_pair_cos": float(pair_cos.item()),
        }

    def flops_per_token(self) -> float:
        # Runs once per chunk (1/stride of tokens) on active microbatches; train = 3x forward
        mat_params = sum(p.numel() for p in self.parameters())
        return 6.0 * mat_params * self._flops_active_frac / max(1, self.stride)

    def forward(self, out, batch, step: int) -> torch.Tensor:
        active_scale = 1.0
        if self.only_max_loop_t:
            t_used = int(getattr(out, "tc_loop_steps_used", 1))
            t_max = int(getattr(out, "tc_loop_current_max_t", t_used))
            if t_used != t_max:
                # F1a / A2: fire FM strictly on T == current_maxT; omit diluted FM metrics on skipped microbatches.
                self.log_items = {"fm_active": 0.0}
                return out.hidden.sum() * 0.0 + sum(p.sum() for p in self.parameters()) * 0.0
            if self.normalize_active_frac:
                f_act = max(1e-4, float(getattr(out, "tc_loop_max_t_frac", 1.0)))
                active_scale = 1.0 / f_act

        z_raw = getattr(out, "chunk_latents", None)
        cu_c = getattr(out, "chunk_cu_seqlens", None)
        min_chunks = 2 if self.fm_version == "v3" else 4
        if z_raw is None or cu_c is None or z_raw.shape[0] < min_chunks:
            self.log_items = {
                "fm_mse": 0.0,
                "dyn_h1_mse": 0.0,
                "dyn_h1_cos": 0.0,
                "n_pairs": 0.0,
                **({"fm_active": 1.0} if self.only_max_loop_t else {}),
            }
            return out.hidden.sum() * 0.0 + sum(p.sum() for p in self.parameters()) * 0.0

        m, d = z_raw.shape
        with torch.amp.autocast(z_raw.device.type, enabled=False):
            z_live = F.rms_norm(z_raw.float(), (d,))

            if self.fm_version == "v3":
                # FM-2: include doc starts m=0 via learned z_bos (same_doc(..., 1) needs only >= 2 chunks/doc!)
                v1 = same_doc(cu_c, m, 1).nonzero().squeeze(1)
                if v1.numel() < 1:
                    self.log_items = {"fm_mse": 0.0, "dyn_h1_mse": 0.0, "dyn_h1_cos": 0.0, "n_pairs": 0.0}
                    return out.hidden.sum() * 0.0 + sum(p.sum() for p in self.parameters()) * 0.0

                z_cur, z_prev, z_hist = self._build_v3_lag_features(z_live, cu_c, v1, self.backbone_grad_scale)
                z_t1 = z_live[v1 + 1].detach()
                ctx = self.encode_ctx(z_cur, z_prev, z_hist=z_hist)

                # Head B: clean low-variance deterministic dynamics (carries gentle backbone_grad_scale)
                p1 = z_cur + self.dyn_h1(ctx)
                l_h1 = F.mse_loss(p1, z_t1)
                cos_h1 = F.cosine_similarity(p1.detach(), z_t1, dim=-1).mean()

                v2 = same_doc(cu_c, m, 2).nonzero().squeeze(1)
                if v2.numel() >= 1:
                    zc2, zp2, zh2 = self._build_v3_lag_features(z_live, cu_c, v2, self.backbone_grad_scale)
                    ctx2 = self.encode_ctx(zc2, zp2, z_hist=zh2)
                    p2 = zc2 + self.dyn_h2(ctx2)
                    z_t2 = z_live[v2 + 2].detach()
                    l_h2 = F.mse_loss(p2, z_t2)
                    cos_h2 = F.cosine_similarity(p2.detach(), z_t2, dim=-1).mean()
                else:
                    l_h2 = sum(p.sum() for p in self.dyn_h2.parameters()) * 0.0
                    cos_h2 = cos_h1.new_zeros(())

                # Head A (FM-1, FM-2, FM-3, FM-4): x_1-prediction on logit-normal tau, detached from backbone R
                self._call_count += 1
                gen = torch.Generator(device=z_raw.device).manual_seed(
                    self.noise_seed + int(step) * 997 + self._call_count
                )
                z0 = torch.randn(z_t1.shape, generator=gen, device=z_raw.device, dtype=torch.float32)
                tau = self._sample_tau(int(z_t1.shape[0]), z_raw.device, gen)
                z_tau = (1.0 - tau[:, None]) * z0 + tau[:, None] * z_t1
                ctx_fm = ctx.detach() if self.detach_fm_backbone else ctx
                anchor = p1.detach()
                x1_hat = self.predict_x1(z_tau, tau, ctx_fm, anchor=anchor)
                l_fm = F.mse_loss(x1_hat, z_t1)
                x1_cos = F.cosine_similarity(x1_hat.detach(), z_t1, dim=-1).mean()

                l_dyn = 0.5 * (l_h1 + l_h2)
                total = self.fm_weight * l_fm + self.dyn_weight * l_dyn
                self.log_items = {
                    "fm_mse": l_fm.detach(),
                    "fm_x1_cos": x1_cos.detach(),
                    "dyn_h1_mse": l_h1.detach(),
                    "dyn_h2_mse": l_h2.detach(),
                    "dyn_h1_cos": cos_h1.detach(),
                    "dyn_h2_cos": cos_h2.detach(),
                    "n_pairs": float(v1.numel()),
                    **({"fm_active": 1.0} if self.only_max_loop_t else {}),
                }
                return total * active_scale

            # Legacy v2 forward (exact Wave 3 behavior)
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
                **({"fm_active": 1.0} if self.only_max_loop_t else {}),
            }
            return total * active_scale


def load_latent_fm_from_extra(extra_sd: dict, model_cfg, device: torch.device | str = "cpu") -> LatentWorldFMLoss | None:
    """Reconstruct a trained `LatentWorldFMLoss` (auto-detecting v2 vs v3) from checkpoint `extra.pt`."""
    aux_sd = extra_sd.get("aux", extra_sd)
    fm_sub = {k[len("losses.latent_fm."):]: v for k, v in aux_sd.items() if k.startswith("losses.latent_fm.")}
    if not fm_sub:
        return None
    d = int(model_cfg.d_model)
    h_dim = int(fm_sub["ctx_enc.0.weight"].shape[0])
    if "z_bos" in fm_sub:
        t_dim = int(fm_sub["cond_mlp.0.weight"].shape[1]) - d
        h_lags = int(fm_sub["hist_logits"].shape[0]) if "hist_logits" in fm_sub else 4
        fm_mod = LatentWorldFMLoss(
            model_cfg=model_cfg, hidden_dim=h_dim, time_dim=t_dim, fm_version="v3", hist_lags=h_lags
        )
    else:
        t_dim = int(fm_sub["fm_in.weight"].shape[1]) - 2 * d
        fm_mod = LatentWorldFMLoss(model_cfg=model_cfg, hidden_dim=h_dim, time_dim=t_dim, fm_version="v2")
    fm_mod.load_state_dict(fm_sub, strict=True)
    return fm_mod.to(device).eval()


VALID_RERANK_ALIGN_MODES = ("det_h12", "det_h1", "fm_mean", "fm_max", "hybrid")


@torch.no_grad()
def rerank_candidates_latent_fm(
    model,
    fm_mod: LatentWorldFMLoss,
    prompt_ids: torch.Tensor,
    candidate_ids: list[torch.Tensor],
    *,
    prompt_gaps: torch.Tensor | None = None,
    candidate_gaps: list[torch.Tensor | None] | None = None,
    fm_weight: float = 10.0,
    align_mode: str = "det_h12",
    scale_fm_by_len: bool = True,
    n_steps: int = 5,
    k_samples: int = 8,
    seed: int = 0,
) -> dict:
    """FM-5 Inference-Time Latent Lookahead Reranker (non-greedy chunk-level planning).

    Given a prompt `prompt_ids [L_p]` (containing >= 1 completed chunk) and `C` multi-token
    candidate continuations `[cand_0, ..., cand_{C-1}]`, forecasts future chunk latents from
    `prompt_ids`, scores all `C` continuations in ONE batched varlen forward pass through `model`,
    and ranks candidates by:
        score(c) = lm_logp(c) + eff_w * align(c)
    where `eff_w = fm_weight * mean_cand_len` when `scale_fm_by_len=True` (making `fm_weight`
    length-scale-invariant while preserving exact summed `lm_logp` ordering on variable-length
    candidates when `fm_weight == 0`), or `eff_w = fm_weight` when `scale_fm_by_len=False`.

    `align_mode` selects how `align(c)` is computed (all candidates must close chunk `m_p` for
    alignment to apply, avoiding asymmetric chunk-closure bias; `h=2` is used only when all
    candidates close chunk `m_p + 1`):
      - `"det_h12"` (default): `0.5 * (cos(z_{m+1}, det_h1) + cos(z_{m+2}, det_h2))` if all
        candidates span >= 2 chunks, else `cos(z_{m+1}, det_h1)`. Skips Heun ODE (~10x faster).
      - `"det_h1"`: 1-chunk deterministic world-model cosine `cos(z_{m+1}, det_h1)`. Skips ODE.
      - `"fm_mean"`: cosine against the RMS-normalized `K`-sample 5-step Heun ODE ensemble mean.
      - `"fm_max"`: nearest-mode cosine `max_k cos(z_{m+1}, fm_sample_k)` (multimodal).
      - `"hybrid"`: `0.5 * (det_term + fm_cos_max)`, combining `det_h12` anchor + multimodal ODE.
    """
    from tcelm.model.loss import token_logprobs

    if align_mode not in VALID_RERANK_ALIGN_MODES:
        raise ValueError(f"Invalid align_mode={align_mode!r}; expected one of {VALID_RERANK_ALIGN_MODES}")

    dev = next(model.parameters()).device
    p_ids = prompt_ids.reshape(-1).to(dev)
    L_p = int(p_ids.numel())
    if L_p < 1:
        raise ValueError("rerank_candidates_latent_fm requires non-empty prompt_ids")
    n_cand = len(candidate_ids)
    if n_cand < 1:
        raise ValueError("rerank_candidates_latent_fm requires at least one candidate")
    cand_tensors: list[torch.Tensor] = []
    for ci, c_tok in enumerate(candidate_ids):
        ct = c_tok.reshape(-1).to(dev)
        if int(ct.numel()) < 1:
            raise ValueError(f"rerank_candidates_latent_fm candidate {ci} is empty")
        cand_tensors.append(ct)

    if (prompt_gaps is None) != (candidate_gaps is None) and model.gap_head is not None:
        raise ValueError("On gap-head models, prompt_gaps and candidate_gaps must either both be provided or both be None")
    if candidate_gaps is not None and len(candidate_gaps) != n_cand:
        raise ValueError(f"candidate_gaps length ({len(candidate_gaps)}) != candidate_ids length ({n_cand})")

    has_gaps = prompt_gaps is not None and candidate_gaps is not None and model.gap_head is not None
    p_gaps: torch.Tensor | None = None
    if has_gaps:
        p_gaps = prompt_gaps.reshape(-1).to(dev)
        if int(p_gaps.numel()) != L_p:
            raise ValueError(f"prompt_gaps length ({int(p_gaps.numel())}) != prompt_ids length ({L_p})")
        for ci, (ct, cg) in enumerate(zip(cand_tensors, candidate_gaps)):
            if cg is not None and int(cg.reshape(-1).numel()) != int(ct.numel()):
                raise ValueError(
                    f"candidate_gaps[{ci}] length ({int(cg.reshape(-1).numel())}) != candidate_ids[{ci}] length ({int(ct.numel())})"
                )

    d = int(model.cfg.d_model)
    use_amp = dev.type == "cuda"
    need_det = align_mode in ("det_h12", "det_h1", "hybrid")
    need_fm = align_mode in ("fm_mean", "fm_max", "hybrid")

    # 1. Extract prompt chunk latents and forecast requested future chunk latents in latent space
    cu_p = torch.tensor([0, L_p], dtype=torch.int32, device=dev)
    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
        out_p = model(p_ids, cu_p, input_gaps=p_gaps)
    z_p_raw = getattr(out_p, "chunk_latents", None)
    m_p = int(z_p_raw.shape[0]) if z_p_raw is not None else 0

    det1 = det2 = fm_preds = fm_mean = None
    if m_p >= 1:
        fm_param = next(fm_mod.parameters())
        fm_dev, fm_dtype = fm_param.device, fm_param.dtype
        z_p = F.rms_norm(z_p_raw.float(), (d,)).to(device=fm_dev)
        if fm_mod.fm_version == "v3":
            idx_last = torch.tensor([m_p - 1], dtype=torch.long, device=fm_dev)
            cu_cp = torch.tensor([0, m_p], dtype=torch.int32, device=fm_dev)
            z_cur, z_prev, z_hist = fm_mod._build_v3_lag_features(z_p, cu_cp, idx_last, grad_scale=0.0)
        else:
            z_cur = z_p[-1:]
            z_prev = z_p[-2:-1] if m_p >= 2 else z_p[-1:]
            z_hist = None

        z_cur_m = z_cur.to(dtype=fm_dtype)
        z_prev_m = z_prev.to(dtype=fm_dtype)
        z_hist_m = z_hist.to(dtype=fm_dtype) if z_hist is not None else None
        if need_det:
            p1, p2 = fm_mod.predict_det(z_cur_m, z_prev_m, z_hist=z_hist_m)
            det1 = F.rms_norm(p1.float(), (d,))[0].to(dev)  # [d]
            det2 = F.rms_norm(p2.float(), (d,))[0].to(dev)  # [d]
        if need_fm:
            # sample_next_chunk_fm runs Heun ODE in float32; use autocast only when fm_mod is low-precision
            fm_lowp = (fm_dtype == torch.bfloat16) or (fm_dtype == torch.float16 and fm_dev.type == "cuda")
            with torch.amp.autocast(fm_dev.type, dtype=fm_dtype, enabled=fm_lowp):
                fm_preds_raw = fm_mod.sample_next_chunk_fm(
                    z_cur_m, z_prev_m, n_steps=n_steps, n_samples=max(1, int(k_samples)), seed=seed, z_hist=z_hist_m
                )[0]
            fm_preds = fm_preds_raw.float().to(dev)  # [K, d]
            fm_mean = F.rms_norm(fm_preds.mean(dim=0, keepdim=True), (d,))[0]  # [d]

    # 2. Score all C continuations in ONE packed varlen forward pass
    in_parts, lab_parts, ig_parts, tg_parts = [], [], [], []
    cu_list = [0]
    cand_lens = []

    for ci, ct in enumerate(cand_tensors):
        L_c = int(ct.numel())
        cand_lens.append(L_c)
        # Keep all L_p + L_c tokens in input so a K-token candidate closes chunk m_p; ignore last slot's LM loss.
        full = torch.cat([p_ids, ct], dim=0)  # [L_p + L_c]
        in_parts.append(full)
        lab_c = torch.full((L_p + L_c,), -100, dtype=torch.long, device=dev)
        lab_c[L_p - 1 : L_p + L_c - 1] = ct
        lab_parts.append(lab_c)
        if has_gaps:
            cg = candidate_gaps[ci]
            cg_t = cg.reshape(-1).to(dev) if cg is not None else torch.full((L_c,), -1, dtype=torch.long, device=dev)
            full_g = torch.cat([p_gaps, cg_t], dim=0)
            ig_parts.append(full_g)
            tg_c = torch.full((L_p + L_c,), -1, dtype=torch.long, device=dev)
            tg_c[L_p - 1 : L_p + L_c - 1] = cg_t
            tg_parts.append(tg_c)
        cu_list.append(cu_list[-1] + L_p + L_c)

    in_all = torch.cat(in_parts, dim=0)
    lab_all = torch.cat(lab_parts, dim=0)
    cu_all = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    ig_all = torch.cat(ig_parts, dim=0) if has_gaps else None
    tg_all = torch.cat(tg_parts, dim=0) if has_gaps else None

    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
        out_c = model(in_all, cu_all, input_gaps=ig_all)
        nll_all, _, _ = token_logprobs(out_c.hidden, model.output_weight, lab_all, bias=model.logit_bias())
        if has_gaps and tg_all is not None:
            gm = (lab_all != -100) & (tg_all >= 0)
            if gm.any():
                g_logits = model.predict_gap_logits(out_c.hidden[gm], lab_all[gm]).float()
                g_nll = F.cross_entropy(g_logits, tg_all[gm], reduction="none")
                nll_all = nll_all.float().clone()
                nll_all[gm] = nll_all[gm] + g_nll

    zc_all = getattr(out_c, "chunk_latents", None)
    cu_cc = getattr(out_c, "chunk_cu_seqlens", None)
    cu_cc_l = cu_cc.tolist() if cu_cc is not None else None

    # 3. Check uniform chunk closure across ALL candidates before applying alignment
    can_score_chunks = m_p >= 1 and zc_all is not None and cu_cc_l is not None and len(cu_cc_l) > n_cand
    has_h1_list = [
        can_score_chunks and ((cu_cc_l[ci + 1] - cu_cc_l[ci]) > m_p)
        for ci in range(n_cand)
    ]
    has_h2_list = [
        can_score_chunks and ((cu_cc_l[ci + 1] - cu_cc_l[ci]) > (m_p + 1))
        for ci in range(n_cand)
    ]
    all_have_h1 = all(has_h1_list)
    all_have_h2 = all_have_h1 and all(has_h2_list)

    mean_cand_len = sum(cand_lens) / float(n_cand)
    eff_w = float(fm_weight) * (mean_cand_len if scale_fm_by_len else 1.0)

    # 4. Extract exact LM log-prob + world-model / FM latent alignment per candidate
    results = []
    for ci in range(n_cand):
        s_tok, e_tok = cu_list[ci], cu_list[ci + 1]
        seg_nll = nll_all[s_tok + L_p - 1 : e_tok - 1].float()
        lm_logp = float(-seg_nll.sum().item())
        det_cos_h1 = 0.0
        det_cos_h2 = 0.0
        det_cos_h12 = 0.0
        fm_cos_mean = 0.0
        fm_cos_max = 0.0
        align = 0.0

        if all_have_h1:
            c_s = cu_cc_l[ci]
            z_next1 = F.rms_norm(zc_all[c_s + m_p].float(), (d,))
            if need_det:
                det_cos_h1 = float(F.cosine_similarity(z_next1, det1, dim=0).item())
                if all_have_h2:
                    z_next2 = F.rms_norm(zc_all[c_s + m_p + 1].float(), (d,))
                    det_cos_h2 = float(F.cosine_similarity(z_next2, det2, dim=0).item())
                    det_cos_h12 = 0.5 * (det_cos_h1 + det_cos_h2)
                else:
                    det_cos_h12 = det_cos_h1
            if need_fm:
                fm_cos_mean = float(F.cosine_similarity(z_next1, fm_mean, dim=0).item())
                fm_cos_max = float(F.cosine_similarity(z_next1[None, :], fm_preds, dim=-1).max().item())

            if align_mode == "det_h12":
                align = det_cos_h12
            elif align_mode == "det_h1":
                align = det_cos_h1
            elif align_mode == "fm_mean":
                align = fm_cos_mean
            elif align_mode == "fm_max":
                align = fm_cos_max
            else:  # "hybrid"
                align = 0.5 * (det_cos_h12 + fm_cos_max)

        combined = lm_logp + eff_w * align
        results.append({
            "idx": ci,
            "cand_len": cand_lens[ci],
            "lm_logp": lm_logp,
            "lm_mean_logp": lm_logp / float(cand_lens[ci]),
            "det_cos_h1": det_cos_h1,
            "det_cos_h2": det_cos_h2,
            "det_cos_h12": det_cos_h12,
            "fm_cos_mean": fm_cos_mean,
            "fm_cos_max": fm_cos_max,
            "align": align,
            "score": combined,
        })

    order = [r["idx"] for r in sorted(results, key=lambda r: r["score"], reverse=True)]
    return {
        "order": order,
        "best_idx": order[0],
        "align_mode": align_mode,
        "fm_weight": float(fm_weight),
        "effective_fm_weight": eff_w,
        "scale_fm_by_len": bool(scale_fm_by_len),
        "all_have_h1": all_have_h1,
        "all_have_h2": all_have_h2,
        "candidates": results,
    }
