"""E2 round 2, R2-A: next-block residual targets (docs/prereg/E2_round2.md §2; master plan v2 H3, P1).

In the round-1 target space (RMS-normed layer-24 states, centered by the running buffer mu, fixed orthonormal P with
seed 20261203), before L2 normalization:
  y_t = P c_t
  m_t = gamma * m_{t-1} + (1 - gamma) * y_t, causal, reset at each document start (m = y at the start), stop-gradient,
        gamma = 0.95
  target_t = normalize(mean_{j=1..16} y_{t+j} - m_t)   (only if t+1 ... t+16 lie in t's document)
  prediction: the round-1 head (MLP d -> 1024 -> 256, SiLU) from the final hidden state; loss = mean(1 - cos)
The running mean is a linear recurrence with a reset; `linear_scan` evaluates it in parallel (chunked, hierarchical),
tested against a naive loop (tests/test_residual_target.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from tcelm.e2.future_state import FutureStateLoss, roll_rows
from tcelm.model.kernels import same_doc


def linear_scan(a: torch.Tensor, u: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """m_t = a_t * m_{t-1} + u_t (m_{-1} = 0) for a [n] in [0, 1] (zeros allowed: resets) and u [n, k]; float32.
    Within a chunk, prod_{s in (j, i]} a_s = exp(S_i - S_j) if no zero in (j, i] (S = cumsum log a over the non-zero
    entries); the chunks' carries follow the same recurrence one level up."""
    n, k = u.shape
    pad = (-n) % chunk
    a = F.pad(a.float(), (0, pad))
    u = F.pad(u.float(), (0, 0, 0, pad))
    nc = a.numel() // chunk
    a, u = a.view(nc, chunk), u.view(nc, chunk, k)
    zero = a == 0
    la = torch.where(zero, torch.zeros_like(a), torch.log(a.clamp(min=1e-30)))
    S = la.cumsum(1)
    rs = zero.long().cumsum(1)
    tri = torch.ones(chunk, chunk, dtype=torch.bool, device=a.device).tril()
    same = rs[:, :, None] == rs[:, None, :]
    W = torch.where(tri & same, torch.exp((S[:, :, None] - S[:, None, :]).clamp(max=0.0)), torch.zeros(()))
    part = torch.bmm(W, u)  # [nc, chunk, k]: the recurrence within each chunk from m = 0
    carry = torch.where(rs == 0, torch.exp(S), torch.zeros_like(S))  # prod_{s <= i} a_s within the chunk
    if nc > 1:
        last = linear_scan(carry[:, -1], part[:, -1], chunk)  # m at each chunk's end
        prev = torch.cat([torch.zeros(1, k, device=u.device), last[:-1]])
        part = part + carry[:, :, None] * prev[:, None, :]
    return part.reshape(-1, k)[:n]


def doc_running_mean(y: torch.Tensor, cu_seqlens: torch.Tensor, gamma: float, fp32_scan: bool = False) -> torch.Tensor:
    """Causal running mean of y [n, k] with m = y at each document start (cu_seqlens [docs + 1]).
    fp32_scan (audit item 3): run the scan with autocast off, so its bmm is float32 (under an outer BF16 autocast it
    would run in BF16); off = as before."""
    if fp32_scan:
        with torch.autocast(y.device.type, enabled=False):
            return doc_running_mean(y.float(), cu_seqlens, gamma)
    n = y.shape[0]
    start = torch.zeros(n, dtype=torch.bool, device=y.device)
    start[cu_seqlens[:-1].long()] = True
    a = torch.where(start, torch.zeros(n, device=y.device), torch.full((n,), gamma, device=y.device))
    u = torch.where(start[:, None], y.float(), (1 - gamma) * y.float())
    return linear_scan(a, u)


def block_residual_targets(y: torch.Tensor, cu_seqlens: torch.Tensor, block: int = 16, gamma: float = 0.95,
                           fp32_scan: bool = False):
    """-> (positions idx [m], targets [m, k] = normalize(mean y_{t+1..t+block} - m_t), m_t [n, k])."""
    n = y.shape[0]
    y = y.float()
    m = doc_running_mean(y, cu_seqlens, gamma, fp32_scan)
    idx = same_doc(cu_seqlens, n, block).nonzero().squeeze(1)  # t and t + block in one document
    cs = torch.cat([torch.zeros(1, y.shape[1], device=y.device), y.cumsum(0)])  # cs[i] = sum y[:i]
    fut = (cs[idx + block + 1] - cs[idx + 1]) / block
    return idx, F.normalize(fut - m[idx], dim=-1), m


class ResidualBlockLoss(FutureStateLoss):
    """R2-A. Same target space and head design as round 1 (FutureStateLoss with source_norm, center, a fixed
    orthonormal P); one head (key str(block)); target = the next-block residual against the causal running mean."""

    name = "residual_block"

    def __init__(self, model_cfg=None, block: int = 16, gamma: float = 0.95, controller: dict | None = None,
                 fp32_scan: bool = False, **kw):
        kw["horizons"], kw["horizon_weights"] = [block], [1.0]
        kw.setdefault("weight_sum_norm", False)
        super().__init__(model_cfg, **kw)
        self.block, self.gamma = int(block), float(gamma)
        self._fp32_scan = bool(fp32_scan)  # audit item 3 (D-085); off for every existing config
        # realized-dose controller (D-054, amendments of 2026-12-04): its state lives in buffers, so it is saved in every
        # checkpoint with the aux module and restored on resume; the trainer reads ctrl_lam as this loss's weight
        self.controller = dict(controller) if controller else None
        if self.controller:
            lref = float(self.controller["lambda_ref"])
            self.register_buffer("ctrl_lam", torch.tensor(lref / 4, dtype=torch.float64))
            self.register_buffer("ctrl_rbar", torch.tensor(float("nan"), dtype=torch.float64))

    def dose_update(self, d_hat: float) -> dict:
        """One monitor step: the realized global-batch backbone dose (lambda included) -> the next lambda."""
        from tcelm.e2.dose_controller import DoseController

        c = DoseController(float(self.controller["lambda_ref"]), target=float(self.controller["target"]),
                           lam=float(self.ctrl_lam), smooth_ratio=True)
        rb = float(self.ctrl_rbar)
        c.r_bar = None if rb != rb else rb
        lam = c.update(float(d_hat))
        self.ctrl_lam.fill_(lam)
        self.ctrl_rbar.fill_(c.r_bar)
        lo, hi = 0.7 * c.target, 1.4 * c.target
        return {"ctrl/lambda": lam, "ctrl/d_bar": c.d_bar, "ctrl/d_hat": float(d_hat),
                "ctrl/outside_band": float(not lo <= d_hat <= hi)}

    def forward(self, out, batch, step: int) -> torch.Tensor:
        h_raw = out.hidden_layers[self.source_layer]
        if self.center:
            u = self._norm(h_raw)
            self._accumulate(u)
            hs = self._center(u)
        else:
            hs = self._src(h_raw)
        y = self.proj(hs).detach()  # targets and the running mean carry no gradient
        idx, tgt, _ = block_residual_targets(y, batch.cu_seqlens, self.block, self.gamma, self._fp32_scan)
        n = y.shape[0]
        if self.shuffle_targets:  # R2's shuffled-target control: targets from the next row, same offset and mask
            rows = len(batch.seq_ids)
            if rows < 2 or n % rows:
                raise ValueError("shuffle_targets needs >= 2 equal-length sequences per micro-batch")
            full = torch.zeros(n, tgt.shape[1], device=y.device)
            ok = torch.zeros(n, dtype=torch.bool, device=y.device)
            full[idx], ok[idx] = tgt, True
            full, okr = roll_rows(full, rows), roll_rows(ok[:, None].float(), rows)[:, 0] > 0
            idx = (ok & okr).nonzero().squeeze(1)
            tgt = full[idx]
        items = {"mask_frac": torch.tensor(idx.numel() / max(1, n))}
        if idx.numel() == 0:
            self.log_items = items
            return hs.sum() * 0.0
        inp = out.hidden if self.predictor_input == "final" else out.hidden_layers[int(self.predictor_input)]
        pred = self.heads[str(self.block)](inp[idx]).float()
        loss = (1 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
        items["r2a"] = loss.detach()
        if self.center and int(self.mu_updates) > 0:
            items["mu_norm"] = (self.mu / (1.0 - self.center_decay ** int(self.mu_updates))).norm().detach()
        self.log_items = items
        return loss
