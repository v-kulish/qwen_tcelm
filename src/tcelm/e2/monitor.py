"""E2 dynamics monitor (docs/TASK_E1_addons_E2_prep.md §4.2), run every `train.e2_monitor_every` steps on a fixed
monitor batch (the first 64 packed 4096-token sequences of val_fwe_small: the same batch in every run).

- Predictor smoothness: spectral norm of d(prediction_h)/d(final hidden state) per horizon, per position, by 10-step
  power iteration with JVP / VJP pairs (torch.func; the heads are plain MLPs), mean and max over positions.
- Learned-field dynamics: ridge operator from the projected state s_t = P(h^src_t) to the predicted next state
  s^_{t+1} = head_1(input_t), in coordinates whitened by a running covariance of s (EMA over monitor calls). Logged:
  rotational share rho of A - I, persistent-mode fraction (|lambda| > 0.9), top-5 |lambda| (the X3 analysis, applied to
  the learned field, so baseline and E2 numbers are comparable).
- Collapse alarms: effective rank, participation ratio and anisotropy (mean cosine of random cross-document pairs) of
  the projected states.
The gradient ratio aux/CE comes from the registry's dashboard (diagnostic steps).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.analysis.dynamics import rotational_share
from tcelm.analysis.stats import erank_from_eigs, participation_ratio
from tcelm.model.kernels import same_doc, segment_ids


def monitor_batch(val_dir: str, set_name: str = "val_fwe_small", n_seqs: int = 64, seq_len: int = 4096):
    from tcelm.data.loader import SequenceSource, ValStream

    src = SequenceSource(ValStream(val_dir, set_name), seq_len)
    return src.collate(list(range(n_seqs)))


def collapse_metrics(s: torch.Tensor, cu_seqlens: torch.Tensor, seed: int, n_pairs: int = 4096) -> tuple[dict, torch.Tensor]:
    """Collapse alarms on projected states s [N, k]: effective rank and participation ratio of their (centered)
    covariance, and anisotropy = mean cosine of random cross-document pairs of the (uncentered) states. Returns
    (metrics, covariance). Used by E2Monitor and by scripts/e2_alarm_calibration.py (same definitions)."""
    c = torch.cov(s.T.double())
    lam = torch.linalg.eigvalsh(c).clamp(min=0)
    res = {"erank": erank_from_eigs(lam), "pr": participation_ratio(lam)}
    seg = segment_ids(cu_seqlens, s.shape[0])
    g = torch.Generator(device=s.device).manual_seed(seed)
    i = torch.randint(0, s.shape[0], (n_pairs,), generator=g, device=s.device)
    j = torch.randint(0, s.shape[0], (n_pairs,), generator=g, device=s.device)
    ok = seg[i] != seg[j]
    res["anisotropy"] = float(F.cosine_similarity(s[i[ok]], s[j[ok]], dim=-1).mean())
    return res, c


def field_dynamics(s: torch.Tensor, s_next_pred: torch.Tensor, cov: torch.Tensor, lam_rel: float = 1e-3) -> dict:
    """Ridge A with  W s^_{t+1} ~ A W s_t  (W = cov^{-1/2}); rho of A - I, persistent fraction, top-5 |lambda|."""
    w, U = torch.linalg.eigh(cov.double())
    W = (U * w.clamp(min=1e-8).rsqrt()) @ U.T
    x = (s.double() - s.double().mean(0)) @ W
    y = (s_next_pred.double() - s.double().mean(0)) @ W
    G = x.T @ x
    lam = lam_rel * float(torch.trace(G)) / G.shape[0]
    A = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype, device=G.device), x.T @ y).T
    ev = torch.linalg.eigvals(A.cpu()).abs().numpy()
    return {"rho": rotational_share(A - torch.eye(A.shape[0], dtype=A.dtype, device=A.device)),
            "persistent_frac": float((ev > 0.9).mean()), "top5_abs_lambda": [float(x) for x in np.sort(ev)[::-1][:5]]}


def spectral_norms(head, x: torch.Tensor, iters: int = 10, seed: int = 0) -> torch.Tensor:
    """Per-row spectral norm of the Jacobian of a row-wise head (power iteration on J^T J with jvp / vjp)."""
    from torch.func import functional_call, jvp, vjp

    params = {k: p.detach() for k, p in head.named_parameters()}  # differentiate w.r.t. x only (no graph to params)
    fn = lambda inp: functional_call(head, params, (inp,))
    x = x.detach()
    g = torch.Generator(device=x.device).manual_seed(seed)
    v = F.normalize(torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype), dim=-1)
    _, pullback = vjp(fn, x)
    for _ in range(iters):
        _, jv = jvp(fn, (x,), (v,))
        (jtjv,) = pullback(jv)
        v = F.normalize(jtjv, dim=-1)
    _, jv = jvp(fn, (x,), (v,))
    return jv.detach().norm(dim=-1)


class E2Monitor:
    def __init__(self, cfg, device, n_positions: int = 512, ema: float = 0.9):
        self.batch = monitor_batch(cfg.data.val_dir, seq_len=cfg.data.seq_len).to(device)
        self.cov, self.ema = None, ema
        self.n_positions = n_positions

    def __call__(self, model, aux_module, step: int) -> dict:
        b = self.batch
        was_training = model.training
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(b.input_ids, b.cu_seqlens, max_seqlen=b.max_seqlen,
                        return_hidden_layers=list(aux_module.hidden_layers))
            hs = out.hidden_layers[aux_module.source_layer]
            inp = out.hidden if aux_module.predictor_input == "final" else out.hidden_layers[int(aux_module.predictor_input)]
            s = aux_module.proj(aux_module._src(hs) if hasattr(aux_module, "_src") else hs).float()
        # collapse alarms on the projected states
        res, c = collapse_metrics(s, b.cu_seqlens, step)
        self.cov = c if self.cov is None else self.ema * self.cov + (1 - self.ema) * c
        # learned-field dynamics (horizon 1)
        if "1" in aux_module.heads:
            m = same_doc(b.cu_seqlens, s.shape[0], 1)
            idx = m.nonzero().squeeze(1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred1 = aux_module.heads["1"](inp[idx]).float()
            res.update({f"field_{k}": v for k, v in field_dynamics(s[idx], pred1, self.cov).items()})
        # predictor smoothness (FP32 heads on a subset of positions)
        sel = torch.randperm(inp.shape[0], generator=torch.Generator().manual_seed(step))[: self.n_positions].to(inp.device)
        x = inp[sel].float()
        for h, head in aux_module.heads.items():
            sn = spectral_norms(head, x, seed=step)  # heads hold FP32 parameters (no in-place .float() on the live module)
            res[f"smooth_h{h}_mean"], res[f"smooth_h{h}_max"] = float(sn.mean()), float(sn.max())
        if was_training:
            model.train()
        return res
