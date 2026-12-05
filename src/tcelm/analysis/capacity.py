"""Capacity checks C-1 and C-2 (docs/prereg/A_track.md, amendment of 2026-12-05 20:51), inference only.

  python -m tcelm.analysis.capacity <stage>[,<stage>...] <model_id> [--docs N] [--head-docs N] [--out DIR] ...
      -> <out>/<model_id>/<stage>.json and <stage>_per_doc.npz   (default out: analysis_cache/capacity)

Stages (several can share one process, one model load and one intact pass, e.g. `c1,c1_heads,c2`; a stage whose JSON
exists is skipped):
  c1        layer-level mean ablation of each attention layer (all 8 heads), plus a numerical check (the unmodified
            suffix from the last attention layer, stacked like the conditions; its cost should be ~0).
  c1_heads  head-level mean ablation of each of the 56 heads, on the first --head-docs documents of each set (the
            budget cut of the amendment: head-level documents are cut first, never below 150).
  c2        the attention output (before the gate) replaced by a causal average of the values, per attention layer,
            variants uniform / EMA half-life 16, 64, 256. For a model without a pre-registered C-1 layer ablation
            (s0_10B_d) the layer-level ablation and the numerical check run here too, so its averaging share has its
            own ablation cost.

Documents: the first --docs (500) documents of val_fwe_clean and val_web_raw, each truncated at 2,048 tokens: the first
window of S-c's protocol (tcelm.analysis.doc_bpb / tcelm.eval.run._doc_windows) at T = 2,048, i.e. tokens [s, min(e,
s + 2048)) of the document's range [s, e) (which ends with its EOS, as in S-c), targets = the next tokens, the last
position unscored. Bytes are S-c's (doc_bpb.tok_bytes, EOS = 0 bytes) and the position bins are S-c's [0, 32), [32, 128),
[128, 512), [512, end) by the predicted token's position in its document. Every model and condition sees the same
documents, so costs are paired.

Mean ablation: the unit's slice of `o` in GatedAttention.forward (the attention output after sigmoid_gate_f, the input
of o_proj) is replaced by its mean over all token positions of the reference set: documents 500-599 of the same
validation set, same truncation. One 256-vector per head, per model and per set, captured with a forward pre-hook on
o_proj in the model's own forward.

C-2 substitution: v_proj, the gate and o_proj are kept; the result of attn_fn (before the gate) is replaced by a causal
average of the values v [n, KV, D] within the document: uniform over s <= t, or m_t = g m_{t-1} + (1 - g) v_t with
m = v at the document start, g = 2^(-1/h) (tcelm.e2.residual_target.doc_running_mean, the document-reset linear_scan).
Each KV head's average is repeated across its query heads as the attention kernel's GQA does (query head h reads KV
head h // (H / KV): repeat_interleave, as SDPA's enable_gqa and FlashAttention).

Speed: per document batch the intact model runs once (tcelm.analysis.doc_bpb's BF16 autocast forward) and caches the
residual stream at the input of every attention layer. A condition at layer L runs layers L ... 28 from that cache,
with everything between layers recomputed as TCELM.forward does it (H4's context register is applied at layer
read_layer + 1's input, so it is recomputed for conditions below it and is already in the cache above it). Conditions
of the same layer share its pre-o_proj work (projections, attention, averages) and are stacked as extra varlen
sequences into one call of up to --call-tokens tokens. NLL is FP32 from chunked logits (model.loss.token_logprobs, as
S-c), never the full [n, vocab] matrix.

Cost = bpb(condition) - bpb(intact), same model and documents, pooled over the set's bytes, with a paired document
bootstrap 95% CI (1,000 resamples, the same resamples for every condition of a set). The readout rules
(c1_readout, averaging_share, c2_readout) are the amendment's; scripts/capacity_report.py applies them.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis.doc_bpb import BINS, LN2  # S-c's position bins and ln 2 (bytes: doc_bpb.tok_bytes)

ROOT = Path("analysis_cache/capacity")
SETS = ("val_fwe_clean", "val_web_raw")
N_DOCS = 500
N_HEAD_DOCS = 200          # budget cut for c1_heads (amendment: >= 150 per set); see the runtime plan
REF_DOCS = (500, 600)
MAX_LEN = 2048
N_BOOT = 1000
BOOT_SEED = 20261205
BIN_LABELS = ["[0, 32)", "[32, 128)", "[128, 512)", "[512, end)"]  # S-c's position bins (doc_bpb.BINS)
VARIANTS = (("uniform", None), ("ema16", 16), ("ema64", 64), ("ema256", 256))
STAGES = ("c1", "c1_heads", "c2")

H4 = "a1_h4_2.5B_d"
H6 = "a2_h6_2.5B_d"
SEEDS = tuple(f"s{k}_2.5B_d" for k in range(5))
C1_MODELS = (H4,) + SEEDS                               # layer level
C1_HEAD_MODELS = (H4, "s0_2.5B_d", "s1_2.5B_d", "s2_2.5B_d")
C2_MODELS = ("s0_2.5B_d", "s0_10B_d", H4)
C2_RULE_MODELS = ("s0_2.5B_d", "s0_10B_d")
C1_ABLATION_ELSEWHERE = C1_MODELS + (H6,)               # c2 takes their layer ablation from c1 (H6: the add-on)
FREED_LAYERS = (16, 20, 24, 28)
SHARE_MIN = 0.75
UNSTABLE_ABLATION = 0.001


# ===================================================================================== conditions
@dataclass(frozen=True)
class Cond:
    name: str
    layer: int                     # 1-based attention layer
    kind: str                      # identity | abl_layer | abl_head | sub
    head: int | None = None
    half_life: float | None = None  # sub: None = uniform
    head_docs_only: bool = False


def attn_layers(model) -> list[int]:
    """1-based indices of the attention layers."""
    return [i + 1 for i, t in enumerate(model.cfg.layer_types()) if t == "full"]


def stage_conditions(stage: str, model_id: str, layers: list[int], n_heads: int) -> list[Cond]:
    abl = [Cond(f"abl_L{L}", L, "abl_layer") for L in layers]
    check = [Cond(f"check_identity_L{layers[-1]}", layers[-1], "identity")]
    if stage == "c1":
        return abl + check
    if stage == "c1_heads":
        return [Cond(f"abl_L{L}_h{h}", L, "abl_head", head=h, head_docs_only=True) for L in layers for h in range(n_heads)]
    if stage == "c2":
        sub = [Cond(f"sub_L{L}_{v}", L, "sub", half_life=hl) for L in layers for v, hl in VARIANTS]
        return sub + ([] if model_id in C1_ABLATION_ELSEWHERE else abl + check)
    raise ValueError(stage)


# ===================================================================================== averaging (C-2)
def causal_average(v: torch.Tensor, cu: torch.Tensor, half_life: float | None = None) -> torch.Tensor:
    """v [n, KV, D] -> FP32 [n, KV, D]: the causal average within each document (segments of cu): uniform over s <= t,
    or the EMA m_t = g m_{t-1} + (1 - g) v_t with m = v at the document start, g = 2^(-1/half_life). Computed in FP32
    (EMA: the document-reset linear_scan) or FP64 (uniform: per-document cumulative sums), autocast off (linear_scan's
    bmm would otherwise run in BF16)."""
    from tcelm.e2.residual_target import doc_running_mean
    from tcelm.model.kernels import segment_ids

    n = v.shape[0]
    flat = v.reshape(n, -1)
    with torch.autocast(v.device.type, enabled=False):
        if half_life is not None:
            return doc_running_mean(flat.float(), cu, 2.0 ** (-1.0 / float(half_life))).reshape(v.shape)
        cs = torch.cat([torch.zeros(1, flat.shape[1], dtype=torch.float64, device=v.device), flat.double().cumsum(0)])
        seg = segment_ids(cu, n)
        start = cu.long()[seg]
        cnt = (torch.arange(n, device=v.device) - start + 1).double()
        return ((cs[1:] - cs[start]) / cnt[:, None]).float().reshape(v.shape)


def expand_gqa(a: torch.Tensor, n_heads: int) -> torch.Tensor:
    """[n, KV, D] -> [n, H, D]: query head h gets KV head h // (H / KV) (the attention kernels' GQA grouping)."""
    return a.repeat_interleave(n_heads // a.shape[1], dim=1)


# ===================================================================================== forward pieces
def _reg_at(model) -> int:
    return model.cfg.context_register.read_layer if model.ctx_register is not None else -1


def _apply_register(model, x, pending, ctx):
    h_reg = x if pending is None else x + pending
    delta = model.ctx_register(h_reg, ctx.cu_seqlens)
    if pending is None:
        return x + delta, pending
    return x, pending + delta


def final_hidden(model, x, pending):
    from tcelm.model.model import add_rmsnorm_f

    _, h = add_rmsnorm_f(x, pending, model.norm.weight, model.cfg.norm_eps)
    if model.extra_mlp is not None:
        h = model.extra_mlp(h)
    return h


@torch.no_grad()
def forward_cached(model, ids: torch.Tensor, ctx, cache_at) -> tuple[torch.Tensor, dict]:
    """TCELM.forward's loop (no labels) -> (final normed hidden, {0-based layer i: the residual at layer i's input},
    the input taken after the register's write when the register writes at i)."""
    cache_at = set(cache_at)
    x = model.embed_tokens(ids)
    if torch.is_autocast_enabled("cuda") and x.is_cuda:
        x = x.to(torch.get_autocast_dtype("cuda"))
    pending, cache, reg_at = None, {}, _reg_at(model)
    for i, layer in enumerate(model.layers):
        if i == reg_at:
            x, pending = _apply_register(model, x, pending, ctx)
        if i in cache_at:
            cache[i] = x if pending is None else x + pending
        x, pending = layer(x, ctx, None, pending)
    return final_hidden(model, x, pending), cache


@torch.no_grad()
def run_suffix(model, x, pending, ctx, start: int) -> torch.Tensor:
    """Layers start ... end (0-based) from (x, pending), the register recomputed if it writes in that range."""
    reg_at = _reg_at(model)
    for i in range(start, len(model.layers)):
        if i == reg_at:
            x, pending = _apply_register(model, x, pending, ctx)
        x, pending = model.layers[i](x, ctx, None, pending)
    return final_hidden(model, x, pending)


class LayerParts:
    """The pre-o_proj work of one attention layer on the cached input, shared by all its conditions (lazy)."""

    def __init__(self, layer, x_in, ctx):
        from tcelm.model.model import rmsnorm_f

        self.layer, self.attn, self.ctx = layer, layer.self_attn, ctx
        self.x_in = x_in
        a = self.attn
        n = x_in.shape[0]
        self.n = n
        xn = rmsnorm_f(x_in, layer.input_layernorm.weight, layer.eps)
        qg, k, v = a.qkv(xn)                                  # GatedAttention.forward, line by line
        q, gate = qg.view(n, a.H, 2 * a.D).chunk(2, dim=-1)
        self.q, self.k, self.v = q, k, v.view(n, a.KV, a.D)
        self.gate = gate.reshape(n, -1)
        self.dtype = self.v.dtype
        self._o, self._avg = None, {}

    def o_intact(self) -> torch.Tensor:
        from tcelm.model.model import attn_qk_f, sigmoid_gate_f

        if self._o is None:
            a, n, ctx = self.attn, self.n, self.ctx
            q, k = attn_qk_f(self.q, self.k.view(n, a.KV, a.D), a.q_norm.weight, a.k_norm.weight, ctx.cos, ctx.sin,
                             a.eps)
            o = a.attn_fn(q.contiguous(), k.contiguous(), self.v.contiguous(), ctx.cu_seqlens, ctx.max_seqlen, a.scale)
            self._o = sigmoid_gate_f(o.reshape(n, -1), self.gate)
        return self._o

    def o_substituted(self, half_life) -> torch.Tensor:
        from tcelm.model.model import sigmoid_gate_f

        if half_life not in self._avg:
            avg = causal_average(self.v, self.ctx.cu_seqlens, half_life).to(self.dtype)
            self._avg[half_life] = sigmoid_gate_f(expand_gqa(avg, self.attn.H).reshape(self.n, -1), self.gate)
        return self._avg[half_life]

    def o_for(self, cond: Cond, mean: torch.Tensor) -> torch.Tensor:
        """mean [H, D] (the reference mean of o per head)."""
        D = self.attn.D
        if cond.kind == "identity":
            return self.o_intact()
        if cond.kind == "abl_layer":
            return mean.reshape(1, -1).to(self.dtype).expand(self.n, -1)
        if cond.kind == "abl_head":
            o = self.o_intact().clone()
            o[:, cond.head * D:(cond.head + 1) * D] = mean[cond.head].to(self.dtype)
            return o
        if cond.kind == "sub":
            return self.o_substituted(cond.half_life)
        raise ValueError(cond.kind)

    def finish(self, os: list, ctx_k) -> tuple[torch.Tensor, torch.Tensor]:
        """k stacked replacement o's [n, H*D] -> the layer's (residual, MLP output) on k copies of the batch."""
        from tcelm.model.model import add_rmsnorm_f

        k = len(os)
        o = os[0].contiguous() if k == 1 else torch.cat(os, 0)
        h = self.attn.o_proj(o)
        x = self.x_in if k == 1 else self.x_in.repeat(k, 1)
        x, n2 = add_rmsnorm_f(x, h, self.layer.post_attention_layernorm.weight, self.layer.eps)
        return x, self.layer.mlp(n2)


def tiled_context(model, cu: torch.Tensor, n: int, k: int, max_seqlen: int):
    """The batch's SeqContext for k copies of it packed back to back (every document stays its own segment)."""
    if k > 1:
        cu = torch.cat([cu[:-1] + j * n for j in range(k)] + [cu[-1:] + (k - 1) * n])
    return model.make_context(cu, k * n, None, max_seqlen)


# ===================================================================================== documents and batches
def first_windows(val_dir, set_name: str, d0: int, d1: int, max_len: int = MAX_LEN) -> tuple[list, np.ndarray]:
    """Documents d0 .. d1-1 of a validation set: the first window of S-c's protocol at T = max_len (token arrays)."""
    from tcelm.data.loader import ValStream
    from tcelm.eval.run import _doc_windows

    vs = ValStream(val_dir, set_name)
    out, ids = [], []
    for d, s, e in _doc_windows(vs, max_len, d1):
        if d >= d0 and (not ids or ids[-1] != d):
            out.append(np.asarray(vs.read(s, e - s)).astype(np.int64))
            ids.append(d)
    return out, np.asarray(ids, dtype=np.int64)


def pack(lengths, max_tokens: int, groups) -> list:
    """Consecutive documents packed into batches of <= max_tokens tokens (S-c's rule), never across a group boundary.
    groups: [(j0, j1, flag)] -> [(j0, j1, flag)] per batch."""
    out = []
    for g0, g1, flag in groups:
        j = g0
        while j < g1:
            j1, ntok = j, 0
            while j1 < g1 and (j1 == j or ntok + lengths[j1] <= max_tokens):
                ntok += lengths[j1]
                j1 += 1
            out.append((j, j1, flag))
            j = j1
    return out


def batch_arrays(docs: list, j0: int, j1: int) -> dict:
    """S-c's targets and positions for documents j0..j1-1 (first windows): labels = the next token, -100 at the last
    position; pos = the predicted token's position in its document; bin = S-c's position bin; doc = local index."""
    seqs = docs[j0:j1]
    lens = [len(s) for s in seqs]
    ids = np.concatenate(seqs)
    lab = np.concatenate([np.append(s[1:], -100) for s in seqs])
    pos = np.concatenate([np.arange(1, L + 1) for L in lens])
    return {"ids": ids, "labels": lab, "valid": lab != -100, "bin": np.searchsorted(BINS, pos, side="right") - 1,
            "doc": np.concatenate([np.full(L, j0 + i) for i, L in enumerate(lens)]), "lens": lens,
            "cu": np.concatenate([[0], np.cumsum(lens)]), "max_seqlen": max(lens)}


def _dev(model) -> torch.device:
    return next(model.parameters()).device


def _autocast(dev):
    import contextlib

    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def token_nll(model, h: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    """FP32 NLL per token from chunked logits (model.loss.token_logprobs, as S-c; BF16 GEMM on CUDA, FP32 on CPU)."""
    from tcelm.model.loss import token_logprobs

    cd = torch.bfloat16 if h.is_cuda else torch.float32
    nll, _, _ = token_logprobs(h, model.output_weight, labels.clamp(min=0), bias=model.logit_bias(), compute_dtype=cd)
    return nll.double().cpu().numpy()


# ===================================================================================== reference means
@torch.no_grad()
def reference_means(model, docs: list, batch_tokens: int) -> tuple[dict, int]:
    """{1-based attention layer: [H, D] float64}: the mean of o (o_proj's input in the model's own forward) over all
    token positions of the reference documents; and the number of positions."""
    dev = _dev(model)
    layers = attn_layers(model)
    sums = {L: None for L in layers}
    count = [0]
    hooks = []
    for L in layers:
        def hook(mod, args, _L=L):
            o = args[0]
            s = o.sum(0, dtype=torch.float64)
            sums[_L] = s if sums[_L] is None else sums[_L] + s
            if _L == layers[0]:
                count[0] += o.shape[0]
        hooks.append(model.layers[L - 1].self_attn.o_proj.register_forward_pre_hook(hook))
    try:
        for j0, j1, _ in pack([len(d) for d in docs], batch_tokens, [(0, len(docs), False)]):
            b = batch_arrays(docs, j0, j1)
            ids = torch.from_numpy(b["ids"]).to(dev)
            cu = torch.tensor(b["cu"], dtype=torch.int32, device=dev)
            with _autocast(dev):
                model(ids, cu, max_seqlen=b["max_seqlen"])
    finally:
        for h in hooks:
            h.remove()
    a = model.layers[layers[0] - 1].self_attn
    return {L: (sums[L] / count[0]).reshape(a.H, a.D).cpu() for L in layers}, count[0]


# ===================================================================================== evaluation
@torch.no_grad()
def evaluate_set(model, docs: list, ref_docs: list, conds: list, n_head_docs: int, batch_tokens: int = 32768,
                 call_tokens: int = 65536, tb: np.ndarray = None, log=print, tag: str = "") -> dict:
    """Intact and every condition on one validation set -> per-document per-bin NLL sums (float64 [docs, 4]; the
    head-level conditions on the first n_head_docs documents), bytes [docs, 4], the reference means and timings."""
    dev = _dev(model)
    layers = attn_layers(model)
    t0 = time.time()
    if dev.type == "cuda":
        model.prepare_weights()  # BF16 weight copies once (the values autocast would make at every call)
    means, ref_tokens = reference_means(model, ref_docs, batch_tokens)
    _sync(dev)
    timing = {"reference": time.time() - t0, "intact": 0.0}
    means_dev = {L: m.to(dev) for L, m in means.items()}
    nh = min(n_head_docs, len(docs))
    if conds and all(c.head_docs_only for c in conds):  # c1_heads alone: nothing to score beyond the head documents
        docs = docs[:nh]
    nd = len(docs)
    by = np.zeros((nd, len(BINS)), dtype=np.int64)
    nll = {"intact": np.zeros((nd, len(BINS)))}
    for c in conds:
        nll[c.name] = np.zeros((nh if c.head_docs_only else nd, len(BINS)))
    by_layer = {L: [c for c in conds if c.layer == L] for L in layers}
    kinds = sorted({c.kind for c in conds})
    timing.update({f"cond_{k}": 0.0 for k in kinds})
    batches = pack([len(d) for d in docs], batch_tokens, [(0, nh, True), (nh, nd, False)])
    n_tok = 0
    for bi, (j0, j1, head_batch) in enumerate(batches):
        b = batch_arrays(docs, j0, j1)
        n = len(b["ids"])
        n_tok += n
        ids = torch.from_numpy(b["ids"]).to(dev)
        lab = torch.from_numpy(b["labels"]).to(dev)
        cu = torch.tensor(b["cu"], dtype=torch.int32, device=dev)
        m, dd, bb = b["valid"], b["doc"][b["valid"]], b["bin"][b["valid"]]
        np.add.at(by, (dd, bb), tb[b["labels"][m]])
        t1 = time.time()
        ctx = model.make_context(cu, n, None, b["max_seqlen"])
        with _autocast(dev):
            h, cache = forward_cached(model, ids, ctx, [L - 1 for L in layers])
        np.add.at(nll["intact"], (dd, bb), token_nll(model, h, lab)[m])
        del h
        _sync(dev)
        timing["intact"] += time.time() - t1
        k_max = max(1, call_tokens // n)
        ctxs = {1: ctx}
        for L in layers:
            todo = [c for c in by_layer[L] if head_batch or not c.head_docs_only]
            if not todo:
                continue
            with _autocast(dev):
                parts = LayerParts(model.layers[L - 1], cache[L - 1], ctx)
            for g in range(0, len(todo), k_max):
                grp = todo[g:g + k_max]
                k = len(grp)
                t2 = time.time()
                if k not in ctxs:
                    ctxs[k] = tiled_context(model, cu, n, k, b["max_seqlen"])
                with _autocast(dev):
                    x, pending = parts.finish([parts.o_for(c, means_dev[L]) for c in grp], ctxs[k])
                    h = run_suffix(model, x, pending, ctxs[k], L)
                del x, pending
                v = token_nll(model, h, lab.repeat(k) if k > 1 else lab)
                del h
                for i, c in enumerate(grp):
                    np.add.at(nll[c.name], (dd, bb), v[i * n:(i + 1) * n][m])
                _sync(dev)
                dt = (time.time() - t2) / k
                for c in grp:
                    timing[f"cond_{c.kind}"] += dt
            del parts
        del cache
        log(f"[capacity] {tag} batch {bi + 1}/{len(batches)}: docs {j0}-{j1 - 1}, {n} tokens, head-level "
            f"{'yes' if head_batch else 'no'}, {time.time() - t0:.0f} s", flush=True)
    timing = {k: round(v, 2) for k, v in timing.items()}
    timing["total"] = round(time.time() - t0, 2)
    return {"nll": nll, "bytes": by, "means": means, "ref_tokens": ref_tokens, "tokens": n_tok, "n_docs": nd,
            "n_head_docs": nh, "seconds": timing}


# ===================================================================================== costs
def boot_index(n_docs: int, set_name: str, n_boot: int = N_BOOT) -> np.ndarray:
    """Document resamples [n_boot, n_docs], fixed per set and document count (shared by all conditions and models)."""
    k = SETS.index(set_name) if set_name in SETS else len(SETS)
    return np.random.default_rng([BOOT_SEED, k, n_docs]).integers(0, n_docs, (n_boot, n_docs))


def _ci(num_b: np.ndarray, den_b: np.ndarray) -> list:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num_b / den_b
    return [float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))]


def cost_summary(nll_c: np.ndarray, nll_i: np.ndarray, by: np.ndarray, idx: np.ndarray) -> dict:
    """Cost = bpb(condition) - bpb(intact), pooled over bytes, overall and per position bin, with the paired document
    bootstrap CI (idx = the resamples)."""
    d = (nll_c - nll_i) / LN2                       # [docs, bins] bits
    num, den = d.sum(1), by.sum(1)
    cost = float(num.sum() / den.sum())
    ci = _ci(num[idx].sum(1), den[idx].sum(1))
    bins = {}
    for k, lab in enumerate(BIN_LABELS):
        if by[:, k].sum() == 0:
            continue
        bins[lab] = {"cost": float(d[:, k].sum() / by[:, k].sum()),
                     "ci95": _ci(d[idx, k].sum(1), by[idx, k].sum(1)), "bytes": int(by[:, k].sum())}
    return {"bpb": float(nll_c.sum() / LN2 / den.sum()), "cost": cost, "ci95": ci,
            "ci_halfwidth": (ci[1] - ci[0]) / 2, "bins": bins}


def intact_summary(nll_i: np.ndarray, by: np.ndarray) -> dict:
    return {"bpb": float(nll_i.sum() / LN2 / by.sum()), "bytes": int(by.sum()),
            "bins": {lab: {"bpb": float(nll_i[:, k].sum() / LN2 / by[:, k].sum()), "bytes": int(by[:, k].sum())}
                     for k, lab in enumerate(BIN_LABELS) if by[:, k].sum() > 0}}


# ===================================================================================== readout rules (amendment)
def c1_readout(costs: dict, arm: str = H4, seeds=SEEDS, layers=FREED_LAYERS, sets=SETS) -> dict:
    """costs[model][set][layer] = layer-level cost. "freed": at >= 2 of the layers the arm's cost is below the minimum
    of the seeds' costs on both sets; "not freed": at all the layers the arm's cost lies within the seeds' [min, max]
    (inclusive) on both sets; "mixed": anything else; "pending" while an input is missing."""
    missing = [f"{m} {s} L{L}" for m in (arm,) + tuple(seeds) for s in sets for L in layers
               if costs.get(m, {}).get(s, {}).get(L) is None]
    if missing:
        return {"verdict": "pending", "missing": missing}
    per_layer = {}
    for L in layers:
        row = {}
        for s in sets:
            sc = [costs[m][s][L] for m in seeds]
            a, lo, hi = costs[arm][s][L], min(sc), max(sc)
            row[s] = {"arm": a, "min": lo, "max": hi, "below_min": a < lo, "within": lo <= a <= hi}
        row["below_min_both"] = all(row[s]["below_min"] for s in sets)
        row["within_both"] = all(row[s]["within"] for s in sets)
        per_layer[L] = row
    n_below = sum(r["below_min_both"] for r in per_layer.values())
    if n_below >= 2:
        verdict = "freed"
    elif all(r["within_both"] for r in per_layer.values()):
        verdict = "not freed"
    else:
        verdict = "mixed"
    return {"verdict": verdict, "n_layers_below_min_both": n_below, "layers": per_layer, "missing": []}


def averaging_share(sub_costs: dict, abl_cost: float) -> dict:
    """sub_costs {variant: cost} -> the best (lowest-cost) variant and the averaging share 1 - best / ablation cost;
    a share from an ablation cost < 0.001 bpb is marked unstable (it still counts)."""
    best = min(sub_costs, key=lambda v: sub_costs[v])
    b = sub_costs[best]
    share = 1.0 - b / abl_cost if abl_cost != 0 else float("nan")
    return {"best_variant": best, "best_cost": b, "ablation_cost": abl_cost, "share": share,
            "unstable": bool(abl_cost < UNSTABLE_ABLATION)}


def c2_readout(shares: dict, layers, models=C2_RULE_MODELS, sets=SETS) -> dict:
    """shares[model][set][layer] = averaging_share(...) dict. "Averaging layer": share >= 0.75 for s0_2.5B_d and
    s0_10B_d on both sets (unstable shares count); None (pending) while one of the four is missing."""
    per_layer, avg_layers, pending = {}, [], []
    for L in layers:
        got = [shares.get(m, {}).get(s, {}).get(L) for m in models for s in sets]
        if any(g is None for g in got):
            per_layer[L] = {"averaging": None}
            pending.append(L)
            continue
        ok = all(g["share"] >= SHARE_MIN for g in got)  # NaN (ablation cost exactly 0) fails
        per_layer[L] = {"averaging": bool(ok), "any_unstable": any(g["unstable"] for g in got)}
        if ok:
            avg_layers.append(L)
    return {"layers": per_layer, "averaging_layers": avg_layers, "pending_layers": pending}


# ===================================================================================== stage outputs
def stage_output(stage: str, model_id: str, conds: list, per_set: dict) -> tuple[dict, dict]:
    """(JSON dict, npz arrays) of one stage from evaluate_set's results per set."""
    res, arrays = {"sets": {}, "layers": {}}, {}
    head = stage == "c1_heads"
    for s, r in per_set.items():
        nd = r["n_head_docs"] if head else r["n_docs"]
        by, ni = r["bytes"][:nd], r["nll"]["intact"][:nd]
        idx = boot_index(nd, s)
        conds_out = {c.name: {"layer": c.layer, "kind": c.kind, "head": c.head,
                              "variant": None if c.kind != "sub" else
                              ("uniform" if c.half_life is None else f"ema{int(c.half_life)}"),
                              **cost_summary(r["nll"][c.name], ni, by, idx)} for c in conds}
        res["sets"][s] = {"n_docs": nd, "doc_index": r["doc_index"][:nd].tolist(),
                          "targets": int(r["targets"][:nd].sum()), "intact": intact_summary(ni, by),
                          "conditions": conds_out,
                          "reference": {"docs": list(r["ref_range"]), "positions": r["ref_tokens"],
                                        "mean_norm": {str(L): m.norm(dim=-1).tolist() for L, m in r["means"].items()}},
                          "seconds": r["seconds"]}
        arrays[f"{s}__doc_index"] = r["doc_index"][:nd]
        arrays[f"{s}__bytes"] = by
        arrays[f"{s}__intact"] = ni
        for c in conds:
            arrays[f"{s}__{c.name}"] = r["nll"][c.name]
        arrays[f"{s}__ref_mean"] = np.stack([r["means"][L].float().numpy() for L in sorted(r["means"])])
    # per-layer tables
    for s in per_set:
        co = res["sets"][s]["conditions"]
        tab = {}
        for c in conds:
            row = tab.setdefault(str(c.layer), {})
            if c.kind == "abl_layer":
                row["ablation"] = co[c.name]["cost"]
            elif c.kind == "abl_head":
                row.setdefault("heads_by_index", {})[c.head] = co[c.name]["cost"]
            elif c.kind == "sub":
                row.setdefault("substitution", {})[co[c.name]["variant"]] = co[c.name]["cost"]
            elif c.kind == "identity":
                row["check_identity"] = co[c.name]["cost"]
        for L, row in tab.items():
            if "heads_by_index" in row:
                hb = row.pop("heads_by_index")
                row["heads"] = [hb[h] for h in sorted(hb)]
                row["heads_sorted"] = sorted(row["heads"])
                row["heads_sum"] = float(sum(row["heads"]))
            if "substitution" in row and "ablation" in row:
                row["share"] = averaging_share(row["substitution"], row["ablation"])
            elif "substitution" in row:
                best = min(row["substitution"], key=row["substitution"].get)
                row["best_variant"], row["best_cost"] = best, row["substitution"][best]
        res["layers"][s] = tab
    return res, arrays


# ===================================================================================== CLI
def load_sets(cfg: dict, n_docs: int, ref: tuple, max_len: int) -> dict:
    vd = cfg["data"]["val_dir"]
    out = {}
    for s in SETS:
        docs, ids = first_windows(vd, s, 0, n_docs, max_len)
        rdocs, rids = first_windows(vd, s, ref[0], ref[1], max_len)
        assert len(docs) == n_docs and len(rdocs) == ref[1] - ref[0], (s, len(docs), len(rdocs))
        out[s] = (docs, ids, rdocs, rids)
    return out


def run(model_id: str, stages: list, n_docs: int = N_DOCS, n_head_docs: int = N_HEAD_DOCS, ref=REF_DOCS,
        max_len: int = MAX_LEN, batch_tokens: int = 32768, call_tokens: int = 65536, out_root: Path = ROOT,
        model=None, sets: dict | None = None, tb: np.ndarray | None = None) -> list:
    """Runs the requested stages (those without output) in one process -> the paths written. model / sets / tb are
    loaded from configs/e1.yaml, the validation data and the tokenizer unless given (tests)."""
    from tcelm.analysis.a_track import peak_memory
    from tcelm.utils import atomic_write_json, env_fingerprint

    out_dir = Path(out_root) / model_id
    todo = [s for s in stages if not (out_dir / f"{s}.json").exists()]
    for s in stages:
        if s not in todo:
            print(f"skip {s} {model_id}: {out_dir / f'{s}.json'} exists", flush=True)
    if not todo:
        return []
    t0 = time.time()
    if model is None or sets is None:
        from tcelm.analysis import extract as X
        from tcelm.utils import limit_gpu_memory

        cfg = X.load_cfg()
        if model_id not in cfg["models"]:
            raise SystemExit(f"unknown model id {model_id} (configs/e1.yaml models:)")
        limit_gpu_memory()
        sets = sets or load_sets(cfg, n_docs, ref, max_len)
        model = model or X.load_model(cfg, model_id)
    if tb is None:
        from tcelm.analysis.doc_bpb import tok_bytes

        tb = tok_bytes()
    t_load = time.time() - t0
    layers = attn_layers(model)
    H = model.layers[layers[0] - 1].self_attn.H
    stage_conds = {s: stage_conditions(s, model_id, layers, H) for s in todo}
    conds = list({c.name: c for s in todo for c in stage_conds[s]}.values())
    nh = n_head_docs if "c1_heads" in todo else 0
    print(f"[capacity] {model_id}: stages {todo}, {len(conds)} conditions, {n_docs} documents per set "
          f"(head level {min(nh, n_docs)}), load {t_load:.0f} s", flush=True)
    per_set = {}
    for s, (docs, ids, rdocs, rids) in sets.items():
        r = evaluate_set(model, docs, rdocs, conds, nh, batch_tokens, call_tokens, tb, tag=f"{model_id} {s}")
        r["doc_index"], r["ref_range"] = np.asarray(ids), (int(rids[0]), int(rids[-1]) + 1)
        r["targets"] = np.array([len(d) - 1 for d in docs])
        per_set[s] = r
        print(f"[capacity] {model_id} {s}: intact bpb "
              f"{r['nll']['intact'].sum() / LN2 / r['bytes'].sum():.5f}, {r['tokens']} tokens, {r['seconds']}", flush=True)
    written = []
    spec = {"n_docs": n_docs, "n_head_docs": min(n_head_docs, n_docs), "max_len": max_len, "ref_docs": list(ref),
            "batch_tokens": batch_tokens, "call_tokens": call_tokens, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
            "variants": {v: hl for v, hl in VARIANTS}, "attn_layers": layers, "sets": list(per_set),
            "bins": BIN_LABELS, "prereg": "docs/prereg/A_track.md, amendment 2026-12-05 20:51 (C-1, C-2)"}
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in todo:
        res, arrays = stage_output(s, model_id, stage_conds[s], per_set)
        np.savez(out_dir / f"{s}_per_doc.npz", **arrays)
        res = {"model": model_id, "stage": s, "spec": spec, **res, "per_doc_file": f"{s}_per_doc.npz",
               "process": {"stages": todo, "seconds": round(time.time() - t0, 1), "load_seconds": round(t_load, 1)},
               "memory": peak_memory(), "provenance": env_fingerprint()}
        atomic_write_json(out_dir / f"{s}.json", res)
        written.append(out_dir / f"{s}.json")
        print(f"done {s} {model_id} ({res['process']['seconds']} s, {res['memory']})", flush=True)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("stages", help="comma-separated: " + ", ".join(STAGES))
    p.add_argument("model")
    p.add_argument("--docs", type=int, default=N_DOCS)
    p.add_argument("--head-docs", type=int, default=N_HEAD_DOCS)
    p.add_argument("--ref", type=int, nargs=2, default=list(REF_DOCS))
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--batch-tokens", type=int, default=32768)
    p.add_argument("--call-tokens", type=int, default=65536)
    p.add_argument("--out", default=str(ROOT))
    a = p.parse_args(argv)
    stages = a.stages.split(",")
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stage(s) {bad}; stages: {STAGES}")
    run(a.model, stages, a.docs, a.head_docs, tuple(a.ref), a.max_len, a.batch_tokens, a.call_tokens, Path(a.out))


if __name__ == "__main__":
    main(sys.argv[1:])
