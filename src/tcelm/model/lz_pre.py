"""Track 3B (LZ-Pre): Strictly Causal Prefix-Consistent Local Macro Compression + INT-Style HashMeanEPHN.

Locked from Phase 0 P0.6 (n4_c2_M512: n_max=4, c_min=2, cap_M=512; 100% prefix-consistent, 0% avalanche).

Causality & Exact UTF-8 bpb Design (M4, M10):
  - Each document segment x[s:e] is encoded left-to-right into lossless macros m_0..m_{J-1} using
    ONLY n-grams (2 <= n <= n_max) whose prior occurrences completed STRICTLY BEFORE the current cursor
    with count >= c_min (LRU-bounded to cap_M).
  - At macro step j (predicting m_{j+1} from backbone hidden state h_j which saw ONLY m_0..m_j = x_{<a_{j+1}}):
      * Active causal local dictionary D_{a_{j+1}} consists of promoted macros u with birth[u] <= j+1 < evict[u].
      * Every promoted macro u = (u_1..u_k) has a tied input/output embedding f_phi(u) produced by HashMeanEPHN,
        anchored on Mean(embed_tokens(u_1..u_k)) + zero-init hash-embedding SwiGLU residual (INT Appendix F).
      * Output probability P(m_{j+1} | m_{<=j}) is an exact normalized softmax over the disjoint union
        V_base U D_{a_{j+1}}, computed without materializing [J, V_base] via chunked base logsumexp + exact logaddexp.
  - Because the encoding x -> (m_0..m_{J-1}) is lossless & injective and every step is a normalized probability
    over V_base U D_{a_{j+1}}, -sum_j log2 P(m_j | m_{<j}) / UTF8_bytes(x) is an exact valid lossless UTF-8 bpb
    with ZERO future leakage (mutating any token at >= a_j leaves all logits/NLLs before a_j bit-exact 0.0).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcelm.config import ModelConfig
from tcelm.model.loss import IGNORE, _mm_f32

_SHIFT = 20  # supports base vocabularies up to 1,048,575


def _det_u01(seed: int, idx: int) -> float:
    """Deterministic uniform [0, 1) hash from (seed, idx) for reproducible per-doc p_local sampling."""
    x = ((int(seed) * 0x9E3779B97F4A7C15) ^ (int(idx) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x = x ^ (x >> 31)
    return (x & 0xFFFFFFFF) / 4294967296.0


def fast_causal_lz_encode(
    tokens: list[int],
    n_max: int = 4,
    c_min: int = 2,
    cap_M: int = 512,
) -> tuple[list[int], list[int], list[int], list[tuple[int, ...]], list[int], list[int]]:
    """Bit-exact integer-packed equivalent of P0.6 `causal_lz_encode`.

    Returns:
      macros_start: base start index a_j for each emitted macro j = 0..J-1
      macros_len:   span length k_j in 1..n_max for each emitted macro j
      macros_loc:   -1 for base singleton, else unique local macro id u in 0..U-1
      uniq_tokens:  list of length-k tuples (k >= 2) for each promoted macro u in 0..U-1
      uniq_birth:   first target macro step t_step (= j + 1) where macro u is active in D
      uniq_evict:   first target macro step t_step (= j + 1) where macro u is evicted (or L + 1)
    """
    L = len(tokens)
    counts: dict[int, int] = {}
    active: OrderedDict[int, int] = OrderedDict()

    macros_start: list[int] = []
    macros_len: list[int] = []
    macros_loc: list[int] = []
    uniq_tokens: list[tuple[int, ...]] = []
    uniq_birth: list[int] = []
    uniq_evict: list[int] = []

    i = 0
    j = 0
    while i < L:
        rem = L - i
        t0 = tokens[i]
        matched_n = 1
        matched_uid = -1
        if rem >= 2 and active:
            raw2 = (t0 << _SHIFT) | tokens[i + 1]
            if rem >= 3 and n_max >= 3:
                raw3 = (raw2 << _SHIFT) | tokens[i + 2]
                if rem >= 4 and n_max >= 4:
                    key4 = (((raw3 << _SHIFT) | tokens[i + 3]) << 3) | 4
                    if key4 in active:
                        matched_n = 4
                        matched_uid = active[key4]
                        active.move_to_end(key4)
                if matched_n == 1:
                    key3 = (raw3 << 3) | 3
                    if key3 in active:
                        matched_n = 3
                        matched_uid = active[key3]
                        active.move_to_end(key3)
            if matched_n == 1:
                key2 = (raw2 << 3) | 2
                if key2 in active:
                    matched_n = 2
                    matched_uid = active[key2]
                    active.move_to_end(key2)

        macros_start.append(i)
        macros_len.append(matched_n)
        macros_loc.append(matched_uid)
        end = i + matched_n
        next_j = j + 1

        # Register n-grams ending at e in [i, end - 1] (strictly < end = a_{j+1})
        for e in range(i, end):
            te = tokens[e]
            if e >= 1:
                r2 = (tokens[e - 1] << _SHIFT) | te
                k2 = (r2 << 3) | 2
                c = counts.get(k2, 0) + 1
                counts[k2] = c
                if c == c_min:
                    if len(active) >= cap_M:
                        _, old_uid = active.popitem(last=False)
                        uniq_evict[old_uid] = next_j
                    uid = len(uniq_tokens)
                    active[k2] = uid
                    uniq_tokens.append((tokens[e - 1], te))
                    uniq_birth.append(next_j)
                    uniq_evict.append(L + 1)
                if e >= 2 and n_max >= 3:
                    r3 = (tokens[e - 2] << (2 * _SHIFT)) | r2
                    k3 = (r3 << 3) | 3
                    c = counts.get(k3, 0) + 1
                    counts[k3] = c
                    if c == c_min:
                        if len(active) >= cap_M:
                            _, old_uid = active.popitem(last=False)
                            uniq_evict[old_uid] = next_j
                        uid = len(uniq_tokens)
                        active[k3] = uid
                        uniq_tokens.append((tokens[e - 2], tokens[e - 1], te))
                        uniq_birth.append(next_j)
                        uniq_evict.append(L + 1)
                    if e >= 3 and n_max >= 4:
                        r4 = (tokens[e - 3] << (3 * _SHIFT)) | r3
                        k4 = (r4 << 3) | 4
                        c = counts.get(k4, 0) + 1
                        counts[k4] = c
                        if c == c_min:
                            if len(active) >= cap_M:
                                _, old_uid = active.popitem(last=False)
                                uniq_evict[old_uid] = next_j
                            uid = len(uniq_tokens)
                            active[k4] = uid
                            uniq_tokens.append((tokens[e - 3], tokens[e - 2], tokens[e - 1], te))
                            uniq_birth.append(next_j)
                            uniq_evict.append(L + 1)
        i = end
        j = next_j

    return macros_start, macros_len, macros_loc, uniq_tokens, uniq_birth, uniq_evict


@dataclass
class LZBatchPlan:
    n_base: int
    n_macros: int
    n_uniq: int
    cu_macros: torch.Tensor            # int32 [S+1]
    max_macros: int
    macro_pos_ids: torch.Tensor        # int64 [J] token-scale end position a_j + k_j - 1
    in_base_id: torch.Tensor           # int64 [J]
    in_loc_uid: torch.Tensor           # int64 [J] (-1 for base, 0..U-1 for local macro)
    uniq_pad: torch.Tensor             # int64 [U, n_max]
    uniq_lens: torch.Tensor            # int64 [U]
    # Per-segment metadata for local dictionary softmax: (j_start, j_end, u_start, u_end)
    seg_slices: list[tuple[int, int, int, int]]
    uniq_birth: torch.Tensor           # int32 [U] segment-local birth target step
    uniq_evict: torch.Tensor           # int32 [U] segment-local evict target step
    # Targets at each backbone position j = 0..J-1 (predicting step j+1)
    tgt_valid: torch.Tensor            # bool  [J]
    tgt_is_loc: torch.Tensor           # bool  [J]
    tgt_base_id: torch.Tensor          # int64 [J]
    tgt_loc_local: torch.Tensor        # int64 [J] segment-local index in 0..U_s-1
    tgt_base_start: torch.Tensor       # int64 [J] index in original `labels` array for first token of target span
    tgt_base_len: torch.Tensor         # int64 [J] number of base tokens covered by target (1..n_max)
    n_valid_base: int


class _ChunkedBaseLogSumExpAndTarget(torch.autograd.Function):
    """Exact chunked (lse_base, tgt_base) over [J, V_base] without materializing [J, V_base]."""

    @staticmethod
    def forward(ctx, h, weight, bias, base_tgt, chunk: int, compute_dtype, w_lp=None):
        j_tot = h.shape[0]
        w = w_lp if (w_lp is not None and w_lp.dtype == compute_dtype) else weight.to(compute_dtype)
        lse = torch.empty(j_tot, dtype=torch.float32, device=h.device)
        tgt = torch.empty(j_tot, dtype=torch.float32, device=h.device)
        safe_tgt = base_tgt.clamp(min=0)
        for s in range(0, j_tot, chunk):
            e = min(s + chunk, j_tot)
            hc = h[s:e].to(compute_dtype)
            logits = _mm_f32(hc, w.t())
            if bias is not None:
                logits += bias.float()
            lse[s:e] = torch.logsumexp(logits, dim=-1)
            tgt[s:e] = logits.gather(1, safe_tgt[s:e, None])[:, 0]
            del logits
        ctx.save_for_backward(h, weight, bias, safe_tgt, lse, w_lp)
        ctx.chunk = int(chunk)
        ctx.compute_dtype = compute_dtype
        return lse, tgt

    @staticmethod
    def backward(ctx, g_lse, g_tgt):
        h, weight, bias, safe_tgt, lse, w_lp = ctx.saved_tensors
        chunk = ctx.chunk
        compute_dtype = ctx.compute_dtype
        j_tot = h.shape[0]
        w = w_lp if (w_lp is not None and w_lp.dtype == compute_dtype) else weight.to(compute_dtype)

        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.needs_input_grad[2] and (bias is not None)
        grad_h = torch.empty_like(h) if need_h else None
        grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=h.device) if need_w else None
        grad_b = torch.zeros(weight.shape[0], dtype=torch.float32, device=h.device) if need_b else None

        for s in range(0, j_tot, chunk):
            e = min(s + chunk, j_tot)
            hc = h[s:e].to(compute_dtype)
            logits = _mm_f32(hc, w.t())
            if bias is not None:
                logits += bias.float()
            p = torch.exp(logits - lse[s:e, None]) * g_lse[s:e].float()[:, None]
            del logits
            p.scatter_add_(1, safe_tgt[s:e, None], g_tgt[s:e].float()[:, None])
            if need_b:
                grad_b += p.sum(0)
            dl = p.to(compute_dtype)
            del p
            if need_h:
                grad_h[s:e] = (dl @ w).to(h.dtype)
            if need_w:
                grad_w += _mm_f32(dl.t(), hc)
            del dl

        return (
            grad_h,
            grad_w.to(weight.dtype) if need_w else None,
            grad_b.to(bias.dtype) if need_b else None,
            None,
            None,
            None,
            None,
        )


class HashMeanEPHN(nn.Module):
    """INT-style Embedding Prediction Hypernetwork (Minixhofer et al. 2026 Appendix F):
    Anchors macro embedding on Mean(embed_tokens(u_1..u_k)) + zero-init hash-embedding SwiGLU residual.
    """

    # Distinct large odd 63-bit primes for multi-hash prefix mixing
    _PRIMES = (
        (6364136223846793005, 1442695040888963407, 2862933555777941757, 3037000493, 7046029254386353131),
        (2685821657736338717, 7664345821815920749, 1181783497276652981, 4294967291, 9182736455647382917),
        (5608710903289171653, 3935559000370003845, 6840044001122334455, 2147483647, 1315423911223344557),
        (8380416470237516213, 1984913174455667789, 4444444444444444447, 1000000007, 5555555555555555559),
    )

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        from tcelm.model.model import Linear

        lc = cfg.lz_pre
        self.d_model = cfg.d_model
        self.n_max = int(lc.n_max)
        self.n_hash = int(lc.n_hash)
        self.n_bucket = int(lc.n_bucket)
        self.hash_dim = int(lc.hash_dim)
        assert self.hash_dim % self.n_hash == 0, (self.hash_dim, self.n_hash)
        per_dim = self.hash_dim // self.n_hash
        self.hash_tables = nn.ModuleList([nn.Embedding(self.n_bucket, per_dim) for _ in range(self.n_hash)])
        self.len_emb_dim = 32
        self.len_emb = nn.Embedding(max(1, self.n_max - 1), self.len_emb_dim)
        in_dim = self.d_model + self.hash_dim + self.len_emb_dim
        hid = int(lc.ephn_hidden)
        self.w_g = Linear(in_dim, hid, bias=False)
        self.w_u = Linear(in_dim, hid, bias=False)
        self.w_d = Linear(hid, self.d_model, bias=False)
        self.len_logit_bias = nn.Parameter(torch.zeros(self.n_max + 1))
        self.eps = cfg.norm_eps

    @torch.no_grad()
    def init(self, gen: torch.Generator, std: float):
        for tab in self.hash_tables:
            tab.weight.zero_()
        self.len_emb.weight.zero_()
        self.w_g.weight.copy_(torch.randn(self.w_g.weight.shape, generator=gen) * std)
        self.w_u.weight.copy_(torch.randn(self.w_u.weight.shape, generator=gen) * std)
        self.w_d.weight.zero_()  # exact zero at step 0 -> f_phi(u) == Mean(Emb(u_1..u_k))
        self.len_logit_bias.zero_()

    def _hash_indices(self, uniq_pad: torch.Tensor, uniq_lens: torch.Tensor, hi: int) -> torch.Tensor:
        p = self._PRIMES[hi % len(self._PRIMES)]
        h = uniq_lens * p[0]
        for r in range(self.n_max):
            valid_r = (r < uniq_lens).to(torch.int64)
            term = ((uniq_pad[:, r] + 1) * p[1 + (r % 4)]) * valid_r
            h = h ^ term
        return (h & 0x7FFFFFFFFFFFFFFF) % self.n_bucket

    def forward(self, uniq_pad: torch.Tensor, uniq_lens: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        if uniq_pad.shape[0] == 0:
            return embed_weight.new_zeros((0, self.d_model))
        dev = embed_weight.device
        pos = torch.arange(self.n_max, device=dev)[None, :]
        mask = (pos < uniq_lens[:, None]).to(embed_weight.dtype)
        # Anchor on constituent mean
        const = F.embedding(uniq_pad, embed_weight)  # [U, n_max, d]
        mean_emb = (const * mask[:, :, None]).sum(dim=1) / uniq_lens[:, None].to(embed_weight.dtype)
        # Hash-embedding features
        hs = [tab(self._hash_indices(uniq_pad, uniq_lens, hi)) for hi, tab in enumerate(self.hash_tables)]
        h_feat = torch.cat(hs, dim=-1).to(mean_emb.dtype)
        l_feat = self.len_emb((uniq_lens - 2).clamp(min=0, max=max(0, self.n_max - 2))).to(mean_emb.dtype)
        x_norm = F.rms_norm(mean_emb.float(), (self.d_model,), eps=self.eps).to(mean_emb.dtype)
        # INT Appendix F scale-matching: normalize SwiGLU input & hidden activations and scale the
        # residual by sigma_LM = RMS(embed_weight) with a smooth ±2*sigma_LM bound so tied output
        # logits (h @ uniq_emb^T) stay scale-matched to base logits under high pretraining LRs.
        sigma_lm = embed_weight.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        z_cat = torch.cat([h_feat, x_norm, l_feat], dim=-1)
        z = F.rms_norm(z_cat.float(), (z_cat.shape[-1],), eps=self.eps).to(mean_emb.dtype)
        a = F.silu(self.w_g(z)) * self.w_u(z)
        a = F.rms_norm(a.float(), (a.shape[-1],), eps=self.eps).to(mean_emb.dtype)
        delta = (2.0 * sigma_lm * torch.tanh(self.w_d(a).float() * 0.5)).to(mean_emb.dtype)
        return mean_emb + delta


class LZPreModule(nn.Module):
    """Full Track 3B LZ-Pre wrapper: causal batch compressor + HashMeanEPHN + augmented softmax loss."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        lc = cfg.lz_pre
        self.n_max = int(lc.n_max)
        self.c_min = int(lc.c_min)
        self.cap_M = int(lc.cap_M)
        self.d_model = cfg.d_model
        self.ephn = HashMeanEPHN(cfg)

    @torch.no_grad()
    def init(self, gen: torch.Generator, std: float):
        self.ephn.init(gen, std)

    def encode_batch(
        self,
        input_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        labels: torch.Tensor | None = None,
        p_local: float = 1.0,
        seed: int = 0,
    ) -> LZBatchPlan:
        dev = input_ids.device
        ids_list = input_ids.detach().cpu().tolist()
        cu_list = cu_seqlens.detach().cpu().tolist()
        lab_list = labels.detach().cpu().tolist() if labels is not None else None
        n_base = len(ids_list)

        cu_macros = [0]
        macro_pos_ids: list[int] = []
        in_base_id: list[int] = []
        in_loc_uid: list[int] = []
        uniq_rows: list[list[int]] = []
        uniq_lens: list[int] = []
        uniq_birth: list[int] = []
        uniq_evict: list[int] = []
        seg_slices: list[tuple[int, int, int, int]] = []

        tgt_valid: list[bool] = []
        tgt_is_loc: list[bool] = []
        tgt_base_id: list[int] = []
        tgt_loc_local: list[int] = []
        tgt_base_start: list[int] = []
        tgt_base_len: list[int] = []
        n_valid_base = 0

        j_off = 0
        u_off = 0
        n_max = self.n_max
        min_len_compress = 2 * self.c_min

        for seg_idx, (s, e) in enumerate(zip(cu_list[:-1], cu_list[1:])):
            L = e - s
            if L <= 0:
                continue
            seg_toks = ids_list[s:e]
            do_comp = (L >= min_len_compress) and (
                p_local >= 1.0 or (p_local > 0.0 and _det_u01(seed, seg_idx) < p_local)
            )
            if do_comp:
                ms, ml, mloc, ut, ub, ue = fast_causal_lz_encode(seg_toks, n_max, self.c_min, self.cap_M)
            else:
                ms = list(range(L))
                ml = [1] * L
                mloc = [-1] * L
                ut, ub, ue = [], [], []

            J_s = len(ms)
            U_s = len(ut)
            seg_slices.append((j_off, j_off + J_s, u_off, u_off + U_s))

            for tup, b_step, e_step in zip(ut, ub, ue):
                row = list(tup) + [0] * (n_max - len(tup))
                uniq_rows.append(row)
                uniq_lens.append(len(tup))
                uniq_birth.append(b_step)
                uniq_evict.append(e_step)

            for j in range(J_s):
                a_j = ms[j]
                k_j = ml[j]
                loc_j = mloc[j]
                macro_pos_ids.append(a_j + k_j - 1)
                if loc_j < 0:
                    in_base_id.append(seg_toks[a_j])
                    in_loc_uid.append(-1)
                else:
                    in_base_id.append(0)
                    in_loc_uid.append(u_off + loc_j)

                # Target predicted by backbone position j -> next macro j+1 (or labels[e-1] at j == J_s - 1)
                if j < J_s - 1:
                    a_nxt = ms[j + 1]
                    k_nxt = ml[j + 1]
                    loc_nxt = mloc[j + 1]
                    if lab_list is None:
                        ok = True
                    else:
                        # Inside a segment, labels[s + a_nxt - 1 .. s + a_nxt + k_nxt - 2] are the k_nxt targets
                        ok = all(lab_list[s + a_nxt - 1 + r] != IGNORE for r in range(k_nxt))
                    tgt_valid.append(ok)
                    tgt_base_start.append(s + a_nxt - 1)
                    tgt_base_len.append(k_nxt)
                    if ok:
                        n_valid_base += k_nxt
                    if loc_nxt >= 0:
                        tgt_is_loc.append(True)
                        tgt_base_id.append(0)
                        tgt_loc_local.append(loc_nxt)
                    else:
                        tgt_is_loc.append(False)
                        tgt_base_id.append(seg_toks[a_nxt])
                        tgt_loc_local.append(0)
                else:
                    ok = (lab_list is not None) and (lab_list[e - 1] != IGNORE)
                    tgt_valid.append(ok)
                    tgt_is_loc.append(False)
                    tgt_base_id.append(int(lab_list[e - 1]) if ok else 0)
                    tgt_loc_local.append(0)
                    tgt_base_start.append(e - 1)
                    tgt_base_len.append(1)
                    if ok:
                        n_valid_base += 1

            j_off += J_s
            u_off += U_s
            cu_macros.append(j_off)

        max_macros = max((b - a for a, b in zip(cu_macros[:-1], cu_macros[1:])), default=0)
        uniq_pad_t = (
            torch.tensor(uniq_rows, dtype=torch.long, device=dev)
            if u_off > 0
            else torch.zeros((0, n_max), dtype=torch.long, device=dev)
        )
        return LZBatchPlan(
            n_base=n_base,
            n_macros=j_off,
            n_uniq=u_off,
            cu_macros=torch.tensor(cu_macros, dtype=torch.int32, device=dev),
            max_macros=max_macros,
            macro_pos_ids=torch.tensor(macro_pos_ids, dtype=torch.long, device=dev),
            in_base_id=torch.tensor(in_base_id, dtype=torch.long, device=dev),
            in_loc_uid=torch.tensor(in_loc_uid, dtype=torch.long, device=dev),
            uniq_pad=uniq_pad_t,
            uniq_lens=torch.tensor(uniq_lens, dtype=torch.long, device=dev),
            seg_slices=seg_slices,
            uniq_birth=torch.tensor(uniq_birth, dtype=torch.int32, device=dev),
            uniq_evict=torch.tensor(uniq_evict, dtype=torch.int32, device=dev),
            tgt_valid=torch.tensor(tgt_valid, dtype=torch.bool, device=dev),
            tgt_is_loc=torch.tensor(tgt_is_loc, dtype=torch.bool, device=dev),
            tgt_base_id=torch.tensor(tgt_base_id, dtype=torch.long, device=dev),
            tgt_loc_local=torch.tensor(tgt_loc_local, dtype=torch.long, device=dev),
            tgt_base_start=torch.tensor(tgt_base_start, dtype=torch.long, device=dev),
            tgt_base_len=torch.tensor(tgt_base_len, dtype=torch.long, device=dev),
            n_valid_base=n_valid_base,
        )

    def embed_inputs(self, plan: LZBatchPlan, embed_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute unique local macro embeddings and assemble macro input tensor [J, d]."""
        uniq_emb = self.ephn(plan.uniq_pad, plan.uniq_lens, embed_weight)
        base_emb = F.embedding(plan.in_base_id, embed_weight)
        if plan.n_uniq == 0:
            return base_emb, uniq_emb
        is_loc = plan.in_loc_uid >= 0
        if not is_loc.any():
            return base_emb, uniq_emb
        loc_emb = uniq_emb[plan.in_loc_uid.clamp(min=0)].to(base_emb.dtype)
        x = torch.where(is_loc[:, None], loc_emb, base_emb)
        return x, uniq_emb

    def _local_lse_and_target(
        self,
        h: torch.Tensor,
        uniq_emb: torch.Tensor,
        plan: LZBatchPlan,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly causal local-dictionary (lse_loc, tgt_loc) for every macro step j in fp32."""
        dev = h.device
        j_tot = plan.n_macros
        lse_parts: list[torch.Tensor] = []
        tgt_parts: list[torch.Tensor] = []
        len_bias = self.ephn.len_logit_bias.float()

        with torch.amp.autocast(dev.type, enabled=False):
            h_f = h.float()
            u_f = uniq_emb.float()
            for j0, j1, u0, u1 in plan.seg_slices:
                j_s = j1 - j0
                u_s = u1 - u0
                if u_s == 0:
                    lse_parts.append(torch.full((j_s,), float("-inf"), dtype=torch.float32, device=dev))
                    tgt_parts.append(torch.zeros((j_s,), dtype=torch.float32, device=dev))
                    continue
                hs = h_f[j0:j1]                    # [J_s, d]
                ws = u_f[u0:u1]                    # [U_s, d]
                lb = len_bias[plan.uniq_lens[u0:u1]]  # [U_s]
                loc_logits = hs @ ws.t() + lb[None, :]  # [J_s, U_s]
                # Target step predicted by backbone position r (0..J_s-1) is t_step = r + 1
                t_step = torch.arange(1, j_s + 1, dtype=torch.int32, device=dev)[:, None]  # [J_s, 1]
                active = (plan.uniq_birth[u0:u1][None, :] <= t_step) & (t_step < plan.uniq_evict[u0:u1][None, :])
                masked = loc_logits.masked_fill(~active, float("-inf"))
                lse_s = torch.logsumexp(masked, dim=-1)  # -inf when no macros active yet
                loc_idx = plan.tgt_loc_local[j0:j1]
                tgt_s = loc_logits.gather(1, loc_idx[:, None])[:, 0]
                lse_parts.append(lse_s)
                tgt_parts.append(tgt_s)

        if not lse_parts:
            empty = torch.zeros((0,), dtype=torch.float32, device=dev)
            return empty, empty
        return torch.cat(lse_parts, dim=0), torch.cat(tgt_parts, dim=0)

    def compute_loss(
        self,
        h: torch.Tensor,
        output_weight: torch.Tensor,
        bias: torch.Tensor | None,
        uniq_emb: torch.Tensor,
        plan: LZBatchPlan,
        z_coef: float = 0.0,
        ce_chunk: int = 8192,
        w_lp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact per-base-token (loss, ce, z, per_macro_nll) over V_base U D_{a_{j+1}}."""
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if (torch.is_autocast_enabled("cuda") and h.is_cuda)
            else h.dtype
        )
        lse_base, tgt_base = _ChunkedBaseLogSumExpAndTarget.apply(
            h, output_weight, bias, plan.tgt_base_id, int(ce_chunk), compute_dtype,
            w_lp.detach() if w_lp is not None else None,
        )
        lse_loc, tgt_loc = self._local_lse_and_target(h, uniq_emb, plan)
        lse_total = torch.logaddexp(lse_base, lse_loc)
        tgt_total = torch.where(plan.tgt_is_loc, tgt_loc, tgt_base)
        nll = lse_total - tgt_total
        valid_f = plan.tgt_valid.float()
        denom = max(plan.n_valid_base, 1)
        ce = (nll * valid_f).sum() / denom
        z = (lse_total.square() * valid_f).sum() / denom
        loss = ce + float(z_coef) * z
        return loss, ce.detach(), z.detach(), nll.detach()

    @torch.no_grad()
    def map_macro_nll_to_base(self, nll_macro: torch.Tensor, plan: LZBatchPlan) -> torch.Tensor:
        """Map exact macro NLL onto base-token label slots [n_base], preserving exact total NLL sum."""
        out = torch.zeros(plan.n_base, dtype=torch.float32, device=nll_macro.device)
        valid_idx = plan.tgt_valid.nonzero().squeeze(1)
        if valid_idx.numel() == 0:
            return out
        starts = plan.tgt_base_start[valid_idx]
        lens = plan.tgt_base_len[valid_idx]
        vals = nll_macro[valid_idx]
        # Vectorized uniform distribution across span length k in {1..n_max}
        for k in range(1, self.n_max + 1):
            mk = lens == k
            if not mk.any():
                continue
            st_k = starts[mk]
            v_k = vals[mk] / float(k)
            for r in range(k):
                out[st_k + r] = v_k
        return out
