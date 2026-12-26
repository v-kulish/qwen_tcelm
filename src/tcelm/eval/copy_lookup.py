"""Unified Phase 1 Copy-vs-Non-Copy & Synthetic KV-Lookup Recall Evaluation Harness (M1, M4, M6).

Works seamlessly across ALL model families (B0, B1, B2, S2/StageAdapter, TC-H1/H2/H3, TC-C1, LZ-Pre):
  1. Copy-vs-non-copy exact UTF-8 bpb on per-document windows (`val_fwe`, `val_web_raw`, etc.),
     partitioning every target token into disjoint strata:
       - copy_long:  exact 4-gram repeat within the same doc whose most recent prior match is at dist > 128
       - copy_short: exact 4-gram repeat within the same doc whose most recent prior match is at dist <= 128
       - noncopy:    all other target tokens (t >= 1)
       - all:        exact union (matches `docval --exact-bytes`!)
  2. Synthetic 1k and 4k Key-Value lookup recall:
       - Exact target-value NLL / UTF-8 bpb (teacher-forced) AND greedy exact-match accuracy
         (autoregressive, supporting multi-token macro emission for LZ-Pre).
  3. 3-Budget accounting & optional GPU steady-state 4k prefill latency benchmark.

Usage:
  python -m tcelm.eval.copy_lookup --ckpt runs/<run>/exports/<exp> --out reports/eval/<name>_copylookup.json \
      [--sets val_fwe val_web_raw] [--max-docs 500] [--kv-prompts 64] [--bench-latency]
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.data.loader import ValStream
from tcelm.eval.run import _doc_windows, load_model
from tcelm.hooks.flops import accounting_report, kv_state_bytes
from tcelm.model.loss import IGNORE
from tcelm.model.model import set_compile
from tcelm.utils import atomic_write_json

LN2 = math.log(2.0)


def classify_copy_strata(tokens: np.ndarray | list[int], ngram: int = 4, long_dist: int = 128) -> np.ndarray:
    """Classify every target position t in [1..L-1] (predicting tokens[t] from tokens[:t]) into:
      0 = noncopy, 1 = copy_short (dist <= long_dist), 2 = copy_long (dist > long_dist).
    Returns int8 array of length L - 1 aligned with labels = tokens[1:] (index r = t - 1).
    """
    seq = [int(x) for x in tokens]
    L = len(seq)
    if L <= 1:
        return np.zeros((0,), dtype=np.int8)
    out = np.zeros(L - 1, dtype=np.int8)
    last_pos: dict[tuple[int, ...], int] = {}
    for t in range(ngram - 1, L):
        key = tuple(seq[t - ngram + 1 : t + 1])
        prev = last_pos.get(key)
        if prev is not None:
            dist = t - prev
            out[t - 1] = 2 if dist > long_dist else 1
        last_pos[key] = t
    return out


def _exact_token_bytes_for_cfg(cfg) -> np.ndarray:
    if cfg.data.tokenizer:
        from tcelm.eval.run import load_tokenizer, token_bytes

        tok = load_tokenizer(cfg.data.tokenizer, cfg.data.tokenizer_loader)
        return token_bytes(cfg.data.tokenizer, tok)
    from tcelm.tokenizer import SmolLM2Tokenizer

    return SmolLM2Tokenizer().token_bytes(legacy=False)


@torch.no_grad()
def eval_copy_strata(
    model,
    vs: ValStream,
    tok_bytes: np.ndarray,
    device: torch.device,
    seq_len: int = 4096,
    max_docs: int = 0,
    batch_tokens: int = 16384,
    long_dist: int = 128,
) -> dict:
    """Score exact UTF-8 bpb stratified into all / copy_long / copy_short / noncopy."""
    wins = list(_doc_windows(vs, seq_len, max_docs))
    # Accumulators: [nll_sum, tok_count, byte_count] for strata 0=noncopy, 1=copy_short, 2=copy_long
    acc = {0: [0.0, 0, 0], 1: [0.0, 0, 0], 2: [0.0, 0, 0]}
    lz_base_tot = 0
    lz_macro_tot = 0

    i = 0
    while i < len(wins):
        batch, ntok = [], 0
        while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= batch_tokens:
            batch.append(wins[i])
            ntok += wins[i][2] - wins[i][1]
            i += 1
        if not batch:
            batch = [wins[i]]
            i += 1

        seg_arrs = [vs.read(s, e - s).astype(np.int64) for _, s, e in batch]
        ids = np.concatenate(seg_arrs)
        lens = [len(a) for a in seg_arrs]
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
        lab = np.concatenate([np.append(a[1:], IGNORE) for a in seg_arrs])
        strata = np.concatenate([np.append(classify_copy_strata(a, ngram=4, long_dist=long_dist), -1) for a in seg_arrs])

        ids_t = torch.from_numpy(ids).to(device)
        lab_t = torch.from_numpy(lab).to(device)

        if model.cfg.lz_pre.enabled:
            lz_plan = model.lz_pre.encode_batch(ids_t, cu, lab_t, p_local=1.0, seed=0)
            lz_base_tot += lz_plan.n_base
            lz_macro_tot += lz_plan.n_macros

        use_amp = device.type == "cuda"
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            nll_t, _, _ = model.token_nll(ids_t, cu, lab_t)
        nll = nll_t.float().cpu().numpy()

        valid = lab != IGNORE
        for code in (0, 1, 2):
            m = valid & (strata == code)
            if m.any():
                acc[code][0] += float(nll[m].astype(np.float64).sum())
                acc[code][1] += int(m.sum())
                acc[code][2] += int(tok_bytes[lab[m]].sum())

    def fmt(nll_s: float, n_t: int, n_b: int) -> dict:
        return {
            "loss": nll_s / max(1, n_t),
            "bpb": nll_s / LN2 / max(1, n_b),
            "tokens": int(n_t),
            "bytes": int(n_b),
        }

    tot_nll = sum(v[0] for v in acc.values())
    tot_tok = sum(v[1] for v in acc.values())
    tot_byt = sum(v[2] for v in acc.values())
    res = {
        "all": fmt(tot_nll, tot_tok, tot_byt),
        "copy_long": fmt(*acc[2]),
        "copy_short": fmt(*acc[1]),
        "noncopy": fmt(*acc[0]),
        "copy_long_frac": acc[2][1] / max(1, tot_tok),
        "copy_short_frac": acc[1][1] / max(1, tot_tok),
    }
    if lz_base_tot > 0:
        res["lz_macro_savings_pct"] = round(100.0 * (1.0 - lz_macro_tot / lz_base_tot), 3)
    return res


def build_synthetic_kv_prompts(
    tok,
    target_ctx_tokens: int,
    n_prompts: int = 64,
    seed: int = 2026,
    vocab_size: int = 49152,
) -> list[tuple[list[int], list[int]]]:
    """Build deterministic (prefix_ids, value_ids) pairs for synthetic KV-lookup recall at ~target_ctx_tokens.
    Works with any tokenizer (or synthetic integer vocab when tok is None for CPU tests)."""
    rng = np.random.default_rng(seed + target_ctx_tokens)
    prompts: list[tuple[list[int], list[int]]] = []

    if tok is None:
        # Synthetic token-ID mode (CPU unit tests without HF tokenizer)
        sep_eq, sep_nl, marker = 10, 11, 12
        for _ in range(n_prompts):
            n_pairs = max(8, (target_ctx_tokens - 12) // 9)
            tgt_slot = int(rng.integers(1, max(2, n_pairs // 3)))
            seq: list[int] = []
            tgt_k: list[int] = []
            tgt_v: list[int] = []
            for p in range(n_pairs):
                k = rng.integers(20, min(vocab_size, 200), size=3).tolist()
                v = rng.integers(20, min(vocab_size, 200), size=3).tolist()
                if p == tgt_slot:
                    tgt_k, tgt_v = k, v
                seq.extend(k + [sep_eq] + v + [sep_nl])
            prefix = seq + [marker] + tgt_k + [sep_eq]
            prompts.append((prefix, tgt_v))
        return prompts

    # Real SmolLM2 text prompts: distinct 6-char hex keys & 6-char decimal values (~3-4 tokens each)
    alpha = list("abcdefghjkmnpqrstuvwxyz23456789")
    for _ in range(n_prompts):
        pairs = []
        used_k = set()
        # Roughly ~12 tokens per line "K <key> = <val>\n"
        est_pairs = max(12, target_ctx_tokens // 12)
        while len(pairs) < est_pairs:
            k = "".join(rng.choice(alpha, size=6))
            if k in used_k:
                continue
            used_k.add(k)
            v = str(int(rng.integers(100000, 999999)))
            pairs.append((k, v))
        # Place target in the first 25% of context so lookup distance is long (~75% of ctx!)
        tgt_idx = int(rng.integers(1, max(2, len(pairs) // 4)))
        tgt_k, tgt_v = pairs[tgt_idx]
        lines = [f"Key {k} = {v}\n" for k, v in pairs]
        # Trim/pad pair count so tokenized prefix sits cleanly near target_ctx_tokens (and < 4060)
        body = "".join(lines)
        query = f"Recall Key {tgt_k} ="
        pref_ids = tok.encode(body + query)
        val_ids = tok.encode(" " + tgt_v)
        if len(pref_ids) + len(val_ids) > 4064:
            # Keep first tgt_idx+1 lines intact and trim trailing distractor lines
            keep = max(tgt_idx + 2, int(len(lines) * (target_ctx_tokens / len(pref_ids))))
            pref_ids = tok.encode("".join(lines[:keep]) + query)
        prompts.append((pref_ids, val_ids))
    return prompts


@torch.no_grad()
def eval_kv_lookup(
    model,
    prompts: list[tuple[list[int], list[int]]],
    device: torch.device,
    do_greedy: bool = True,
) -> dict:
    """Evaluate teacher-forced target-value NLL + greedy exact-match accuracy."""
    use_amp = device.type == "cuda"
    tot_nll = 0.0
    tot_tok = 0
    exact_matches = 0
    tok_matches = 0
    ctx_lens = []

    for pref_ids, val_ids in prompts:
        ctx_lens.append(len(pref_ids))
        full = pref_ids + val_ids
        ids = torch.tensor(full[:-1], dtype=torch.long, device=device)
        lab = torch.full((len(full) - 1,), IGNORE, dtype=torch.long, device=device)
        # Score ONLY the value tokens (positions len(pref_ids)-1 .. len(full)-2)
        v_start = len(pref_ids) - 1
        lab[v_start:] = torch.tensor(val_ids, dtype=torch.long, device=device)
        cu = torch.tensor([0, len(ids)], dtype=torch.int32, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            nll, _, _ = model.token_nll(ids, cu, lab)
        val_nll = float(nll[v_start:].double().sum().item())
        tot_nll += val_nll
        tot_tok += len(val_ids)

        if do_greedy:
            cur = list(pref_ids)
            gen_toks: list[int] = []
            while len(gen_toks) < len(val_ids):
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    nxt = model.lz_greedy_next(cur, device=device)
                gen_toks.extend(nxt)
                cur.extend(nxt)
            gen_toks = gen_toks[: len(val_ids)]
            if gen_toks == val_ids:
                exact_matches += 1
            tok_matches += sum(1 for a, b in zip(gen_toks, val_ids) if a == b)

    return {
        "n_prompts": len(prompts),
        "mean_ctx_tokens": round(float(np.mean(ctx_lens)), 1),
        "target_val_nll": tot_nll / max(1, tot_tok),
        "greedy_exact_match": (exact_matches / max(1, len(prompts))) if do_greedy else None,
        "greedy_token_acc": (tok_matches / max(1, tot_tok)) if do_greedy else None,
    }


@torch.no_grad()
def bench_prefill_latency(model, device: torch.device, seq_len: int = 4096, warmup: int = 3, iters: int = 10) -> dict:
    """Measure steady-state 4k prefill latency on CUDA."""
    if device.type != "cuda":
        return {}
    ids = torch.randint(1, model.cfg.vocab_size, (seq_len,), dtype=torch.long, device=device)
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    for _ in range(warmup):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(ids, cu)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(ids, cu)
    torch.cuda.synchronize()
    ms = 1000.0 * (time.perf_counter() - t0) / iters
    return {
        "seq_len": seq_len,
        "prefill_ms": round(ms, 2),
        "prefill_tok_per_s": round(seq_len / (ms / 1000.0), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--sets", nargs="+", default=["val_fwe", "val_web_raw"])
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--long-dist", type=int, default=128)
    ap.add_argument("--kv-prompts", type=int, default=64)
    ap.add_argument("--kv-lengths", nargs="+", type=int, default=[1024, 3800])
    ap.add_argument("--no-kv-greedy", action="store_true")
    ap.add_argument("--bench-latency", action="store_true")
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()

    from tcelm.utils import limit_gpu_memory

    limit_gpu_memory()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(a.ckpt, device=device, config=a.config)
    set_compile(bool(a.compile))

    t0 = time.time()
    tok_bytes = _exact_token_bytes_for_cfg(cfg)
    from tcelm.tokenizer import get_tokenizer

    tok = get_tokenizer(cfg.data.tokenizer)

    res = {
        "ckpt": str(a.ckpt),
        "protocol": "copy_lookup_v1",
        "accounting": accounting_report(model, cfg.data.seq_len),
        "kv_cache_4k": kv_state_bytes(cfg.model, 4096),
        "sets": {},
        "kv_lookup": {},
    }
    for name in a.sets:
        vs = ValStream(cfg.data.val_dir, name)
        res["sets"][name] = eval_copy_strata(
            model, vs, tok_bytes, device,
            seq_len=cfg.data.seq_len, max_docs=a.max_docs,
            batch_tokens=a.batch_tokens, long_dist=a.long_dist,
        )
        s = res["sets"][name]
        print(
            f"{name}: all={s['all']['bpb']:.4f} | copy>{a.long_dist}={s['copy_long']['bpb']:.4f} "
            f"| copy<={a.long_dist}={s['copy_short']['bpb']:.4f} | noncopy={s['noncopy']['bpb']:.4f}",
            flush=True,
        )

    if a.kv_prompts > 0:
        for L in a.kv_lengths:
            prompts = build_synthetic_kv_prompts(tok, target_ctx_tokens=L, n_prompts=a.kv_prompts, seed=2026)
            kr = eval_kv_lookup(model, prompts, device, do_greedy=not a.no_kv_greedy)
            res["kv_lookup"][f"ctx_{L}"] = kr
            print(
                f"kv_lookup ctx~{L}: nll={kr['target_val_nll']:.4f} "
                f"em={kr['greedy_exact_match']} tok_acc={kr['greedy_token_acc']}",
                flush=True,
            )

    if a.bench_latency:
        res["latency_4k"] = bench_prefill_latency(model, device, seq_len=4096)
        print("latency_4k:", res["latency_4k"], flush=True)

    res["seconds"] = round(time.time() - t0, 1)
    atomic_write_json(a.out, res)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
