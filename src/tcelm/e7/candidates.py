"""E7 phase A, step 2: candidates per context (docs/TASK_spark_queue_E4_E7_R1.md §4.2). GPU stages are resumable and
each stays under ~1 h (TASK §1.1):

  python -m tcelm.e7.candidates states            # mean layer-24 state of each 256-token context (s0_10B_d) -> T3 NN
  python -m tcelm.e7.candidates sample <split> <chunk>   # T4: 8 samples (s0_10B_d); test also 4 held-out (s1_5B_d)
  python -m tcelm.e7.candidates build             # gold, T1, T2, T3, T5, T6 + checks -> data/e7/candidates.npz
  python -m tcelm.e7.candidates logprob <split>   # V0 log p(candidate | context) under s0_10B_d (val/test/ood)

Types (16-token blocks after a 256-token context; contexts from data/e7/pool.npz):
  0 gold  true tokens 256-271                     1 T1 random: tokens 256-271 of a random other document (same split)
  2 T2 in-batch similar: the other context's gold block (same split) whose bag of tokens is most similar (cosine of
       hashed token counts) to this context's last 32 tokens
  3 T3 similar document: tokens 256-271 of the nearest-neighbour document (cosine of mean layer-24 states, same split)
  4 T4 proposal samples: 8 x s0_10B_d (temperature 1.0, top-p 0.95, exactly 16 tokens, EOS suppressed)
  5 T5 same document, wrong place: tokens 456-471      6 T6 entity/number swap of gold: one number token replaced by a
       different number token from the same document, else one capitalized-word token (>= 2 letters, not sentence-
       initial) by a different one from the same document; contexts without either get no T6
  held-out generator (test only): 4 x s1_5B_d samples, never used in training
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.data.prepare import rng_for

D = Path("data/e7")
CTX, BLK = 256, 16
CHUNK = 4000  # contexts per sampling stage (~1 h budget, TASK §1.1)


def pool():
    z = np.load(D / "pool.npz")
    return z["tokens"].astype(np.int64), z["split"], z["source"]


def stage_states():
    toks, split, _ = pool()
    cfg = X.load_cfg()
    model = X.load_model(cfg, "s0_10B_d")
    out = np.zeros((len(toks), model.cfg.d_model), dtype=np.float16)
    for s in range(0, len(toks), 64):
        h = X.forward_states(model, torch.from_numpy(toks[s:s + 64, :CTX]), layers=[24])[:, :, 0].float()
        out[s:s + 64] = h.mean(1).cpu().numpy()
    np.save(D / "ctx_states_L24.npy", out)


def load_hf(model_id: str):
    from transformers import AutoModelForCausalLM

    spec = X.load_cfg()["models"][model_id]
    m = AutoModelForCausalLM.from_pretrained(X.resolve_export(spec), dtype=torch.bfloat16).cuda().eval()
    return m


@torch.no_grad()
def sample(m, ctx: np.ndarray, n: int, seed: int, eos: int = 0, batch: int = 64) -> np.ndarray:
    out = np.zeros((len(ctx), n, BLK), dtype=np.int32)
    for s in range(0, len(ctx), batch):
        torch.manual_seed(seed + s)
        ids = torch.from_numpy(ctx[s:s + batch, :CTX]).cuda()
        g = m.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=1.0, top_p=0.95,
                       top_k=0, max_new_tokens=BLK, min_new_tokens=BLK, num_return_sequences=n,
                       suppress_tokens=[eos], pad_token_id=eos)
        out[s:s + batch] = g[:, CTX:CTX + BLK].view(-1, n, BLK).cpu().numpy()
    return out


def stage_sample(split: str, chunk: int):
    toks, sp, _ = pool()
    idx = np.flatnonzero(sp == split)[chunk * CHUNK:(chunk + 1) * CHUNK]
    if not len(idx):
        return print(f"no contexts in {split} chunk {chunk}")
    out = D / f"t4_{split}_{chunk:02d}.npz"
    if out.exists():
        return print(f"skip {out}")
    t0 = time.time()
    m = load_hf("s0_10B_d")
    res = {"idx": idx, "t4": sample(m, toks[idx], 8, seed=1000 + chunk)}
    del m
    torch.cuda.empty_cache()
    if split == "test":
        m = load_hf("s1_5B_d")
        res["heldout"] = sample(m, toks[idx], 4, seed=2000 + chunk)
    np.savez(out, **res)
    print(f"{out}: {len(idx)} contexts in {time.time() - t0:.0f} s")


def _hashed_counts(blocks: np.ndarray, dim: int = 4096) -> np.ndarray:
    v = np.zeros((len(blocks), dim), dtype=np.float32)
    rows = np.repeat(np.arange(len(blocks)), blocks.shape[1])
    np.add.at(v, (rows, (blocks.reshape(-1) * 2654435761) % dim), 1.0)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def t6_swap(doc: np.ndarray, gold: np.ndarray, tok) -> np.ndarray | None:
    """One token of gold replaced (number by number, else capitalized word by capitalized word) from the same document."""
    words = [tok.decode([int(t)]) for t in doc]
    is_num = np.array([w.strip().isdigit() for w in words])
    is_cap = np.array([len(w) > 2 and w.startswith(" ") and w[1].isupper() and w[1:].isalpha() for w in words])
    rng = np.random.default_rng(int(gold.sum()))
    for kind in (is_num, is_cap):
        pos = [j for j in range(BLK) if kind[CTX + j] and (kind is not is_cap or not words[CTX + j - 1].strip().endswith((".", "!", "?")))]
        pool_ids = np.unique(doc[kind])
        for j in rng.permutation(pos) if pos else []:
            alts = pool_ids[pool_ids != gold[j]]
            if len(alts):
                new = gold.copy()
                new[j] = rng.choice(alts)
                return new
    return None


def stage_build():
    toks, split, source = pool()
    states = np.load(D / "ctx_states_L24.npy").astype(np.float32)
    from transformers import AutoTokenizer

    man = json.loads(Path("data/manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(man["tokenizer"]["name"], revision=man["tokenizer"]["revision"])
    gold = toks[:, CTX:CTX + BLK]
    n = len(toks)
    cand = {k: np.full((n, BLK), -1, dtype=np.int64) for k in ("t1", "t2", "t3", "t5", "t6")}
    for sp in np.unique(split):
        idx = np.flatnonzero(split == sp)
        rng = rng_for(20261203, f"e7/cand/{sp}")
        other = rng.integers(0, len(idx) - 1, len(idx))
        other = np.where(other >= np.arange(len(idx)), other + 1, other)  # never the same document
        cand["t1"][idx] = gold[idx[other]]
        a = torch.from_numpy(_hashed_counts(toks[idx, CTX - 32:CTX])).cuda()
        b = torch.from_numpy(_hashed_counts(gold[idx])).cuda()
        sim = a @ b.T
        sim.fill_diagonal_(-1)
        cand["t2"][idx] = gold[idx[sim.argmax(1).cpu().numpy()]]
        s = torch.nn.functional.normalize(torch.from_numpy(states[idx]).cuda(), dim=1)
        ss = s @ s.T
        ss.fill_diagonal_(-1)
        cand["t3"][idx] = toks[idx[ss.argmax(1).cpu().numpy()], CTX:CTX + BLK]
    cand["t5"] = toks[:, CTX + 200:CTX + 200 + BLK]
    has_t6 = np.zeros(n, dtype=bool)
    for i in range(n):
        new = t6_swap(toks[i], gold[i], tok)
        if new is not None:
            cand["t6"][i], has_t6[i] = new, True
    # checks (TASK §4.2). A negative identical to its gold (duplicated or boilerplate documents for T1-T3, repetitive
    # text for T5) is not a negative: it is excluded (-1, skipped by the later stages) and counted
    checks = {}
    for k, v in cand.items():
        same = (v == gold).all(1) & (v >= 0).all(1)
        checks[f"{k}_equal_to_gold_excluded"] = int(same.sum())
        v[same] = -1
        if k == "t6":
            has_t6 &= ~same
        valid = (v >= 0).all(1)
        checks[f"{k}_equals_gold"] = int(((v == gold).all(1) & valid).sum())
        checks[f"{k}_count"] = int(valid.sum())
    checks["t6_changed_positions"] = np.bincount(((cand["t6"] != gold) & has_t6[:, None]).sum(1)[has_t6]).tolist()
    checks["all_blocks_16_tokens"] = all(v.shape[1] == BLK for v in cand.values())
    assert all(checks[f"{k}_equals_gold"] == 0 for k in cand if k != "t6") and checks["t6_equals_gold"] == 0
    assert set(checks["t6_changed_positions"][:1]) <= {0} and len(checks["t6_changed_positions"]) == 2  # exactly one
    np.savez(D / "candidates.npz", gold=gold, has_t6=has_t6, **cand)
    (D / "candidates_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))


@torch.no_grad()
def stage_logprob(split: str):
    toks, sp, _ = pool()
    idx = np.flatnonzero(sp == split)
    # load every array once: indexing an NpzFile re-reads the whole array on each access (memory churn on the test split)
    c = dict(np.load(D / "candidates.npz"))
    t4 = {}
    for f in sorted(D.glob(f"t4_{split}_*.npz")):
        z = dict(np.load(f))
        t4.update({int(i): (z["t4"][j], z["heldout"][j] if "heldout" in z else None) for j, i in enumerate(z["idx"])})
    cfg = X.load_cfg()
    model = X.load_model(cfg, "s0_10B_d")
    blocks, owner, kinds = [], [], []
    n_t4_gold = [0]
    for i in idx:
        for k in ("gold", "t1", "t2", "t3", "t5", "t6"):
            b = c[k][i]
            if (b >= 0).all() and (k != "t6" or c["has_t6"][i]):
                blocks.append(b); owner.append(i); kinds.append(k)
        if i in t4:
            for b in t4[i][0]:
                if (b == c["gold"][i]).all():  # a sample identical to the gold is not a negative (phase A check)
                    n_t4_gold[0] += 1
                    continue
                blocks.append(b); owner.append(i); kinds.append("t4")
            if t4[i][1] is not None:
                for b in t4[i][1]:
                    blocks.append(b); owner.append(i); kinds.append("heldout")
    lp = np.zeros(len(blocks), dtype=np.float32)
    for s in range(0, len(blocks), 64):
        seq = np.stack([np.concatenate([toks[o, :CTX], b]) for o, b in zip(owner[s:s + 64], blocks[s:s + 64])])
        ids = torch.from_numpy(seq).cuda()
        L = seq.shape[1]
        cu = torch.arange(0, ids.numel() + 1, L, dtype=torch.int32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids.reshape(-1), cu, max_seqlen=L)
            logits = model.lm_logits(out.hidden) if hasattr(model, "lm_logits") else None
        if logits is None:  # per-token log-probs through the eval path
            from tcelm.model.loss import token_logprobs

            labels = torch.cat([ids[:, 1:], torch.full_like(ids[:, :1], -100)], 1).reshape(-1)
            nll, _, _ = token_logprobs(out.hidden, model.output_weight, labels, bias=model.logit_bias())
            nll = nll.view(len(seq), L)
        lp[s:s + 64] = (-nll[:, CTX - 1:CTX - 1 + BLK].sum(1)).float().cpu().numpy()
    np.savez(D / f"logprob_{split}.npz", owner=np.asarray(owner), kind=np.asarray(kinds), logprob=lp,
             n_t4_equal_gold_dropped=n_t4_gold[0])
    print(split, {k: float(np.mean(lp[np.asarray(kinds) == k])) for k in sorted(set(kinds))})


if __name__ == "__main__":
    st = sys.argv[1]
    {"states": lambda: stage_states(), "build": lambda: stage_build(),
     "sample": lambda: stage_sample(sys.argv[2], int(sys.argv[3])),
     "logprob": lambda: stage_logprob(sys.argv[2])}[st]()
