"""swe_blimp contamination check (swe prereg amendment 2 §4): token 8-gram overlap of the minimal-pair sentences with
a training stream up to a step.

  .venv/bin/python scripts/swe_blimp_overlap.py --run swe_A128_s0_d25 [--out reports/swe/swe_blimp_overlap_A128.json]

- Sentences: every good and bad sentence of data/swe_bench/swe_blimp/swe_blimp_v1.csv, encoded with the run's own
  tokenizer. The first token is dropped (it depends on whether a space precedes the sentence in running text).
- Sentences with ≥ 8 remaining tokens: every 8-gram is looked up in the stream's first `tokens` tokens (the run's
  DONE marker; the screen's documents). Shorter sentences: the whole remaining sequence is looked up (reported apart;
  short sequences are common phrases, so a hit there is weak evidence).
- Lookup: 64-bit polynomial hashes of every stream window (uint64 arithmetic), searched against the sorted sentence
  hashes; a hit is then confirmed token by token.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

P = np.uint64(1_000_003)
N = 8


def hashes(seq: np.ndarray, n: int) -> np.ndarray:
    """Hash of every window of length n (uint64 wrap-around)."""
    L = len(seq) - n + 1
    h = np.zeros(L, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * P + seq[j:j + L].astype(np.uint64)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--chunk", type=int, default=100_000_000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    from tcelm.config import load_config
    from tcelm.data.loader import TokenStream
    from tcelm.eval.minimal_pairs import load_blimp
    from tcelm.tokenizer import get_tokenizer

    cfg = load_config(f"runs/{a.run}/config.resolved.yaml")
    n_tok = int(json.loads(Path(f"runs/{a.run}/DONE").read_text())["tokens"]) + 1
    tok = get_tokenizer(cfg.data.tokenizer)
    items = load_blimp()
    sents = sorted({s for it in items for s in (it["good"], it["bad"])})
    seqs = {s: np.array(tok.encode(s)[1:], dtype=np.int64) for s in sents}
    by_len = {}  # length -> {hash: [(sentence, offset)]}
    for s, q in seqs.items():
        if len(q) >= N:
            for o, h in enumerate(hashes(q, N)):
                by_len.setdefault(N, {}).setdefault(int(h), []).append((s, o))
        elif len(q) >= 2:
            by_len.setdefault(len(q), {}).setdefault(int(hashes(q, len(q))[0]), []).append((s, 0))
    keys = {n: np.array(sorted(d), dtype=np.uint64) for n, d in by_len.items()}
    st = TokenStream(cfg.data.train_dir)
    hits = {}  # sentence -> count of confirmed window hits
    for c0 in range(0, n_tok, a.chunk):
        seg = np.asarray(st.read(c0, min(a.chunk + N, n_tok - c0)))
        for n, K in keys.items():
            if len(seg) < n:
                continue
            h = hashes(seg, n)
            i = np.searchsorted(K, h)
            i[i == len(K)] = len(K) - 1
            for pos in np.nonzero(K[i] == h)[0]:
                if c0 + pos + n > n_tok:
                    continue
                for s, o in by_len[n][int(h[pos])]:
                    if np.array_equal(seg[pos:pos + n].astype(np.int64), seqs[s][o:o + n]):
                        hits[s] = hits.get(s, 0) + 1
        print(f"{c0 / 1e9:.1f}B tokens, {len(hits)} sentences with a hit, {time.time() - t0:.0f}s", flush=True)
    long_s = [s for s in sents if len(seqs[s]) >= N]
    short_s = [s for s in sents if 2 <= len(seqs[s]) < N]
    pairs_hit = [it for it in items if it["good"] in hits or it["bad"] in hits]
    res = {"run": a.run, "train_dir": cfg.data.train_dir, "tokens_checked": n_tok - 1, "n": N,
           "sentences": len(sents), "sentences_ge8": len(long_s), "sentences_short": len(short_s),
           "hit_ge8": sum(1 for s in long_s if s in hits), "hit_short": sum(1 for s in short_s if s in hits),
           "pairs_with_any_hit": len(pairs_hit),
           "by_phenomenon": {}, "examples_ge8": [s for s in long_s if s in hits][:20],  # local only; strip before git
           "seconds": round(time.time() - t0, 1)}
    for it in pairs_hit:
        res["by_phenomenon"][it["group"]] = res["by_phenomenon"].get(it["group"], 0) + 1
    out = Path(a.out or f"reports/swe/swe_blimp_overlap_{a.run}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "examples_ge8"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
