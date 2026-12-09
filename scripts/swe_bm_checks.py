"""Bm hand-off checks (planner's task 2026-12-09 evening §3.3 and §3.5), on the machine's swe_llm copy (data/swe).

  .venv/bin/python scripts/swe_bm_checks.py steps                      # screen steps for every stream (§3.3)
  .venv/bin/python scripts/swe_bm_checks.py stream Bm_128k [--workers 8]  # the partial stream against A_128k's
  .venv/bin/python scripts/swe_bm_checks.py evalsets Bm_128k           # eval-set documents against A_128k's
  .venv/bin/python scripts/swe_bm_checks.py prefix_pairs A_128k B_128k Bm_128k   # swe_blimp token-prefix pairs
  -> reports/swe/bm/<check>[_<name>].json (no text, no token data)

steps: decay end = the stream manifest's screen_25 step, which is floor(tokens to screen_25 / 2^20) (A 2,364, B 2,624,
B64 2,724); rounding is reported next to it. Trunk end = round(0.8 x decay end) (A 1,891, B 2,099, B64 2,179).
stream: the partial manifest; doc_ids.parquet equal to A's over every packed document; screen_25 at the same byte
offset as A's (sum of doc_meta n_bytes before the marker document); every token id below the vocabulary; EOS (id 0)
count; doc_index consistent with the shards; the loader (TrainLoader's length check) accepts the trunk (steps
0..1912 + the stop probe) and the decay branch (1912..2390) and refuses a run past the packed tokens; batch hashes at
the trunk's first step, its milestone and the branch's last step.
evalsets: per val set, the document ids (texts.parquet `id`) and doc_nbytes equal A_128k's; the packed token count
equals sets.json; EOS per document.
prefix_pairs: under the registered encoding ([EOS] + tokens(sentence)), the swe_blimp pairs where one sentence's tokens
are a proper prefix of the other's, in all 2,600 pairs and in the read set (without RESUMPTION 2 and EMBEDDED V3 OBJ.).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SWE = ROOT / "data" / "swe"
TPS = 2 ** 20
STREAMS = {"A_128k": "A_128k/10B", "B_128k": "B_128k/10B", "B_64k": "B_64k/10B", "Bm_128k": "Bm_128k/10B_screen25",
           "Bm_64k": "Bm_64k/10B_screen25"}
EXCLUDED = {"RESUMPTION 2", "EMBEDDED V3 OBJ."}


def manifest(name: str) -> dict:
    return json.loads((SWE / "data" / "tokenized" / STREAMS[name] / "manifest.json").read_text())


def steps() -> dict:
    out = {}
    for name in STREAMS:
        p = SWE / "data" / "tokenized" / STREAMS[name] / "manifest.json"
        if not p.exists():
            continue
        s25 = json.loads(p.read_text())["train"]["schedule"]["screen_25"]
        tok = s25["token_offset"]
        out[name] = {"tokens_to_screen_25": tok, "manifest_step": s25["step"], "floor": tok // TPS,
                     "round": round(tok / TPS), "fraction": round(tok / TPS - tok // TPS, 3),
                     "trunk_end": round(0.8 * s25["step"]), "decay_steps": s25["step"] - round(0.8 * s25["step"])}
    out["function"] = ("decay end = manifest screen_25 step = floor(tokens / 2^20); trunk end = round(0.8 x decay end); "
                       "floor and round agree for A, B and B64")
    out["floor_equals_manifest"] = all(v["floor"] == v["manifest_step"] for k, v in out.items() if isinstance(v, dict))
    return out


def _shard_stats(path: str, dtype: str, vocab: int) -> dict:
    a = np.fromfile(path, dtype=dtype)
    return {"n": int(a.size), "max": int(a.max()), "zeros": int((a == 0).sum()), "below_vocab": bool(a.max() < vocab)}


def stream(name: str, workers: int) -> dict:
    import pyarrow.parquet as pq

    from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream, TrainLoader
    from tcelm.train.trainer import batch_sha256

    t0 = time.time()
    m, ma = manifest(name), manifest("A_128k")
    d, da = SWE / "data" / "tokenized" / STREAMS[name] / "train", SWE / "data" / "tokenized" / "A_128k/10B/train"
    part, tr = m.get("partial") or {}, m["train"]
    n_docs = tr["n_docs"]
    res = {"stream": STREAMS[name], "partial": part, "n_docs": n_docs, "n_tokens": tr["n_tokens"], "dtype": tr["dtype"],
           "vocab_size": m["vocab_size"], "tokenizer": m["tokenizer"]}
    # the same documents as A
    ids, ida = (pq.read_table(x / "doc_ids.parquet").column("id") for x in (d, da))
    res["doc_ids_equal_A"] = bool(len(ids) == n_docs and ids.equals(ida.slice(0, n_docs)))
    mb, mba = np.load(d / "doc_meta.npz"), np.load(da / "doc_meta.npz")
    res["doc_meta_equal_A"] = {k: bool(np.array_equal(mb[k], mba[k][:n_docs])) for k in
                               ("source", "fid", "row", "n_bytes", "genre", "era")}
    s25, s25a = tr["schedule"]["screen_25"], ma["train"]["schedule"]["screen_25"]
    byte_at = int(mb["n_bytes"][:s25["doc_ordinal"]].sum())
    byte_at_a = int(mba["n_bytes"][:s25a["doc_ordinal"]].sum())
    res["screen_25"] = {"doc_ordinal": s25["doc_ordinal"], "A_doc_ordinal": s25a["doc_ordinal"], "byte_offset": byte_at,
                        "A_byte_offset": byte_at_a, "manifest_marker_byte_offset": part.get("marker_byte_offset"),
                        "same": bool(s25["doc_ordinal"] == s25a["doc_ordinal"] and byte_at == byte_at_a ==
                                     part.get("marker_byte_offset", byte_at))}
    # tokens: ids below the vocabulary, EOS count, totals
    shards = sorted(d.glob("shard_*.bin"))
    with ProcessPoolExecutor(workers) as ex:
        st = list(ex.map(_shard_stats, map(str, shards), [tr["dtype"]] * len(shards), [m["vocab_size"]] * len(shards)))
    di = np.load(d / "doc_index.npy")
    n_tok = sum(s["n"] for s in st)
    res["tokens"] = {"shards": len(shards), "n_tokens": n_tok, "manifest_n_tokens": tr["n_tokens"],
                     "max_id": max(s["max"] for s in st), "all_below_vocab": all(s["below_vocab"] for s in st),
                     "eos": sum(s["zeros"] for s in st), "eos_expected": n_docs + 1,
                     "doc_index_len": int(len(di)), "doc_index_monotone": bool((np.diff(di) > 0).all()),
                     "doc_index_last_below_n_tokens": bool(di[-1] < n_tok)}
    # the loader: the trunk and the branch fit, a run past the packed tokens fails at start
    seq_len, G = 4096, 256
    src = SequenceSource(TokenStream(d), seq_len)
    plan = BatchPlan(G)
    sc = steps()[name]
    trunk, end = sc["trunk_end"], sc["manifest_step"]
    ok = {}
    for label, (a, b) in {"trunk 0..stop+probe": (0, trunk + 1), "branch": (trunk, end)}.items():
        ld = TrainLoader(src, plan, 0, 1, 8, a, b)
        ld._stop = True
        ok[label] = True
    past = src.n_sequences // G + 1
    try:
        TrainLoader(src, plan, 0, 1, 8, 0, past)._stop = True
        ok[f"refuses end {past}"] = False
    except ValueError as e:
        ok[f"refuses end {past}"] = True
        res["loader_error"] = str(e)
    res["loader"] = {"n_sequences": src.n_sequences, "steps_available": src.n_sequences // G, **ok}
    res["batch_sha256"] = {str(s): batch_sha256(src, plan, s) for s in (0, trunk, end - 1)}
    res["pass"] = bool(res["doc_ids_equal_A"] and all(res["doc_meta_equal_A"].values()) and res["screen_25"]["same"]
                       and res["tokens"]["all_below_vocab"] and res["tokens"]["eos"] == res["tokens"]["eos_expected"]
                       and n_tok == tr["n_tokens"] and len(di) == n_docs and all(ok.values()))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def evalsets(name: str) -> dict:
    import pyarrow.parquet as pq

    ev, eva = SWE / "frozen" / "eval" / name, SWE / "frozen" / "eval" / "A_128k"
    sets = json.loads((ev / "sets.json").read_text())["sets"]
    out = {"tokenizer": json.loads((ev / "sets.json").read_text())["tokenizer"], "sets": {}}
    for s, info in sets.items():
        if s.startswith("test"):  # sealed: not opened
            continue
        z, za = np.load(ev / f"{s}.idx.npz"), np.load(eva / f"{s}.idx.npz")
        ids = pq.read_table(ev / f"{s}.texts.parquet", columns=["id"]).column("id")
        ida = pq.read_table(eva / f"{s}.texts.parquet", columns=["id"]).column("id")
        dtype = json.loads((ev / "stream_meta.json").read_text())["dtype"]
        toks = np.fromfile(ev / f"{s}.bin", dtype=dtype)
        starts = z["doc_starts"]
        eos_ok = bool((toks[starts[1:] - 1] == 0).all()) and int((toks == 0).sum()) >= len(starts) - 1
        r = {"n_docs": int(len(z["doc_nbytes"])), "ids_equal_A": bool(ids.equals(ida)),
             "doc_nbytes_equal_A": bool(np.array_equal(z["doc_nbytes"], za["doc_nbytes"])),
             "doc_hash_equal_A": bool(np.array_equal(z["doc_hash"], za["doc_hash"])),
             "n_tokens": int(toks.size), "sets_json_n_tokens": info.get("n_tokens"),
             "eos_ends_every_doc": eos_ok, "max_id_below_vocab": bool(toks.max() < (128000 if "128" in name else 64000))}
        r["pass"] = all(v for k, v in r.items() if k not in ("n_docs", "n_tokens", "sets_json_n_tokens")) and \
            r["n_tokens"] == r["sets_json_n_tokens"]
        out["sets"][s] = r
    out["pass"] = all(r["pass"] for r in out["sets"].values())
    return out


def prefix_pairs(names: list[str]) -> dict:
    from tcelm.eval.minimal_pairs import build_ids, load_blimp
    from tcelm.tokenizer import get_tokenizer

    rows = load_blimp()
    out = {}
    for n in names:
        tok = get_tokenizer(f"swe:{n}")
        c = {"ill_formed_is_prefix": 0, "well_formed_is_prefix": 0, "read_ill_formed_is_prefix": 0,
             "read_well_formed_is_prefix": 0}
        for r in rows:
            g, _ = build_ids(r["good"], tok.encode, 0)
            b, _ = build_ids(r["bad"], tok.encode, 0)
            read = r["group"] not in EXCLUDED
            if len(b) < len(g) and g[:len(b)] == b:
                c["ill_formed_is_prefix"] += 1
                c["read_ill_formed_is_prefix"] += read
            if len(g) < len(b) and b[:len(g)] == g:
                c["well_formed_is_prefix"] += 1
                c["read_well_formed_is_prefix"] += read
        out[n] = {"kind": tok.kind, "encoder": type(tok.inner).__name__, "pairs": len(rows), **c}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["steps", "stream", "evalsets", "prefix_pairs"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="reports/swe/bm")
    a = ap.parse_args()
    od = ROOT / a.out_dir
    od.mkdir(parents=True, exist_ok=True)
    if a.check == "steps":
        res, path = steps(), od / "steps.json"
    elif a.check == "stream":
        res, path = stream(a.names[0], a.workers), od / f"stream_{a.names[0]}.json"
    elif a.check == "evalsets":
        res, path = evalsets(a.names[0]), od / f"evalsets_{a.names[0]}.json"
    else:
        res, path = prefix_pairs(a.names), od / "prefix_pairs.json"
    from tcelm.tokenizer import swellm_src

    res = {"check": a.check, "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "swellm_root": str(SWE.resolve()),
           "swellm_src": str(swellm_src()), **res}
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    print(f"-> {path}")


if __name__ == "__main__":
    main()
