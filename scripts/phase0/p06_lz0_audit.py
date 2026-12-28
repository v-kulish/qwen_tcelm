#!/usr/bin/env python3
"""P0.6 (LZ-0): Strictly Causal, Prefix-Consistent Per-Document Local-Dictionary Audit.

CPU-only gate for Track 3B (LZ-Pre).
Tests:
  1. Unit tests: lossless roundtrip, strict prefix consistency (T(p_k) == tau[:k] at EVERY macro boundary),
     and strict causality (mutating tokens after index i never changes earlier macro decisions).
  2. Sweep n_max in {2, 3, 4}, c_min in {2, 3}, M in {128, 256, 512} across 4 corpora:
       - val_fwe_clean (4k SmolLM2 tokens)
       - val_long PG-19 (4k AND 32k SmolLM2 tokens)
       - swe_llm val_texts (4k SmolLM2 tokens)
       - python_code (4k SmolLM2 tokens from local repo .py files)
  3. Repeated 5-gram copy-token overlap (fraction of copy tokens absorbed inside local macro-tokens).
  4. 1-token prefix-edit perturbation audit: boundary flips in [p, p+16], [p+16, p+128], [p+128, end],
     and avalanche rate (docs with > 5% boundary flips past p+128).
  5. Evaluates preregistered GO / KILL gate for LZ-Pre.

Outputs:
  reports/phase0/p06_lz0_audit.json
  reports/phase0/p06_lz0_audit.md
"""
from __future__ import annotations

import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "phase0"


def causal_lz_encode(
    tokens: list[int],
    n_max: int = 4,
    c_min: int = 2,
    cap_M: int = 256,
) -> tuple[list[tuple[int, ...]], list[int], dict]:
    """Strictly causal, prefix-consistent per-document local macro-token encoder.

    Rule at cursor position i:
      - The active local dictionary D_i contains ONLY n-grams (2 <= n <= n_max) whose occurrences
        completed STRICTLY BEFORE position i (end_idx < i) with count >= c_min, bounded to the
        most-recently-promoted/used cap_M entries (LRU eviction on promotion).
      - Greedy left-to-right longest match: pick the longest n in [n_max..2] such that
        tuple(tokens[i:i+n]) is in D_i; otherwise emit the single base token (tokens[i],).
      - After advancing cursor i -> i + step, register every n-gram (2 <= n <= n_max) that ENDS
        at any newly completed position e in [i, i + step - 1] (so its end index < next cursor!).
        Wait: updating counts strictly for positions < cursor guarantees that any prefix truncation
        at a macro-token boundary produces the EXACT SAME dictionary state D_j at every prior step j!

    Returns:
      macros: list of tuples of base token IDs (concatenating them reproduces `tokens` losslessly)
      boundaries: list of end indices (exclusive) for each emitted macro
      stats: dict of summary counts
    """
    L = len(tokens)
    counts: dict[tuple[int, ...], int] = {}
    # OrderedDict maps active macro tuple -> local_id (LRU order on promotion/use)
    active: OrderedDict[tuple[int, ...], int] = OrderedDict()
    next_id = 0

    macros: list[tuple[int, ...]] = []
    boundaries: list[int] = []
    n_merged_spans = 0
    n_merged_tokens = 0
    evictions = 0

    i = 0
    while i < L:
        matched_n = 1
        # Greedy longest match in current causal dictionary D_i
        max_try = min(n_max, L - i)
        for n in range(max_try, 1, -1):
            cand = tuple(tokens[i : i + n])
            if cand in active:
                matched_n = n
                active.move_to_end(cand)
                break

        span = tuple(tokens[i : i + matched_n])
        macros.append(span)
        end = i + matched_n
        boundaries.append(end)
        if matched_n > 1:
            n_merged_spans += 1
            n_merged_tokens += matched_n

        # Update n-gram counts for all n-grams ending at e in [i, end - 1]
        # These depend ONLY on tokens[:end], never on tokens[end:]!
        for e in range(i, end):
            max_k = min(n_max, e + 1)
            for k in range(2, max_k + 1):
                ng = tuple(tokens[e - k + 1 : e + 1])
                c = counts.get(ng, 0) + 1
                counts[ng] = c
                if c == c_min and ng not in active:
                    if len(active) >= cap_M:
                        active.popitem(last=False)
                        evictions += 1
                    active[ng] = next_id
                    next_id += 1
        i = end

    return macros, boundaries, {
        "base_tokens": L,
        "out_tokens": len(macros),
        "merged_spans": n_merged_spans,
        "merged_base_tokens": n_merged_tokens,
        "unique_macros_promoted": next_id,
        "evictions": evictions,
    }


def causal_lz_decode(macros: list[tuple[int, ...]]) -> list[int]:
    out: list[int] = []
    for sp in macros:
        out.extend(sp)
    return out


def run_unit_tests(sample_docs: list[list[int]]) -> dict:
    """Mandatory unit tests: lossless roundtrip, strict prefix consistency, strict causality."""
    rng = np.random.default_rng(2026)
    roundtrip_ok = 0
    prefix_checks = 0
    prefix_fails = 0
    causality_checks = 0
    causality_fails = 0

    for doc in sample_docs[:25]:
        seq = doc[:1024]
        for n_max, c_min, cap_M in [(4, 2, 256), (3, 2, 128), (4, 3, 64)]:
            macros, bounds, _ = causal_lz_encode(seq, n_max=n_max, c_min=c_min, cap_M=cap_M)
            assert causal_lz_decode(macros) == seq, "Roundtrip mismatch!"
            roundtrip_ok += 1

            # Prefix consistency at 8 random macro-token boundaries
            if len(bounds) > 5:
                idxs = rng.choice(len(bounds) - 1, size=min(8, len(bounds) - 1), replace=False)
                for k in idxs:
                    cut = bounds[k]
                    m_pref, _, _ = causal_lz_encode(seq[:cut], n_max=n_max, c_min=c_min, cap_M=cap_M)
                    prefix_checks += 1
                    if m_pref != macros[: k + 1]:
                        prefix_fails += 1

            # Strict causality: mutate seq[cut:] and verify macros[:k+1] unchanged
            if len(bounds) > 5:
                k = int(rng.integers(1, len(bounds) - 1))
                cut = bounds[k]
                mut = list(seq)
                for pos in range(cut, min(len(mut), cut + 16)):
                    mut[pos] = (mut[pos] + 137) % 49000 + 10
                m_mut, _, _ = causal_lz_encode(mut, n_max=n_max, c_min=c_min, cap_M=cap_M)
                causality_checks += 1
                if m_mut[: k + 1] != macros[: k + 1]:
                    causality_fails += 1

    assert prefix_fails == 0, f"Prefix consistency failed {prefix_fails}/{prefix_checks}!"
    assert causality_fails == 0, f"Causality failed {causality_fails}/{causality_checks}!"
    return {
        "roundtrip_passed": roundtrip_ok,
        "prefix_consistency_passed": prefix_checks,
        "prefix_consistency_failed": prefix_fails,
        "causality_passed": causality_checks,
        "causality_failed": causality_fails,
    }


def copy5_mask(seq: list[int]) -> np.ndarray:
    L = len(seq)
    mask = np.zeros(L, dtype=bool)
    seen = set()
    for t in range(4, L):
        key = tuple(seq[t - 4 : t + 1])
        if key in seen:
            mask[t] = True
        else:
            seen.add(key)
    return mask


def eval_config(docs: list[list[int]], n_max: int, c_min: int, cap_M: int) -> dict:
    tot_base = 0
    tot_out = 0
    tot_copy = 0
    tot_copy_covered = 0
    tot_noncopy = 0
    tot_noncopy_covered = 0
    per_doc_savings = []

    for seq in docs:
        macros, bounds, st = causal_lz_encode(seq, n_max=n_max, c_min=c_min, cap_M=cap_M)
        tot_base += st["base_tokens"]
        tot_out += st["out_tokens"]
        per_doc_savings.append(1.0 - st["out_tokens"] / max(st["base_tokens"], 1))

        # Mark positions covered by a multi-token macro (len >= 2)
        in_macro = np.zeros(len(seq), dtype=bool)
        pos = 0
        for sp in macros:
            ln = len(sp)
            if ln > 1:
                in_macro[pos : pos + ln] = True
            pos += ln

        cm = copy5_mask(seq)
        tot_copy += int(cm.sum())
        tot_copy_covered += int((cm & in_macro).sum())
        ncm = ~cm
        ncm[:4] = False
        tot_noncopy += int(ncm.sum())
        tot_noncopy_covered += int((ncm & in_macro).sum())

    sav = 1.0 - tot_out / max(tot_base, 1)
    pds = np.array(per_doc_savings, dtype=np.float64)
    return {
        "n_max": n_max,
        "c_min": c_min,
        "cap_M": cap_M,
        "n_docs": len(docs),
        "total_base_tokens": tot_base,
        "total_out_tokens": tot_out,
        "position_savings_pct": round(100.0 * sav, 3),
        "doc_savings_mean_pct": round(100.0 * float(pds.mean()), 3),
        "doc_savings_p25_p50_p75_pct": [round(100.0 * float(x), 3) for x in np.percentile(pds, [25, 50, 75])],
        "copy5_tokens": tot_copy,
        "copy5_frac_pct": round(100.0 * tot_copy / max(tot_base, 1), 3),
        "copy5_macro_overlap_pct": round(100.0 * tot_copy_covered / max(tot_copy, 1), 3),
        "noncopy_macro_overlap_pct": round(100.0 * tot_noncopy_covered / max(tot_noncopy, 1), 3),
    }


def perturbation_audit(docs: list[list[int]], n_max: int, c_min: int, cap_M: int, n_sample: int = 50) -> dict:
    """1-token random substitution at p in [256, min(2048, L-256)] -> measure boundary flip locality."""
    rng = np.random.default_rng(12345)
    elig = [d for d in docs if len(d) >= 768][:n_sample]
    flips_0_16 = []
    flips_16_128 = []
    flips_gt_128 = []
    far_flip_fracs = []
    avalanches = 0

    for seq in elig:
        L = len(seq)
        p = int(rng.integers(256, min(2048, L - 256)))
        _, b0, _ = causal_lz_encode(seq, n_max=n_max, c_min=c_min, cap_M=cap_M)
        mut = list(seq)
        mut[p] = (mut[p] + 7919) % 49000 + 10
        _, b1, _ = causal_lz_encode(mut, n_max=n_max, c_min=c_min, cap_M=cap_M)

        s0, s1 = set(b0), set(b1)
        diff = s0 ^ s1
        # Sanity: no boundary strictly before p can flip!
        assert all(x >= p for x in diff), "Causality violated in perturbation!"
        f0 = sum(1 for x in diff if p <= x < p + 16)
        f1 = sum(1 for x in diff if p + 16 <= x < p + 128)
        f2 = sum(1 for x in diff if x >= p + 128)
        far_total = max(1, sum(1 for x in s0 if x >= p + 128))
        far_frac = f2 / far_total
        flips_0_16.append(f0)
        flips_16_128.append(f1)
        flips_gt_128.append(f2)
        far_flip_fracs.append(far_frac)
        if far_frac > 0.05:
            avalanches += 1

    return {
        "n_docs": len(elig),
        "mean_flips_0_16": round(float(np.mean(flips_0_16)), 3),
        "mean_flips_16_128": round(float(np.mean(flips_16_128)), 3),
        "mean_flips_gt_128": round(float(np.mean(flips_gt_128)), 3),
        "mean_far_boundary_flip_pct": round(100.0 * float(np.mean(far_flip_fracs)), 3),
        "p95_far_boundary_flip_pct": round(100.0 * float(np.percentile(far_flip_fracs, 95)), 3),
        "avalanche_docs_gt5pct": avalanches,
        "avalanche_rate_pct": round(100.0 * avalanches / max(len(elig), 1), 2),
    }


def load_smollm2_val_bin(bin_path: Path, idx_path: Path, max_len: int, max_docs: int, min_len: int = 512) -> list[list[int]]:
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    idx = np.load(idx_path)
    starts = idx["offsets"] if "offsets" in idx else idx[list(idx.keys())[0]]
    docs = []
    for i in range(len(starts) - 1):
        a, b = int(starts[i]), int(starts[i + 1])
        # drop trailing EOS=0 if present
        ln = b - a
        if ln > 0 and data[b - 1] == 0:
            ln -= 1
        if ln < min_len:
            continue
        docs.append(data[a : a + min(ln, max_len)].astype(np.int64).tolist())
        if len(docs) >= max_docs:
            break
    return docs


def load_parquet_tok(pq_path: Path, tok, col: str, max_len: int, max_docs: int, min_len: int = 512) -> list[list[int]]:
    tbl = pq.read_table(pq_path, columns=[col])
    texts = tbl[col].to_pylist()
    docs = []
    for t in texts:
        if not t or len(t) < min_len * 2:
            continue
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) < min_len:
            continue
        docs.append(ids[:max_len])
        if len(docs) >= max_docs:
            break
    return docs


def load_python_code(tok, max_len: int = 4096, max_docs: int = 120, min_len: int = 512) -> list[list[int]]:
    roots = [
        ROOT / "src",
        ROOT / "scripts",
        Path("/home/dianegative/prelude9b_tests/src"),
        Path("/home/dianegative/prelude9b_tests/scripts"),
        Path("/home/dianegative/swe_llm/src"),
    ]
    files = []
    for r in roots:
        if r.exists():
            files.extend(sorted(r.rglob("*.py")))
    docs = []
    for f in files:
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < min_len * 2:
            continue
        ids = tok(txt, add_special_tokens=False)["input_ids"]
        if len(ids) < min_len:
            continue
        docs.append(ids[:max_len])
        if len(docs) >= max_docs:
            break
    return docs


def main():
    t0 = time.time()
    print("[P0.6 LZ-0] Loading SmolLM2 tokenizer & 4 corpora...", flush=True)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M", local_files_only=True)

    fwe_4k = load_smollm2_val_bin(
        ROOT / "data/val/val_fwe_clean.bin", ROOT / "data/val/val_fwe_clean.idx.npz", max_len=4096, max_docs=200
    )
    pg19_4k = load_smollm2_val_bin(
        ROOT / "data/val/val_long.bin", ROOT / "data/val/val_long.idx.npz", max_len=4096, max_docs=100, min_len=4096
    )
    pg19_32k = load_smollm2_val_bin(
        ROOT / "data/val/val_long.bin", ROOT / "data/val/val_long.idx.npz", max_len=32768, max_docs=40, min_len=16384
    )
    swe_4k = load_parquet_tok(
        Path("/home/dianegative/swe_llm/frozen/eval/val_texts.parquet"), tok, "text", max_len=4096, max_docs=200
    )
    py_4k = load_python_code(tok, max_len=4096, max_docs=120)

    corpora = {
        "val_fwe_clean_4k": fwe_4k,
        "val_long_pg19_4k": pg19_4k,
        "val_long_pg19_32k": pg19_32k,
        "swe_llm_val_4k": swe_4k,
        "python_code_4k": py_4k,
    }
    for k, v in corpora.items():
        print(f"  {k}: {len(v)} docs, median_len={int(np.median([len(x) for x in v]))}", flush=True)

    print("[P0.6 LZ-0] Running mandatory lossless/prefix-consistency/causality unit tests...", flush=True)
    unit = run_unit_tests(fwe_4k + py_4k)
    print("  Unit tests PASSED:", unit, flush=True)

    # Full sweep on 4k corpora + primary configs on 32k
    grid = [
        (n_max, c_min, cap_M)
        for n_max in (2, 3, 4)
        for c_min in (2, 3)
        for cap_M in (128, 256, 512)
    ]
    results = {name: [] for name in corpora}
    for name, docs in corpora.items():
        use_grid = grid if "32k" not in name else [(4, 2, 256), (4, 2, 512), (4, 3, 256), (3, 2, 256), (2, 2, 256)]
        print(f"[P0.6 LZ-0] Sweeping {name} ({len(use_grid)} configs)...", flush=True)
        for n_max, c_min, cap_M in use_grid:
            r = eval_config(docs, n_max, c_min, cap_M)
            results[name].append(r)

    # Perturbation stability audit on primary configs
    print("[P0.6 LZ-0] Running 1-token prefix-edit perturbation audit...", flush=True)
    stab_configs = [(4, 2, 256), (4, 2, 512), (4, 3, 256), (3, 2, 256)]
    stability = {}
    for cfg in stab_configs:
        key = f"n{cfg[0]}_c{cfg[1]}_M{cfg[2]}"
        stability[key] = {}
        for name in ("val_fwe_clean_4k", "val_long_pg19_4k", "swe_llm_val_4k", "python_code_4k"):
            stability[key][name] = perturbation_audit(corpora[name], *cfg, n_sample=50)

    # Evaluate preregistered GO / KILL gate for LZ-Pre
    gate_candidates = []
    for n_max, c_min, cap_M in [(4, 2, 256), (4, 2, 512), (4, 3, 256), (3, 2, 256)]:
        key = f"n{n_max}_c{c_min}_M{cap_M}"
        fwe_r = next(x for x in results["val_fwe_clean_4k"] if (x["n_max"], x["c_min"], x["cap_M"]) == (n_max, c_min, cap_M))
        swe_r = next(x for x in results["swe_llm_val_4k"] if (x["n_max"], x["c_min"], x["cap_M"]) == (n_max, c_min, cap_M))
        pg32_r = next(x for x in results["val_long_pg19_32k"] if (x["n_max"], x["c_min"], x["cap_M"]) == (n_max, c_min, cap_M))
        py_r = next(x for x in results["python_code_4k"] if (x["n_max"], x["c_min"], x["cap_M"]) == (n_max, c_min, cap_M))
        av_max = max(stability[key][c]["avalanche_rate_pct"] for c in ("val_fwe_clean_4k", "swe_llm_val_4k", "python_code_4k"))
        c1 = (fwe_r["position_savings_pct"] >= 8.0) or (swe_r["position_savings_pct"] >= 8.0) or (pg32_r["position_savings_pct"] >= 15.0)
        c2 = (fwe_r["copy5_macro_overlap_pct"] >= 30.0) and (py_r["copy5_macro_overlap_pct"] >= 30.0)
        c3 = (av_max < 10.0) and (unit["prefix_consistency_failed"] == 0)
        gate_candidates.append({
            "config": key,
            "fwe_4k_sav_pct": fwe_r["position_savings_pct"],
            "swe_4k_sav_pct": swe_r["position_savings_pct"],
            "pg19_32k_sav_pct": pg32_r["position_savings_pct"],
            "py_4k_sav_pct": py_r["position_savings_pct"],
            "fwe_copy5_overlap_pct": fwe_r["copy5_macro_overlap_pct"],
            "py_copy5_overlap_pct": py_r["copy5_macro_overlap_pct"],
            "max_avalanche_pct": av_max,
            "pass_savings": c1,
            "pass_copy_overlap": c2,
            "pass_stability": c3,
            "verdict": "GO" if (c1 and c2 and c3) else "KILL",
        })

    overall_verdict = "GO" if any(g["verdict"] == "GO" for g in gate_candidates) else "KILL"
    out = {
        "experiment": "P0.6_LZ0_Audit",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.time() - t0, 1),
        "unit_tests": unit,
        "results": results,
        "stability": stability,
        "gate_evaluation": gate_candidates,
        "overall_verdict": overall_verdict,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "p06_lz0_audit.json").write_text(json.dumps(out, indent=2))

    # Write concise Markdown report
    lines = [
        "# P0.6 (LZ-0) — Causal Local-Dictionary Headroom & Stability Audit",
        "",
        f"- **Timestamp:** {out['timestamp']} | **Runtime:** {out['seconds']}s (CPU-only)",
        f"- **Unit tests:** roundtrip={unit['roundtrip_passed']}, prefix-consistency={unit['prefix_consistency_passed']} (0 fails), causality={unit['causality_passed']} (0 fails)",
        f"- **Overall Preregistered Gate Verdict for Track 3B (`LZ-Pre`):** **{overall_verdict}**",
        "",
        "## Gate Summary Across Candidate Configs",
        "",
        "| Config | `fwe_4k` Sav% | `swe_4k` Sav% | `pg19_32k` Sav% | `py_4k` Sav% | `fwe` Copy5 Ovlp% | `py` Copy5 Ovlp% | Max Avalanche% | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for g in gate_candidates:
        lines.append(
            f"| `{g['config']}` | {g['fwe_4k_sav_pct']:.2f}% | {g['swe_4k_sav_pct']:.2f}% | "
            f"{g['pg19_32k_sav_pct']:.2f}% | {g['py_4k_sav_pct']:.2f}% | "
            f"{g['fwe_copy5_overlap_pct']:.1f}% | {g['py_copy5_overlap_pct']:.1f}% | "
            f"{g['max_avalanche_pct']:.1f}% | **{g['verdict']}** |"
        )
    lines += ["", "## Perturbation Locality (1-Token Prefix Edit)", ""]
    lines.append("| Config | Corpus | Flips `[p,p+16)` | Flips `[p+16,p+128)` | Flips `>=p+128` | Mean Far Flip% | p95 Far Flip% | Avalanche (>5%) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cfg_k, d in stability.items():
        for cname, s in d.items():
            lines.append(
                f"| `{cfg_k}` | `{cname}` | {s['mean_flips_0_16']:.2f} | {s['mean_flips_16_128']:.2f} | "
                f"{s['mean_flips_gt_128']:.2f} | {s['mean_far_boundary_flip_pct']:.2f}% | "
                f"{s['p95_far_boundary_flip_pct']:.2f}% | {s['avalanche_rate_pct']:.1f}% |"
            )
    (OUT_DIR / "p06_lz0_audit.md").write_text("\n".join(lines) + "\n")
    print(f"[P0.6 LZ-0] DONE in {out['seconds']}s -> Verdict: {overall_verdict}", flush=True)


if __name__ == "__main__":
    main()
