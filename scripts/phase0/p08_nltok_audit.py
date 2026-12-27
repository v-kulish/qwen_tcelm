#!/usr/bin/env python3
"""P0.8 (NL-0): Non-Linear / Discontinuous Tokenization (Track 3C · NL-Tok) CPU Gate.

Strictly follows docs/prereg/phase0_addendum_p08_nltok.md.
CPU-only (0 GPU-hours, safe to run alongside Spark GPU training via CUDA_VISIBLE_DEVICES="" nice -n 10).

Outputs:
  reports/phase0/p08_nltok_audit.json
  reports/phase0/p08_nltok_audit.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

# Ensure repo src/ is importable
ROOT = Path("/home/dianegative/qwen_tcelm")
sys.path.insert(0, str(ROOT / "src"))

from tcelm.nltok import NLTokenizer, evaluate_tokenizer_suite, train_nl_tokenizer
from tcelm.nltok.codec import VALID_MODES

DATA_DIR = ROOT / "data" / "p08_nltok"
UD_DIR = DATA_DIR / "ud"
OUT_DIR = ROOT / "reports" / "phase0"
DATA_DIR.mkdir(parents=True, exist_ok=True)
UD_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

UD_URLS = {
    "EN": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-test.conllu",
    "SV": "https://raw.githubusercontent.com/UniversalDependencies/UD_Swedish-Talbanken/master/sv_talbanken-ud-test.conllu",
    "DE": "https://raw.githubusercontent.com/UniversalDependencies/UD_German-GSD/master/de_gsd-ud-test.conllu",
    "AR": "https://raw.githubusercontent.com/UniversalDependencies/UD_Arabic-PADT/master/ar_padt-ud-test.conllu",
    "HE": "https://raw.githubusercontent.com/UniversalDependencies/UD_Hebrew-HTB/master/he_htb-ud-test.conllu",
}

LOCAL_PARQUETS = {
    "EN": Path("/home/dianegative/swe_llm/data/tok_sample_v2/fineweb_edu.parquet"),
    "SV": Path("/home/dianegative/swe_llm/data/tok_sample_v2/fineweb2hq_swe.parquet"),
    "DE": Path("/home/dianegative/swe_llm/data/tok_sample_v2/fineweb2hq_deu.parquet"),
}

HF_FINEWEB2_CFGS = {
    "AR": "arb_Arab",
    "HE": "heb_Hebr",
}


def _doc_bucket(text: str) -> str:
    """Deterministic document-hash split (M13): 80% train / 10% dev / 10% test."""
    h = int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16) % 100
    if h < 80:
        return "train"
    if h < 90:
        return "dev"
    return "test"


def _save_splits(lang: str, splits: dict[str, list[str]]) -> None:
    p = DATA_DIR / f"{lang}.json"
    p.write_text(json.dumps(splits, ensure_ascii=False))


def _load_splits(lang: str) -> dict[str, list[str]] | None:
    p = DATA_DIR / f"{lang}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def prepare_ud_files() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for lang, url in UD_URLS.items():
        dst = UD_DIR / f"{lang}.conllu"
        if not dst.exists() or dst.stat().st_size < 10_000:
            print(f"[prep] Downloading UD {lang} -> {dst.name} ...", flush=True)
            urllib.request.urlretrieve(url, dst)
        paths[lang] = dst
    return paths


def _collect_by_bytes(
    doc_iter,
    train_mb: float = 8.0,
    dev_mb: float = 1.0,
    test_mb: float = 1.0,
    max_doc_chars: int = 16000,
) -> dict[str, list[str]]:
    targets = {
        "train": int(train_mb * 1024 * 1024),
        "dev": int(dev_mb * 1024 * 1024),
        "test": int(test_mb * 1024 * 1024),
    }
    got = {"train": 0, "dev": 0, "test": 0}
    splits: dict[str, list[str]] = {"train": [], "dev": [], "test": []}
    seen_hashes: set[bytes] = set()

    for raw in doc_iter:
        if not raw or len(raw) < 80:
            continue
        text = raw[:max_doc_chars]
        dh = hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()
        if dh in seen_hashes:
            continue
        seen_hashes.add(dh)
        bkt = _doc_bucket(text)
        if got[bkt] >= targets[bkt]:
            if all(got[k] >= targets[k] for k in targets):
                break
            continue
        splits[bkt].append(text)
        got[bkt] += len(text.encode("utf-8"))
    return splits


def _iter_local_parquet(path: Path):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for val in tbl["text"].to_pylist():
            if isinstance(val, str):
                yield val


def _iter_hf_fineweb2(cfg: str):
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-2", name=cfg, split="train", streaming=True)
    for ex in ds:
        txt = ex.get("text")
        if isinstance(txt, str):
            yield txt


def _iter_local_code_and_html():
    """Collect authentic Python & HTML/XML files locally (70% Python, 30% HTML/XML)."""
    py_roots = [
        ROOT / "src",
        ROOT / "scripts",
        ROOT / "tests",
        Path("/home/dianegative/swe_llm/src"),
        Path("/home/dianegative/swe_llm/scripts"),
        Path("/usr/lib/python3.12"),
    ]
    html_roots = [
        ROOT / "docs",
        ROOT / "reports",
        Path("/home/dianegative/qwen_tcelm/.venv/lib/python3.12/site-packages"),
        Path("/usr/share/doc"),
    ]

    py_files: list[Path] = []
    for r in py_roots:
        if r.exists():
            py_files.extend(sorted(r.rglob("*.py")))
    html_files: list[Path] = []
    for r in html_roots:
        if r.exists():
            for ext in ("*.html", "*.xml", "*.htm"):
                html_files.extend(sorted(r.rglob(ext)))
                if len(html_files) > 1500:
                    break

    # Interleave 2 Python files per 1 HTML/XML file
    pi = hi = 0
    while pi < len(py_files) or hi < len(html_files):
        for _ in range(2):
            if pi < len(py_files):
                p = py_files[pi]
                pi += 1
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    if len(txt) >= 120:
                        yield txt
                except Exception:
                    pass
        if hi < len(html_files):
            p = html_files[hi]
            hi += 1
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if len(txt) >= 120 and ("<" in txt and ">" in txt):
                    yield txt
            except Exception:
                pass


def prepare_all_corpora(train_mb: float = 8.0) -> dict[str, dict[str, list[str]]]:
    corpora: dict[str, dict[str, list[str]]] = {}
    for lang, pq_path in LOCAL_PARQUETS.items():
        cached = _load_splits(lang)
        if cached is None:
            print(f"[prep] Building {lang} splits from {pq_path.name} ({train_mb} MB train)...", flush=True)
            cached = _collect_by_bytes(_iter_local_parquet(pq_path), train_mb=train_mb)
            _save_splits(lang, cached)
        corpora[lang] = cached

    for lang, cfg in HF_FINEWEB2_CFGS.items():
        cached = _load_splits(lang)
        if cached is None:
            print(f"[prep] Streaming {lang} ({cfg}) from FineWeb-2 ({train_mb} MB train)...", flush=True)
            cached = _collect_by_bytes(_iter_hf_fineweb2(cfg), train_mb=train_mb)
            _save_splits(lang, cached)
        corpora[lang] = cached

    cached_code = _load_splits("Code")
    if cached_code is None:
        print(f"[prep] Collecting local Python + HTML/XML corpus ({train_mb} MB train)...", flush=True)
        cached_code = _collect_by_bytes(_iter_local_code_and_html(), train_mb=train_mb)
        _save_splits("Code", cached_code)
    corpora["Code"] = cached_code

    # Construct matched 50/50 bilingual EN+SV split from cached EN & SV
    en_sp, sv_sp = corpora["EN"], corpora["SV"]
    biling: dict[str, list[str]] = {}
    for k in ("train", "dev", "test"):
        half_en = en_sp[k][: len(en_sp[k]) // 2]
        half_sv = sv_sp[k][: len(sv_sp[k]) // 2]
        merged: list[str] = []
        for a, b in zip(half_en, half_sv):
            merged.append(a)
            merged.append(b)
        biling[k] = merged
    corpora["EN+SV"] = biling

    for lang, sp in corpora.items():
        tb = sum(len(x.encode("utf-8")) for x in sp["train"]) / 1e6
        vb = sum(len(x.encode("utf-8")) for x in sp["test"]) / 1e6
        print(
            f"  [corpus] {lang:5s}: train={len(sp['train']):5d} docs ({tb:.2f} MB), "
            f"test={len(sp['test']):4d} docs ({vb:.2f} MB)",
            flush=True,
        )
    return corpora


def evaluate_existing_swe_llm_anchors(
    sv_train: list[str],
    sv_test: list[str],
    ud_sv_path: Path,
) -> list[dict]:
    """Score existing swe_llm A_64k / B_64k / Bm_64k tokenizers on the exact same SV test split."""
    from tokenizers import Tokenizer

    out: list[dict] = []
    swe_tok_dir = Path("/home/dianegative/swe_llm/tokenizers")
    for name in ("A_64k", "B_64k", "Bm_64k"):
        tj = swe_tok_dir / name / "tokenizer.json"
        if not tj.exists():
            continue
        t = Tokenizer.from_file(str(tj))
        nl = NLTokenizer(mode="B0", base_tok=t, v_total=t.get_vocab_size(), window_W=6, meta={"anchor": name})
        res = evaluate_tokenizer_suite(
            nl, sv_train, sv_test, lang="SV", ud_conllu_path=ud_sv_path, pbp_cuts=500
        )
        res["mode"] = f"swe_llm:{name}"
        out.append(res)
    return out


def _run_id(lang: str, v_total: int, mode: str, W: int, onset: str, policy: str, quota: float) -> str:
    q_s = f"_q{int(round(quota*100))}" if policy == "quota" else ""
    return f"{lang}|V{v_total}|{mode}|W{W}|{onset}|{policy}{q_s}"


def format_markdown_report(records: list[dict], anchors: list[dict], verdict: dict) -> str:
    lines: list[str] = []
    lines.append("# Phase 0 Addendum (`P0.8`): Non-Linear / Discontinuous Tokenization (`Track 3C · NL-Tok`) Audit")
    lines.append("")
    lines.append(f"- **Date:** {time.strftime('%Y-%m-%d %H:%M %Z')}")
    lines.append(f"- **Preregistration:** [`docs/prereg/phase0_addendum_p08_nltok.md`](../../docs/prereg/phase0_addendum_p08_nltok.md)")
    lines.append(f"- **Verdict:** **{verdict['decision']}** — {verdict['summary']}")
    lines.append("")

    # Table 1: Primary V=32768 W=6 late unified comparison across all 6 domains
    lines.append("## 1. Core 6-Domain Matrix (`V = 32,768`, `W = 6`, Late Onset, Unified MDL)")
    lines.append("")
    lines.append(
        "| Domain | Mode | Roundtrip | Bytes/Step | `H1` bpb | `H2` bpb (tot) | Gap bpb | `ΔH2` vs `B0` | `ΔH2` vs `B1-MW` | Disc% | Rényi | PBP Open% | Gold Cap% |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    by_key = {}
    for r in records:
        k = (r["lang"], r["v_total"], r["window_W"], r["meta"].get("onset", "late"), r["meta"].get("disc_policy", "unified"), r["mode"])
        by_key[k] = r

    for lang in ("EN", "SV", "DE", "AR", "HE", "Code"):
        r_b0 = by_key.get((lang, 32768, 6, "late", "none", "B0")) or by_key.get((lang, 32768, 6, "late", "unified", "B0"))
        r_b1 = by_key.get((lang, 32768, 6, "late", "unified", "B1-MW"))
        for mode in VALID_MODES:
            r = None
            for pol in ("unified", "none"):
                r = by_key.get((lang, 32768, 6, "late", pol, mode))
                if r is not None:
                    break
            if r is None:
                continue
            dh2_b0 = (r["h2_total_bpb"] - r_b0["h2_total_bpb"]) if r_b0 else 0.0
            dh2_b1 = (r["h2_total_bpb"] - r_b1["h2_total_bpb"]) if r_b1 else 0.0
            gold = (
                r.get("code_align", {}).get("code_disc_capture_rate", 0.0)
                if lang == "Code"
                else r.get("ud", {}).get("ud_disc_capture_rate", 0.0)
            )
            lines.append(
                f"| {lang} | `{mode}` | {r['roundtrip_exact_rate']*100:.1f}% | {r['bytes_per_lm_step']:.3f} | "
                f"{r['h1_total_bpb']:.4f} | **{r['h2_total_bpb']:.4f}** | {r['gap_cond_bpb']:.4f} | "
                f"{dh2_b0:+.4f} | {dh2_b1:+.4f} | {r['disc_share_of_steps']*100:.1f}% | "
                f"{r['renyi_eff_2p5']:.3f} | {r['pbp_open_frame_rate']*100:.1f}% | {gold*100:.1f}% |"
            )
    lines.append("")

    # Table 2: Small-vocab stress test V=8192
    lines.append("## 2. Small-Vocab Stress Test (`V = 8,192`, `W = 6`, Late Onset, Unified MDL)")
    lines.append("")
    lines.append(
        "| Domain | Mode | Bytes/Step | `H2` bpb (tot) | `ΔH2` vs `B0` | `ΔH2` vs `B1-MW` | Disc% | PBP Open% | Gold Cap% |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lang in ("EN", "SV", "DE", "AR", "HE", "Code"):
        r_b0 = by_key.get((lang, 8192, 6, "late", "none", "B0")) or by_key.get((lang, 8192, 6, "late", "unified", "B0"))
        r_b1 = by_key.get((lang, 8192, 6, "late", "unified", "B1-MW"))
        for mode in VALID_MODES:
            r = None
            for pol in ("unified", "none"):
                r = by_key.get((lang, 8192, 6, "late", pol, mode))
                if r is not None:
                    break
            if r is None:
                continue
            dh2_b0 = (r["h2_total_bpb"] - r_b0["h2_total_bpb"]) if r_b0 else 0.0
            dh2_b1 = (r["h2_total_bpb"] - r_b1["h2_total_bpb"]) if r_b1 else 0.0
            gold = (
                r.get("code_align", {}).get("code_disc_capture_rate", 0.0)
                if lang == "Code"
                else r.get("ud", {}).get("ud_disc_capture_rate", 0.0)
            )
            lines.append(
                f"| {lang} | `{mode}` | {r['bytes_per_lm_step']:.3f} | **{r['h2_total_bpb']:.4f}** | "
                f"{dh2_b0:+.4f} | {dh2_b1:+.4f} | {r['disc_share_of_steps']*100:.1f}% | "
                f"{r['pbp_open_frame_rate']*100:.1f}% | {gold*100:.1f}% |"
            )
    lines.append("")

    # Table 3: No-fix vs Fix ablations (Early vs Late onset, Quota vs Unified, Window W, V=65536)
    lines.append("## 3. Ablations: Early (`0.15·V`) vs. Late (`0.80·V`) Onset, Quota vs. Unified MDL, Window `W`, & `V = 64k`")
    lines.append("")
    lines.append(
        "| Run ID | Bytes/Step | `H1` bpb | `H2` bpb (tot) | Gap bpb | Disc% | CrossPairs | PBP Open% | Intra-Word Lemma Share% | UD/Code Cap% |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in records:
        onset = r["meta"].get("onset", "late")
        pol = r["meta"].get("disc_policy", "unified")
        if onset == "early" or pol == "quota" or r["window_W"] != 6 or r["v_total"] == 65536 or r["lang"] == "EN+SV":
            gold = (
                r.get("code_align", {}).get("code_disc_capture_rate", 0.0)
                if r["lang"] == "Code"
                else r.get("ud", {}).get("ud_disc_capture_rate", 0.0)
            )
            iw = r.get("ud", {}).get("ud_intra_word_lemma_disc_share_rate", 0.0)
            lines.append(
                f"| `{r['run_id']}` | {r['bytes_per_lm_step']:.3f} | {r['h1_total_bpb']:.4f} | "
                f"**{r['h2_total_bpb']:.4f}** | {r['gap_cond_bpb']:.4f} | {r['disc_share_of_steps']*100:.1f}% | "
                f"{r['crossing_pairs']} | {r['pbp_open_frame_rate']*100:.1f}% | {iw*100:.1f}% | {gold*100:.1f}% |"
            )
    lines.append("")

    if anchors:
        lines.append("## 4. Existing `swe_llm` Swedish Anchors on Identical `SV` Test Split")
        lines.append("")
        lines.append("| Anchor | `V` | Bytes/Step | `H1` bpb | `H2` bpb | Rényi | UD Steps/Word |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for a in anchors:
            lines.append(
                f"| `{a['mode']}` | {a['v_total']} | {a['bytes_per_lm_step']:.3f} | {a['h1_total_bpb']:.4f} | "
                f"**{a['h2_total_bpb']:.4f}** | {a['renyi_eff_2p5']:.3f} | {a.get('ud', {}).get('ud_steps_per_word', 0.0):.3f} |"
            )
        lines.append("")

    # Qualitative examples of top discovered discontinuous tokens
    lines.append("## 5. Top Discovered Discontinuous Tokens (`V = 32,768`, `NL2b` & `NL1-fixed`)")
    lines.append("")
    for lang in ("EN", "SV", "DE", "AR", "HE", "Code"):
        for mode in ("NL1-fixed", "NL2b"):
            r = by_key.get((lang, 32768, 6, "late", "unified", mode))
            if r and r.get("top_disc_tokens"):
                ex = ", ".join(f"`{t['repr']}` ({t['test_count']})" for t in r["top_disc_tokens"][:10])
                lines.append(f"- **{lang} `{mode}`:** {ex}")
    lines.append("")
    return "\n".join(lines)


def evaluate_gate(records: list[dict]) -> dict:
    """Evaluate the preregistered GO / CONDITIONAL / KILL gate from phase0_addendum_p08_nltok.md."""
    all_roundtrip_ok = all(r["roundtrip_exact_rate"] == 1.0 for r in records)
    by_k = {}
    for r in records:
        by_k[(r["lang"], r["v_total"], r["window_W"], r["meta"].get("onset", "late"), r["meta"].get("disc_policy", "unified"), r["mode"])] = r

    # Check primary V=32768 W=6 fixed architectures (NL1-fixed, NL1-hybrid, NL2b) across {late, early}
    target_langs = ("SV", "DE", "AR", "HE", "Code")
    winner_details = {}
    for mode in ("NL1-fixed", "NL1-hybrid", "NL2b"):
        wins_32k = []
        wins_8k = []
        for lang in target_langs:
            r_b0 = by_k.get((lang, 32768, 6, "late", "none", "B0")) or by_k.get((lang, 32768, 6, "late", "unified", "B0"))
            r_b1 = by_k.get((lang, 32768, 6, "late", "unified", "B1-MW"))
            for onset in ("late", "early"):
                rm = by_k.get((lang, 32768, 6, onset, "unified", mode))
                if rm and r_b0 and r_b1:
                    if (
                        rm["bytes_per_lm_step"] > r_b0["bytes_per_lm_step"]
                        and rm["h2_total_bpb"] < r_b0["h2_total_bpb"]
                        and rm["h2_total_bpb"] < r_b1["h2_total_bpb"]
                        and rm["pbp_open_frame_rate"] <= 0.25
                    ):
                        wins_32k.append(f"{lang}({onset}: {rm['h2_total_bpb']-r_b1['h2_total_bpb']:+.4f} vs B1-MW)")
                        break
            r_b0_8 = by_k.get((lang, 8192, 6, "late", "none", "B0")) or by_k.get((lang, 8192, 6, "late", "unified", "B0"))
            r_b1_8 = by_k.get((lang, 8192, 6, "late", "unified", "B1-MW"))
            for onset in ("late", "early"):
                rm8 = by_k.get((lang, 8192, 6, onset, "unified", mode))
                if rm8 and r_b0_8 and r_b1_8:
                    if (
                        rm8["bytes_per_lm_step"] > r_b0_8["bytes_per_lm_step"]
                        and rm8["h2_total_bpb"] < r_b0_8["h2_total_bpb"]
                        and rm8["h2_total_bpb"] < r_b1_8["h2_total_bpb"]
                    ):
                        wins_8k.append(f"{lang}({onset})")
                        break
        # Check EN regression <= 1.0%
        en_b0 = by_k.get(("EN", 32768, 6, "late", "none", "B0")) or by_k.get(("EN", 32768, 6, "late", "unified", "B0"))
        en_m = by_k.get(("EN", 32768, 6, "late", "unified", mode))
        en_rel = ((en_m["h2_total_bpb"] / en_b0["h2_total_bpb"]) - 1.0) if (en_m and en_b0) else 0.0
        winner_details[mode] = {
            "wins_32k": wins_32k,
            "wins_8k": wins_8k,
            "en_rel_h2_delta": en_rel,
            "passes_go": (len(wins_32k) >= 2 and en_rel <= 0.01),
        }

    any_go = all_roundtrip_ok and any(v["passes_go"] for v in winner_details.values())
    any_cond = all_roundtrip_ok and any(len(v["wins_32k"]) >= 1 or len(v["wins_8k"]) >= 2 for v in winner_details.values())

    if any_go:
        passing = [m for m, v in winner_details.items() if v["passes_go"]]
        decision = "GO"
        summary = f"100% lossless roundtrip; {', '.join(passing)} cleared preregistered 32k gate on >=2 domains vs both B0 and B1-MW."
    elif any_cond:
        decision = "CONDITIONAL / NARROW GO"
        summary = "100% lossless roundtrip; wins concentrate in targeted small-vocab or specific high-discontinuity regimes (see breakdown)."
    else:
        decision = "KILL"
        summary = "No non-linear architecture beat both B0 and B1-MW on held-out H2 bits/byte on >=2 domains."

    return {
        "decision": decision,
        "summary": summary,
        "all_roundtrip_ok": all_roundtrip_ok,
        "by_mode": winner_details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-mb", type=float, default=8.0, help="MB of train text per domain")
    ap.add_argument("--pbp-cuts", type=int, default=1000, help="Random prefix cuts for PBP audit")
    ap.add_argument("--resume", action="store_true", help="Skip run_ids already present in output JSON")
    args = ap.parse_args()

    t0 = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = "4"

    ud_paths = prepare_ud_files()
    corpora = prepare_all_corpora(train_mb=args.train_mb)

    out_json = OUT_DIR / "p08_nltok_audit.json"
    out_md = OUT_DIR / "p08_nltok_audit.md"

    existing: dict[str, dict] = {}
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text())
        for r in prev.get("records", []):
            existing[r["run_id"]] = r
        print(f"[resume] Loaded {len(existing)} completed runs.", flush=True)

    # Build ordered job queue matching docs/prereg/phase0_addendum_p08_nltok.md
    jobs: list[tuple[str, int, str, int, str, str, float]] = []

    # Sweep 1: Core 6-domain matrix at V=32768 and V=8192, W=6, late, unified
    for v_total in (32768, 8192):
        for lang in ("EN", "SV", "DE", "AR", "HE", "Code"):
            for mode in VALID_MODES:
                pol = "none" if mode == "B0" else "unified"
                jobs.append((lang, v_total, mode, 6, "late", pol, 0.10))

    # Sweep 2a: Early-onset ablation (M27: 0.15*V) on SV, DE, AR, HE, Code at V=32768 (and AR/HE/SV at 8192)
    for lang in ("AR", "HE", "SV", "DE", "Code"):
        for mode in ("B1-MW", "NL1-fixed", "NL1-hybrid", "NL2b"):
            jobs.append((lang, 32768, mode, 6, "early", "unified", 0.10))
    for lang in ("AR", "HE", "SV"):
        for mode in ("B1-MW", "NL1-fixed", "NL2b"):
            jobs.append((lang, 8192, mode, 6, "early", "unified", 0.10))

    # Sweep 2b: Quota ablation (alpha in {5%, 15%}) vs Unified on SV, DE, AR, Code at V=32768
    for lang in ("SV", "DE", "AR", "Code"):
        for mode in ("NL1-raw", "NL1-fixed", "NL2b"):
            for q in (0.05, 0.15):
                jobs.append((lang, 32768, mode, 6, "late", "quota", q))

    # Sweep 3a: Window W in {3, 12} on SV, DE, Code at V=32768
    for lang in ("SV", "DE", "Code"):
        for W in (3, 12):
            for mode in ("NL1-hybrid", "NL2b"):
                jobs.append((lang, 32768, mode, W, "late", "unified", 0.10))

    # Sweep 3b: Large vocab V=65536 on SV, DE, AR, and bilingual EN+SV
    for lang in ("SV", "DE", "AR", "EN+SV"):
        for mode in ("B0", "B1-MW", "NL1-fixed", "NL1-hybrid", "NL2b"):
            pol = "none" if mode == "B0" else "unified"
            jobs.append((lang, 65536, mode, 6, "late", pol, 0.10))

    print(f"[P0.8] Total jobs planned: {len(jobs)}", flush=True)

    base_cache: dict = {}
    records: list[dict] = list(existing.values())
    done_ids = set(existing.keys())

    for idx, (lang, v_total, mode, W, onset, pol, quota) in enumerate(jobs, 1):
        rid = _run_id(lang, v_total, mode, W, onset, pol, quota)
        if rid in done_ids:
            continue
        t_j = time.time()
        sp = corpora[lang]
        tok = train_nl_tokenizer(
            texts=sp["train"],
            mode=mode,
            v_total=v_total,
            window_W=W,
            onset=onset,
            disc_policy="unified" if pol == "none" else pol,
            disc_quota=quota,
            base_tok_cache=base_cache,
            cache_key=lang,
        )
        ud_p = ud_paths.get(lang)
        res = evaluate_tokenizer_suite(
            tok=tok,
            train_docs=sp["train"],
            test_docs=sp["test"],
            lang=lang,
            ud_conllu_path=ud_p,
            pbp_cuts=args.pbp_cuts,
        )
        res["run_id"] = rid
        res["elapsed_s"] = round(time.time() - t_j, 2)
        records.append(res)
        done_ids.add(rid)

        print(
            f"[{idx:3d}/{len(jobs)}] {rid:46s} | rt={res['roundtrip_exact_rate']*100:.0f}% "
            f"B/step={res['bytes_per_lm_step']:.3f} H2={res['h2_total_bpb']:.4f} "
            f"(gap={res['gap_cond_bpb']:.4f}) disc={res['disc_share_of_steps']*100:.1f}% "
            f"pbp_open={res['pbp_open_frame_rate']*100:.1f}% ({res['elapsed_s']:.1f}s)",
            flush=True,
        )

        # Checkpoint incremental JSON every 10 runs
        if len(records) % 10 == 0:
            out_json.write_text(json.dumps({"records": records}, indent=2, ensure_ascii=False))

    # Existing swe_llm anchors on identical SV test split
    print("[P0.8] Evaluating existing swe_llm Swedish anchors (A_64k, B_64k, Bm_64k)...", flush=True)
    anchors = evaluate_existing_swe_llm_anchors(
        corpora["SV"]["train"], corpora["SV"]["test"], ud_paths["SV"]
    )
    for a in anchors:
        print(
            f"  [anchor] {a['mode']:16s} | B/step={a['bytes_per_lm_step']:.3f} H2={a['h2_total_bpb']:.4f}",
            flush=True,
        )

    verdict = evaluate_gate(records)
    payload = {
        "verdict": verdict,
        "total_elapsed_s": round(time.time() - t0, 1),
        "n_runs": len(records),
        "anchors": anchors,
        "records": records,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    md = format_markdown_report(records, anchors, verdict)
    out_md.write_text(md)

    print(f"\n=== P0.8 COMPLETE in {payload['total_elapsed_s']:.1f}s ===", flush=True)
    print(f"VERDICT: {verdict['decision']} — {verdict['summary']}", flush=True)
    print(f"Saved: {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
