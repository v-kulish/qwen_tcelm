#!/usr/bin/env python3
"""P0.8b: Track 3C (NL-Tok) Large-Vocab (32k-512k), Careful Gap Limits & Scope/Data-Informed Audit.

Strictly follows docs/prereg/phase0_addendum_p08b_nltok_scale.md.
CPU-only (0 GPU-hours, safe alongside Spark GPU training via CUDA_VISIBLE_DEVICES="" nice -n 10).

Git clean-tree safety (M23 / launch_guard):
  - All live caches, incremental checkpoints, and live reports are written ONLY inside
    gitignored `data/p08b_nltok/` so `git status` stays 100% clean during long runs.
  - Pass `--publish` (once complete or on demand) to write final artifacts to
    `reports/phase0/p08b_nltok_scale_audit.{json,md}`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("/home/dianegative/qwen_tcelm")
sys.path.insert(0, str(ROOT / "src"))

from tcelm.nltok import evaluate_tokenizer_suite, train_nl_tokenizer

DATA_DIR = ROOT / "data" / "p08b_nltok"
UD_DIR = ROOT / "data" / "p08_nltok" / "ud"
PUB_DIR = ROOT / "reports" / "phase0"
DATA_DIR.mkdir(parents=True, exist_ok=True)
UD_DIR.mkdir(parents=True, exist_ok=True)
PUB_DIR.mkdir(parents=True, exist_ok=True)

CKPT_JSON = DATA_DIR / "p08b_checkpoint.json"
LIVE_MD = DATA_DIR / "p08b_report.md"

LOCAL_PARQUETS = {
    "SV": Path("/home/dianegative/swe_llm/data/tok_sample_v2/fineweb2hq_swe.parquet"),
    "EN": Path("/home/dianegative/swe_llm/data/tok_sample_v2/fineweb_edu.parquet"),
    "DE": Path("/home/dianegative/swe_llm/data/tok_sample_v2/fineweb2hq_deu.parquet"),
}

UD_URLS = {
    "EN": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-test.conllu",
    "SV": "https://raw.githubusercontent.com/UniversalDependencies/UD_Swedish-Talbanken/master/sv_talbanken-ud-test.conllu",
    "DE": "https://raw.githubusercontent.com/UniversalDependencies/UD_German-GSD/master/de_gsd-ud-test.conllu",
}

CORPUS_SIZES_MB = {
    "SV": (80.0, 4.0),
    "EN": (80.0, 4.0),
    "DE": (48.0, 3.0),
    "Code": (16.0, 2.0),
}


def _doc_bucket(text: str) -> str:
    """Deterministic document-hash split (M13): 85% train / 15% test (strictly disjoint)."""
    h = int(hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest(), 16) % 100
    return "train" if h < 85 else "test"


def _iter_local_parquet(path: Path):
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["text"])
        for val in tbl["text"].to_pylist():
            if isinstance(val, str):
                yield val


def _iter_local_code_and_html():
    """Collect authentic Python & HTML/XML files locally (70% Python, 30% HTML/XML)."""
    py_roots = [
        ROOT / "src",
        ROOT / "scripts",
        ROOT / "tests",
        Path("/home/dianegative/swe_llm/src"),
        Path("/home/dianegative/swe_llm/scripts"),
        Path("/usr/lib/python3.12"),
        ROOT / ".venv" / "lib" / "python3.12" / "site-packages",
    ]
    html_roots = [
        ROOT / "docs",
        ROOT / "reports",
        ROOT / ".venv" / "lib" / "python3.12" / "site-packages",
        Path("/usr/share/doc"),
    ]

    py_files: list[Path] = []
    for r in py_roots:
        if r.exists():
            for p in sorted(r.rglob("*.py")):
                py_files.append(p)
                if len(py_files) >= 6000:
                    break
        if len(py_files) >= 6000:
            break

    html_files: list[Path] = []
    for r in html_roots:
        if r.exists():
            for ext in ("*.html", "*.xml", "*.htm"):
                for p in sorted(r.rglob(ext)):
                    html_files.append(p)
                    if len(html_files) >= 2500:
                        break
                if len(html_files) >= 2500:
                    break
        if len(html_files) >= 2500:
            break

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


def _collect_splits(doc_iter, train_mb: float, test_mb: float, max_doc_chars: int = 20000) -> dict[str, list[str]]:
    targets = {"train": int(train_mb * 1024 * 1024), "test": int(test_mb * 1024 * 1024)}
    got = {"train": 0, "test": 0}
    splits: dict[str, list[str]] = {"train": [], "test": []}
    seen: set[bytes] = set()
    for raw in doc_iter:
        if not raw or len(raw) < 80:
            continue
        text = raw[:max_doc_chars]
        dh = hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()
        if dh in seen:
            continue
        seen.add(dh)
        bkt = _doc_bucket(text)
        if got[bkt] >= targets[bkt]:
            if got["train"] >= targets["train"] and got["test"] >= targets["test"]:
                break
            continue
        splits[bkt].append(text)
        got[bkt] += len(text.encode("utf-8"))
    return splits


def load_or_build_corpus(lang: str) -> dict[str, list[str]]:
    cache_path = DATA_DIR / f"{lang}_splits.json"
    if cache_path.exists():
        sp = json.loads(cache_path.read_text())
    else:
        tr_mb, te_mb = CORPUS_SIZES_MB[lang]
        print(f"[prep] Building {lang} corpus ({tr_mb:.0f} MB train / {te_mb:.0f} MB test)...", flush=True)
        if lang == "Code":
            sp = _collect_splits(_iter_local_code_and_html(), tr_mb, te_mb)
        else:
            sp = _collect_splits(_iter_local_parquet(LOCAL_PARQUETS[lang]), tr_mb, te_mb)
        cache_path.write_text(json.dumps(sp, ensure_ascii=False))
    tb = sum(len(x.encode("utf-8")) for x in sp["train"]) / 1e6
    vb = sum(len(x.encode("utf-8")) for x in sp["test"]) / 1e6
    print(f"  [corpus] {lang:4s}: train={len(sp['train']):6d} docs ({tb:.2f} MB), test={len(sp['test']):4d} docs ({vb:.2f} MB)", flush=True)
    return sp


def prepare_ud_files() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for lang, url in UD_URLS.items():
        dst = UD_DIR / f"{lang}.conllu"
        if not dst.exists() or dst.stat().st_size < 10_000:
            print(f"[prep] Downloading UD {lang} -> {dst.name} ...", flush=True)
            urllib.request.urlretrieve(url, dst)
        paths[lang] = dst
    return paths


def build_jobs(smoke: bool = False) -> list[dict]:
    """Construct the preregistered P0.8b experiment matrix grouped by language for optimal cache reuse."""
    if smoke:
        return [
            dict(grid="smoke", lang="SV", v_total=32768, mode="B1-MW", onset="cap64k", policy="unified", quota=0.0, W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=0.0, max_h=None, ban_punct=False, tag="smoke_b1mw_32k"),
            dict(grid="smoke", lang="SV", v_total=32768, mode="NL1-fixed", onset="cap64k", policy="unified", quota=0.0, W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=None, ban_punct=True, tag="smoke_nl1f_32k"),
            dict(grid="smoke", lang="SV", v_total=131072, mode="NL1-fixed", onset="cap64k", policy="unified", quota=0.0, W=4, fixed_gaps=(1, 2), scope="entropy_clause", min_pmi=2.5, max_h=None, ban_punct=True, tag="smoke_nl1f_ent_128k"),
        ]

    jobs: list[dict] = []

    def add(grid, lang, v_total, mode, onset="cap64k", policy="unified", quota=0.0, W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=0.0, max_h=None, ban_punct=False, tag=""):
        jobs.append(
            dict(
                grid=grid,
                lang=lang,
                v_total=v_total,
                mode=mode,
                onset=onset,
                policy=policy,
                quota=quota,
                W=W,
                fixed_gaps=tuple(fixed_gaps),
                scope=scope,
                min_pmi=min_pmi,
                max_h=max_h,
                ban_punct=ban_punct,
                tag=tag,
            )
        )

    # 1) Code (16 MB): V in {32k, 131k} — fastest domain first for immediate signal
    for v_total, onset in [(32768, "late"), (131072, "cap64k")]:
        add("grid2_code", "Code", v_total, "B0", onset=onset, tag=f"code_v{v_total//1024}k_b0")
        add("grid2_code", "Code", v_total, "B1-MW", onset=onset, tag=f"code_v{v_total//1024}k_b1mw")
        add("grid2_code", "Code", v_total, "NL1-fixed", onset=onset, W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=0.0, ban_punct=False, tag=f"code_v{v_total//1024}k_nl1f_raw")
        add("grid2_code", "Code", v_total, "NL1-fixed", onset=onset, W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.0, ban_punct=True, tag=f"code_v{v_total//1024}k_nl1f_clause_g12")
        add("grid2_code", "Code", v_total, "NL1-fixed", onset=onset, W=4, fixed_gaps=(1, 2, 3, 4), scope="punct_clause", min_pmi=2.5, ban_punct=True, tag=f"code_v{v_total//1024}k_nl1f_clause_g1234")
        add("grid2_code", "Code", v_total, "NL1-fixed", onset=onset, W=4, fixed_gaps=(1, 2), scope="entropy_clause", min_pmi=2.0, ban_punct=True, tag=f"code_v{v_total//1024}k_nl1f_ent_g12")
        add("grid2_code", "Code", v_total, "NL2b", onset=onset, W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.0, max_h=1.25, ban_punct=True, tag=f"code_v{v_total//1024}k_nl2b_clause_h1p25")

    # 2) DE (48 MB): V = 131k Satzklammer & scope/heuristic test
    add("grid2_de", "DE", 131072, "B0", onset="cap64k", tag="de_128k_b0")
    add("grid2_de", "DE", 131072, "B1-MW", onset="cap64k", tag="de_128k_b1mw_cap64k")
    add("grid2_de", "DE", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=0.0, ban_punct=False, tag="de_128k_nl1f_raw")
    add("grid2_de", "DE", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, ban_punct=True, tag="de_128k_nl1f_clause_g12")
    add("grid2_de", "DE", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="phrase_punct", min_pmi=2.5, ban_punct=True, tag="de_128k_nl1f_phrase_g12")
    add("grid2_de", "DE", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="entropy_clause", min_pmi=2.5, ban_punct=True, tag="de_128k_nl1f_ent_g12")
    add("grid2_de", "DE", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2, 3, 4), scope="punct_clause", min_pmi=3.0, ban_punct=True, tag="de_128k_nl1f_clause_g1234")
    add("grid2_de", "DE", 131072, "NL2b", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=1.25, ban_punct=True, tag="de_128k_nl2b_clause_h1p25")

    # 3) SV (80 MB): Grid 1 (32k, 128k, 256k, 512k) + full Grid 2 heuristic/gap ablation at 128k
    for v_total in (32768, 131072, 262144, 524288):
        vk = v_total // 1024
        add("grid1_scale", "SV", v_total, "B0", onset="cap64k", tag=f"sv_{vk}k_b0")
        add("grid1_scale", "SV", v_total, "B1-MW", onset="cap64k", tag=f"sv_{vk}k_b1mw_cap64k")
        if v_total in (131072, 262144):
            add("grid1_scale", "SV", v_total, "B1-MW", onset="late", tag=f"sv_{vk}k_b1mw_late")
        add("grid1_scale", "SV", v_total, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, ban_punct=True, tag=f"sv_{vk}k_nl1f_clause_g12")
        add("grid1_scale", "SV", v_total, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2, 3, 4), scope="punct_clause", min_pmi=3.0, ban_punct=True, tag=f"sv_{vk}k_nl1f_clause_g1234")
        add("grid1_scale", "SV", v_total, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="entropy_clause", min_pmi=2.5, ban_punct=True, tag=f"sv_{vk}k_nl1f_ent_g12")
        add("grid1_scale", "SV", v_total, "NL2b", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=1.25, ban_punct=True, tag=f"sv_{vk}k_nl2b_clause_h1p25")

    # SV 128k single-lever Grid 2 ablations
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=0.0, ban_punct=False, tag="sv_128k_abl_doc_raw")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=2.5, ban_punct=True, tag="sv_128k_abl_doc_pmi2p5")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="phrase_punct", min_pmi=2.5, ban_punct=True, tag="sv_128k_abl_phrase_pmi2p5")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=0.0, ban_punct=False, tag="sv_128k_abl_clause_pmi0_noban")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=0.0, ban_punct=True, tag="sv_128k_abl_clause_pmi0_ban")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=3.5, ban_punct=True, tag="sv_128k_abl_clause_pmi3p5")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1,), scope="punct_clause", min_pmi=2.5, ban_punct=True, tag="sv_128k_abl_clause_g1only")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", policy="quota", quota=0.05, W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=3.0, ban_punct=True, tag="sv_128k_abl_clause_q5")
    add("grid2_sv_ablate", "SV", 131072, "NL1-fixed", onset="cap64k", policy="quota", quota=0.10, W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=3.0, ban_punct=True, tag="sv_128k_abl_clause_q10")
    add("grid2_sv_ablate", "SV", 131072, "NL2b", onset="cap64k", W=2, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=None, ban_punct=True, tag="sv_128k_abl_nl2b_w2")
    add("grid2_sv_ablate", "SV", 131072, "NL2b", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=None, ban_punct=True, tag="sv_128k_abl_nl2b_w4_nocap")
    add("grid2_sv_ablate", "SV", 131072, "NL2b", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=1.0, ban_punct=True, tag="sv_128k_abl_nl2b_w4_h1p0")
    add("grid2_sv_ablate", "SV", 131072, "NL2b", onset="cap64k", W=6, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=1.5, ban_punct=True, tag="sv_128k_abl_nl2b_w6_h1p5")

    # 4) EN (80 MB): Grid 1 (32k, 128k, 256k, 512k) + key Grid 2 ablations at 128k
    for v_total in (32768, 131072, 262144, 524288):
        vk = v_total // 1024
        add("grid1_scale", "EN", v_total, "B0", onset="cap64k", tag=f"en_{vk}k_b0")
        add("grid1_scale", "EN", v_total, "B1-MW", onset="cap64k", tag=f"en_{vk}k_b1mw_cap64k")
        if v_total in (131072, 262144):
            add("grid1_scale", "EN", v_total, "B1-MW", onset="late", tag=f"en_{vk}k_b1mw_late")
        add("grid1_scale", "EN", v_total, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, ban_punct=True, tag=f"en_{vk}k_nl1f_clause_g12")
        add("grid1_scale", "EN", v_total, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2, 3, 4), scope="punct_clause", min_pmi=3.0, ban_punct=True, tag=f"en_{vk}k_nl1f_clause_g1234")
        add("grid1_scale", "EN", v_total, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="entropy_clause", min_pmi=2.5, ban_punct=True, tag=f"en_{vk}k_nl1f_ent_g12")
        add("grid1_scale", "EN", v_total, "NL2b", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=1.25, ban_punct=True, tag=f"en_{vk}k_nl2b_clause_h1p25")

    add("grid2_en_ablate", "EN", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="doc", min_pmi=0.0, ban_punct=False, tag="en_128k_abl_doc_raw")
    add("grid2_en_ablate", "EN", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="phrase_punct", min_pmi=2.5, ban_punct=True, tag="en_128k_abl_phrase_pmi2p5")
    add("grid2_en_ablate", "EN", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=3.5, ban_punct=True, tag="en_128k_abl_clause_pmi3p5")
    add("grid2_en_ablate", "EN", 131072, "NL1-fixed", onset="cap64k", W=4, fixed_gaps=(1,), scope="punct_clause", min_pmi=2.5, ban_punct=True, tag="en_128k_abl_clause_g1only")
    add("grid2_en_ablate", "EN", 131072, "NL2b", onset="cap64k", W=2, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=None, ban_punct=True, tag="en_128k_abl_nl2b_w2")
    add("grid2_en_ablate", "EN", 131072, "NL2b", onset="cap64k", W=4, fixed_gaps=(1, 2), scope="punct_clause", min_pmi=2.5, max_h=1.0, ban_punct=True, tag="en_128k_abl_nl2b_w4_h1p0")

    return jobs


def write_markdown_report(results: list[dict], out_md: Path, elapsed_s: float) -> None:
    lines: list[str] = []
    lines.append("# Phase 0 Addendum B (`P0.8b`): Large-Vocab (`32k–512k`) & Data-Informed Non-Linear Tokenization Audit\n")
    lines.append(f"- **Total completed runs:** {len(results)} (CPU-only, `0` GPU-hours, wall `{elapsed_s/60:.1f} min`)")
    rt_ok = sum(1 for r in results if abs(r["roundtrip_exact_rate"] - 1.0) < 1e-12)
    lines.append(f"- **100.0% byte-exact lossless round-trip:** `{rt_ok}/{len(results)}` runs\n")

    # Table 1: Large-Vocab Scaling (SV & EN, 32k -> 512k)
    lines.append("## 1. Large-Vocab Scaling (`V ∈ {32k, 128k, 256k, 512k}` on `80 MB` `SV` & `EN`)\n")
    for lang in ("SV", "EN"):
        sub = [r for r in results if r["lang"] == lang and r["job"]["grid"] == "grid1_scale"]
        if not sub:
            continue
        lines.append(f"### `{lang}` (`80 MB` train / `4 MB` test)\n")
        lines.append("| V | Tag | Mode | Onset | Scope | B/step | H1 | H2_abs | H2_WB | **H2_KN** | BigramHit | Rényi | PBP_open | Clause_open | UD_cap | Disc% |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(sub, key=lambda x: (x["v_total"], x["job"]["tag"])):
            j = r["job"]
            ud_cap = r.get("ud", {}).get("ud_disc_capture_rate", 0.0)
            lines.append(
                f"| {r['v_total']//1024}k | `{j['tag']}` | `{r['mode']}` | {j['onset']} | {j['scope']} "
                f"| {r['bytes_per_lm_step']:.3f} | {r['h1_total_bpb']:.4f} | {r['h2_total_bpb']:.4f} "
                f"| {r['h2_wb_total_bpb']:.4f} | **{r['h2_kn_total_bpb']:.4f}** | {100*r['bigram_hit_rate']:.1f}% "
                f"| {r['renyi_eff_2p5']:.4f} | {100*r['pbp_open_frame_rate']:.1f}% "
                f"| {100*r['pbp_clause_open_frame_rate']:.1f}% | {100*ud_cap:.1f}% | {100*r['disc_share_of_steps']:.1f}% |"
            )
        lines.append("")

    # Table 2: Single-Lever Heuristic & Gap Ablation (V=128k on SV, EN, DE + Code 32k/128k)
    lines.append("## 2. Gap-Limit & Data-Informed Heuristic Ablations (`V = 128k` on `SV`, `EN`, `DE`; `32k/128k` `Code`)\n")
    for lang, grid_set in [("SV", {"grid1_scale", "grid2_sv_ablate"}), ("EN", {"grid1_scale", "grid2_en_ablate"}), ("DE", {"grid2_de"}), ("Code", {"grid2_code"})]:
        sub = [r for r in results if r["lang"] == lang and r["job"]["grid"] in grid_set and (lang == "Code" or r["v_total"] == 131072)]
        if not sub:
            continue
        lines.append(f"### `{lang}`\n")
        lines.append("| V | Tag | Mode | Scope | PMI | Gaps/W | B/step | H1 | H2_WB | **H2_KN** | Rényi | PBP_open | Clause_open | Align% | Top Disc |")
        lines.append("|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in sorted(sub, key=lambda x: (x["v_total"], x["h2_kn_total_bpb"])):
            j = r["job"]
            align = (
                r.get("code_align", {}).get("code_disc_capture_rate", 0.0)
                if lang == "Code"
                else r.get("ud", {}).get("ud_disc_capture_rate", 0.0)
            )
            g_str = f"g={j['fixed_gaps']}" if r["mode"] == "NL1-fixed" else f"W={j['W']},H<={j['max_h']}"
            top3 = ", ".join(f"`{t['repr']}`" for t in r.get("top_disc_tokens", [])[:3])
            lines.append(
                f"| {r['v_total']//1024}k | `{j['tag']}` | `{r['mode']}` | {j['scope']} | {j['min_pmi']:.1f} | {g_str} "
                f"| {r['bytes_per_lm_step']:.3f} | {r['h1_total_bpb']:.4f} | {r['h2_wb_total_bpb']:.4f} "
                f"| **{r['h2_kn_total_bpb']:.4f}** | {r['renyi_eff_2p5']:.4f} | {100*r['pbp_open_frame_rate']:.1f}% "
                f"| {100*r['pbp_clause_open_frame_rate']:.1f}% | {100*align:.1f}% | {top3} |"
            )
        lines.append("")

    # Table 3: Delta summary vs B0 and B1-MW (cap64k) across every (lang, V) cell
    lines.append("## 3. Best `NL` vs. `B0` and `B1-MW` Summary (`Δ = NL − Baseline`; negative BPB / positive B/step = WIN)\n")
    lines.append("| Lang | V | Best NL Tag | ΔB/step vs B1 | ΔH1 vs B1 | ΔH2_WB vs B1 | **ΔH2_KN vs B1** | **ΔH2_KN vs B0** | Clause_open | Gate Signal |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    cells = sorted({(r["lang"], r["v_total"]) for r in results})
    for lang, vt in cells:
        cell = [r for r in results if r["lang"] == lang and r["v_total"] == vt]
        b0 = next((r for r in cell if r["mode"] == "B0"), None)
        b1 = next((r for r in cell if r["mode"] == "B1-MW" and r["job"]["onset"] != "late"), None) or next((r for r in cell if r["mode"] == "B1-MW"), None)
        nls = [r for r in cell if r["mode"] not in ("B0", "B1-MW")]
        if not (b1 and nls):
            continue
        best = min(nls, key=lambda r: r["h2_kn_total_bpb"])
        db = best["bytes_per_lm_step"] - b1["bytes_per_lm_step"]
        dh1 = best["h1_total_bpb"] - b1["h1_total_bpb"]
        dwb = best["h2_wb_total_bpb"] - b1["h2_wb_total_bpb"]
        dkn = best["h2_kn_total_bpb"] - b1["h2_kn_total_bpb"]
        dkn0 = (best["h2_kn_total_bpb"] - b0["h2_kn_total_bpb"]) if b0 else float("nan")
        c_open = best["pbp_clause_open_frame_rate"]
        if db > 0 and dh1 < 0 and dkn <= 0.0 and c_open == 0.0:
            sig = "STRICT WIN"
        elif db > 0 and dh1 < 0 and dkn <= 0.0020 and c_open == 0.0:
            sig = "TIE-BREAKER ELIGIBLE"
        else:
            sig = "TRAILS B1-MW"
        lines.append(
            f"| `{lang}` | {vt//1024}k | `{best['job']['tag']}` | {db:+.3f} | {dh1:+.4f} | {dwb:+.4f} "
            f"| **{dkn:+.4f}** | {dkn0:+.4f} | {100*c_open:.1f}% | {sig} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Resume from data/p08b_nltok/p08b_checkpoint.json")
    ap.add_argument("--smoke", action="store_true", help="Run 3-job timing & memory sanity check only")
    ap.add_argument("--publish", action="store_true", help="Copy completed checkpoint & report into reports/phase0/")
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--pbp-cuts", type=int, default=600)
    args = ap.parse_args()

    if args.publish and not args.resume and not args.smoke:
        if not CKPT_JSON.exists():
            raise SystemExit(f"No checkpoint found at {CKPT_JSON}")
        shutil.copy2(CKPT_JSON, PUB_DIR / "p08b_nltok_scale_audit.json")
        if LIVE_MD.exists():
            shutil.copy2(LIVE_MD, PUB_DIR / "p08b_nltok_scale_audit.md")
        print(f"[publish] Copied P0.8b artifacts to {PUB_DIR}", flush=True)
        return

    t0 = time.time()
    ud_paths = prepare_ud_files()
    jobs = build_jobs(smoke=args.smoke)

    ckpt_path = (DATA_DIR / "p08b_smoke.json") if args.smoke else CKPT_JSON
    md_path = (DATA_DIR / "p08b_smoke.md") if args.smoke else LIVE_MD

    results: list[dict] = []
    done_tags: set[str] = set()
    if args.resume and ckpt_path.exists():
        saved = json.loads(ckpt_path.read_text())
        results = saved.get("results", [])
        done_tags = {r["job"]["tag"] for r in results}
        print(f"[resume] Loaded {len(results)} completed runs from {ckpt_path}", flush=True)

    print(f"[p0.8b] Starting {len(jobs)} jobs ({len(done_tags)} already done, smoke={args.smoke})", flush=True)

    cur_lang: str | None = None
    cur_splits: dict[str, list[str]] = {}
    base_tok_cache: dict = {}
    base_enc_cache: dict = {}

    for idx, job in enumerate(jobs, 1):
        tag = job["tag"]
        if tag in done_tags:
            continue
        lang = job["lang"]
        if lang != cur_lang:
            # Release previous language corpus & caches cleanly to keep RAM bounded
            base_tok_cache.clear()
            base_enc_cache.clear()
            cur_splits.clear()
            gc.collect()
            cur_lang = lang
            cur_splits = load_or_build_corpus(lang)

        tr_docs = cur_splits["train"]
        te_docs = cur_splits["test"]
        wall_chars = "\n\r;" if lang == "Code" else ".!?;\n\r"
        jt0 = time.time()

        tok = train_nl_tokenizer(
            tr_docs,
            mode=job["mode"],
            v_total=job["v_total"],
            window_W=job["W"],
            onset=job["onset"],
            disc_policy=job["policy"],
            disc_quota=job["quota"],
            fixed_gaps=job["fixed_gaps"],
            min_count=args.min_count,
            scope_mode=job["scope"],
            clause_wall_chars=wall_chars,
            min_pmi=job["min_pmi"],
            max_gap_entropy=job["max_h"],
            ban_punct_pairs=job["ban_punct"],
            base_tok_cache=base_tok_cache,
            base_enc_cache=base_enc_cache,
            cache_key=lang,
        )
        t_train = time.time() - jt0

        ev0 = time.time()
        res = evaluate_tokenizer_suite(
            tok=tok,
            train_docs=tr_docs,
            test_docs=te_docs,
            lang=lang,
            ud_conllu_path=ud_paths.get(lang),
            pbp_cuts=args.pbp_cuts,
            max_train_eval_docs=None,  # Fit full 16-80 MB corpus for unbiased Kneser-Ney / Witten-Bell!
        )
        t_eval = time.time() - ev0
        res["job"] = job
        res["train_s"] = round(t_train, 2)
        res["eval_s"] = round(t_eval, 2)
        assert abs(res["roundtrip_exact_rate"] - 1.0) < 1e-12, f"LOSSY ROUNDTRIP on {tag}: {res['roundtrip_exact_rate']}"

        results.append(res)
        done_tags.add(tag)

        print(
            f"[{idx:02d}/{len(jobs):02d}] {tag:34s} V={job['v_total']//1024:3d}k "
            f"act={res['actual_vocab_size']:6d} B/st={res['bytes_per_lm_step']:.3f} "
            f"H1={res['h1_total_bpb']:.4f} WB={res['h2_wb_total_bpb']:.4f} KN={res['h2_kn_total_bpb']:.4f} "
            f"hit={100*res['bigram_hit_rate']:4.1f}% cl_open={100*res['pbp_clause_open_frame_rate']:.1f}% "
            f"({t_train:.1f}s+{t_eval:.1f}s)",
            flush=True,
        )

        # Save incremental checkpoint inside gitignored data/p08b_nltok/ every 2 runs
        if len(results) % 2 == 0 or idx == len(jobs):
            payload = {
                "prereg": "docs/prereg/phase0_addendum_p08b_nltok_scale.md",
                "elapsed_s": round(time.time() - t0, 1),
                "n_completed": len(results),
                "n_total": len(jobs),
                "results": results,
            }
            tmp = ckpt_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
            tmp.replace(ckpt_path)
            write_markdown_report(results, md_path, time.time() - t0)

        del tok
        gc.collect()

    elapsed = time.time() - t0
    print(f"[p0.8b] DONE: {len(results)}/{len(jobs)} runs in {elapsed/60:.1f} min -> {ckpt_path}", flush=True)
    if args.publish and not args.smoke:
        shutil.copy2(ckpt_path, PUB_DIR / "p08b_nltok_scale_audit.json")
        shutil.copy2(md_path, PUB_DIR / "p08b_nltok_scale_audit.md")
        print(f"[publish] Copied final P0.8b artifacts to {PUB_DIR}", flush=True)


if __name__ == "__main__":
    main()
