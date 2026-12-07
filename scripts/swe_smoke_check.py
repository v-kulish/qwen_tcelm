"""Check a swe smoke run (swe integration §3.1).

  .venv/bin/python scripts/swe_smoke_check.py runs/swe_smoke_<name> [--bench-task hellaswag] [--bench-limit 8]

1. finite training losses and grad norms; the loss falls (mean of the last 10 steps < mean of the first 10);
2. the final export carries the stream's tokenizer (tcelm_export.json "tokenizer"; tokenizer.json byte-identical to
   the release tokenizer's) and reloads: our loader's forward on 2 val documents matches the final checkpoint's (cosine
   of the final hidden states > 0.999; BF16 export weights);
3. docval on the export: the tokenizer check (packed tokens == adapter encoding, token bytes == doc_nbytes) on 200
   documents of val_small, and a finite bpb;
4. both benchmark paths load the export with the tokenizer adapter and score a few items (bench and bench-internal);
5. model C (model.metadata): the metadata tables moved from zero, the in-training validation logged <set>_meta, and the
   export holds no metadata table.
-> runs/<run>/swe_smoke_check.json; exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bench-task", default="hellaswag")
    ap.add_argument("--bench-limit", type=int, default=8)
    a = ap.parse_args()
    from tcelm.config import load_config
    from tcelm.data.loader import ValStream
    from tcelm.eval.run import load_model
    from tcelm.model.model import TCELM, set_compile
    from tcelm.tokenizer import resolve_tokenizer_dir
    from tcelm.train import checkpoint as C

    run = Path(a.run)
    res: dict = {"run": str(run), "checks": {}}
    rows = [json.loads(x) for x in open(run / "metrics.jsonl") if x.strip()]
    tr = [r for r in rows if "loss" in r and "grad_norm" in r and "event" not in r]
    first, last = np.mean([r["loss"] for r in tr[:10]]), np.mean([r["loss"] for r in tr[-10:]])
    res["checks"]["finite_and_falling"] = bool(all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in tr)
                                               and last < first)
    res["loss_first10_last10"] = [float(first), float(last)]
    res["steps"] = len(tr)
    tps = [r.get("tokens_per_s") for r in tr[5:] if r.get("tokens_per_s")]
    res["tokens_per_s_median"] = float(np.median(tps)) if tps else None
    cfg = load_config(str(run / "config.resolved.yaml"))
    tdir = resolve_tokenizer_dir(cfg.data.tokenizer)
    exp = sorted((run / "exports").glob("*"))[-1]
    meta = json.loads((exp / "tcelm_export.json").read_text())
    res["export"] = str(exp)
    res["checks"]["export_tokenizer"] = bool(meta.get("tokenizer") == cfg.data.tokenizer
                                             and sha(exp / "tokenizer.json") == sha(tdir / "tokenizer.json"))
    # reload: export (our loader) vs the final checkpoint
    ck = sorted(p for p in (run / "checkpoints").glob("step_*") if (p / "COMPLETE").exists())[-1]
    m_ck = TCELM(cfg.model, init_seed=None)
    C.load_checkpoint(ck, m_ck, optimizer=None, restore_rng=False)
    m_ck = m_ck.cuda().eval()
    m_ex, _ = load_model(exp)
    set_compile(False)
    vs = ValStream(cfg.data.val_dir, "val_small")
    ids = torch.from_numpy(vs.read(0, 2048).astype(np.int64)).cuda()
    cu = torch.tensor([0, 1024, 2048], dtype=torch.int32, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h1, h2 = m_ck(ids, cu, max_seqlen=1024).hidden.float(), m_ex(ids, cu, max_seqlen=1024).hidden.float()
    cos = float(torch.nn.functional.cosine_similarity(h1.flatten(), h2.flatten(), dim=0))
    res["export_reload_cosine"] = cos
    res["checks"]["export_reload"] = cos > 0.999
    if cfg.model.metadata:
        from safetensors.torch import load_file

        moved = float(m_ck.genre_emb.weight.abs().sum() + m_ck.era_emb.weight.abs().sum())
        keys = load_file(exp / "model.safetensors").keys()
        res["metadata"] = {"tables_abs_sum": moved, "val_meta_logged": any("val/val_small_meta/bpb" in r for r in rows),
                           "export_has_tables": any("_emb." in k for k in keys)}
        res["checks"]["metadata"] = bool(moved > 0 and res["metadata"]["val_meta_logged"]
                                         and not res["metadata"]["export_has_tables"])
    del m_ck, m_ex
    torch.cuda.empty_cache()
    # docval with the tokenizer check
    out = run / "swe_smoke_docval.json"
    r = subprocess.run([sys.executable, "-m", "tcelm.eval.run", "docval", "--ckpt", str(exp), "--sets", "val_small",
                        "--max-docs", "200", "--check-docs", "200", "--out", str(out)], cwd=ROOT, capture_output=True,
                       text=True)
    dv = json.loads(out.read_text())["sets"]["val_small"] if r.returncode == 0 and out.exists() else {"error": r.stderr[-1500:]}
    res["docval"] = dv
    tc = dv.get("tokenizer_check", {})
    res["checks"]["docval_exact_bytes"] = bool(tc and tc["docs"] == tc["token_match"] == tc["bytes_match"] == 200
                                               and math.isfinite(dv.get("bpb", float("nan"))))
    # both benchmark paths, tokenizer adapter
    for mode in ("bench", "bench-internal"):
        o = run / f"swe_smoke_{mode}.json"
        r = subprocess.run([sys.executable, "-m", "tcelm.eval.run", mode, "--model", str(exp), "--tasks", a.bench_task,
                            "--limit", str(a.bench_limit), "--batch-size", "4", "--out", str(o)], cwd=ROOT,
                           capture_output=True, text=True)
        ok = r.returncode == 0 and o.exists()
        b = json.loads(o.read_text()) if ok else {"error": r.stderr[-1500:]}
        res[mode] = {k: b.get(k) for k in ("tokenizer", "tasks", "error") if k in b}
        res["checks"][f"{mode}_adapter"] = bool(ok and b.get("tokenizer") == cfg.data.tokenizer)
    res["pass"] = all(res["checks"].values())
    (run / "swe_smoke_check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"run": res["run"], "checks": res["checks"], "loss": res["loss_first10_last10"],
                      "tok_s": res["tokens_per_s_median"], "pass": res["pass"]}))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
