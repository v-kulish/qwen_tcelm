"""The swe benchmark and minimal-pair harness for any HF causal LM (the planner's task 2026-12-09 evening §6.3).
Additive: it calls the existing paths (`tcelm.eval.run` bench, `tcelm.eval.minimal_pairs`) with the swe runs'
settings (`scripts/swe_bench_h100.sh`), so on a swe export with no document start it reproduces their numbers.

  python -m tcelm.eval.swe_harness --model <HF dir | hub id> --out-dir DIR [--name NAME] [--revision R]
      [--jobs k0 k5 mp gate] [--doc-start eos|bos|<id>] [--tokenizer swe:<name>] [--batch-size 16] [--raw <DaLAJ root>]

- k0 / k5: the 20 Swedish tasks (swe_bench + swe_bench_extra, src/tcelm/eval/swe_bench) at zero / five shots, float32
  log-softmax, per-item output (`<name>_k0.items.jsonl.gz`). lm-eval shares a context's forward pass across choices
  with one-token continuations (its logits cache), which is the prefix sharing that keeps results exact; longer
  continuations are scored as full sequences.
- mp: swe_blimp and DaLAJ pairs, the registered scoring (a lone document-start token before each sentence: EOS by
  default). gate: Stage 2's gated scoring ("Här är en mening." before, "." only where neither sentence has final
  punctuation, then EOS).
- --doc-start: one token before every context (Prelude: eos, i.e. <eos> + text); default none, as for our exports
  (benchmarks) and the registered lone EOS (minimal pairs). --tokenizer: a swe tokenizer for a model whose HF
  tokenizer.json is not its encoder (swe B-family exports name theirs in tcelm_export.json already).
Each output is skipped if it exists, so the harness is resumable.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--revision", default="")
    ap.add_argument("--jobs", nargs="+", default=["k0", "k5", "mp", "gate"])
    ap.add_argument("--doc-start", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--batch-size", default="16")
    ap.add_argument("--raw", default="data/raw_decontam", help="DaLAJ: swe_llm raw data root")
    ap.add_argument("--limit", type=int, default=0, help="smokes only")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    name = a.name or Path(a.model.rstrip("/")).name
    py = sys.executable
    common = (["--revision", a.revision] if a.revision else []) + (["--tokenizer", a.tokenizer] if a.tokenizer else [])
    ds = ["--doc-start", a.doc_start] if a.doc_start else []
    lim = ["--limit", str(a.limit)] if a.limit else []
    steps = []
    for job in a.jobs:
        if job in ("k0", "k5"):
            o = out / f"{name}_{job}.json"
            steps.append((o, [py, "-m", "tcelm.eval.run", "bench", "--model", a.model, "--tasks", "swe_bench",
                              "swe_bench_extra", *(["--num-fewshot", "5"] if job == "k5" else []), "--include-path",
                              str(ROOT / "src/tcelm/eval/swe_bench"), "--batch-size", a.batch_size, "--softmax-dtype",
                              "float32", "--out", str(o), "--per-item", str(o.with_suffix("")) + ".items.jsonl.gz",
                              *common, *ds, *lim]))
        elif job in ("mp", "gate"):
            for s in ("swe_blimp", "dalaj_pairs"):
                args = ["--end", "none"] if job == "mp" else ["--end", "pair", "--prefix", "Här är en mening."]
                o = out / f"{name}_{s}{'_gated' if job == 'gate' else ''}.json"
                steps.append((o, [py, "-m", "tcelm.eval.minimal_pairs", "--model", a.model, "--set", s, *args,
                                  *(["--raw", a.raw] if s == "dalaj_pairs" else []), "--out", str(o), "--per-item",
                                  str(o.with_suffix("")) + ".items.jsonl.gz", *ds, *lim]))
        else:
            raise SystemExit(f"unknown job {job}")
    if a.tokenizer and any(j in ("mp", "gate") for j in a.jobs):
        raise SystemExit("--tokenizer applies to the benchmarks; minimal pairs read the export's tcelm_export.json")
    failed = 0
    for o, cmd in steps:
        if o.exists():
            print(f"[harness] skip {o} (exists)")
            continue
        t0 = time.time()
        with open(out / "logs" / (o.stem + ".log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[harness] {'done' if rc == 0 else 'FAILED'} {o} in {time.time() - t0:.0f} s", flush=True)
        failed += rc != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
