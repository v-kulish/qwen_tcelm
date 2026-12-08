"""swe Stage 1: paired-document comparison of two arms across tokenizers, with document-bootstrap CIs (prereg §3 "also
reported", §4 subsets; planner's answers 2026-12-08 noon §B4).

  .venv/bin/python scripts/swe_paired.py --arm swe_B128_s0_d25 --ref swe_A128_s0_d25 [--n-boot 1000] [--out OUT.json]

Inputs: `python -m tcelm.analysis.doc_bpb sc <id> <export> --sets ...` for both runs
(analysis_cache/sc/<id>.json and <id>_per_doc.npz: per-document NLL and scored bytes, documents in the frozen set's
order, which is the same for every tokenizer).
- bpb of an arm on a set = sum NLL / ln 2 / sum of ITS OWN scored bytes (docval's definition). Across tokenizers the
  scored bytes differ per document by the unscored first token of each window, so doc_bpb.paired_delta (which requires
  identical bytes) does not apply; the max relative byte difference is reported.
- Δ = bpb(arm) − bpb(ref); CIs: 1,000 document resamples (the same indices for both arms; rng seed 0), percentile 95%.
- Per-arm CIs on each set (Nynorsk, Old Swedish: prereg §4).
- Byte-position bins: the sc JSON's byte_bins for both arms, side by side (descriptive; no CI).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

LN2 = math.log(2)


def load(run: str):
    js = json.loads(Path(f"analysis_cache/sc/{run}.json").read_text())
    return js, np.load(f"analysis_cache/sc/{run}_per_doc.npz")


def compare(arm: str, ref: str, n_boot: int = 1000) -> dict:
    ja, na = load(arm)
    jr, nr = load(ref)
    rng = np.random.default_rng(0)
    out = {"arm": arm, "ref": ref, "n_boot": n_boot, "sets": {}}
    for s in sorted(set(ja["sets"]) & set(jr["sets"])):
        la, ba = na[f"{s}__nll"], na[f"{s}__bytes"].astype(np.float64)
        lr, br = nr[f"{s}__nll"], nr[f"{s}__bytes"].astype(np.float64)
        assert len(la) == len(lr), (s, len(la), len(lr))
        bpb = lambda l, b: l.sum() / LN2 / b.sum()  # noqa: E731
        a, r = bpb(la, ba), bpb(lr, br)
        idx = rng.integers(0, len(la), (n_boot, len(la)))
        A = la[idx].sum(1) / LN2 / ba[idx].sum(1)
        R = lr[idx].sum(1) / LN2 / br[idx].sum(1)
        ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
        rel = np.abs(ba - br) / np.maximum(br, 1)
        out["sets"][s] = {
            "docs": int(len(la)), "arm_bpb": float(a), "ref_bpb": float(r), "delta": float(a - r),
            "delta_ci95": ci(A - R), "arm_ci95": ci(A), "ref_ci95": ci(R),
            "docs_arm_better": int((la / LN2 / np.maximum(ba, 1) < lr / LN2 / np.maximum(br, 1)).sum()),
            "bytes_arm": int(ba.sum()), "bytes_ref": int(br.sum()), "max_rel_doc_byte_diff": float(rel.max()),
            "check_vs_sc_json": [ja["sets"][s]["bpb"], jr["sets"][s]["bpb"]],
            "byte_bins": {k: {"arm": ja["sets"][s]["byte_bins"][k]["bpb"], "ref": jr["sets"][s]["byte_bins"][k]["bpb"],
                              "delta": ja["sets"][s]["byte_bins"][k]["bpb"] - jr["sets"][s]["byte_bins"][k]["bpb"],
                              "bytes_ref": jr["sets"][s]["byte_bins"][k]["bytes"]}
                          for k in jr["sets"][s]["byte_bins"]},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = compare(a.arm, a.ref, a.n_boot)
    out = Path(a.out or f"reports/swe/paired_{a.arm}_vs_{a.ref}.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"| set | docs | {a.ref} | {a.arm} | Δ (95% CI) | docs where arm is lower |")
    print("|---|---|---|---|---|---|")
    for s, r in res["sets"].items():
        print(f"| {s} | {r['docs']:,} | {r['ref_bpb']:.5f} [{r['ref_ci95'][0]:.4f}, {r['ref_ci95'][1]:.4f}] | "
              f"{r['arm_bpb']:.5f} [{r['arm_ci95'][0]:.4f}, {r['arm_ci95'][1]:.4f}] | {r['delta']:+.5f} "
              f"[{r['delta_ci95'][0]:+.5f}, {r['delta_ci95'][1]:+.5f}] | {r['docs_arm_better']:,} |")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
