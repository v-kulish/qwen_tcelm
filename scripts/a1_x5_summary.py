"""N9 (TASK_roadmap_2026-12-04 §2.4): threshold-free summary of the X5 influence curves, from the stored curves.

  .venv/bin/python scripts/a1_x5_summary.py   -> reports/A1_x5_summary.json (+ printed table)

Per model and layer, on the stored normalized mean curve I(k) / I(0) over k in {0, 1, 2, 4, ..., 256} (probe_id; the
three target positions 256 / 384 / 511 pooled):
- mean influence distance  sum_k k I(k) / sum_k I(k) over k <= 256 (on the grid; trapezoid weights in log2(1+k) would
  change the numbers, so the plain grid sum is used and stated)
- normalized area: mean of I(k)/I(0) over the grid points k >= 1
- plateau flag: |I - 0.5| < 0.1 at >= 2 consecutive grid points
- far uptick: max(I(128), I(256)) / min(I(16..64)); > 1 means influence rises again at 128-256 tokens back.
Whether the uptick tracks the distance to the document start needs per-target curves (not stored); see the queued
per-target recompute for s0_10B_d.
"""
import json
from pathlib import Path

import numpy as np

C = Path("analysis_cache/e1")
MODELS = ["s0_init", "s0_2.0B_s", "s0_2.5B_d", "s0_4.0B_s", "s0_5B_d", "s0_8.0B_s", "s0_10B_d"]
ATTN = {4, 8, 12, 16, 20, 24, 28}


def main():
    out = {}
    for m in MODELS:
        d = json.loads((C / m / "influence.json").read_text())
        dist = np.asarray(d["distances"], dtype=float)
        res = {}
        for l, e in d["sets"]["probe_id"].items():
            I = np.asarray(e["normalized_mean"], dtype=float)
            mean_dist = float((dist * I).sum() / I.sum())
            area = float(I[1:].mean())
            near = np.abs(I - 0.5) < 0.1
            plateau = bool(any(near[i] and near[i + 1] for i in range(len(near) - 1)))
            mid = I[(dist >= 16) & (dist <= 64)].min()
            far = max(I[dist == 128][0], I[dist == 256][0])
            res[l] = {"mean_distance": mean_dist, "area": area, "plateau": plateau, "half_distance_old": e["half_influence_distance"],
                      "far_uptick_ratio": float(far / max(mid, 1e-12)), "I_at": dict(zip([int(x) for x in dist], I.tolist()))}
        out[m] = res
    Path("reports/A1_x5_summary.json").write_text(json.dumps(out, indent=1))
    print("layer | " + " | ".join(f"{m} mean-dist / area / plateau / uptick" for m in ("s0_4.0B_s", "s0_8.0B_s", "s0_2.5B_d", "s0_10B_d")))
    for l in ("4", "12", "16", "20", "24", "26", "27", "28"):
        row = [l + ("ᴬ" if int(l) in ATTN else "")]
        for m in ("s0_4.0B_s", "s0_8.0B_s", "s0_2.5B_d", "s0_10B_d"):
            r = out[m][l]
            row.append(f"{r['mean_distance']:.1f} / {r['area']:.3f} / {'P' if r['plateau'] else '-'} / {r['far_uptick_ratio']:.2f}")
        print(" | ".join(row))


if __name__ == "__main__":
    main()
