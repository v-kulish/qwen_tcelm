"""N8 (TASK_roadmap_2026-12-04 §2.4): is the slow context anchored in the document's opening?

  python -m tcelm.analysis.anchoring <model>   -> analysis_cache/e1/<model>/anchoring.json

Documents: 500 from probe_id (eval half) and 300 from probe_ood (seeded). Perturbations, each with a donor document
(another document of the same set, seeded):
  open16 / open32   the first 16 / 32 tokens replaced by the donor's first 16 / 32 tokens
  mid16 / mid32     control: positions 200-215 / 200-231 replaced by the donor's tokens at the same positions
Measured at positions 300-511 against the unperturbed run:
  - cosine distance (1 - cos) of the layer-20 / 24 / 28 states, mean over positions
  - relative change of the running mean m_511 (gamma = 0.95, causal from position 0) of the layer-24 R4 coordinates
  - per-token loss: mean change and mean absolute change of the NLL
Also: attention mass from positions 300-511 onto positions 0-31, per attention layer and head (unperturbed run;
q, k captured as in R1 ground truth). Not exposed to the R1 reader.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.analysis.r1_truth import attn_probs, capture_attention
from tcelm.analysis.representations import affine

LATE = [20, 24, 28]
PERT = {"open16": (0, 16), "open32": (0, 32), "mid16": (200, 216), "mid32": (200, 232)}
WIN = slice(300, 512)


def nll_and_states(model, toks: torch.Tensor):
    from tcelm.model.loss import token_logprobs

    B, L = toks.shape
    ids = toks.reshape(-1).cuda()
    cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
    labels = torch.cat([toks[:, 1:], torch.full_like(toks[:, :1], -100)], 1).reshape(-1).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(ids, cu, max_seqlen=L, return_hidden_layers=LATE)
        nll, _, _ = token_logprobs(out.hidden, model.output_weight, labels, bias=model.logit_bias())
    H = {l: out.hidden_layers[l].float().view(B, L, -1) for l in LATE}
    return nll.float().view(B, L), H


@torch.no_grad()
def run(cfg: dict, model_id: str) -> dict:
    t0 = time.time()
    model = X.load_model(cfg, model_id)
    ps = X.probe_sets(cfg)
    tfs = torch.load(Path(cfg["cache_dir"]) / model_id / "transforms.pt", weights_only=False)
    shift, T = [t.to("cuda", torch.float32) for t in affine(tfs[24], "R4", "cuda")]
    rng = X.rng_for(cfg["e1_seed"], "n8/docs")
    ev = np.flatnonzero(ps["pid_fit_eval"] == "eval")
    sets = {"probe_id": ps["pid_tokens"][np.sort(rng.choice(ev, 500, replace=False))],
            "probe_ood": ps["ood_tokens"][np.sort(rng.choice(len(ps["ood_tokens"]), 300, replace=False))]}
    res = {"model": model_id, "sets": {}}
    per_doc = {}
    for name, toks in sets.items():
        toks = toks.astype(np.int64)
        donor = (np.arange(len(toks)) + 1 + rng.integers(0, len(toks) - 1, len(toks))) % len(toks)
        acc = {p: {"cos_dist": {l: [] for l in LATE}, "m511_rel": [], "dnll": [], "absdnll": []} for p in PERT}
        attn_mass = {}
        for s in range(0, len(toks), 25):
            base = torch.from_numpy(toks[s:s + 25])
            nll0, H0 = nll_and_states(model, base)
            m0 = None
            z0 = (H0[24] - shift) @ T
            g = 0.95
            m = z0[:, 0].clone()
            for t in range(1, 512):
                m = g * m + (1 - g) * z0[:, t]
            m0 = m
            for p, (a, b) in PERT.items():
                pert = base.clone()
                d = torch.from_numpy(toks[donor[s:s + 25]])
                pert[:, a:b] = d[:, a:b]
                nll1, H1 = nll_and_states(model, pert)
                for l in LATE:
                    cs = torch.nn.functional.cosine_similarity(H0[l][:, WIN], H1[l][:, WIN], dim=-1)
                    acc[p]["cos_dist"][l] += (1 - cs).mean(1).tolist()
                z1 = (H1[24] - shift) @ T
                m = z1[:, 0].clone()
                for t in range(1, 512):
                    m = g * m + (1 - g) * z1[:, t]
                acc[p]["m511_rel"] += ((m - m0).norm(dim=-1) / m0.norm(dim=-1)).tolist()
                dn = (nll1 - nll0)[:, WIN]
                acc[p]["dnll"] += dn.mean(1).tolist()
                acc[p]["absdnll"] += dn.abs().mean(1).tolist()
            # attention mass from 300-511 onto 0-31 (unperturbed)
            with capture_attention(model) as store:
                X.forward_states(model, base, layers=[0])
            for l, st in store.items():
                for bi in range(base.shape[0]):
                    P = attn_probs(st["q"], st["k"], st["H"], st["KV"], bi * 512, 512, model.cfg.head_dim ** -0.5)
                    attn_mass.setdefault(l, []).append(P[:, 300:512, :32].sum(-1).mean(1).cpu().numpy())
        for p, v in acc.items():  # per-document values (D-062 Q10: paired CIs need them), saved next to the JSON
            per_doc[f"{name}__{p}__m511_rel"] = np.asarray(v["m511_rel"], dtype=np.float32)
            per_doc[f"{name}__{p}__dnll"] = np.asarray(v["dnll"], dtype=np.float32)
            per_doc[f"{name}__{p}__absdnll"] = np.asarray(v["absdnll"], dtype=np.float32)
            for l in LATE:
                per_doc[f"{name}__{p}__cos_dist_L{l}"] = np.asarray(v["cos_dist"][l], dtype=np.float32)
        summ = {}
        for p, v in acc.items():
            ci = lambda x: [float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
            summ[p] = {"cos_dist": {str(l): ci(v["cos_dist"][l]) for l in LATE}, "m511_rel_change": ci(v["m511_rel"]),
                       "dnll_mean": ci(v["dnll"]), "absdnll_mean": ci(v["absdnll"])}
        res["sets"][name] = {"perturbations": summ, "n_docs": int(len(toks)),
                             "attention_mass_300_511_on_0_31": {str(l): np.mean(v, 0).tolist() for l, v in attn_mass.items()}}
        print(model_id, name, {p: round(summ[p]["cos_dist"]["28"][0], 4) for p in PERT}, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["_per_doc"] = per_doc
    return res


if __name__ == "__main__":
    cfg = X.load_cfg()
    m = sys.argv[1]
    out = Path(cfg["cache_dir"]) / m / "anchoring.json"
    if out.exists():
        print(f"skip {m}")
    else:
        from tcelm.utils import env_fingerprint

        r = run(cfg, m)
        np.savez(out.with_name("anchoring_per_doc.npz"), **r.pop("_per_doc"))
        r["provenance"] = env_fingerprint()
        r["per_doc_file"] = "anchoring_per_doc.npz"
        out.write_text(json.dumps(r, indent=1))
