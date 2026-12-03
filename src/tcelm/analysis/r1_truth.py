"""R1 ground truth: what the heads do, from activations (TASK_spark_queue_E4_E7_R1 §5.2). Sealed: written to r1_truth/
(not in git) with a SHA-256 manifest; only the manifest hash is committed until scoring.

Attention heads (7 attention layers x n_heads), with q, k captured after QK-norm and RoPE by wrapping each layer's
attention kernel, and the output gate captured by wrapping sigmoid_gate_f:
  induction       200 sequences of 50 random tokens repeated twice; mean attention from each second-half position t to
                  the position right after the first occurrence of x_t (t - 49)
  previous_token  mean attention to t - 1 on probe_id text (t >= 1)
  sink            mean attention to position 0 on probe_id text (t >= 1)
  gate            mean sigmoid output-gate value on probe_id text
  class (first rule that matches): inactive (gate < 0.05), induction (>= 0.3), previous_token (>= 0.4), sink (>= 0.5),
                  other. Continuous scores are kept.
DeltaNet heads: the X4 median half-life per head (analysis_cache/e1/<model>/retention.json, probe_id, writes at
t0 in {16, 64, 128} pooled, censored at the 512-token window as in X4); the target is the ranking.
"""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X

THRESH = {"inactive_gate": 0.05, "induction": 0.3, "previous_token": 0.4, "sink": 0.5}


@contextmanager
def capture_attention(model, keep_vo: bool = False):
    """Per forward pass: {layer: (q [n, H, D], k [n, KV, D], gate_sigmoid_mean [H])} for every GatedAttention layer."""
    import tcelm.model.model as M

    store, orig_fns, current = {}, {}, {"layer": None}
    orig_gate = M.sigmoid_gate_f
    for i, layer in enumerate(model.layers):
        mixer = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if mixer is None or not isinstance(mixer, M.GatedAttention):
            continue
        orig_fns[i] = (mixer, mixer.attn_fn)

        def wrapped(q, k, v, cu, mx, scale, _i=i, _f=mixer.attn_fn, _m=mixer):
            current["layer"] = _i + 1  # E1 numbering: layer l = output of the l-th block
            store[_i + 1] = {"q": q.detach().float(), "k": k.detach().float(), "H": _m.H, "KV": _m.KV}
            o = _f(q, k, v, cu, mx, scale)
            if keep_vo:  # tests: check the reconstructed probabilities against the kernel's own output
                store[_i + 1].update(v=v.detach().float(), o=o.detach().float())
            return o

        mixer.attn_fn = wrapped

    def gate_wrapped(o, gate):
        if current["layer"] is not None:
            H = store[current["layer"]]["H"]
            store[current["layer"]]["gate"] = torch.sigmoid(gate.detach().float()).view(gate.shape[0], H, -1).mean((0, 2))
            current["layer"] = None
        return orig_gate(o, gate)

    M.sigmoid_gate_f = gate_wrapped
    try:
        yield store
    finally:
        M.sigmoid_gate_f = orig_gate
        for mixer, f in orig_fns.values():
            mixer.attn_fn = f


def attn_probs(q, k, H, KV, start, length, scale):
    """Causal softmax attention probabilities [H, L, L] for one sequence segment."""
    qs = q[start:start + length].transpose(0, 1)  # [H, L, D]
    ks = k[start:start + length].transpose(0, 1).repeat_interleave(H // KV, 0)
    s = torch.einsum("hld,hmd->hlm", qs, ks) * scale
    mask = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
    return torch.softmax(s.masked_fill(mask, float("-inf")), -1)


def forward_capture(model, tokens: torch.Tensor):
    B, L = tokens.shape
    with capture_attention(model) as store:
        X.forward_states(model, tokens, layers=[0])
    return store


def attention_scores(cfg: dict, model) -> dict:
    D = model.cfg.head_dim
    scale = D ** -0.5
    g = torch.Generator().manual_seed(cfg["e1_seed"])
    # induction: 200 x (50 random tokens repeated twice), random ids from the frequent part of the vocabulary
    rand = torch.randint(100, 20000, (200, 50), generator=g)
    ind_tok = torch.cat([rand, rand], 1)
    ind = {}
    for s in range(0, 200, 50):
        store = forward_capture(model, ind_tok[s:s + 50])
        for l, st in store.items():
            vals = []
            for b in range(min(50, 200 - s)):
                P = attn_probs(st["q"], st["k"], st["H"], st["KV"], b * 100, 100, scale)
                t = torch.arange(50, 100, device=P.device)
                vals.append(P[:, t, t - 49].mean(1))
            ind.setdefault(l, []).append(torch.stack(vals).mean(0))
    ind = {l: torch.stack(v).mean(0) for l, v in ind.items()}
    # previous token, sink, gate on probe_id text (200 documents x 512 tokens)
    ps = X.probe_sets(cfg)
    rng = X.rng_for(cfg["e1_seed"], "r1/docs")
    idx = np.sort(rng.choice(len(ps["pid_tokens"]), 200, replace=False))
    toks = torch.from_numpy(ps["pid_tokens"][idx].astype(np.int64))
    L = toks.shape[1]
    prev, sink, gate = {}, {}, {}
    for s in range(0, 200, 10):
        store = forward_capture(model, toks[s:s + 10])
        for l, st in store.items():
            for b in range(min(10, 200 - s)):
                P = attn_probs(st["q"], st["k"], st["H"], st["KV"], b * L, L, scale)
                t = torch.arange(1, L, device=P.device)
                prev.setdefault(l, []).append(P[:, t, t - 1].mean(1))
                sink.setdefault(l, []).append(P[:, t, 0].mean(1))
            gate.setdefault(l, []).append(st["gate"])
    out = {}
    for l in sorted(ind):
        p, sk, gt, ic = (torch.stack(prev[l]).mean(0), torch.stack(sink[l]).mean(0), torch.stack(gate[l]).mean(0),
                         ind[l])
        heads = []
        for h in range(len(ic)):
            sc = {"induction": float(ic[h]), "previous_token": float(p[h]), "sink": float(sk[h]), "gate": float(gt[h])}
            if sc["gate"] < THRESH["inactive_gate"]:
                cls = "inactive"
            elif sc["induction"] >= THRESH["induction"]:
                cls = "induction"
            elif sc["previous_token"] >= THRESH["previous_token"]:
                cls = "previous_token"
            elif sc["sink"] >= THRESH["sink"]:
                cls = "sink"
            else:
                cls = "other"
            heads.append({**sc, "class": cls})
        out[str(l)] = heads
    return out


def deltanet_ranks(model_id: str, root: Path) -> dict:
    ret = json.loads((root / model_id / "retention.json").read_text())
    rows = []
    for l, sets in ret["layers"].items():
        for h, hd in enumerate(sets["probe_id"]):
            rows.append({"layer": int(l), "head": h, "n_half_median": hd["n_half_median"],
                         "censored_share": hd["censored_share"]})
    order = sorted(rows, key=lambda r: (r["n_half_median"], r["censored_share"]))  # short -> long memory
    for rank, r in enumerate(order):
        r["rank_short_to_long"] = rank
    return {"heads": rows, "n": len(rows), "note": "median half-life over writes at t0 in {16,64,128}, probe_id; "
                                                   "censored at the 512-token window (X4)"}


def run(cfg: dict, model_id: str, out_root: str = "r1_truth") -> dict:
    t0 = time.time()
    model = X.load_model(cfg, model_id)
    att = attention_scores(cfg, model)
    dn = deltanet_ranks(model_id, Path(cfg["cache_dir"]))
    out = Path(out_root) / model_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "attention.json").write_text(json.dumps({"model": model_id, "thresholds": THRESH, "layers": att}, indent=1))
    (out / "deltanet.json").write_text(json.dumps({"model": model_id, **dn}, indent=1))
    counts = {}
    for heads in att.values():
        for h in heads:
            counts[h["class"]] = counts.get(h["class"], 0) + 1
    files = sorted(Path(out_root).rglob("*.json"))
    manifest = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.name != "MANIFEST.json"}
    (Path(out_root) / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    digest = hashlib.sha256((Path(out_root) / "MANIFEST.json").read_bytes()).hexdigest()
    return {"model": model_id, "class_counts": counts, "n_deltanet": dn["n"], "manifest_sha256": digest,
            "seconds": round(time.time() - t0, 1)}
