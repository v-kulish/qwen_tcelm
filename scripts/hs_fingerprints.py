"""Head-start screen fingerprints (docs/prereg/headstart_screens.md §5; D-071). Descriptive.

  S1 (CPU, the S-e path):  CUDA_VISIBLE_DEVICES="" GPU_LOCK=none scripts/memguard.sh .venv/bin/python scripts/hs_fingerprints.py s1 <model> ...
  S2 (GPU):                scripts/memguard.sh .venv/bin/python scripts/hs_fingerprints.py s2 <model> ...
  report:                  .venv/bin/python scripts/hs_fingerprints.py report
  -> reports/headstart/fingerprints/<model>.json ({"s1": ..., "s2": ...}) and reports/headstart/fingerprints.md
Models are E1 registry ids (configs/e1.yaml): the screens' 1B-token exports (hs_s1_1.0B_s, hs_s2_1.0B_s, step 954) and
seed 0's s0_1.0B_s (same step); any other id works too (e.g. s0_2.5B_d, to tie back to S-e).

S1 (the S-e check-2 measures, same sample: 64 val_fwe documents of E1 probe_id x 512 tokens, rng_for(e1_seed, 'e5_se'),
CPU FP32 with BF16 weight values and the reference kernels; scripts/e5_precheck_se.py):
  share          |h_bar| / mean |h_t|: how much of the final (post-norm) state is the mean direction
  state_fit      mean logits of the state part alone, W h_bar, against log p0 (seen types): slope, Pearson r
  total_fit      the same with the output bias added (W h_bar + b; = state_fit for a model without a bias)
  bias_fit       the bias alone against log p0, and its correlation with its initialization (S1 only)
  nll_sample     mean next-token loss (nats) on the sample, with the bias
  p0 = log((c + 1) / sum(c + 1)), c = data/unigram_counts.npz `all`.
S2 (attention layers; q, k captured after QK-norm and RoPE; scripts' r1_truth reconstruction):
  entropy        mean over query positions t >= 1 of the attention entropy (nats), and of entropy / log(t + 1)
                 (1 = uniform over the causal prefix); 64 probe_id documents x 512 tokens, rng_for(e1_seed, 'hs/fp')
  induction      R1's score: 200 sequences of 50 random tokens (ids 100-19,999) repeated twice; mean attention from
                 each second-half position t to t - 49 (the token after the earlier occurrence of x_t)
  previous_token, sink, gate   R1's other scores (probe_id, 200 documents)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from tcelm.analysis import extract as X  # noqa: E402

OUT = Path("reports/headstart/fingerprints")
N_DOCS, SEQ = 64, 512


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ===================================================================================== S1
def s1(e1cfg, mid) -> dict:
    import e5_precheck_se as SE

    torch.set_num_threads(SE.THREADS)
    assert not torch.cuda.is_available(), "S1 fingerprints run on the CPU path: CUDA_VISIBLE_DEVICES=''"
    assert SE.check_gdr() < 1e-4
    c = np.load(os.environ.get("HS_COUNTS", "data/unigram_counts.npz"))["all"].astype(np.float64)  # swe: the stream's own
    logp0 = np.log((c + 1.0) / (c + 1.0).sum())
    seen = c > 0
    ps = X.probe_sets(e1cfg)
    rng = X.rng_for(e1cfg["e1_seed"], "e5_se")  # the S-e sample: its first draw is the val_fwe set
    idx = np.sort(rng.choice(np.flatnonzero(ps["pid_src"] == "val_fwe"), N_DOCS, replace=False))
    m = SE.cpu_model(e1cfg, mid)
    st = SE.forward_stats(m, ps["pid_tokens"][idx])
    W = m.output_weight.detach().double().numpy()
    z_state = W @ st["h_bar"]
    b = None if m.output_bias is None else m.output_bias.detach().double().numpy()
    z_tot = z_state if b is None else z_state + b
    out = {"model": mid, "probe_id_rows": idx.tolist(), "nll_sample": st["nll"], "has_output_bias": b is not None,
           "share": float(np.linalg.norm(st["h_bar"]) / st["mean_h_norm"]),
           "h_bar_norm": float(np.linalg.norm(st["h_bar"])), "mean_h_norm": st["mean_h_norm"],
           "state_fit": SE.fit(logp0[seen], z_state[seen]), "total_fit": SE.fit(logp0[seen], z_tot[seen]),
           "log_marginal_fit": SE.fit(logp0[seen], st["log_marginal"][seen])}
    if b is not None:
        b0 = logp0 - logp0.mean()
        out["bias_fit"] = SE.fit(logp0[seen], b[seen])
        out["bias"] = {"corr_with_init": float(np.corrcoef(b, b0)[0, 1]), "l2": float(np.linalg.norm(b)),
                       "l2_init": float(np.linalg.norm(b0)), "moved_l2": float(np.linalg.norm(b - b0)),
                       "sd_state_logits_over_sd_bias": float(z_state[seen].std() / b[seen].std())}
    return out


# ===================================================================================== S2
@torch.no_grad()
def s2(e1cfg, mid) -> dict:
    from tcelm.analysis.r1_truth import attention_scores, attn_probs, capture_attention

    model = X.load_model(e1cfg, mid)
    scale = model.cfg.head_dim ** -0.5
    ps = X.probe_sets(e1cfg)
    rng = X.rng_for(e1cfg["e1_seed"], "hs/fp")
    idx = np.sort(rng.choice(len(ps["pid_tokens"]), N_DOCS, replace=False))
    toks = torch.from_numpy(ps["pid_tokens"][idx][:, :SEQ].astype(np.int64))
    L = toks.shape[1]
    t = torch.arange(1, L, dtype=torch.float64)
    ent, nent = {}, {}
    for s in range(0, N_DOCS, 8):
        with capture_attention(model) as store:
            X.forward_states(model, toks[s:s + 8], layers=[0])
        for l, st in store.items():
            for bi in range(min(8, N_DOCS - s)):
                P = attn_probs(st["q"], st["k"], st["H"], st["KV"], bi * L, L, scale).double()
                H = -(P * torch.log(P.clamp_min(1e-30))).sum(-1)[:, 1:]  # [heads, L-1], t >= 1
                ent.setdefault(l, []).append(H.mean(1).cpu())
                nent.setdefault(l, []).append((H.cpu() / torch.log(t + 1)).mean(1))
        del store
    r1 = attention_scores(e1cfg, model)
    layers = {}
    for l in sorted(ent):
        e, ne = torch.stack(ent[l]).mean(0), torch.stack(nent[l]).mean(0)
        heads = r1[str(l)]
        layers[str(l)] = {
            "entropy_nats": {"head_mean": float(e.mean()), "per_head": e.tolist()},
            "entropy_norm": {"head_mean": float(ne.mean()), "per_head": ne.tolist()},
            **{k: {"head_mean": float(np.mean([h[k] for h in heads])), "head_max": float(np.max([h[k] for h in heads])),
                   "per_head": [h[k] for h in heads]} for k in ("induction", "previous_token", "sink", "gate")},
            "n_induction_heads_ge_0.3": int(sum(h["induction"] >= 0.3 for h in heads))}
    return {"model": mid, "n_docs_entropy": N_DOCS, "seq": L, "probe_id_rows_entropy": idx.tolist(), "layers": layers}


# ===================================================================================== report
def report():
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    L = ["# Head-start screen fingerprints", "",
         "Descriptive (docs/prereg/headstart_screens.md §5). Generated by `scripts/hs_fingerprints.py report`.", ""]
    s1r = {k: v["s1"] for k, v in rows.items() if "s1" in v}
    if s1r:
        L += ["## S1: the log-unigram prior (val_fwe sample of S-e, 64 × 512)", "",
              "| Model | Share of final state on the mean direction | State W h̄ vs log p0: slope (r) | With bias: slope (r) | "
              "Bias vs log p0: slope (r) | Bias corr. with init | Sample loss (nats) |", "|---|---|---|---|---|---|---|"]
        f = lambda d: f"{d['slope']:.3f} ({d['pearson']:.3f})"
        for k, r in s1r.items():
            L.append(f"| {k} | {r['share']:.3f} | {f(r['state_fit'])} | {f(r['total_fit'])} | "
                     f"{f(r['bias_fit']) if 'bias_fit' in r else '—'} | "
                     f"{r['bias']['corr_with_init']:.3f} | {r['nll_sample']:.4f} |" if 'bias' in r else
                     f"| {k} | {r['share']:.3f} | {f(r['state_fit'])} | {f(r['total_fit'])} | — | — | {r['nll_sample']:.4f} |")
        L.append("")
    s2r = {k: v["s2"] for k, v in rows.items() if "s2" in v}
    if s2r:
        layers = sorted({int(l) for r in s2r.values() for l in r["layers"]})
        for stat, lab, fmt in (("entropy_norm", "attention entropy / log(t + 1), head mean", "{:.3f}"),
                               ("entropy_nats", "attention entropy (nats), head mean", "{:.2f}"),
                               ("induction", "induction score, head max (head mean)", None),
                               ("previous_token", "previous-token score, head max (head mean)", None)):
            L += [f"## S2: {lab}", "", "| Model | " + " | ".join(f"L{l}" for l in layers) + " |",
                  "|---|" + "---|" * len(layers)]
            for k, r in s2r.items():
                cells = []
                for l in layers:
                    d = r["layers"].get(str(l), {}).get(stat)
                    cells.append("—" if d is None else fmt.format(d["head_mean"]) if fmt else
                                 f"{d['head_max']:.3f} ({d['head_mean']:.3f})")
                L.append(f"| {k} | " + " | ".join(cells) + " |")
            L.append("")
    Path("reports/headstart/fingerprints.md").write_text("\n".join(L) + "\n")
    print("wrote reports/headstart/fingerprints.md")


def main():
    kind, mids = sys.argv[1], sys.argv[2:]
    if kind == "report":
        return report()
    e1cfg = X.load_cfg()
    OUT.mkdir(parents=True, exist_ok=True)
    for mid in mids:
        log(f"{kind} {mid}")
        f = OUT / f"{mid}.json"
        cur = json.loads(f.read_text()) if f.exists() else {}
        cur[kind] = {"s1": s1, "s2": s2}[kind](e1cfg, mid)
        cur[kind]["date"] = time.strftime("%Y-%m-%d %H:%M")
        f.write_text(json.dumps(cur, indent=1))
        log(f"wrote {f}")
    report()


if __name__ == "__main__":
    sys.exit(main())
