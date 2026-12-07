"""N10 (TASK_roadmap_2026-12-04 §2.4): cross-model replication of the A1 measures, one code path for all models.

  python -m tcelm.analysis.cross_model tokens <model>        documents in the model's tokenizer (+ counts)
  python -m tcelm.analysis.cross_model states <model>        R4 fit + whitened coordinates z of every document
  python -m tcelm.analysis.cross_model n7 <model> <set>      N7 (a)-(e), X3 (rho, eigenvalue split, Markov), X2-type
  python -m tcelm.analysis.cross_model x5 <model>            influence curves + the N9 summaries
  python -m tcelm.analysis.cross_model n8 <model>            opening anchoring (perturbations + attention mass)
  python -m tcelm.analysis.cross_model x4 <model>            DeltaNet retention (hybrids) + the J3-type kernel check
  python -m tcelm.analysis.cross_model check <model>         ours only: HF path vs our model code (states, NLL)

Models (MODELS): SmolLM2-135M / 360M / 1.7B (pure attention, our tokenizer), Qwen3.5-0.8B-Base / 2B-Base (hybrid
Gated DeltaNet + gated attention, own tokenizer; text tower only), and two of ours (s0_10B_d, s0_2.5B_d) through the
same HF path (our exports are Qwen3_5ForCausalLM checkpoints) so every number is comparable. Revisions are pinned
(scripts/download_n10.py; all Apache-2.0).

Layers by relative depth REL of n decoder layers: index round(r * n) on the scale 0 = embedding output, i = output
of decoder layer i before the final norm (forward hooks; HF's hidden_states tuple ends after the final norm).
Documents: the E1 probe_id / probe_ood documents. Models with our tokenizer use E1's 512 tokens exactly; Qwen3.5
re-tokenizes each full document (text decoded from data/val) and keeps its first 512 tokens; documents with fewer
tokens are dropped and counted. probe_ood is the primary set for cross-model claims (newer crawl, less overlap with
SmolLM2's training data); probe_id comes from FineWeb-Edu / Cosmopedia, which SmolLM2 was trained on (contamination
note in the report). Splits: probe_id keeps E1's probe split (train / val / test); probe_ood gets a seeded document
split 60 / 15 / 25 (tag "n10/ood_split"). R4 (whitened PCA-256) is fitted per model on all positions of the probe_id
fit half, as in E1.
X5 differs from E1 in one detail: Hutchinson probes are drawn per target position (batch of R = 8 per call instead of
3 x 8), to bound memory for the 2B models; the estimator is the same.
Output: analysis_cache/n10/<model>/ (states are float16 .npy, one file per set and layer).

X1, reduced (D-062 Q4): model ids "smollm2_360m@step-<N>" are SmolLM2-360M intermediate checkpoints (branch step-<N>
of HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints, pinned by commit; N x 1,572,864 training tokens, the global
batch in the repo README), and "smollm2_360m@final" is N10's final SmolLM2-360M run through the reduced path (a
code-path check against N10). For these ids the stages tokens / states / n7 / x5 run reduced, with N10's documents,
seeds and settings: states fit R4 for the last layer only and write probe_ood only (another set on request);
n7 computes the last layer's mu_doc share and the k = 1 residual-target lookahead only
(two_timescale.layer_metrics_x1, the same numbers as layer_metrics) and stores per-document / per-position values;
x5 computes the last layer only (same documents and Hutchinson probes as N10) and stores the per-document curves.
Every X1 stage appends its runtime and peak memory to x1_runs.jsonl. N10 ids are unaffected.
The 135M series (D-066 Q5) works the same way: "smollm2_135m@step-<N>" are branches of
HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints (pinned by commit; N x 1,048,576 training tokens, the repo README's
global batch), "smollm2_135m@final" is N10's final SmolLM2-135M through the reduced path. X1_SERIES lists both series.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.analysis import extract as X

SMOKE = bool(os.environ.get("N10_SMOKE"))  # code-path test: first 120 / 80 documents, few docs per measure
ROOT = Path("analysis_cache/n10_smoke" if SMOKE else "analysis_cache/n10")
REL = [0.0, 0.25, 0.5, 0.6, 0.75, 0.86, 1.0]
L = 512
MODELS = {
    "smollm2_135m": {"repo": "HuggingFaceTB/SmolLM2-135M", "rev": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "tok": "ours"},
    "smollm2_360m": {"repo": "HuggingFaceTB/SmolLM2-360M", "rev": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49", "tok": "ours"},
    "smollm2_1.7b": {"repo": "HuggingFaceTB/SmolLM2-1.7B", "rev": "effd688a12921b4cc83e3312b6feb579f70f9c71", "tok": "ours"},
    "qwen35_0.8b": {"repo": "Qwen/Qwen3.5-0.8B-Base", "rev": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", "tok": "own"},
    "qwen35_2b": {"repo": "Qwen/Qwen3.5-2B-Base", "rev": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c", "tok": "own"},
    "ours_10B_d": {"e1": "s0_10B_d", "tok": "ours"},
    "ours_2.5B_d": {"e1": "s0_2.5B_d", "tok": "ours"},
}

# X1 (reduced, D-062 Q4): every branch of the intermediate-checkpoints repo, pinned by commit (list_repo_refs,
# 2026-12-05). All share the final model's tokenizer files (vocab, merges, tokenizer.json) and architecture; their
# config has RoPE theta 1e4 and 2,048 positions, the final release 1e5 and 8,192 (long-context stage after these).
X1_REPO = "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints"
X1_GBS_TOKENS = 1_572_864  # global batch in tokens (repo README): tokens = step x GBS
X1_BRANCHES = {
    "step-160000": "0c922937fdb52bd5a68d9505e98492a57d930a75", "step-320000": "24f9f6ba2ae2a79fe893df62646dffe67a794f50",
    "step-480000": "dec14b4f5093fff3e528cc7adda81a8113422c8d", "step-640000": "f834a2cc301459b1b27ccbff78e8f67404a4aacd",
    "step-800000": "e1871f370b015aecd2a7bcdde726faf4e4778261", "step-960000": "9b2b7a1735e5029271b9d5cfc0d377d7199049ad",
    "step-1120000": "35f75f09e8cd23f9099632ec723f552db4289eab", "step-1280000": "ed07699cbec92fa63564cd46abdf52e262080bc3",
    "step-1440000": "54fe40b902a8c379b8478a1ce3d4c676a10d3ad6", "step-1600000": "4237a21dced2e30f357406e092c5960980a4c848",
    "step-1760000": "54e6c8efd5832d2608d7985d6ca25e85983ee533", "step-1920000": "af134f51feb3a2bfcbc06b3e37f3337d0f3281ae",
    "step-2080000": "94c6cef4a924c2c2edbf0da3b9d082010c1f2629", "step-2240000": "8f5f6865f1d1d368a03a55a9a3a90b458ab7b513",
    "step-2400000": "94a4fe6b676f6a84980793194d34798aabd24e48", "step-2560000": "6587c7a7b6179794ee17a43d3e0376d560a49183"}
# the reduced X1 grid: doubling in tokens from the earliest branch (0.25T) to the last (4.03T), plus step-1920000
# (3.02T), the last branch before the 20% WSD decay (SmolLM2 paper; decay start inferred at ~step 2.05M)
X1_GRID = ["step-160000", "step-320000", "step-640000", "step-1280000", "step-1920000", "step-2560000"]
for _b, _sha in X1_BRANCHES.items():
    MODELS[f"smollm2_360m@{_b}"] = {"repo": X1_REPO, "rev": _sha, "branch": _b, "tok": "ours", "x1": True,
                                    "train_tokens": int(_b.split("-")[1]) * X1_GBS_TOKENS}
MODELS["smollm2_360m@final"] = dict(MODELS["smollm2_360m"], branch="final release (N10)", x1=True, train_tokens=None)

# X1, 135M series (D-066 Q5; same measures and checks as the 360M series): every branch of
# HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints (Apache-2.0, repository card), pinned by commit (list_repo_refs,
# 2026-12-05). Same regime as the 360M branches: config RoPE theta 1e4 and 2,048 positions in every branch, and
# tokenizer files blob-identical to the 360M branches' (vocab, merges, tokenizer.json, special tokens,
# tokenizer_config); the 135M final release has 1e5 and 8,192 (long-context stage after these). BF16, 0.27 GB each.
X1_135M_REPO = "HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints"
X1_135M_GBS_TOKENS = 1_048_576  # global batch in tokens (repo README): tokens = step x GBS
X1_135M_BRANCHES = {
    "step-240000": "cd6db122f2fe64994a4f97cfd63428aeb07701ca", "step-480000": "3190c70fdde0b895a1a2f7a2f5e6f452b0b7f596",
    "step-720000": "4b66cd7322bd2fb9b263f9825821b221370664bf", "step-960000": "2d0ad661c9ea1dc2dfd01b54797fe4b097981cb4",
    "step-1200000": "365e069c459ebfd503fa6e1b7a491ca23a0e1d2b", "step-1440000": "7d524e6e0203ec6caf26212aa04545791720a7f5",
    "step-1680000": "0358168bedba488ef105b46bcab4fba876bc4d08", "step-1920000": "7b33576aa44871e16089e3eb7b108639f3cd6f7d"}
# the reduced 135M grid: the 360M grid's token positions 0.25T / 0.50T / 1.01T / 2.01T (equal token counts: 240000 x
# 1,048,576 = 160000 x 1,572,864) from the earliest branch to the last, plus step-1440000 (1.51T), the last branch
# before the 20% WSD decay (inferred as for the 360M: decay from step 1.536M; not published)
X1_135M_GRID = ["step-240000", "step-480000", "step-960000", "step-1440000", "step-1920000"]
for _b, _sha in X1_135M_BRANCHES.items():
    MODELS[f"smollm2_135m@{_b}"] = {"repo": X1_135M_REPO, "rev": _sha, "branch": _b, "tok": "ours", "x1": True,
                                    "train_tokens": int(_b.split("-")[1]) * X1_135M_GBS_TOKENS}
MODELS["smollm2_135m@final"] = dict(MODELS["smollm2_135m"], branch="final release (N10)", x1=True, train_tokens=None)
# the X1 series by N10 base id: repository, tokens per step, pinned branches, reduced grid
X1_SERIES = {
    "smollm2_360m": {"repo": X1_REPO, "gbs_tokens": X1_GBS_TOKENS, "branches": X1_BRANCHES, "grid": X1_GRID},
    "smollm2_135m": {"repo": X1_135M_REPO, "gbs_tokens": X1_135M_GBS_TOKENS, "branches": X1_135M_BRANCHES,
                     "grid": X1_135M_GRID}}
X1_SETS = ("probe_ood",)  # sets the reduced states stage writes by default (N10's primary set)


def is_x1(mid: str) -> bool:
    return bool(MODELS[mid].get("x1"))


def model_path(mid: str) -> str:
    spec = MODELS[mid]
    if "e1" in spec:
        return X.resolve_export(X.load_cfg()["models"][spec["e1"]])
    from huggingface_hub.constants import HF_HUB_CACHE

    path = Path(HF_HUB_CACHE) / f"models--{spec['repo'].replace('/', '--')}" / "snapshots" / spec["rev"]
    script = "scripts/download_x1.py" if spec.get("x1") else "scripts/download_n10.py"
    if spec["repo"] == X1_135M_REPO:
        script += " --only 135m"
    assert (path / "config.json").exists(), f"{spec['repo']}@{spec['rev']} not downloaded ({script})"
    return str(path)


def load_hf(mid: str, device="cuda"):
    """-> (full model, decoder stack with .embed_tokens / .layers, lm_head, text config)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    path = model_path(mid)
    cfg = AutoConfig.from_pretrained(path)
    if getattr(cfg, "text_config", None) is not None:
        # multimodal Qwen3.5 checkpoint (weights under model.language_model.*): load it whole, use the text tower
        from transformers import Qwen3_5ForConditionalGeneration

        m = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
        m.model.visual = None
        m = m.to(device).eval()
        return m, m.model.language_model, m.lm_head, m.config.text_config
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    return m, m.model, m.lm_head, m.config


class Subject:
    """An HF causal LM seen through layer-output hooks."""

    def __init__(self, mid: str, device="cuda"):
        self.mid, self.device = mid, device
        self.m, self.base, self.lm_head, self.cfg = load_hf(mid, device)
        self.blocks = self.base.layers
        self.n = len(self.blocks)
        self.layers = [int(round(r * self.n)) for r in REL]
        assert len(set(self.layers)) == len(self.layers), self.layers
        self.d = self.cfg.hidden_size
        self.layer_types = list(getattr(self.cfg, "layer_types", None) or ["full_attention"] * self.n)

    @contextmanager
    def hooks(self, layers):
        store, hs = {}, []
        if 0 in layers:
            hs.append(self.base.embed_tokens.register_forward_hook(lambda m, i, o: store.__setitem__(0, o)))
        for l in layers:
            if l > 0:
                hs.append(self.blocks[l - 1].register_forward_hook(
                    lambda m, i, o, l=l: store.__setitem__(l, o[0] if isinstance(o, tuple) else o)))
        try:
            yield store
        finally:
            for h in hs:
                h.remove()

    def forward(self, toks: torch.Tensor | None, layers, inputs_embeds=None):
        """toks [B, L] (each row one document from position 0) -> ({layer: [B, L, d]}, final-normed last hidden)."""
        with self.hooks(layers) as st:
            out = self.base(input_ids=None if toks is None else toks.to(self.device), inputs_embeds=inputs_embeds,
                            use_cache=False)
        return dict(st), out.last_hidden_state

    @torch.no_grad()
    def nll(self, last: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
        """[B, L] per-token NLL of the next token (last position NaN), one document at a time (large vocabularies)."""
        W = self.lm_head.weight
        b = getattr(self.lm_head, "bias", None)
        out = torch.full(toks.shape, float("nan"), device=last.device)
        for i in range(len(toks)):
            lg = (last[i, :-1] @ W.T).float()
            if b is not None:
                lg = lg + b.float()
            out[i, :-1] = F.cross_entropy(lg, toks[i, 1:].to(last.device), reduction="none")
        return out


# ===================================================================================== documents
def ood_split(n: int) -> np.ndarray:
    rng = X.rng_for(X.load_cfg()["e1_seed"], "n10/ood_split")
    lab = np.array(["train"] * int(round(0.6 * n)) + ["val"] * int(round(0.15 * n)))
    lab = np.concatenate([lab, np.array(["test"] * (n - len(lab)))])
    return lab[rng.permutation(n)]


def stage_tokens(mid: str) -> dict:
    """Per set: tokens [N, 512], the E1 row index of each kept document, and its split (probe_id also fit / eval)."""
    cfg = X.load_cfg()
    ps = X.probe_sets(cfg)
    sets = {"probe_id": {"tokens": ps["pid_tokens"], "row": np.arange(len(ps["pid_tokens"])),
                         "split": np.asarray(ps["pid_probe_split"]).astype(str),
                         "fit_eval": np.asarray(ps["pid_fit_eval"]).astype(str)},
            "probe_ood": {"tokens": ps["ood_tokens"], "row": np.arange(len(ps["ood_tokens"])),
                          "split": ood_split(len(ps["ood_tokens"]))}}
    stats = {}
    if MODELS[mid]["tok"] == "own":
        from transformers import AutoTokenizer

        ours = json.loads(Path("data/manifest.json").read_text())["tokenizer"]
        dec = AutoTokenizer.from_pretrained(ours["name"], revision=ours["revision"])
        enc = AutoTokenizer.from_pretrained(model_path(mid))
        vdir = Path(cfg["data"]["val_dir"])
        from tcelm.utils import stream_dtype

        def doc_text(src: str, d: int) -> str:
            st = np.load(vdir / f"{src}.idx.npz")["doc_starts"]
            t = np.memmap(vdir / f"{src}.bin", dtype=stream_dtype(vdir), mode="r")[st[d]:st[d + 1] - 1]  # without EOS
            return dec.decode(t.astype(np.int64).tolist())

        srcs = {"probe_id": list(zip(ps["pid_src"], ps["pid_doc"])), "probe_ood": [("val_web_raw", d) for d in ps["ood_doc"]]}
        for name, s in sets.items():
            toks, keep = [], []
            for i, (src, d) in enumerate(srcs[name]):
                ids = enc(doc_text(str(src), int(d)), add_special_tokens=False)["input_ids"]
                if len(ids) >= L:
                    toks.append(ids[:L])
                    keep.append(i)
            keep = np.asarray(keep)
            stats[name] = {"docs": len(srcs[name]), "kept_ge_512_tokens": int(len(keep))}
            s["tokens"] = np.asarray(toks, dtype=np.int32)
            for k in ("row", "split", "fit_eval"):
                if k in s:
                    s[k] = s[k][keep]
    else:
        stats = {n: {"docs": len(s["row"]), "kept_ge_512_tokens": len(s["row"])} for n, s in sets.items()}
    out = ROOT / mid
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "docs.npz", **{f"{n}__{k}": v for n, s in sets.items() for k, v in s.items()})
    (out / "docs.json").write_text(json.dumps(stats, indent=1))
    print(mid, stats)
    return stats


def docs(mid: str) -> dict:
    z = np.load(ROOT / mid / "docs.npz")
    out = {}
    for k in z.files:
        n, f = k.split("__")
        out.setdefault(n, {})[f] = z[k]
    if SMOKE:
        out = {n: {k: v[:120 if n == "probe_id" else 80] for k, v in s.items()} for n, s in out.items()}
    return out


# ===================================================================================== states and R4
@torch.no_grad()
def stage_states(mid: str, part: str | None = None, batch: int = 16):
    """part None: everything; "fit": the R4 fit only; "probe_id" / "probe_ood": that set's coordinates (after "fit").
    The large models run as three queue stages to stay under an hour each."""
    from tcelm.analysis.representations import affine, fit_layer
    from tcelm.analysis.stats import Moments

    t0 = time.time()
    out = ROOT / mid
    if part not in (None, "fit") and (out / "transforms.pt").exists() and all(
            (out / f"z_{part}_L{l}.npy").exists() for l in layer_meta(mid)["layers"]) and (out / f"z_{part}.done").exists():
        return print(f"skip {mid} {part}")
    S = Subject(mid)
    D = docs(mid)
    seed = X.load_cfg()["e1_seed"]
    # X1 (reduced): the last layer only (its R4 fit is N10's: per-layer moments and seed); N10: every layer of REL
    layers, rel = (S.layers[-1:], REL[-1:]) if is_x1(mid) else (S.layers, REL)
    if part in (None, "fit"):
        pid = D["probe_id"]
        fit = np.flatnonzero(pid["fit_eval"] == "fit")
        mom = {l: Moments(S.d) for l in layers}
        for s in range(0, len(fit), batch):
            st, _ = S.forward(torch.from_numpy(pid["tokens"][fit[s:s + batch]].astype(np.int64)), layers)
            for l in layers:
                mom[l].add(st[l].float().reshape(-1, S.d))
        tfs = {l: fit_layer(mom[l], rand_seed=seed * 100 + l) for l in layers}
        del mom
        torch.save({"layers": layers, "rel": rel, "n_layers": S.n, "d": S.d, "layer_types": S.layer_types,
                    "transforms": {l: {k: tfs[l][k] for k in ("mean", "eigvals", "eigvecs")} for l in layers}},
                   out / "transforms.pt")
        meta = {"model": mid, "layers": layers, "n_layers": S.n, "d": S.d, "seconds_fit": round(time.time() - t0, 1),
                "eigvals_top5": {str(l): tfs[l]["eigvals"][:5].tolist() for l in layers}}
        (out / "states.json").write_text(json.dumps(meta, indent=1))
        if part == "fit":
            return print(json.dumps(meta))
    tfs = layer_meta(mid)["transforms"]
    r4 = {l: [t.to("cuda", torch.float32) for t in affine(tfs[l], "R4", "cuda")] for l in layers}
    for name, s in D.items():
        if part not in (None, name) or (part is None and is_x1(mid) and name not in X1_SETS):
            continue
        n = len(s["tokens"])
        mm = {l: np.lib.format.open_memmap(out / f"z_{name}_L{l}.npy", mode="w+", dtype=np.float16, shape=(n, L, 256))
              for l in layers}
        for b in range(0, n, batch):
            st, _ = S.forward(torch.from_numpy(s["tokens"][b:b + batch].astype(np.int64)), layers)
            for l in layers:
                shift, T = r4[l]
                mm[l][b:b + batch] = ((st[l].float() - shift) @ T).half().cpu().numpy()
        for m in mm.values():
            m.flush()
        (out / f"z_{name}.done").write_text(f"{time.time() - t0:.1f} s\n")
    meta = json.loads((out / "states.json").read_text())
    meta[f"seconds_{part or 'all'}"] = round(time.time() - t0, 1)
    (out / "states.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def layer_meta(mid: str) -> dict:
    return torch.load(ROOT / mid / "transforms.pt", weights_only=False)


# ===================================================================================== N7 / X3 / X2
@torch.no_grad()
def stage_n7(mid: str, name: str):
    from tcelm.analysis.two_timescale import layer_metrics, layer_metrics_x1

    t0 = time.time()
    meta = layer_meta(mid)
    sp = docs(mid)[name]["split"]
    idx = {s: torch.as_tensor(np.flatnonzero(sp == s), device="cuda") for s in ("train", "val", "test")}
    res = {"model": mid, "set": name, "n_docs": {s: int(len(v)) for s, v in idx.items()}, "layers": {}}
    if is_x1(mid):  # reduced: last layer, mu_doc share + k = 1 residual lookahead, per-document values
        r, l = meta["rel"][-1], meta["layers"][-1]
        z = torch.from_numpy(np.load(ROOT / mid / f"z_{name}_L{l}.npy")).cuda().float()
        ent, pd = layer_metrics_x1(z, idx)
        ent["rel_depth"] = r
        res["layers"][str(l)] = ent
        res["_per_doc"] = dict({f"L{l}__{k}": v for k, v in pd.items()},
                               **{f"split__{s}": v.cpu().numpy() for s, v in idx.items()})
        print(mid, name, l, round(ent["variance_share_context"], 4),
              round(ent["lookahead_residual_R2"]["1"]["increment_state_beyond_mean"], 5), flush=True)
        res["seconds"] = round(time.time() - t0, 1)
        return res
    for r, l in zip(REL, meta["layers"]):
        if l == 0:
            continue
        z = torch.from_numpy(np.load(ROOT / mid / f"z_{name}_L{l}.npy")).cuda().float()
        ent = layer_metrics(z, idx, x2_raw=True)
        ent["rel_depth"] = r
        res["layers"][str(l)] = ent
        del z
        torch.cuda.empty_cache()
        print(mid, name, l, round(ent["variance_share_context"], 3), round(ent["x3_z"]["rho_J"], 3), flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ===================================================================================== X5 + N9
def n9_summary(curve: list, distances) -> dict:
    """The N9 threshold-free summaries of a normalized mean curve I(k)/I(0) (as scripts/a1_x5_summary.py)."""
    I, dist = np.asarray(curve, dtype=float), np.asarray(distances, dtype=float)
    near = np.abs(I - 0.5) < 0.1
    mid = I[(dist >= 16) & (dist <= 64)].min()
    far = max(I[dist == 128][0], I[dist == 256][0])
    return {"mean_distance": float((dist * I).sum() / I.sum()), "area": float(I[1:].mean()),
            "plateau": bool(any(near[i] and near[i + 1] for i in range(len(near) - 1))),
            "far_uptick_ratio": float(far / max(mid, 1e-12))}


def stage_x5(mid: str, n_id: int = 64, n_ood: int = 32, R: int = 8, budget_s: float | None = None):
    """Per-document curves are kept in x5_parts/ (deterministic seeds per document), so the stage resumes across
    queue entries; it returns None while documents remain (budget E7-style: N10_BUDGET_MIN, default 50 min)."""
    from tcelm.analysis.jacobians import DISTANCES, TARGETS, influence_from_fn, summarize_curves

    t0 = time.time()
    budget_s = budget_s or 60 * float(os.environ.get("N10_BUDGET_MIN", 50))
    parts = ROOT / mid / "x5_parts"
    parts.mkdir(parents=True, exist_ok=True)
    S = Subject(mid)
    for p in S.m.parameters():  # gradients only with respect to the input embeddings
        p.requires_grad_(False)
    meta_layers = [l for l in S.layers if l > 0]
    if is_x1(mid):  # reduced: the last layer only (the probes do not depend on the layers, so its curves are N10's)
        meta_layers = meta_layers[-1:]
    D = docs(mid)
    rng = X.rng_for(X.load_cfg()["e1_seed"], "x5/docs")  # E1's draw (same documents for our tokenizer)
    ev = np.flatnonzero(D["probe_id"]["fit_eval"] == "eval")
    sets = {"probe_id": np.sort(rng.choice(ev, n_id, replace=False)),
            "probe_ood": np.sort(rng.choice(len(D["probe_ood"]["tokens"]), n_ood, replace=False))}
    res = {"model": mid, "distances": DISTANCES, "targets": TARGETS, "R": R, "layers": meta_layers, "sets": {},
           "sets_by_target": {}, "n9": {}, "n9_by_target": {}}
    done_now = 0
    for name, idx in sets.items():
        for di in idx:
            f = parts / f"{name}_{int(di)}.npy"
            if f.exists():
                continue
            if done_now and time.time() - t0 > budget_s:  # at least one document per stage
                n_done = len(list(parts.glob("*.npy")))
                print(f"{mid} x5: {n_done} of {sum(len(v) for v in sets.values())} documents done; resume in the next stage")
                return None
            tok = torch.from_numpy(D[name]["tokens"][di].astype(np.int64)).cuda()
            with torch.no_grad():
                e0 = S.base.embed_tokens(tok).float()
            per_t = []
            for j, t in enumerate(TARGETS):
                def fn(e, tok=tok):
                    st, _ = S.forward(None, meta_layers, inputs_embeds=e.to(torch.bfloat16))
                    return st

                per_t.append(influence_from_fn(fn, e0, [t], DISTANCES, R, seed=int(di) * 10 + j, layers=meta_layers))
            np.save(f, np.stack([np.concatenate([p[l] for p in per_t]) for l in meta_layers]))  # [layers, 3, K]
            done_now += 1
    for name, idx in sets.items():
        arr = [np.load(parts / f"{name}_{int(di)}.npy") for di in idx]
        if is_x1(mid):  # raw E|J|^2 per document: [docs, layers, targets, distances], and the document indices
            res.setdefault("_per_doc", {}).update({f"{name}__curves": np.stack(arr).astype(np.float32),
                                                   f"{name}__docs": np.asarray(idx)})
        acc = {l: [a[i] for a in arr] for i, l in enumerate(meta_layers)}
        res["sets"][name] = {str(l): summarize_curves(np.concatenate(acc[l]), DISTANCES) for l in meta_layers}
        res["sets_by_target"][name] = {str(l): {str(t): summarize_curves(np.stack(acc[l])[:, j], DISTANCES)
                                                for j, t in enumerate(TARGETS)} for l in meta_layers}
        res["n9"][name] = {l: n9_summary(v["normalized_mean"], DISTANCES) for l, v in res["sets"][name].items()}
        res["n9_by_target"][name] = {l: {t: n9_summary(c["normalized_mean"], DISTANCES) for t, c in v.items()}
                                     for l, v in res["sets_by_target"][name].items()}
        print(mid, name, {l: round(v["mean_distance"], 2) for l, v in res["n9"][name].items()}, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ===================================================================================== N8
PERT = {"open16": (0, 16), "open32": (0, 32), "mid16": (200, 216), "mid32": (200, 232)}
WIN = slice(300, 512)


@contextmanager
def attention_weights(S: Subject):
    """Eager attention for the duration; yields {layer index (1-based): [B, H] attention mass from positions 300-511
    onto 0-31 (mean over the query positions)} of the full-attention layers (the module returns (output, weights)
    under eager; reduced inside the hook so the full matrices are never kept)."""
    S.m.set_attn_implementation("eager")
    store, hs = {}, []
    for i, blk in enumerate(S.blocks):
        if S.layer_types[i] == "full_attention":
            hs.append(blk.self_attn.register_forward_hook(lambda m, inp, o, l=i + 1: store.__setitem__(l, o[1][:, :, 300:512, :32].float().sum(-1).mean(-1))))
    try:
        yield store
    finally:
        for h in hs:
            h.remove()
        S.m.set_attn_implementation("sdpa")


@torch.no_grad()
def stage_n8(mid: str, only: str | None = None, n_id: int = 500, n_ood: int = 300, batch: int = 25):
    from tcelm.analysis.representations import affine

    t0 = time.time()
    S = Subject(mid)
    meta = layer_meta(mid)
    late = [meta["layers"][REL.index(r)] for r in (0.75, 0.86, 1.0)]
    l86 = meta["layers"][REL.index(0.86)]
    tf = meta["transforms"][l86]
    shift, T = [t.to("cuda", torch.float32) for t in affine(tf, "R4", "cuda")]
    D = docs(mid)
    rng = X.rng_for(X.load_cfg()["e1_seed"], "n8/docs")  # as tcelm.analysis.anchoring (same draws for our tokenizer)
    ev = np.flatnonzero(D["probe_id"]["fit_eval"] == "eval")
    sets = {"probe_id": D["probe_id"]["tokens"][np.sort(rng.choice(ev, min(n_id, len(ev)), replace=False))],
            "probe_ood": D["probe_ood"]["tokens"][np.sort(rng.choice(len(D["probe_ood"]["tokens"]),
                                                                     min(n_ood, len(D["probe_ood"]["tokens"])), replace=False))]}
    res = {"model": mid, "late_layers": late, "m511_layer": l86, "sets": {}}
    per_doc = {}
    donors = {}
    for name, toks in sets.items():  # all donor draws first, in set order, so a one-set stage gets the same donors
        donors[name] = (np.arange(len(toks)) + 1 + rng.integers(0, len(toks) - 1, len(toks))) % len(toks)

    def run(toks):
        st, last = S.forward(toks, late)
        return S.nll(last, toks), {l: st[l].float() for l in late}

    def m511(H):
        z = (H[l86] - shift) @ T
        m = z[:, 0].clone()
        for t in range(1, L):
            m = 0.95 * m + 0.05 * z[:, t]
        return m

    for name, toks in sets.items():
        if only not in (None, name):
            continue
        toks = toks.astype(np.int64)
        donor = donors[name]
        acc = {p: {"cos_dist": {l: [] for l in late}, "m511_rel": [], "dnll": [], "absdnll": []} for p in PERT}
        mass = {}
        for s in range(0, len(toks), batch):
            base = torch.from_numpy(toks[s:s + batch])
            nll0, H0 = run(base)
            m0 = m511(H0)
            for p, (a, b) in PERT.items():
                pert = base.clone()
                pert[:, a:b] = torch.from_numpy(toks[donor[s:s + batch]])[:, a:b]
                nll1, H1 = run(pert)
                for l in late:
                    cs = F.cosine_similarity(H0[l][:, WIN], H1[l][:, WIN], dim=-1)
                    acc[p]["cos_dist"][l] += (1 - cs).mean(1).tolist()
                acc[p]["m511_rel"] += ((m511(H1) - m0).norm(dim=-1) / m0.norm(dim=-1)).tolist()
                dn = (nll1 - nll0)[:, WIN][:, :-1]  # the last position has no next token
                acc[p]["dnll"] += dn.mean(1).tolist()
                acc[p]["absdnll"] += dn.abs().mean(1).tolist()
            for c in range(0, len(base), 5):  # attention mass from 300-511 onto 0-31 (unperturbed), small batches
                with attention_weights(S) as aw:
                    S.forward(base[c:c + 5], [])
                for l, P in aw.items():
                    mass.setdefault(l, []).append(P.cpu().numpy())
        for p, v in acc.items():  # per-document values (D-062 Q10: paired CIs need them)
            per_doc[f"{name}__{p}__m511_rel"] = np.asarray(v["m511_rel"], dtype=np.float32)
            per_doc[f"{name}__{p}__dnll"] = np.asarray(v["dnll"], dtype=np.float32)
            per_doc[f"{name}__{p}__absdnll"] = np.asarray(v["absdnll"], dtype=np.float32)
            for l in late:
                per_doc[f"{name}__{p}__cos_dist_L{l}"] = np.asarray(v["cos_dist"][l], dtype=np.float32)
        ci = lambda x: [float(np.mean(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
        summ = {p: {"cos_dist": {str(l): ci(v["cos_dist"][l]) for l in late}, "m511_rel_change": ci(v["m511_rel"]),
                    "dnll_mean": ci(v["dnll"]), "absdnll_mean": ci(v["absdnll"])} for p, v in acc.items()}
        res["sets"][name] = {"perturbations": summ, "n_docs": int(len(toks)),
                             "attention_mass_300_511_on_0_31": {str(l): np.concatenate(v).mean(0).tolist()
                                                                for l, v in mass.items()}}
        print(mid, name, {p: round(summ[p]["cos_dist"][str(late[-1])][0], 4) for p in PERT}, flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    res["_per_doc"] = per_doc
    return res


# ===================================================================================== X4 (hybrids)
@contextmanager
def capture_gdn(S: Subject):
    """(layer, q, k, v, g, beta, out) at every chunk_gated_delta_rule call of the Qwen3.5 Gated DeltaNet layers."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    store, cur, hs = [], [None], []
    orig = M.torch_chunk_gated_delta_rule

    def wrapped(q, k, v, g=None, beta=None, **kw):
        o = orig(q, k, v, g=g, beta=beta, **kw)
        store.append((cur[0], q.detach(), k.detach(), v.detach(), g.detach(), beta.detach(), o[0].detach()))
        return o

    for i, blk in enumerate(S.blocks):
        if S.layer_types[i] == "linear_attention":
            hs.append(blk.linear_attn.register_forward_pre_hook(lambda m, a, l=i + 1: cur.__setitem__(0, l)))
    M.torch_chunk_gated_delta_rule = wrapped
    try:
        yield store
    finally:
        M.torch_chunk_gated_delta_rule = orig
        for h in hs:
            h.remove()


@torch.no_grad()
def stage_x4(mid: str, n_id: int = 200, n_ood: int = 100, batch: int = 25):
    from tcelm.analysis.retention import T0S, half_life, normalize_keys, retention_curves
    from tcelm.model.kernels import gdr_naive

    t0_ = time.time()
    S = Subject(mid)
    if "linear_attention" not in S.layer_types:
        return {"model": mid, "skipped": "no Gated DeltaNet layers"}
    D = docs(mid)
    rng = X.rng_for(X.load_cfg()["e1_seed"], "x4/docs")
    sets = {n: np.sort(rng.choice(len(D[n]["tokens"]), min(k, len(D[n]["tokens"])), replace=False))
            for n, k in (("probe_id", n_id), ("probe_ood", n_ood))}
    res = {"model": mid, "t0": T0S, "n_docs": {n: int(len(v)) for n, v in sets.items()}, "layers": {}}
    # J3-type check on 2 documents: the naive FP32 recurrence driven by the captured inputs reproduces the kernel output
    with capture_gdn(S) as store:
        S.forward(torch.from_numpy(D["probe_id"]["tokens"][sets["probe_id"][:2]].astype(np.int64)), [])
    errs = []
    for (li, q, k, v, g, beta, o) in store:
        B = q.shape[0]
        cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
        ref = gdr_naive(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), g.flatten(0, 1), beta.flatten(0, 1), cu)
        errs.append(float((o.flatten(0, 1).float() - ref.float()).norm() / ref.float().norm()))
    res["kernel_check"] = {"max_rel_err": max(errs), "median_rel_err": float(np.median(errs)), "layers": len(errs)}
    acc = {}
    for name, idx in sets.items():
        for s in range(0, len(idx), batch):
            sel = idx[s:s + batch]
            with capture_gdn(S) as store:
                S.forward(torch.from_numpy(D[name]["tokens"][sel].astype(np.int64)), [])
            for (li, q, k, v, g, beta, o) in store:
                B, hv = len(sel), g.shape[-1]
                kk = normalize_keys(k)
                if kk.shape[2] != hv:
                    kk = kk.repeat_interleave(hv // kk.shape[2], dim=2)
                al, be = g.float().exp(), beta.float()
                a = acc.setdefault((name, li), {"nh": [], "cens": [], "nh_dec": [], "cens_dec": [], "alpha": [], "beta": []})
                for t0, (r, dcy) in retention_curves(kk, al, be, T0S, L).items():
                    nh, cen, _ = half_life(r)
                    nhd, cend, _ = half_life(dcy)
                    a["nh"].append(nh.cpu()), a["cens"].append(cen.cpu())
                    a["nh_dec"].append(nhd.cpu()), a["cens_dec"].append(cend.cpu())
                a["alpha"].append(al.reshape(-1, hv).cpu()), a["beta"].append(be.reshape(-1, hv).cpu())
    for (name, li), a in sorted(acc.items(), key=lambda x: (x[0][1], x[0][0])):
        nh, cen = torch.cat(a["nh"]).double(), torch.cat(a["cens"])
        nhd, cend = torch.cat(a["nh_dec"]).double(), torch.cat(a["cens_dec"])
        al, be = torch.cat(a["alpha"]).double(), torch.cat(a["beta"]).double()
        heads = []
        for h in range(nh.shape[1]):
            tau = -1.0 / torch.log(al[:, h].clamp(1e-12, 1 - 1e-12))
            heads.append({"n_half_median": float(nh[:, h].median()), "censored_share": float(cen[:, h].double().mean()),
                          "decay_only_n_half_median": float(nhd[:, h].median()),
                          "decay_only_censored_share": float(cend[:, h].double().mean()),
                          "alpha_timescale_quantiles": {q: float(tau.quantile(q)) for q in (0.1, 0.5, 0.9)},
                          "beta_quantiles": {q: float(be[:, h].quantile(q)) for q in (0.1, 0.5, 0.9)}})
        res["layers"].setdefault(str(li), {})[name] = heads
    res["seconds"] = round(time.time() - t0_, 1)
    return res


# ===================================================================================== check (ours)
@torch.no_grad()
def stage_check(mid: str, n: int = 4) -> dict:
    """The HF path against our model code on the same documents: per-layer cosine of the states and the NLL gap."""
    from tcelm.model.loss import token_logprobs

    spec = MODELS[mid]
    assert "e1" in spec, "check is for our models"
    cfg = X.load_cfg()
    toks = torch.from_numpy(docs(mid)["probe_id"]["tokens"][:n].astype(np.int64))
    S = Subject(mid)
    st, last = S.forward(toks, S.layers)
    nll_hf = S.nll(last, toks)
    hf = {l: st[l].float() for l in S.layers}
    del S
    torch.cuda.empty_cache()
    ours = X.load_model(cfg, spec["e1"])
    B = len(toks)
    ids = toks.reshape(-1).cuda()
    cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
    labels = torch.cat([toks[:, 1:], torch.full_like(toks[:, :1], -100)], 1).reshape(-1).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = ours(ids, cu, max_seqlen=L, return_hidden_layers=list(hf))
        nll, _, _ = token_logprobs(out.hidden, ours.output_weight, labels, bias=ours.logit_bias())
    nll = nll.float().view(B, L)
    res = {"model": mid, "docs": n, "layers": {}}
    for l, h in hf.items():
        o = out.hidden_layers[l].float().view(B, L, -1)
        res["layers"][str(l)] = {"cos_mean": float(F.cosine_similarity(h, o, dim=-1).mean()),
                                 "rel_err": float((h - o).norm() / o.norm())}
    res["nll_mean_hf"] = float(nll_hf[:, :-1].mean())
    res["nll_mean_ours"] = float(nll[:, :-1].mean())
    res["ok"] = all(v["cos_mean"] > 0.99 for v in res["layers"].values()) and abs(res["nll_mean_hf"] - res["nll_mean_ours"]) < 0.02
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    st, mid = sys.argv[1], sys.argv[2]
    arg = sys.argv[3] if len(sys.argv) > 3 else None
    (ROOT / mid).mkdir(parents=True, exist_ok=True)
    if is_x1(mid):  # runtime and peak memory of every X1 stage, for queue planning on the shared Spark (D-062)
        import atexit
        import resource

        _t0 = time.time()

        def _x1_log():
            cuda = torch.cuda.is_initialized()
            rec = {"stage": st, "arg": arg, "seconds": round(time.time() - _t0, 1), "date": time.strftime("%F %T"),
                   "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
                   "peak_cuda_allocated_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None,
                   "peak_cuda_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if cuda else None}
            with (ROOT / mid / "x1_runs.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")

        atexit.register(_x1_log)
    outs = {"n7": f"n7_{arg}.json", "x5": "x5.json", "n8": f"n8_{arg}.json" if arg else "n8.json", "x4": "x4.json",
            "check": "check.json"}
    if st == "tokens":
        stage_tokens(mid)
    elif st == "states":
        stage_states(mid, arg)
    else:
        out = ROOT / mid / outs[st]
        if out.exists():
            print(f"skip {out}")
            sys.exit(0)
        from tcelm.utils import env_fingerprint

        sm = {"x5": dict(n_id=3, n_ood=2), "n8": dict(n_id=10, n_ood=10, batch=5), "x4": dict(n_id=10, n_ood=5)}
        kw = lambda k: sm.get(k, {}) if SMOKE else {}
        r = {"n7": lambda: stage_n7(mid, arg), "x5": lambda: stage_x5(mid, **kw("x5")),
             "n8": lambda: stage_n8(mid, arg, **kw("n8")), "x4": lambda: stage_x4(mid, **kw("x4")),
             "check": lambda: stage_check(mid)}[st]()
        if r is None:  # a resumable stage with work left (x5)
            sys.exit(0)
        pd = r.pop("_per_doc", None)
        if pd:
            np.savez(out.with_name(out.stem + "_per_doc.npz"), **pd)
            r["per_doc_file"] = out.stem + "_per_doc.npz"
        if is_x1(mid):
            r["x1_checkpoint"] = {k: MODELS[mid].get(k) for k in ("repo", "rev", "branch", "train_tokens")}
        r["provenance"] = env_fingerprint()
        out.write_text(json.dumps(r, indent=1))
