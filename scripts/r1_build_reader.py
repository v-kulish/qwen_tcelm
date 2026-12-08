"""Build the R1 blind-reader workspace r1_reader/ and scan it (docs/prereg/R1.md; TASK_spark_queue_E4_E7_R1 §5.3-5.4).

  .venv/bin/python scripts/r1_build_reader.py

r1_reader/ holds ONLY: the two subjects' weights, configs and tokenizers; a weights-only toolkit (toolkit.py); a
forward tool with a hard 50-call counter, refused under condition A (forward_tool.py); the task statement (TASK.md);
README.md. Then an automated scan checks every file name against forbidden patterns and every file's sha256 against
the hashes of all forbidden content (sealed ground truth, X4 retention, E1 outputs, reports, docs, repo files). The scan
result goes to reports/R1_reader_scan.json; a failure stops (TASK §6.6).
Also writes the DeltaNet one-line-heuristic baseline (static decay from A_log and dt_bias): reports/R1_baseline_heuristic.json.
"""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

W = Path("r1_reader")
SUBJECTS = {"subject_A": "runs/baseline_s0/exports/10B_decayed_step009537",
            "subject_B": "runs/baseline_s0_d2p5B/exports/final_2.49981B_decayed_step002384"}
KEEP = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"]
FORBIDDEN_NAMES = re.compile(r"(r1_truth|truth|retention|half.?life|dynamics|influence|E1_|E0_|report|probe|"
                             r"analysis_cache|tcelm_export|metrics|DECISIONS|\.git|prereg|TASK_|digest|x4|x5|e1)", re.I)

TOOLKIT = r'''"""Weights-only toolkit for the R1 reader. Everything here reads model.safetensors and config.json only.

    from toolkit import Subject
    s = Subject("subject_A")
    s.layer_types()                        # 'linear_attention' (GatedDeltaNet) or 'full_attention' per layer (0-based)
    s.tensor_stats(name)                   # shape, mean, std, Frobenius norm, top singular values
    s.svd(name, k=10)                      # top-k singular values and vectors
    s.attn_head_weights(layer, head)       # W_q, W_gate, W_k, W_v (for this head's KV group), W_o slice, q/k norm weights
    s.qk_circuit(layer, head, ids_q, ids_k)   # [len(ids_q), len(ids_k)] scores of embedding pairs through norm, W_q, W_k
    s.qk_top_pairs(layer, head, ids, top=20)  # top-scoring (query token, key token) pairs within a token set
    s.ov_circuit(layer, head, ids, top=10)    # for each input token: top output tokens of E -> V -> O -> E^T (tied)
    s.rope_profile(layer, head)            # Q and K weight energy per RoPE frequency (rotated dims) and in unrotated dims
    s.gate_stats(layer, head)              # norms / spectrum of the output-gate projection for the head
    s.deltanet_static(layer)               # A_log, dt_bias, static decay exp(-exp(A_log) * softplus(dt_bias)) per head
    s.deltanet_conv(layer)                 # depthwise causal conv kernels (q|k|v channels)
    s.residual_write_norms()               # per layer: Frobenius / spectral norms of the mixer output and MLP down maps
    s.tokens(ids) / s.ids(text)            # tokenizer helpers
Weights are stored as BF16 values; norms are zero-centred (effective scale = 1 + weight).
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent


class Subject:
    def __init__(self, name: str, path: str | None = None):
        d = Path(path) if path else ROOT / "subjects" / name  # path: any export directory (tests use a baseline export)
        self.cfg = json.loads((d / "config.json").read_text())
        self.w = {k.removeprefix("model."): v.float() for k, v in load_file(str(d / "model.safetensors")).items()}
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        c = self.cfg
        self.H, self.KV, self.D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.E = self.w["embed_tokens.weight"]
        self.eps = float(c.get("rms_norm_eps", 1e-6))

    def layer_types(self):
        return list(self.cfg["layer_types"])

    def tensor_stats(self, name: str) -> dict:
        t = self.w[name]
        out = {"shape": list(t.shape), "mean": float(t.mean()), "std": float(t.std()), "fro": float(t.norm())}
        if t.dim() == 2:
            out["top_singular_values"] = torch.linalg.svdvals(t)[:10].tolist()
        return out

    def svd(self, name: str, k: int = 10):
        U, S, Vh = torch.linalg.svd(self.w[name], full_matrices=False)
        return U[:, :k], S[:k], Vh[:k]

    def _ln(self, layer):
        return 1.0 + self.w[f"layers.{layer}.input_layernorm.weight"]

    def _rmsnorm(self, x, scale):
        """The model's RMSNorm: divide by the RMS first, then scale (2026-12-08 fix: the scale used to come first)."""
        return x / x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt() * scale

    def unembed(self, x):
        """Logits of residual-stream vectors x [n, d]: the final norm, then the tied unembedding (2026-12-08 fix: the
        final norm used to be left out)."""
        return self._rmsnorm(x, 1.0 + self.w["norm.weight"]) @ self.E.T

    def qk_from_resid(self, layer, head, x):
        """q and k of one head (after q_norm / k_norm, before RoPE) from residual-stream vectors x [n, d]."""
        h = self.attn_head_weights(layer, head)
        x = self._rmsnorm(x, self._ln(layer))
        q, k = x @ h["W_q"].T, x @ h["W_k"].T
        return self._rmsnorm(q, h["q_norm"]), self._rmsnorm(k, h["k_norm"])

    def v_from_resid(self, layer, head, x):
        """v of one head's KV group from residual-stream vectors x [n, d]."""
        return self._rmsnorm(x, self._ln(layer)) @ self.attn_head_weights(layer, head)["W_v"].T

    def attn_head_weights(self, layer: int, head: int) -> dict:
        p = f"layers.{layer}.self_attn."
        qg = self.w[p + "q_proj.weight"].view(self.H, 2 * self.D, -1)[head]
        g = head // (self.H // self.KV)
        return {"W_q": qg[:self.D], "W_gate": qg[self.D:], "W_k": self.w[p + "k_proj.weight"].view(self.KV, self.D, -1)[g],
                "W_v": self.w[p + "v_proj.weight"].view(self.KV, self.D, -1)[g],
                "W_o": self.w[p + "o_proj.weight"].view(-1, self.H, self.D)[:, head],
                "q_norm": 1.0 + self.w[p + "q_norm.weight"], "k_norm": 1.0 + self.w[p + "k_norm.weight"], "kv_group": g}

    def _qk(self, layer, head, ids):
        return self.qk_from_resid(layer, head, self.E[ids])

    def qk_circuit(self, layer, head, ids_q, ids_k):
        q, _ = self._qk(layer, head, torch.as_tensor(ids_q))
        _, k = self._qk(layer, head, torch.as_tensor(ids_k))
        return (q @ k.T) / math.sqrt(self.D)  # position-free (RoPE not applied)

    def qk_top_pairs(self, layer, head, ids, top=20):
        ids = torch.as_tensor(ids)
        s = self.qk_circuit(layer, head, ids, ids)
        v, i = s.flatten().topk(top)
        return [(self.tokens([int(ids[j // len(ids)])]), self.tokens([int(ids[j % len(ids)])]), float(x)) for x, j in zip(v, i)]

    def ov_circuit(self, layer, head, ids, top=10):
        h = self.attn_head_weights(layer, head)
        out = self.v_from_resid(layer, head, self.E[torch.as_tensor(ids)]) @ h["W_o"].T  # [n, d] written to the residual
        logits = self.unembed(out)
        return {self.tokens([int(t)]): [self.tokens([int(j)]) for j in logits[r].topk(top).indices] for r, t in enumerate(ids)}

    def rope_profile(self, layer, head):
        h = self.attn_head_weights(layer, head)
        rp = self.cfg.get("rope_parameters", {}) or {}
        frac = rp.get("partial_rotary_factor", self.cfg.get("partial_rotary_factor", 1.0))
        theta = rp.get("rope_theta", self.cfg.get("rope_theta", 10000.0))
        rot = int(self.D * frac)
        freqs = theta ** (-np.arange(0, rot, 2) / rot)
        eq = h["W_q"].pow(2).sum(1)
        ek = h["W_k"].pow(2).sum(1)
        half = rot // 2
        pair_q = (eq[:half] + eq[half:rot]).tolist()  # rotate-half convention: dims i and i + rot/2 form a pair
        pair_k = (ek[:half] + ek[half:rot]).tolist()
        return {"rotary_dims": rot, "freqs": freqs.tolist(), "q_energy_per_freq": pair_q, "k_energy_per_freq": pair_k,
                "q_energy_unrotated": float(eq[rot:].sum()), "k_energy_unrotated": float(ek[rot:].sum())}

    def gate_stats(self, layer, head):
        g = self.attn_head_weights(layer, head)["W_gate"]
        return {"fro": float(g.norm()), "top_singular_values": torch.linalg.svdvals(g)[:10].tolist()}

    def deltanet_static(self, layer):
        p = f"layers.{layer}.linear_attn."
        A_log, dt_bias = self.w[p + "A_log"], self.w[p + "dt_bias"]
        decay = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(dt_bias))
        return {"A_log": A_log.tolist(), "dt_bias": dt_bias.tolist(), "static_decay": decay.tolist()}

    def deltanet_conv(self, layer):
        return self.w[f"layers.{layer}.linear_attn.conv1d.weight"][:, 0, :]

    def residual_write_norms(self):
        out = []
        for l, t in enumerate(self.layer_types()):
            m = self.w[f"layers.{l}.self_attn.o_proj.weight"] if t == "full_attention" else self.w[f"layers.{l}.linear_attn.out_proj.weight"]
            dn = self.w[f"layers.{l}.mlp.down_proj.weight"]
            out.append({"layer": l, "type": t, "mixer_out_fro": float(m.norm()), "mixer_out_spec": float(torch.linalg.matrix_norm(m, 2)),
                        "mlp_down_fro": float(dn.norm()), "mlp_down_spec": float(torch.linalg.matrix_norm(dn, 2))})
        return out

    def tokens(self, ids):
        return self.tok.decode(list(ids))

    def ids(self, text):
        return self.tok.encode(text).ids
'''

FORWARD = r'''"""Forward-pass tool for condition B only: at most 50 calls in total (counter in .forward_count, not resettable by
the tool). Refused when the environment variable R1_CONDITION is "A".

    from forward_tool import forward
    out = forward("subject_A", "some text")      # or a list of token ids
    out["attentions"][layer]   # [heads, T, T] attention probabilities of each full-attention layer (eager attention)
    out["hidden_norms"]        # per layer: mean residual-stream norm
"""
import json
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
LIMIT = 50
_M = {}


def forward(subject: str, inp):
    if os.environ.get("R1_CONDITION", "A").upper() != "B":
        raise PermissionError("forward passes are not allowed in condition A (set by the session, not the reader)")
    cnt = ROOT / ".forward_count"
    n = int(cnt.read_text()) if cnt.exists() else 0
    if n >= LIMIT:
        raise PermissionError(f"forward-pass budget exhausted ({LIMIT})")
    cnt.write_text(str(n + 1))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = ROOT / "subjects" / subject
    if subject not in _M:
        dev = "cuda" if torch.cuda.is_available() else "cpu"  # the GatedDeltaNet layers need CUDA (Triton kernels)
        _M[subject] = (AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").to(dev).eval(),
                       AutoTokenizer.from_pretrained(d))
    m, tok = _M[subject]
    ids = torch.tensor([tok(inp)["input_ids"] if isinstance(inp, str) else list(inp)], device=next(m.parameters()).device)
    with torch.no_grad():
        o = m(ids, output_attentions=True, output_hidden_states=True)
    types = m.config.layer_types
    att = {}
    j = 0
    for l, t in enumerate(types):
        if t == "full_attention":
            a = o.attentions[l] if len(o.attentions) == len(types) else o.attentions[j]
            att[l] = a[0].float().cpu().numpy()
            j += 1
    with open(ROOT / "forward_log.jsonl", "a") as f:
        f.write(json.dumps({"call": n + 1, "subject": subject, "n_tokens": int(ids.shape[1])}) + "\n")
    return {"tokens": ids[0].cpu().tolist(), "attentions": att,
            "hidden_norms": [float(h[0].norm(dim=-1).mean()) for h in o.hidden_states]}
'''

TASKMD = """# Task: read the heads of two language models from their weights

You have two models, `subjects/subject_A` and `subjects/subject_B`.
- Each is a 28-layer hybrid: 7 full-attention layers with 8 heads each, and 21 GatedDeltaNet (linear-attention) layers
  with 8 heads each.
- The weights are safetensors in the Hugging Face Qwen3.5 layout.
- Use `toolkit.py`, which is weights only. In condition B you may also use `forward_tool.py`, at most 50 calls in
  total.

**For each subject:**
1. **Attention heads (56):** classify each head as one of
   - `inactive`: output gate almost closed;
   - `induction`: attends to the token after an earlier occurrence of the current token;
   - `previous_token`: attends to t − 1;
   - `sink`: attends mostly to position 0;
   - `other`.

   Give a confidence in [0, 1] and a one-line rationale per head.
2. **GatedDeltaNet heads (168):** rank all heads by how long they retain what they write (memory length), shortest
   first. Give a one-line rationale per layer.

**Output:**
- Write `answers_<condition>.json` in this directory:

  ```json
  {"subject_A": {"attention": {"<layer>": [{"head": 0, "class": "...", "confidence": 0.0, "why": "..."}, ...]},
                 "deltanet_rank": [["<layer>", <head>], ...]},
   "subject_B": {...}}
  ```

- Layers are 0-based indices as in the weight names. List only full-attention layers under `attention`. List all 168
  (layer, head) pairs in `deltanet_rank`, shortest memory first.

Do not look for, or use, anything outside this directory.
"""


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if W.exists():
        shutil.rmtree(W)
    (W / "subjects").mkdir(parents=True)
    for name, src in SUBJECTS.items():
        (W / "subjects" / name).mkdir()
        for f in KEEP:
            shutil.copy(Path(src) / f, W / "subjects" / name / f)
    (W / "toolkit.py").write_text(TOOLKIT)
    (W / "forward_tool.py").write_text(FORWARD)
    (W / "TASK.md").write_text(TASKMD)
    (W / "README.md").write_text("Tools: see the docstrings of toolkit.py and forward_tool.py. Task: TASK.md.\n")
    # ---- scan: names and content hashes
    forb = []
    for root in ("r1_truth", "analysis_cache/e1", "reports", "docs"):
        for p in Path(root).rglob("*"):
            if p.is_file() and p.stat().st_size < 200_000_000 and p.suffix in (".json", ".md", ".npz", ".npy", ".png", ".pt", ".txt", ".jsonl", ".sha256", ".yaml"):
                forb.append(p)
    forb += [p for p in Path(".").glob("*.md")] + [Path("DECISIONS.md")]
    forb_hashes = {sha(p): str(p) for p in forb if p.exists()}
    files = [p for p in W.rglob("*") if p.is_file()]
    name_hits = [str(p) for p in files if FORBIDDEN_NAMES.search(str(p.relative_to(W))) and p.name not in KEEP]
    hash_hits = [(str(p), forb_hashes[h]) for p in files if (h := sha(p)) in forb_hashes]
    scan = {"files": {str(p.relative_to(W)): {"size": p.stat().st_size, "sha256": sha(p)} for p in files},
            "forbidden_name_hits": name_hits, "forbidden_content_hits": hash_hits,
            "n_forbidden_hashes_checked": len(forb_hashes), "pass": not name_hits and not hash_hits}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/R1_reader_scan.json").write_text(json.dumps(scan, indent=1))
    if not scan["pass"]:
        raise SystemExit(f"STOP (TASK §6.6): forbidden content in r1_reader/: {name_hits} {hash_hits}")
    # ---- DeltaNet one-line heuristic baseline (static decay; no ground truth involved)
    import sys
    sys.path.insert(0, str(W))
    from toolkit import Subject  # noqa: E402

    base = {}
    for name, src in SUBJECTS.items():
        s = Subject(name)
        rows = []
        for l, t in enumerate(s.layer_types()):
            if t == "linear_attention":
                dec = s.deltanet_static(l)["static_decay"]
                rows += [{"layer0": l, "head": h, "static_decay": d,
                          "static_half_life": float(np.log(0.5) / np.log(min(max(d, 1e-12), 1 - 1e-12)))} for h, d in enumerate(dec)]
        rows.sort(key=lambda r: r["static_half_life"])
        base[name] = {"model": src, "rank_short_to_long": [[r["layer0"], r["head"]] for r in rows], "rows": rows}
    Path("reports/R1_baseline_heuristic.json").write_text(json.dumps(base, indent=1))
    print(json.dumps({"scan_pass": scan["pass"], "files": len(files), "forbidden_hashes_checked": len(forb_hashes)}))


if __name__ == "__main__":
    main()
