"""Evaluation suite (TASK 8.1).

  python -m tcelm.eval.run internal --ckpt runs/<run>/checkpoints/step_XXXXXX --out reports/eval/<name>.json
      (--ckpt may also be an HF export dir, runs/<run>/exports/<name>; --config if the run dir has no config)
      [--sets val_fwe val_cosmo val_web_raw] [--max-tokens N] [--no-long] [--no-freq] [--no-ece]
  python -m tcelm.eval.run hfval   --model <hf dir or hub id> --out ... [--sets ...] [--max-docs N]
  python -m tcelm.eval.run bench   --model <hf dir or hub id> --out ... [--limit N] [--batch-size 16]

Protocols
- "packed" (internal): validation stream packed into 4096-token sequences with document masking,
  exactly as in training. Every token except the stream's first is a target once (including the
  EOS -> next-document-first-token prediction). bits/byte = sum NLL / ln 2 / UTF-8 bytes of the docs.
- "doc" (any model incl. HF / SmolLM2 reference): each document separately from its first token,
  chunked into 4096-token windows; targets are tokens 2..L of each window (incl. the final EOS);
  bits/byte uses the bytes of the predicted tokens. Comparable across models sharing the tokenizer.
- frequency deciles: val_fwe target tokens split into 10 equal-mass buckets by training-set
  frequency of the target token (data/unigram_counts.npz `all`), decile 0 = rarest.
- ECE: 15 equal-width confidence bins of the top-1 next-token probability on val_fwe_small.
- val_long: each book cut into non-overlapping 4096-token windows (positions restart at 0);
  mean NLL per position, reported in 64-token bins.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.config import load_config
from tcelm.data.loader import SequenceSource, ValStream, val_micro_batches
from tcelm.model.loss import token_logprobs
from tcelm.model.model import TCELM, set_compile
from tcelm.utils import atomic_write_json

LN2 = math.log(2)
BENCH_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "openbookqa", "lambada_openai",
               "sciq"]


def export_state_dict(export_dir: str | Path) -> dict:
    """Our parameter names -> tensors from an HF export (names without the "model." prefix; lm_head is tied)."""
    from safetensors.torch import load_file

    return {k[len("model."):]: v for k, v in load_file(Path(export_dir) / "model.safetensors").items()
            if k.startswith("model.")}


def load_model(ckpt: str | Path, device="cuda", config: str | Path | None = None) -> tuple[TCELM, object]:
    """A training checkpoint dir (model.pt) or an HF export dir (model.safetensors). Config: --config, else the
    run's config.resolved.yaml (runs/<run>/ above checkpoints/ or exports/)."""
    ckpt = Path(ckpt)
    cfg = load_config(str(config or ckpt.parent.parent / "config.resolved.yaml"))
    model = TCELM(cfg.model, init_seed=None)
    if (ckpt / "model.safetensors").exists():
        # HF export: our names are the HF names without "model."; lm_head is tied (not stored). Weights are the
        # export's BF16 values (FP32 master weights rounded once), which moves the loss by ~1e-4 (P3 stage E).
        from safetensors.torch import load_file

        sd = {k[len("model."):]: v for k, v in load_file(ckpt / "model.safetensors").items()
              if k.startswith("model.")}
        if (ckpt / "tcelm_extra.safetensors").exists():  # modules outside the HF layout (MTP head, context register)
            sd.update(load_file(ckpt / "tcelm_extra.safetensors"))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        allowed = {"log_p0", "logit_prior_beta", "logit_prior_beta_buf"}  # not exported; only with logit_prior
        if unexpected or set(missing) - allowed or (cfg.model.logit_prior.enabled and missing):
            raise RuntimeError(f"export does not match the model: missing {missing}, unexpected {unexpected}")
    else:
        model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), cfg


# ----------------------------------------------------------------------------------------- packed
@torch.no_grad()
def packed_nll(model, vs: ValStream, T=4096, micro=4, max_tokens=0, want_conf=False):
    """Per-target NLL (and optionally confidence/correctness) over the packed validation stream."""
    nll, conf, corr, tgt = [], [], [], []
    for mb in val_micro_batches(vs, T, micro, max_tokens):
        mb = mb.to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(mb.input_ids, mb.cu_seqlens, max_seqlen=mb.max_seqlen).hidden
        n, c, k = token_logprobs(h, model.output_weight, mb.labels, bias=model.logit_bias(), want_conf=want_conf)
        nll.append(n.cpu())
        tgt.append(mb.labels.cpu())
        if want_conf:
            conf.append(c.cpu())
            corr.append(k.cpu())
    out = {"nll": torch.cat(nll), "target": torch.cat(tgt)}
    if want_conf:
        out["conf"], out["correct"] = torch.cat(conf), torch.cat(corr)
    return out


def loss_bpb(nll: torch.Tensor, vs: ValStream) -> dict:
    n = len(nll)
    frac = n / max(1, vs.n_tokens - 1)
    nbytes = float(vs.doc_nbytes.sum()) * frac
    tot = float(nll.double().sum())
    return {"loss": tot / n, "bpb": tot / LN2 / nbytes, "tokens": n, "bytes": nbytes}


def freq_deciles(nll: torch.Tensor, target: torch.Tensor, counts: np.ndarray) -> dict:
    f = torch.from_numpy(counts.astype(np.float64))[target]
    order = torch.argsort(f, stable=True)
    edges = [int(round(i * len(order) / 10)) for i in range(11)]
    out = []
    for d in range(10):
        idx = order[edges[d]:edges[d + 1]]
        out.append({"decile": d, "loss": float(nll[idx].double().mean()), "n": len(idx),
                    "freq_min": float(f[idx].min()), "freq_max": float(f[idx].max())})
    return {"buckets": out, "definition": "equal-mass deciles of val_fwe target tokens by training frequency"}


def ece(conf: torch.Tensor, correct: torch.Tensor, bins: int = 15) -> dict:
    b = torch.clamp((conf * bins).long(), max=bins - 1)
    tot, rows = 0.0, []
    for i in range(bins):
        m = b == i
        if m.any():
            c, a, w = conf[m].double().mean().item(), correct[m].double().mean().item(), m.double().mean().item()
            tot += w * abs(a - c)
            rows.append({"bin": i, "conf": c, "acc": a, "weight": w})
    return {"ece": tot, "bins": rows, "accuracy": correct.double().mean().item()}


@torch.no_grad()
def long_position_curve(model, vs: ValStream, T=4096, micro=4, max_windows=0) -> dict:
    starts = np.concatenate([vs.doc_starts, [vs.n_tokens]])
    windows = []
    for d in range(len(starts) - 1):
        s, e = int(starts[d]), int(starts[d + 1])
        for w0 in range(s, e - T, T):  # full windows only (+1 token for the last target)
            windows.append(w0)
    if max_windows:
        windows = windows[:max_windows]
    acc = torch.zeros(T, dtype=torch.float64)
    cnt = 0
    for i in range(0, len(windows), micro):
        ws = windows[i:i + micro]
        toks = np.stack([vs.read(w, T + 1).astype(np.int64) for w in ws])
        ids = torch.from_numpy(toks[:, :-1].reshape(-1)).cuda()
        lab = torch.from_numpy(toks[:, 1:].reshape(-1)).cuda()
        cu = torch.arange(0, len(ws) * T + 1, T, dtype=torch.int32, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(ids, cu, max_seqlen=T).hidden
        nll, _, _ = token_logprobs(h, model.output_weight, lab, bias=model.logit_bias())
        acc += nll.view(len(ws), T).double().sum(0).cpu()
        cnt += len(ws)
    curve = (acc / max(1, cnt)).numpy()
    bins = [{"pos_start": p, "pos_end": p + 64, "loss": float(curve[p:p + 64].mean())} for p in range(0, T, 64)]
    return {"n_windows": cnt, "n_books": int(len(starts) - 1), "mean_loss": float(curve.mean()), "bins64": bins}


def run_internal(args) -> dict:
    model, cfg = load_model(args.ckpt, config=args.config)
    set_compile(bool(getattr(args, "compile", False)))
    vdir = cfg.data.val_dir
    res = {"ckpt": str(args.ckpt), "protocol": "packed", "sets": {}}
    t0 = time.time()
    for name in args.sets:
        vs = ValStream(vdir, name)
        want_conf = (not args.no_ece) and name == "val_fwe"
        r = packed_nll(model, vs, cfg.data.seq_len, args.micro, args.max_tokens, want_conf=want_conf)
        res["sets"][name] = loss_bpb(r["nll"], vs)
        if name == "val_fwe" and not args.no_freq:
            counts = np.load(args.unigram)["all"]
            res["freq_deciles_val_fwe"] = freq_deciles(r["nll"], r["target"], counts)
        print(f"{name}: {res['sets'][name]}", flush=True)
    if not args.no_ece:
        vs = ValStream(vdir, "val_fwe_small")
        r = packed_nll(model, vs, cfg.data.seq_len, args.micro, args.max_tokens, want_conf=True)
        res["ece_val_fwe_small"] = ece(r["conf"], r["correct"])
        print(f"ECE {res['ece_val_fwe_small']['ece']:.4f}", flush=True)
    if not args.no_long:
        res["val_long_4k"] = long_position_curve(model, ValStream(vdir, "val_long"), cfg.data.seq_len, args.micro,
                                                 args.max_long_windows)
        print(f"val_long mean {res['val_long_4k']['mean_loss']:.4f}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ----------------------------------------------------------------------------------------- doc protocol
def _doc_windows(vs: ValStream, T: int, max_docs: int):
    starts = np.concatenate([vs.doc_starts, [vs.n_tokens]])
    nd = len(starts) - 1 if not max_docs else min(max_docs, len(starts) - 1)
    for d in range(nd):
        s, e = int(starts[d]), int(starts[d + 1])
        for w0 in range(s, e - 1, T):
            yield d, w0, min(e, w0 + T)


@torch.no_grad()
def run_hfval(args) -> dict:
    """Per-document protocol on a HF causal LM (our export or a SmolLM2 reference)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tok_bytes = np.array([len(tok.convert_tokens_to_string([t]).encode("utf-8")) if t is not None else 0
                          for t in tok.convert_ids_to_tokens(list(range(len(tok))))], dtype=np.int64)
    tok_bytes[tok.eos_token_id] = 0
    res = {"model": args.model, "revision": args.revision, "protocol": "doc", "sets": {}}
    for name in args.sets:
        vs = ValStream(args.val_dir, name)
        tot, n, nbytes = 0.0, 0, 0

        def flush(batch):
            nonlocal tot, n, nbytes
            L = max(e - s for s, e in batch)
            ids = torch.full((len(batch), L), tok.eos_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for i, (s, e) in enumerate(batch):
                ids[i, :e - s] = torch.from_numpy(vs.read(s, e - s).astype(np.int64))
                mask[i, :e - s] = 1
            logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits  # BF16 [B, L, V]
            tgt, m = ids[:, 1:].cuda(), mask[:, 1:].cuda().bool()
            for i in range(len(batch)):  # FP32 log-probs one row at a time: <= 4096 x 49152 x 4 B = 0.8 GB
                lp = torch.log_softmax(logits[i, :-1].float(), -1).gather(-1, tgt[i, :, None])[:, 0]
                tot += float(-(lp[m[i]]).double().sum())
            n += int(m.sum())
            nbytes += int(tok_bytes[ids[:, 1:][m.cpu()].numpy()].sum())
            del logits

        # Batches are bounded by PADDED tokens (rows x longest window <= --batch-tokens), longest first. Bounding
        # the sum of unpadded lengths instead let 25 short documents ride along with one 4096-token window
        # (25 x 4096 padded, ~47 GB of logits), which exhausted the Spark's unified memory (D-024).
        wins = sorted(((s, e) for _, s, e in _doc_windows(vs, 4096, args.max_docs)), key=lambda w: w[0] - w[1])
        batch = []
        for s, e in wins:
            if batch and (len(batch) + 1) * (batch[0][1] - batch[0][0]) > args.batch_tokens:
                flush(batch)
                batch = []
            batch.append((s, e))
        if batch:
            flush(batch)
        res["sets"][name] = {"loss": tot / n, "bpb": tot / LN2 / max(1, nbytes), "tokens": n, "bytes": nbytes}
        print(name, res["sets"][name], flush=True)
    return res


@torch.no_grad()
def run_docval_internal(args) -> dict:
    """Same per-document protocol for our checkpoints (no HF export needed)."""
    model, cfg = load_model(args.ckpt, config=args.config)
    set_compile(bool(getattr(args, "compile", False)))
    from transformers import AutoTokenizer
    from tcelm.eval.export_hf import TOKENIZER

    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    tok_bytes = np.array([len(tok.convert_tokens_to_string([t]).encode("utf-8")) for t in
                          tok.convert_ids_to_tokens(list(range(len(tok))))], dtype=np.int64)
    tok_bytes[0] = 0
    res = {"ckpt": str(args.ckpt), "protocol": "doc", "sets": {}}
    for name in args.sets:
        vs = ValStream(cfg.data.val_dir, name)
        tot, n, nbytes = 0.0, 0, 0
        wins = list(_doc_windows(vs, 4096, args.max_docs))
        i = 0
        while i < len(wins):
            batch, ntok = [], 0
            while i < len(wins) and ntok + (wins[i][2] - wins[i][1]) <= args.batch_tokens:
                batch.append(wins[i])
                ntok += wins[i][2] - wins[i][1]
                i += 1
            if not batch:
                batch = [wins[i]]
                i += 1
            ids = np.concatenate([vs.read(s, e - s).astype(np.int64) for _, s, e in batch])
            lens = [e - s for _, s, e in batch]
            cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device="cuda")
            lab = np.concatenate([np.append(vs.read(s + 1, e - s - 1).astype(np.int64), -100) for _, s, e in batch])
            ids_t, lab_t = torch.from_numpy(ids).cuda(), torch.from_numpy(lab).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(ids_t, cu).hidden
            nll, _, _ = token_logprobs(h, model.output_weight, lab_t.clamp(min=0), bias=model.logit_bias())
            m = lab_t != -100
            tot += float(nll[m].double().sum())
            n += int(m.sum())
            nbytes += int(tok_bytes[lab[lab != -100]].sum())
        res["sets"][name] = {"loss": tot / n, "bpb": tot / LN2 / max(1, nbytes), "tokens": n, "bytes": nbytes}
        print(name, res["sets"][name], flush=True)
    return res


# ----------------------------------------------------------------------------------------- lm-eval
def run_bench(args) -> dict:
    import lm_eval

    t0 = time.time()
    model_args = f"pretrained={args.model},dtype=bfloat16" + (f",revision={args.revision}" if args.revision else "")
    out = lm_eval.simple_evaluate(model="hf", model_args=model_args,
                                  tasks=args.tasks, num_fewshot=0, batch_size=args.batch_size,
                                  limit=args.limit or None, log_samples=False)
    res = {"model": args.model, "revision": args.revision, "limit": args.limit, "tasks": {}, "seconds": 0}
    for t, r in out["results"].items():
        metric = "acc_norm,none" if "acc_norm,none" in r else ("acc,none" if "acc,none" in r else None)
        res["tasks"][t] = {"metric": metric.split(",")[0] if metric else None,
                           "value": r.get(metric) if metric else None,
                           "stderr": r.get(metric.replace(",", "_stderr,")) if metric else None,
                           "all": {k: v for k, v in r.items() if isinstance(v, (int, float))}}
    res["versions"] = {"lm_eval": getattr(lm_eval, "__version__", None)}
    res["seconds"] = round(time.time() - t0, 1)
    return res


class _OurModelForLmEval(torch.nn.Module):
    """Our TCELM behind the interface lm-eval's HFLM uses (config, device, forward(input_ids).logits), so request
    encoding, batching and scoring stay exactly lm-eval's HF path (D-058). Each row is its own sequence from position 0;
    right padding cannot affect earlier positions (causal)."""

    def __init__(self, model, hf_config):
        super().__init__()
        self.inner, self.config = model, hf_config

    @property
    def device(self):
        return next(self.inner.parameters()).device

    @property
    def dtype(self):
        return torch.bfloat16

    def tie_weights(self):
        pass

    @torch.no_grad()
    def forward(self, input_ids, attention_mask=None, **kw):
        from types import SimpleNamespace

        B, L = input_ids.shape
        cu = torch.arange(0, B * L + 1, L, dtype=torch.int32, device=input_ids.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.inner(input_ids.reshape(-1), cu, max_seqlen=L).hidden
            logits = h @ self.inner.output_weight.T
            b = self.inner.logit_bias()
            if b is not None:
                logits = logits + b
        # BF16 logits like the HF path (bf16 model): lm-eval's log_softmax then runs in the same dtype (softmax_dtype
        # unset), so near-tie items (WinoGrande) resolve as they do for the baseline's HF-path benchmarks
        return SimpleNamespace(logits=logits.to(torch.bfloat16).view(B, L, -1))


def run_bench_internal(args) -> dict:
    """Benchmarks through our model code (exports whose forward HF cannot reproduce: tcelm_export.json hf_complete =
    false). lm-eval's HFLM handles the requests; only the forward pass is ours."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoConfig, AutoTokenizer

    t0 = time.time()
    model, _ = load_model(args.model, config=args.config)
    set_compile(False)
    wrapper = _OurModelForLmEval(model, AutoConfig.from_pretrained(args.model))
    tok = AutoTokenizer.from_pretrained(args.model)
    lm = HFLM(pretrained=wrapper, tokenizer=tok, backend="causal", batch_size=args.batch_size, max_length=4096)
    out = lm_eval.simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, batch_size=args.batch_size,
                                  limit=args.limit or None, log_samples=False)
    res = {"model": args.model, "path": "internal (our model code via HFLM)", "limit": args.limit, "tasks": {}}
    for t, r in out["results"].items():
        metric = "acc_norm,none" if "acc_norm,none" in r else ("acc,none" if "acc,none" in r else None)
        res["tasks"][t] = {"metric": metric.split(",")[0] if metric else None,
                           "value": r.get(metric) if metric else None,
                           "stderr": r.get(metric.replace(",", "_stderr,")) if metric else None,
                           "all": {k: v for k, v in r.items() if isinstance(v, (int, float))}}
    res["versions"] = {"lm_eval": getattr(lm_eval, "__version__", None)}
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["internal", "docval", "hfval", "bench", "bench-internal"])
    ap.add_argument("--ckpt")
    ap.add_argument("--model")
    ap.add_argument("--revision", help="hub revision for --model (hfval, bench)")
    ap.add_argument("--config", help="config for --ckpt (default: the run's config.resolved.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=["val_fwe", "val_cosmo", "val_web_raw"])
    ap.add_argument("--val-dir", default="data/val")
    ap.add_argument("--unigram", default="data/unigram_counts.npz")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--max-long-windows", type=int, default=0)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--compile", action="store_true", help="torch.compile the model blocks (internal, docval)")
    ap.add_argument("--no-long", action="store_true")
    ap.add_argument("--no-freq", action="store_true")
    ap.add_argument("--no-ece", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=BENCH_TASKS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", default="16")
    a = ap.parse_args()
    from tcelm.utils import limit_gpu_memory

    limit_gpu_memory()
    fn = {"internal": run_internal, "docval": run_docval_internal, "hfval": run_hfval, "bench": run_bench,
          "bench-internal": run_bench_internal}[a.mode]
    res = fn(a)
    if torch.cuda.is_available():
        res["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    from tcelm.utils import env_fingerprint

    res["provenance"] = {**env_fingerprint(), "argv": sys.argv, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    atomic_write_json(a.out, res)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
