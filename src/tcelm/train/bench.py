"""Throughput / memory benchmark and step-time breakdown (P1, reports/systems.md).

    python -m tcelm.train.bench --micro 1 2 4 8 --compile 0 1 --attn varlen flex --out reports/systems_bench.json
    python -m tcelm.train.bench --profile --micro 4 --compile 1      # torch.profiler kernel breakdown
    python -m tcelm.train.bench --model-config configs/model/swe_1b_v128k.yaml ...   # swellm R5: other model sizes

Micro-batches are built from real tokenized documents when available (data/train or data/work),
so document-masked attention cost reflects real document lengths.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tcelm.config import ModelConfig, TrainConfig, load_config
from tcelm.hooks.flops import model_flops_per_token, peak_flops
from tcelm.model.model import TCELM
from tcelm.train.optim import build_optimizer
from tcelm.utils import library_versions, stream_dtype


def real_batches(micro: int, T: int, n: int, seed: int = 0):
    """n micro-batches of `micro` sequences from real token data (train stream if built, else work files)."""
    rng = np.random.default_rng(seed)
    if Path("data/train/doc_index.npy").exists():
        from tcelm.data.loader import SequenceSource, TokenStream

        src = SequenceSource(TokenStream("data/train"), T)
        out = []
        for i in range(n):
            ids = list(range(i * micro, (i + 1) * micro))
            out.append(src.collate(ids))
        return out, "train_stream"
    files = sorted(glob.glob("data/work/*/*.tok.bin"))
    if not files:
        return None, "synthetic"
    from tcelm.data.loader import MicroBatch

    f = files[0]
    toks = np.memmap(f, dtype=stream_dtype(Path(f).parent), mode="r")
    lens = np.load(f.replace(".tok.bin", ".len.npy")).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(lens)])
    out = []
    for i in range(n):
        s0 = int(rng.integers(0, len(toks) - micro * T - 1))
        seq = np.asarray(toks[s0:s0 + micro * T + 1], dtype=np.int64)
        cus = [0]
        for j in range(micro):
            a, b = s0 + j * T, s0 + (j + 1) * T
            inner = starts[(starts > a) & (starts < b)] - s0
            cus.extend(inner.tolist())
            cus.append((j + 1) * T)
        cu = torch.tensor(cus, dtype=torch.int32)
        out.append(MicroBatch(torch.from_numpy(seq[:-1]), torch.from_numpy(seq[1:]), cu, int(cu.diff().max()), [],
                              micro * T))
    return out, Path(f).parent.name


def mean_visible_keys(batches) -> float:
    tot, n = 0.0, 0
    for mb in batches:
        L = mb.cu_seqlens.diff().double()
        tot += float((L * (L + 1) / 2).sum())
        n += int(L.sum())
    return tot / n


def bench_one(micro: int, compile_: bool, attn: str, T: int = 4096, iters: int = 6, ac: bool = False,
              base: ModelConfig | None = None) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = ModelConfig(**{**(base or ModelConfig()).__dict__, "attn_backend": attn})
    model = TCELM(cfg, init_seed=0).cuda()
    model.activation_checkpointing = ac
    from tcelm.model.model import set_compile
    set_compile(compile_)
    opt = build_optimizer(model, TrainConfig())
    model.prepare_weights(torch.bfloat16)
    batches, kind = real_batches(micro, T, iters + 3)
    if batches is None:
        g = torch.Generator().manual_seed(0)
        from tcelm.data.loader import MicroBatch

        batches = []
        for _ in range(iters + 3):
            ids = torch.randint(0, cfg.vocab_size, (micro * T + 1,), generator=g)
            cu = torch.arange(0, micro * T + 1, 1024, dtype=torch.int32)
            batches.append(MicroBatch(ids[:-1], ids[1:], cu, 1024, [], micro * T))
    batches = [b.to("cuda") for b in batches]
    times = []
    for i, mb in enumerate(batches):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen, z_coef=1e-4)
        out.loss.backward()
        torch.cuda.synchronize()
        if i >= 3:
            times.append(time.time() - t0)
    # optimizer step (fused AdamW) + clip
    model.release_weights()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    opt_time = (time.time() - t0) / 3
    opt.zero_grad(set_to_none=True)
    mem = torch.cuda.max_memory_allocated() / 2**30
    micro_time = float(np.median(times))
    tok_s = micro * T / micro_time
    G = 256
    accum = G // micro
    step_time = accum * micro_time + opt_time
    ctx = mean_visible_keys(batches)
    fl = model_flops_per_token(model, T, ctx)
    peak = peak_flops(torch.cuda.get_device_name())
    del model, opt, out
    return {"micro": micro, "compile": compile_, "attn": attn, "act_ckpt": ac, "data": kind,
            "micro_step_s": micro_time, "fwd_bwd_tokens_per_s": tok_s, "optimizer_step_s": opt_time,
            "est_step_s_256x4096": step_time, "est_tokens_per_s": G * T / step_time,
            "optimizer_share": opt_time / step_time, "peak_mem_gb": mem, "mean_visible_keys": ctx,
            "train_flops_per_token": fl["train_flops_per_token"],
            "mfu_vs_peak": fl["train_flops_per_token"] * G * T / step_time / peak, "peak_flops": peak}


def bench_ce(micro: int, T: int = 4096, base: ModelConfig | None = None) -> dict:
    from tcelm.model.loss import chunked_linear_ce

    n, V, d = micro * T, (base or ModelConfig()).vocab_size, (base or ModelConfig()).d_model
    h = torch.randn(n, d, device="cuda", requires_grad=True)
    w = (torch.randn(V, d, device="cuda") * 0.02).requires_grad_()
    lab = torch.randint(0, V, (n,), device="cuda")
    res = {}
    for chunk in (4096, 8192, 16384):
        for _ in range(2):
            loss, _, _ = chunked_linear_ce(h, w, lab, 1e-4, chunk)
            loss.backward()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            loss, _, _ = chunked_linear_ce(h, w, lab, 1e-4, chunk)
            loss.backward()
        torch.cuda.synchronize()
        res[chunk] = (time.time() - t0) / 5
    return {"micro": micro, "ce_fwd_bwd_s_by_chunk": res}


def profile(micro: int, compile_: bool, attn: str, T: int = 4096, base: ModelConfig | None = None) -> dict:
    from torch.profiler import ProfilerActivity, profile as tprof

    cfg = ModelConfig(**{**(base or ModelConfig()).__dict__, "attn_backend": attn})
    model = TCELM(cfg, init_seed=0).cuda()
    from tcelm.model.model import set_compile
    set_compile(compile_)
    opt = build_optimizer(model, TrainConfig())
    batches, _ = real_batches(micro, T, 6)
    batches = [b.to("cuda") for b in batches]

    def step(mb, with_opt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen, z_coef=1e-4)
        out.loss.backward()
        if with_opt:
            model.release_weights()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.prepare_weights(torch.bfloat16)  # once per optimizer step, as in the trainer

    model.prepare_weights(torch.bfloat16)
    for mb in batches[:3]:
        step(mb, True)
    torch.cuda.synchronize()
    with tprof(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for mb in batches[3:5]:
            step(mb, False)
        step(batches[5], True)
        torch.cuda.synchronize()
    cats = defaultdict(float)
    total = 0.0
    rules = [("cross_entropy_triton", ("_ce_fwd_bwd",)),
             ("gemm", ("gemm", "cutlass", "sm90_xmma", "sm80_xmma", "nvjet", "cublas", "ampere_", "_mma")),
             ("deltanet_fla", ("chunk_", "gated_delta", "fwd_kernel", "bwd_kernel", "recompute", "solve_tril",
                               "prepare_wy", "wy_", "chunk_local", "l2norm")),
             ("short_conv_fla", ("causal_conv", "conv1d")),
             ("attention", ("flash", "fmha", "attention", "flex")),
             ("optimizer", ("adam", "multi_tensor", "foreach")),
             ("cross_entropy_other", ("logsumexp", "gather", "scatter", "index_put", "exp_kernel")),
             ("weight_cache_cat", ("catarraybatchedcopy",)),
             ("norm_gate_fla", ("layer_norm", "rms_norm", "norm_gated", "layernorm")),
             ("compiled_elementwise_norm_swiglu", ("triton_",)),
             ]
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    agg = defaultdict(float)
    for e in kernels:
        agg[e.name] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
    for key, t in agg.items():
        if t <= 0:
            continue
        e = type("E", (), {"key": key})
        name = e.key.lower()
        cat = "other_elementwise"
        for c, keys in rules:
            if any(k in name for k in keys):
                cat = c
                break
        cats[cat] += t
        total += t
    top = sorted(((t, k) for k, t in agg.items()), reverse=True)[:30]
    return {"micro": micro, "compile": compile_, "attn": attn, "total_gpu_ms": total / 1e3,
            "note": "CUDA kernel time over 3 micro-steps (fwd+bwd) + 1 optimizer step",
            "share": {k: v / total for k, v in sorted(cats.items(), key=lambda x: -x[1])},
            "top_kernels": [(round(t / 1e3, 2), k[:120]) for t, k in top]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--compile", type=int, nargs="+", default=[1])
    ap.add_argument("--attn", nargs="+", default=["varlen"])
    ap.add_argument("--ac", type=int, nargs="+", default=[0])
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--ce", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--model-config", default="", help="model YAML (swellm R5); default: the baseline ModelConfig")
    a = ap.parse_args()
    base = load_config(a.model_config).model if a.model_config else None
    res = {"device": torch.cuda.get_device_name(), "libraries": library_versions(), "runs": [],
           "model_config": a.model_config or "default"}
    if a.profile:
        for m in a.micro:
            r = profile(m, bool(a.compile[0]), a.attn[0], base=base)
            print(json.dumps(r, indent=1))
            res["runs"].append(r)
    elif a.ce:
        for m in a.micro:
            r = bench_ce(m, base=base)
            print(json.dumps(r))
            res["runs"].append(r)
    else:
        for attn in a.attn:
            for c in a.compile:
                for ac in a.ac:
                    for m in a.micro:
                        try:
                            r = bench_one(m, bool(c), attn, ac=bool(ac), base=base)
                        except Exception as e:  # OOM or unsupported backend
                            r = {"micro": m, "compile": bool(c), "attn": attn, "act_ckpt": bool(ac),
                                 "error": f"{type(e).__name__}: {str(e)[:300]}"}
                            torch.cuda.empty_cache()
                        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}),
                              flush=True)
                        res["runs"].append(r)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
