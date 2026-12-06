"""Head-start S2 (HS-13) step-0 check (docs/prereg/headstart_screens.md §2; construction in
docs/headstart_S2_construction.md): the baseline and the mimetic-attention init, seed 0, one forward and backward pass
on a fixed training batch (the first 8 sequences of step 0, from the trainer's data path), with the trainer's numerics
(bf16 autocast, fp32 master weights, micro-batch accumulation, eager). Reports the loss, the global and per-group
gradient norms, per-attention-layer statistics (diagonal attention probability and entropy on the first segment, RMS
of the gated attention output and of the sublayer output) and an init check (only the attention q (query half), k, v,
o weights differ from the baseline). Passes (exit 0) if the loss and the global gradient norm are within 2% of the
baseline's and the init check holds.
  GPU, full size: .venv/bin/python scripts/s2_step0_check.py --out reports/headstart/s2_step0_check.json
  CPU test:       CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/s2_step0_check.py --tiny
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

from tcelm.config import load_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream
from tcelm.model.model import TCELM, set_compile

ROOT = Path(__file__).resolve().parents[1]
CPU_BACKENDS = ["model.dn_backend=naive", "model.conv_backend=torch", "model.gated_norm_backend=torch",
                "model.attn_backend=sdpa"]
# tests/test_mimetic_init.py shapes: GQA 4:1 with two KV groups, partial RoPE, two attention layers
TINY = ["model.d_model=128", "model.ffn_dim=256", "model.n_layers=8", "model.n_heads=8", "model.n_kv_heads=2",
        "model.head_dim=32", "model.dn_num_k_heads=2", "model.dn_num_v_heads=2", "model.dn_head_k_dim=32",
        "model.dn_head_v_dim=32", "data.seq_len=256"] + CPU_BACKENDS
ATTN_W = ("q_proj", "k_proj", "v_proj", "o_proj")


def group_of(name: str) -> str:
    if name.startswith("embed_tokens"):
        return "embedding"
    if ".self_attn." in name:
        w = next((w for w in ATTN_W if f".{w}." in name), None)
        return f"attn_{w}" if w else "attn_norms"
    if ".linear_attn." in name:
        return "deltanet_decay" if name.endswith(("A_log", "dt_bias")) else "deltanet"
    if ".mlp." in name:
        return "mlp"
    return "other"   # layer norms, final norm, optional modules


def grad_norms(model) -> tuple[float, dict, dict]:
    D, H = model.cfg.head_dim, model.cfg.n_heads
    sq: dict = {}
    per_layer: dict = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g2 = p.grad.detach().float().pow(2)
        k = group_of(n)
        if k == "attn_q_proj":
            g2h = g2.view(H, 2 * D, -1)
            parts = {"attn_q_query": float(g2h[:, :D].sum()), "attn_q_gate": float(g2h[:, D:].sum())}
        else:
            parts = {k: float(g2.sum())}
        for kk, v in parts.items():
            sq[kk] = sq.get(kk, 0.0) + v
            if kk.startswith("attn_"):
                li = int(n.split(".")[1]) + 1
                per_layer.setdefault(li, {})[kk] = per_layer.setdefault(li, {}).get(kk, 0.0) + v
    total = math.sqrt(sum(sq.values()))
    return total, {k: math.sqrt(v) for k, v in sorted(sq.items())}, \
        {li: {k: math.sqrt(v) for k, v in sorted(d.items())} for li, d in sorted(per_layer.items())}


def instrument(model) -> tuple[dict, list]:
    """Per attention layer: sums of squares of o_proj's input / output and the diagonal attention probability and
    entropy of the first segment of each micro-batch (<= 1024 tokens, fp32, no grad)."""
    acc: dict = {}
    hooks = []
    for i, layer in enumerate(model.layers):
        if layer.layer_type != "full":
            continue
        at, li = layer.self_attn, i + 1
        a = acc.setdefault(li, {"in_sq": 0.0, "out_sq": 0.0, "n_in": 0, "n_out": 0, "p_self": [], "entropy": []})

        def hook(mod, inp, out, a=a):
            x = inp[0].detach().float()
            y = out.detach().float()
            a["in_sq"] += float(x.pow(2).sum()); a["n_in"] += x.numel()
            a["out_sq"] += float(y.pow(2).sum()); a["n_out"] += y.numel()
        hooks.append(at.o_proj.register_forward_hook(hook))
        fn = at.attn_fn

        def wrapped(q, k, v, cu, max_seqlen, scale, fn=fn, a=a):
            with torch.no_grad():
                c = cu.tolist()
                s, e = c[0], min(c[1], c[0] + 1024)
                if e - s >= 2:
                    qs = q[s:e].float()
                    ks = k[s:e].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
                    lg = torch.einsum("qhd,khd->hqk", qs, ks) * scale
                    mask = torch.ones(e - s, e - s, dtype=torch.bool, device=q.device).tril()
                    p = lg.masked_fill(~mask, float("-inf")).softmax(-1)
                    a["p_self"].append(float(torch.diagonal(p, dim1=1, dim2=2).mean()))
                    a["entropy"].append(float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean()))
            return fn(q, k, v, cu, max_seqlen, scale)
        at.attn_fn = wrapped
    return acc, hooks


def run(cfg, mbs, device, amp: bool) -> dict:
    torch.manual_seed(cfg.train.init_seed)
    model = TCELM(cfg.model, init_seed=cfg.train.init_seed)
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model = model.to(device).train()
    acc, hooks = instrument(model)
    t0 = time.time()
    loss = ce = z = 0.0
    if amp:
        model.prepare_weights(torch.bfloat16)
    for mb in mbs:
        mb = mb.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen,
                        z_coef=cfg.train.z_loss, ce_chunk=cfg.train.ce_chunk_tokens)
        (out.loss / len(mbs)).backward()
        loss += float(out.loss.detach()) / len(mbs)
        ce += float(out.ce.detach()) / len(mbs)
        z += float(out.z.detach()) / len(mbs)
    if amp:
        model.release_weights()
    for h in hooks:
        h.remove()
    total, groups, per_layer = grad_norms(model)
    attn = {li: {"p_self": sum(a["p_self"]) / max(len(a["p_self"]), 1),
                 "entropy": sum(a["entropy"]) / max(len(a["entropy"]), 1),
                 "gated_attn_out_rms": math.sqrt(a["in_sq"] / max(a["n_in"], 1)),
                 "sublayer_out_rms": math.sqrt(a["out_sq"] / max(a["n_out"], 1))} for li, a in acc.items()}
    return {"loss": loss, "ce": ce, "z": z, "grad_norm": total, "grad_norm_groups": groups,
            "grad_norm_attn_layers": per_layer, "attn": attn, "seconds": time.time() - t0, "_init_sd": init_sd}


def init_check(cfg, sd_b: dict, sd_m: dict) -> dict:
    D, H = cfg.model.head_dim, cfg.model.n_heads
    attn_layers = [i for i, t in enumerate(cfg.model.layer_types()) if t == "full"]
    allowed = {f"layers.{i}.self_attn.{w}.weight" for i in attn_layers for w in ATTN_W}
    changed = {k for k in sd_b if not torch.equal(sd_b[k], sd_m[k])}
    gate_same = all(torch.equal(sd_b[f"layers.{i}.self_attn.q_proj.weight"].view(H, 2 * D, -1)[:, D:],
                                sd_m[f"layers.{i}.self_attn.q_proj.weight"].view(H, 2 * D, -1)[:, D:])
                    for i in attn_layers)
    return {"same_keys": sd_b.keys() == sd_m.keys(), "n_changed": len(changed),
            "unexpected_changed": sorted(changed - allowed), "unchanged_attention": sorted(allowed - changed),
            "gate_half_identical": gate_same,
            "ok": sd_b.keys() == sd_m.keys() and changed == allowed and gate_same}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/train/headstart/s2_mimetic.yaml"))
    ap.add_argument("--tiny", action="store_true", help="CPU test: tiny shapes, 256-token sequences, fp32")
    ap.add_argument("--seqs", type=int, default=8, help="first N sequences of step 0")
    ap.add_argument("--micro", type=int, default=4, help="sequences per micro-batch")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--out", default="", help="write the JSON result here")
    ap.add_argument("overrides", nargs="*", help="extra dotted config overrides for both arms")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.tiny else "cpu")
    amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False   # as the trainer
        torch.backends.cudnn.allow_tf32 = False
    elif not args.tiny:
        print("no CUDA device: the full-size check needs the GPU (use --tiny on CPU)", file=sys.stderr)
        return 2
    set_compile(False)
    over = (TINY if args.tiny else []) + list(args.overrides)
    cfg_m = load_config(args.config, over)
    cfg_b = load_config(args.config, over + ["model.mimetic_attn.enabled=false"])
    if not cfg_m.model.mimetic_attn.enabled:
        print(f"{args.config}: model.mimetic_attn.enabled is false", file=sys.stderr)
        return 2

    train_dir = Path(cfg_m.data.train_dir)
    train_dir = train_dir if train_dir.is_absolute() else ROOT / train_dir
    source = SequenceSource(TokenStream(train_dir), cfg_m.data.seq_len)
    seq_ids = BatchPlan(cfg_m.data.global_batch_seqs, cfg_m.data.skip_ranges).step_sequences(0)[:args.seqs]
    mbs = [source.collate(seq_ids[i:i + args.micro]) for i in range(0, len(seq_ids), args.micro)]

    rb = run(cfg_b, mbs, device, amp)
    sd_b = rb.pop("_init_sd")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    rm = run(cfg_m, mbs, device, amp)
    sd_m = rm.pop("_init_sd")
    ic = init_check(cfg_m, sd_b, sd_m)
    del sd_b, sd_m

    loss_ratio = rm["loss"] / rb["loss"]
    gn_ratio = rm["grad_norm"] / rb["grad_norm"]
    res = {"check": "S2 (HS-13) mimetic attention init, step 0", "config": args.config, "tiny": args.tiny,
           "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "amp_bf16": amp,
           "seq_ids": seq_ids, "seq_len": cfg_m.data.seq_len, "micro": args.micro,
           "n_tokens": sum(mb.n_tokens for mb in mbs), "mimetic_attn": vars(cfg_m.model.mimetic_attn),
           "baseline": rb, "mimetic": rm, "init_check": ic,
           "loss_ratio": loss_ratio, "grad_norm_ratio": gn_ratio,
           "group_grad_norm_ratio": {k: rm["grad_norm_groups"][k] / v for k, v in rb["grad_norm_groups"].items()
                                     if v > 0 and k in rm["grad_norm_groups"]},
           "attn_out_rms_ratio": {li: {k: rm["attn"][li][k] / rb["attn"][li][k]
                                       for k in ("gated_attn_out_rms", "sublayer_out_rms")} for li in rb["attn"]},
           "tol": args.tol}
    res["pass"] = bool(abs(loss_ratio - 1) <= args.tol and abs(gn_ratio - 1) <= args.tol and ic["ok"])
    txt = json.dumps(res, indent=1, default=str)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n")
    print(txt)
    print(f"S2 step-0 check: loss {rb['loss']:.5f} -> {rm['loss']:.5f} ({loss_ratio - 1:+.3%}), global grad norm "
          f"{rb['grad_norm']:.5f} -> {rm['grad_norm']:.5f} ({gn_ratio - 1:+.3%}), init check "
          f"{'ok' if ic['ok'] else 'FAILED'}: {'PASS' if res['pass'] else 'FAIL'} (tol {args.tol:.0%})", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
