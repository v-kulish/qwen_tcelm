"""S-f (master plan v2 §5; pre-check for E2-PC, §6.2): per-token conflict between the next-token loss and the future-state
aux loss at the aux head's input h_final, on an E2 run's checkpoint with its co-trained heads.

  .venv/bin/python scripts/e2_token_conflict.py --checkpoint runs/e2_r3_main_lref/checkpoints/step_001907 \
      --run-config runs/e2_r3_main_lref/config.resolved.yaml --start-step 1907 --micro 4 --measure 64
  -> reports/e2_screen/token_conflict_<run>_<step>.json

For each token t of one global batch (64 micro-batches of 4 sequences = 256 sequences; the batch of the next step):
g_CE,t = dL_CE/dh_t and g_aux,t = d(lambda * L_aux)/dh_t at h = the final normed hidden state (the aux heads' input),
cos_t = <g_CE,t, g_aux,t> / (|g_CE,t| |g_aux,t|). Tokens with no aux target (the last positions of a document) and no
next-token target are excluded. Reported: the distribution of cos_t (quantiles, share negative), its mean by position
bin, the norm ratio |g_aux,t| / |g_CE,t|, and the cosine of the batch-summed h-gradients (the h-level analogue of the
parameter-level cos = -0.24).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.config import load_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream
from tcelm.e2.future_state import FutureStateLoss
from tcelm.model.model import TCELM, set_compile
from tcelm.train import checkpoint as C
from tcelm.utils import env_fingerprint

BINS = [0, 32, 128, 512, 1024, 2048, 4096]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--start-step", type=int, required=True)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--measure", type=int, default=64)
    a = ap.parse_args()
    t0 = time.time()
    tc = load_config(a.run_config)
    model = TCELM(tc.model, init_seed=None)
    C.load_checkpoint(Path(a.checkpoint), model, optimizer=None, restore_rng=False)
    model = model.cuda().eval()
    set_compile(False)
    for p in model.parameters():
        p.requires_grad_(False)
    spec = tc.aux[0]
    spec = spec if isinstance(spec, dict) else vars(spec)
    aux = FutureStateLoss(tc.model, **spec["kwargs"]).cuda()
    extra = torch.load(Path(a.checkpoint) / "extra.pt", map_location="cuda", weights_only=False)
    sd = {k.split(".", 2)[2]: v for k, v in extra["aux"].items() if k.startswith("losses.future_state.")}
    aux.load_state_dict(sd, strict=False)
    for p in aux.parameters():
        p.requires_grad_(False)
    lam = float(spec["weight"])
    source = SequenceSource(TokenStream(tc.data.train_dir), tc.data.seq_len)
    plan = BatchPlan(tc.data.global_batch_seqs, tc.data.skip_ranges)
    cursor = a.start_step * tc.data.global_batch_seqs
    cos_all, ratio_all, pos_all = [], [], []
    sum_ce, sum_aux = None, None
    for k in range(a.measure):
        mb = source.collate([plan.physical(cursor + j) for j in range(a.micro)]).to("cuda")
        cursor += a.micro
        # the final normed hidden as a leaf: forward to it, then recompute CE and aux from it
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen,
                        z_coef=tc.train.z_loss, ce_chunk=tc.train.ce_chunk_tokens,
                        return_hidden_layers=list(aux.hidden_layers))
        h = out.hidden.detach().float().requires_grad_(True)
        from tcelm.model.loss import chunked_linear_ce

        with torch.autocast("cuda", dtype=torch.bfloat16):
            lce, _, _ = chunked_linear_ce(h, model.output_weight, mb.labels.reshape(-1), z_coef=tc.train.z_loss,
                                          chunk=tc.train.ce_chunk_tokens, bias=model.logit_bias())
            out.hidden = h  # the aux heads read out.hidden ("final"); targets come from the detached layer-24 states
            out.hidden_layers = {l: v.detach() for l, v in out.hidden_layers.items()}
            laux = lam * aux(out, mb, 10**9)
        g_ce, = torch.autograd.grad(lce, h, retain_graph=True)
        g_aux, = torch.autograd.grad(laux, h)
        g_ce, g_aux = g_ce.float(), g_aux.float()
        sum_ce = g_ce.sum(0) if sum_ce is None else sum_ce + g_ce.sum(0)
        sum_aux = g_aux.sum(0) if sum_aux is None else sum_aux + g_aux.sum(0)
        nc, na = g_ce.norm(dim=-1), g_aux.norm(dim=-1)
        ok = (nc > 0) & (na > 0)
        cos = (g_ce * g_aux).sum(-1)[ok] / (nc[ok] * na[ok])
        cu = mb.cu_seqlens.cpu().numpy()
        pos = np.concatenate([np.arange(cu[i + 1] - cu[i]) for i in range(len(cu) - 1)])
        cos_all.append(cos.cpu().numpy()); ratio_all.append((na[ok] / nc[ok]).cpu().numpy())
        pos_all.append(pos[ok.cpu().numpy()])
    cos, ratio, pos = np.concatenate(cos_all), np.concatenate(ratio_all), np.concatenate(pos_all)
    b = np.searchsorted(BINS, pos, side="right") - 1
    res = {"checkpoint": a.checkpoint, "lambda": lam, "tokens": int(len(cos)), "micro_seqs": a.micro,
           "micro_batches": a.measure, "data_start_step": a.start_step,
           "cos_quantiles": {q: float(np.quantile(cos, q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)},
           "cos_mean": float(cos.mean()), "share_negative": float((cos < 0).mean()),
           "share_below_minus_0.1": float((cos < -0.1).mean()),
           "norm_ratio_aux_over_ce_quantiles": {q: float(np.quantile(ratio, q)) for q in (0.1, 0.5, 0.9)},
           "by_position": {f"[{BINS[k]}, {BINS[k + 1] if k + 1 < len(BINS) else 'end'})":
                           {"cos_mean": float(cos[b == k].mean()), "share_negative": float((cos[b == k] < 0).mean()),
                            "tokens": int((b == k).sum())} for k in range(len(BINS)) if (b == k).any()},
           "cos_of_batch_summed_h_gradients": float((sum_ce @ sum_aux) / (sum_ce.norm() * sum_aux.norm())),
           "seconds": round(time.time() - t0, 1), "provenance": env_fingerprint()}
    run = Path(a.checkpoint).parent.parent.name
    out = Path("reports/e2_screen") / f"token_conflict_{run}_{Path(a.checkpoint).name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("tokens", "cos_mean", "share_negative", "cos_quantiles", "by_position",
                                          "cos_of_batch_summed_h_gradients")}, indent=1))


if __name__ == "__main__":
    main()
