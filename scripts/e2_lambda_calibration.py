"""λ calibration for the E2 future-state loss (reports/e2_prep.md §4; docs/prereg/E2_screen.md §10).

In the Spark smoke tests the aux / CE gradient-norm ratio at the shared (backbone) parameters was 0.1-0.5% at
λ = 0.1, but there the predictor heads were untrained. This measures the ratio with TRAINED heads on baseline
checkpoints, so a λ amendment (if any) rests on a measurement:

1. Heads phase: the backbone is frozen (no gradients); the E2 projection P and the horizon heads (the screen's
   architecture: k = 256, L2 norm, width 1,024 from the final hidden state, h in {1, 2, 4, 8, 16}, self-target,
   VICReg 0.04 / 0.04) are trained with AdamW on fresh training data until the per-horizon losses flatten.
2. Measurement: on further fresh micro-batches, the gradients of CE (out.loss = CE + z-loss, as in the trainer's
   dashboard) and of the aux loss (λ = 1) with respect to all backbone parameters, by autograd.grad:
   - per micro-batch norm ratio r = |g_aux| / |g_ce| (what the trainer's dashboard logs, times λ)
   - the ratio of the norms of the micro-batch-averaged gradients (closer to an optimizer step on a bigger batch)
   - the cosine between g_aux and g_ce
   - the same for the cosine part alone (VICReg off)
   λ for a target ratio ρ* is ρ* / r.

Not an E2 run: no backbone update, no comparison. Data: training sequences after the 2.5B position (unseen by the
checkpoints used here).

  python scripts/e2_lambda_calibration.py --model s0_2.0B_s [--layer 24 --steps 400 --measure 16]
  -> reports/e2_lambda_calibration/<model>_L<layer>.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X
from tcelm.config import load_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream
from tcelm.e2.future_state import FutureStateLoss
from tcelm.utils import env_fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="s0_2.0B_s")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--measure", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--start-step", type=int, default=2400, help="data position (global step of 256 sequences)")
    ap.add_argument("--source-norm", action="store_true", help="FutureStateLoss(source_norm=True)")
    ap.add_argument("--vicreg-detach", action="store_true", help="FutureStateLoss(vicreg_backbone_grad=False)")
    a = ap.parse_args()
    t0 = time.time()
    e1 = X.load_cfg()
    tc = load_config("configs/train/baseline.yaml")
    torch.manual_seed(0)
    model = X.load_model(e1, a.model)
    params = [p for p in model.parameters()]
    for p in params:
        p.requires_grad_(False)
    aux = FutureStateLoss(tc.model, source_layer=a.layer, proj_dim=256, l2norm=True, horizons=[1, 2, 4, 8, 16],
                          predictor_width=1024, predictor_input="final", target="self",
                          vicreg_var=0.04, vicreg_cov=0.04, source_norm=a.source_norm,
                          vicreg_backbone_grad=not a.vicreg_detach).cuda()
    opt = torch.optim.AdamW(aux.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    source = SequenceSource(TokenStream(tc.data.train_dir), tc.data.seq_len)
    plan = BatchPlan(tc.data.global_batch_seqs, tc.data.skip_ranges)
    first = a.start_step * tc.data.global_batch_seqs
    cursor = [first]

    def next_mb():
        ids = [plan.physical(cursor[0] + j) for j in range(a.micro)]
        cursor[0] += a.micro
        return source.collate(ids).to("cuda")

    def fwd(mb, grad):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
            return model(mb.input_ids, mb.cu_seqlens, labels=mb.labels if grad else None, max_seqlen=mb.max_seqlen,
                         z_coef=tc.train.z_loss, ce_chunk=tc.train.ce_chunk_tokens,
                         return_hidden_layers=list(aux.hidden_layers))

    # ------------------------------------------------------------------ 1. heads phase (backbone frozen)
    log = []
    warm = 20
    for step in range(1, a.steps + 1):
        for gr in opt.param_groups:
            gr["lr"] = a.lr * min(1.0, step / warm)
        mb = next_mb()
        out = fwd(mb, grad=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = aux(out, mb, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == 1:
            rec = {"step": step, "loss": float(loss), **{k: float(v) for k, v in aux.log_items.items()}}
            log.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    # ------------------------------------------------------------------ 2. gradient measurement
    for p in params:
        p.requires_grad_(True)
    names = [n for n, _ in model.named_parameters()]
    flat = lambda gs: torch.cat([(g if g is not None else torch.zeros_like(p)).float().reshape(-1)
                                 for g, p in zip(gs, params)])
    sum_ce = sum_aux = None
    per = []
    vv, vc = aux.vicreg_var, aux.vicreg_cov
    for k in range(a.measure):
        mb = next_mb()
        out = fwd(mb, grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l_aux = aux(out, mb, a.steps + k)
            aux.vicreg_var = aux.vicreg_cov = 0.0
            l_cos = aux(out, mb, a.steps + k)
            aux.vicreg_var, aux.vicreg_cov = vv, vc
        g_ce = flat(torch.autograd.grad(out.loss, params, retain_graph=True, allow_unused=True))
        g_aux = flat(torch.autograd.grad(l_aux, params, retain_graph=True, allow_unused=True))
        g_cos = flat(torch.autograd.grad(l_cos, params, retain_graph=False, allow_unused=True))
        n_ce, n_aux, n_cos = g_ce.norm().item(), g_aux.norm().item(), g_cos.norm().item()
        per.append({"ce_loss": float(out.loss), "aux_loss": float(l_aux), "g_ce": n_ce, "g_aux": n_aux, "g_cos": n_cos,
                    "ratio": n_aux / n_ce, "ratio_cos_only": n_cos / n_ce,
                    "cos_aux_ce": float(torch.nn.functional.cosine_similarity(g_aux, g_ce, dim=0))})
        sum_ce = g_ce if sum_ce is None else sum_ce + g_ce
        sum_aux = g_aux if sum_aux is None else sum_aux + g_aux
        del g_ce, g_aux, g_cos, out
        print(json.dumps({k: round(v, 5) for k, v in per[-1].items()}), flush=True)
    r = float(np.median([x["ratio"] for x in per]))
    r_mean = (sum_aux.norm() / sum_ce.norm()).item()
    res = {
        "model": a.model, "layer": a.layer, "source_norm": a.source_norm, "vicreg_detach": a.vicreg_detach, "heads_steps": a.steps, "micro_seqs": a.micro, "lr": a.lr,
        "data_start_seq": first, "measure_micro_batches": a.measure,
        "heads_log": log, "per_micro_batch": per,
        "ratio_median_per_micro_batch": r,
        "ratio_cos_only_median": float(np.median([x["ratio_cos_only"] for x in per])),
        "ratio_of_mean_gradients": r_mean,
        "cos_mean_gradients": float(torch.nn.functional.cosine_similarity(sum_aux, sum_ce, dim=0)),
        "lambda_for_target_ratio": {str(t): t / r for t in (0.01, 0.05, 0.1, 0.2)},
        "lambda_0.1_gives_ratio": 0.1 * r,
        "seconds": round(time.time() - t0, 1), "provenance": env_fingerprint(),
        "note": "ratio = |grad aux| / |grad CE| at all backbone parameters with lambda = 1; the trainer's dashboard "
                "logs lambda * ratio on the first micro-batch of diagnostic steps",
    }
    out_dir = Path("reports/e2_lambda_calibration")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{a.model}_L{a.layer}{'_srcnorm' if a.source_norm else ''}{'_vicdetach' if a.vicreg_detach else ''}.json"
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("ratio_median_per_micro_batch", "ratio_of_mean_gradients",
                                           "ratio_cos_only_median", "cos_mean_gradients", "lambda_0.1_gives_ratio",
                                           "lambda_for_target_ratio")}, indent=1))
    print("wrote", p, "in", res["seconds"], "s")


if __name__ == "__main__":
    main()
