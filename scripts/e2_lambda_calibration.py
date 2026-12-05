"""λ / dose calibration for the E2 auxiliary losses (reports/e2_prep.md §6; docs/prereg/E2_screen.md amendments).

Measures the gradient ratio r = |∇ aux| / |∇ CE| at all backbone parameters (aux at weight 1) with the auxiliary
head TRAINED on a frozen baseline checkpoint:
1. Head phase: the backbone is frozen; the auxiliary head is trained with AdamW for --steps micro-batches of fresh
   training data (after the 2.5B position, unseen by the checkpoints used here):
   - future_state: projection + horizon heads of FutureStateLoss with the chosen --design (below); with centering, the
     running mean is updated after every head step (once per "optimizer step")
   - mtp: the model's MTP head (token t+2, one layer, as in the E2 MTP control), initialised as in training
2. Measurement on --measure further micro-batches: gradients of CE (out.loss = CE + z-loss, as the trainer's dashboard)
   and of the aux loss w.r.t. all backbone parameters (MTP head excluded): per-micro-batch ratio, ratio of the
   micro-batch-averaged gradients, cosine between them. λ for a target dose ρ* is ρ* / r.

Designs (future_state):
  specified  the pre-registered design: P learned, VICReg 0.04/0.04 on P(h^src), equal horizon weights
  srcnorm    + RMS normalization of h^src before P
  final      the screen design (planning-agent decisions 2026-12-03 §2): RMSNorm, running-mean centering, fixed random
             orthonormal P, no VICReg, horizon weights {1, 1, 1, 1, 0.5}, loss = sum_k w_k mean(1 - cos)
Not an E2 run: no backbone update, no comparison.

  python scripts/e2_lambda_calibration.py --model s0_2.0B_s --design final
  python scripts/e2_lambda_calibration.py --model s0_2.0B_s --aux mtp
  python scripts/e2_lambda_calibration.py --model s0_2.0B_s --aux residual_block --run-config configs/train/e2/h3_r2a.yaml
    (round 2, docs/prereg/E2_round2.md §3: R2-A's own lambda_ref = 0.07 / ratio_median_per_micro_batch; the run config's
     residual_block head with its controller removed)
  -> reports/e2_lambda_calibration/<model>_<aux/design>_L<layer>.json
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.analysis import extract as X
from tcelm.config import load_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream
from tcelm.e2.future_state import FutureStateLoss
from tcelm.utils import env_fingerprint

DESIGNS = {
    "specified": dict(vicreg_var=0.04, vicreg_cov=0.04),
    "srcnorm": dict(vicreg_var=0.04, vicreg_cov=0.04, source_norm=True),
    "final": dict(source_norm=True, center=True, center_decay=0.99, proj_init="orthonormal", proj_seed=20261203,
                  proj_trainable=False, horizon_weights=[1, 1, 1, 1, 0.5], weight_sum_norm=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="s0_2.0B_s")
    ap.add_argument("--aux", choices=["future_state", "mtp", "residual_block"], default="future_state")
    ap.add_argument("--design", choices=list(DESIGNS), default="final")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--measure", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--start-step", type=int, default=2400, help="data position (global step of 256 sequences)")
    ap.add_argument("--suffix", default="", help="output file name suffix")
    ap.add_argument("--no-mean-grads", action="store_true", help="skip the mean-gradient sums (saves ~3.8 GB)")
    ap.add_argument("--from-checkpoint", default="", help="D-053 Amendment 1: a trainer checkpoint dir of an E2 run; its "
                    "weights and co-trained heads / running mean are loaded, no head phase (--steps 0)")
    ap.add_argument("--run-config", default="", help="with --from-checkpoint: the run's config.resolved.yaml; with --aux "
                    "residual_block: the run config whose residual_block head is calibrated")
    a = ap.parse_args()
    t0 = time.time()
    e1 = X.load_cfg()
    tc = load_config(a.run_config or "configs/train/baseline.yaml")
    torch.manual_seed(0)
    lam = None  # the run's aux weight (dose = lambda * ratio), with --from-checkpoint
    if a.from_checkpoint:
        from tcelm.model.model import TCELM, set_compile
        from tcelm.train import checkpoint as C

        model = TCELM(tc.model, init_seed=None)
        C.load_checkpoint(Path(a.from_checkpoint), model, optimizer=None, restore_rng=False)
        model = model.cuda().eval()
        set_compile(False)
        a.steps = 0
    else:
        model = X.load_model(e1, a.model)
    for p in model.parameters():
        p.requires_grad_(False)

    if a.from_checkpoint:
        spec = tc.aux[0]
        spec = spec if isinstance(spec, dict) else vars(spec)
        aux = FutureStateLoss(tc.model, **spec["kwargs"]).cuda()
        extra = torch.load(Path(a.from_checkpoint) / "extra.pt", map_location="cuda", weights_only=False)
        sd = {k.split(".", 2)[2]: v for k, v in extra["aux"].items() if k.startswith("losses.future_state.")}
        missing, unexpected = aux.load_state_dict(sd, strict=False)
        assert not unexpected and all(m.startswith("_") for m in missing), (missing, unexpected)
        lam = float(spec["weight"])
        head_params = [p for p in aux.parameters() if p.requires_grad]
        tag = f"ckpt-{Path(a.from_checkpoint).parent.parent.name}-{Path(a.from_checkpoint).name}"
    elif a.aux == "residual_block":  # round 2 (E2_round2.md §3): the run config's head, controller removed
        from tcelm.e2.residual_target import ResidualBlockLoss

        specs = [s if isinstance(s, dict) else vars(s) for s in tc.aux]
        spec = next(s for s in specs if s["name"] == "residual_block")
        kw = {k: v for k, v in spec["kwargs"].items() if k != "controller"}
        aux = ResidualBlockLoss(tc.model, **kw).cuda()
        head_params = [p for p in aux.parameters() if p.requires_grad]
        tag = f"r2a-block{kw.get('block', 16)}"
    elif a.aux == "future_state":
        aux = FutureStateLoss(tc.model, source_layer=a.layer, proj_dim=256, l2norm=True, horizons=[1, 2, 4, 8, 16],
                              predictor_width=1024, predictor_input="final", target="self",
                              **DESIGNS[a.design]).cuda()
        head_params = [p for p in aux.parameters() if p.requires_grad]
        tag = f"fs-{a.design}"
    else:
        from tcelm.model.model import TCELM, mtp_labels_from

        mcfg = copy.deepcopy(model.cfg)
        mcfg.mtp.enabled = True
        ref = TCELM(mcfg, init_seed=0)  # MTP head initialised exactly as in an E2 MTP run (seed 0)
        model.mtp = ref.mtp.cuda().float()
        del ref
        model.cfg.mtp.loss_weight = 0.0  # not used: the MTP loss is computed in aux_loss (forward gets no mtp_labels)
        for p in model.mtp.parameters():
            p.requires_grad_(True)
        head_params = list(model.mtp.parameters())
        aux = None
        tag = "mtp"
    opt = torch.optim.AdamW(head_params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0) if head_params else None
    source = SequenceSource(TokenStream(tc.data.train_dir), tc.data.seq_len)
    plan = BatchPlan(tc.data.global_batch_seqs, tc.data.skip_ranges)
    first = a.start_step * tc.data.global_batch_seqs
    cursor = [first]

    def next_mb():
        ids = [plan.physical(cursor[0] + j) for j in range(a.micro)]
        cursor[0] += a.micro
        return source.collate(ids).to("cuda")

    def fwd(mb, labels: bool):
        kw = dict(max_seqlen=mb.max_seqlen, z_coef=tc.train.z_loss, ce_chunk=tc.train.ce_chunk_tokens)
        if aux is not None:
            return model(mb.input_ids, mb.cu_seqlens, labels=mb.labels if labels else None,
                         return_hidden_layers=list(aux.hidden_layers), **kw)
        return model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, return_hidden_layers=[len(model.layers)], **kw)

    def aux_loss(out, mb, step):
        if aux is not None:
            return aux(out, mb, step)
        # the MTP loss exactly as TCELM.forward computes it (there `ce` is returned detached, only the weighted sum
        # carries a gradient), from the final pre-norm state h_last
        from tcelm.model.loss import chunked_linear_ce

        h_last = out.hidden_layers[len(model.layers)]
        n = mb.input_ids.reshape(-1).shape[0]
        ctx = model.make_context(mb.cu_seqlens, n, None, mb.max_seqlen)
        next_emb = model.embed_tokens(mb.labels.clamp(min=0)).to(h_last.dtype)
        hm = model.mtp(h_last, next_emb, ctx)
        mloss, _, _ = chunked_linear_ce(hm, model.output_weight, mtp_labels_from(mb.labels, mb.cu_seqlens), z_coef=0.0,
                                        chunk=tc.train.ce_chunk_tokens, bias=model.logit_bias(), w_lp=model._out_w_lp)
        return mloss

    # ------------------------------------------------------------------ 1. head phase (backbone frozen)
    log = []
    warm = 20
    for step in range(1, a.steps + 1):
        for gr in opt.param_groups:
            gr["lr"] = a.lr * min(1.0, step / warm)
        mb = next_mb()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if aux is not None:
                with torch.no_grad():
                    out = fwd(mb, labels=False)
            else:
                out = fwd(mb, labels=True)  # backbone frozen: only the MTP head builds a graph
            loss = aux_loss(out, mb, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if aux is not None:
            aux.update_center()  # no-op unless the design centers
        if step % 25 == 0 or step == 1:
            items = {k: float(v) for k, v in (aux.log_items.items() if aux is not None else [])}
            rec = {"step": step, "loss": float(loss), **items}
            log.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    # ------------------------------------------------------------------ 2. gradient measurement
    named = [(n, p) for n, p in model.named_parameters() if not n.startswith("mtp.")]
    params = [p for _, p in named]
    # parameter groups (owner's request 2026-12-03): tied embedding / LM-head matrix, transformer layers 1-28, the rest
    group_of = ["embedding" if n.startswith("embed_tokens") else "layers" if n.startswith("layers.") else "other"
                for n, _ in named]
    gsum = {g: {"ce": 0.0, "aux": 0.0} for g in ("embedding", "layers", "other")}
    for p in params:
        p.requires_grad_(True)
    # memory-lean (D-048): per-parameter accumulation, no flattened copies of the ~1.9 GB gradient vectors
    sum_ce = None if a.no_mean_grads else [torch.zeros_like(p, dtype=torch.float32) for p in params]
    sum_aux = None if a.no_mean_grads else [torch.zeros_like(p, dtype=torch.float32) for p in params]
    per = []
    for k in range(a.measure):
        mb = next_mb()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(mb, labels=True)
            l_aux = aux_loss(out, mb, a.steps + k)
        ce_val, aux_val = float(out.loss), float(l_aux)
        gl_ce = torch.autograd.grad(out.loss, params, retain_graph=True, allow_unused=True)
        del out
        grp = {g: {"ce": 0.0, "aux": 0.0, "dot": 0.0} for g in gsum}
        tot = {"ce": 0.0, "aux": 0.0, "dot": 0.0}
        sq_ce = []
        for j, gc in enumerate(gl_ce):
            if gc is not None:
                gcf = gc.float()
                if sum_ce is not None:
                    sum_ce[j] += gcf
                sq_ce.append(float(gcf.pow(2).sum()))
            else:
                sq_ce.append(0.0)
        gl_aux = torch.autograd.grad(l_aux, params, retain_graph=False, allow_unused=True)
        for j, (gname, gc, ga) in enumerate(zip(group_of, gl_ce, gl_aux)):
            c2 = sq_ce[j]
            a2 = float(ga.float().pow(2).sum()) if ga is not None else 0.0
            d = float((gc.float() * ga.float()).sum()) if (gc is not None and ga is not None) else 0.0
            if ga is not None and sum_aux is not None:
                sum_aux[j] += ga.float()
            for bucket in (grp[gname], tot):
                bucket["ce"] += c2; bucket["aux"] += a2; bucket["dot"] += d
        del gl_ce, gl_aux
        n_ce, n_aux = tot["ce"] ** 0.5, tot["aux"] ** 0.5
        per.append({"ce_loss": ce_val, "aux_loss": aux_val, "g_ce": n_ce, "g_aux": n_aux,
                    "ratio": n_aux / n_ce, "cos_aux_ce": tot["dot"] / max(n_ce * n_aux, 1e-30),
                    **{f"ratio_{g}": (v["aux"] ** 0.5) / max(v["ce"] ** 0.5, 1e-30) for g, v in grp.items()},
                    **{f"share_ce_{g}": v["ce"] / max(n_ce ** 2, 1e-30) for g, v in grp.items()},
                    **{f"share_aux_{g}": v["aux"] / max(n_aux ** 2, 1e-30) for g, v in grp.items()}})
        print(json.dumps({k2: round(v, 5) for k2, v in per[-1].items()}), flush=True)
    sce = sum(float(t.pow(2).sum()) for t in sum_ce) ** 0.5 if sum_ce is not None else float("nan")
    sau = sum(float(t.pow(2).sum()) for t in sum_aux) ** 0.5 if sum_aux is not None else float("nan")
    sdot = sum(float((x * y).sum()) for x, y in zip(sum_ce, sum_aux)) if sum_ce is not None else float("nan")
    r = float(np.median([x["ratio"] for x in per]))
    glob_grp = {}
    if sum_ce is not None:  # global (averaged over the measured micro-batches) ratio per group
        for g in ("embedding", "layers", "other"):
            c2 = sum(float(t.pow(2).sum()) for t, gg in zip(sum_ce, group_of) if gg == g)
            a2 = sum(float(t.pow(2).sum()) for t, gg in zip(sum_aux, group_of) if gg == g)
            glob_grp[g] = (a2 ** 0.5) / max(c2 ** 0.5, 1e-30)
    res = {
        "model": a.model, "aux": a.aux, "design": a.design if aux is not None else None,
        "design_kwargs": DESIGNS[a.design] if aux is not None else {"mtp_num_layers": model.cfg.mtp.num_layers},
        "layer": a.layer, "head_steps": a.steps, "micro_seqs": a.micro, "lr": a.lr, "data_start_seq": first,
        "measure_micro_batches": a.measure, "head_log": log, "per_micro_batch": per,
        "ratio_median_per_micro_batch": r,
        "ratio_of_mean_gradients": sau / sce,
        "cos_mean_gradients": sdot / max(sce * sau, 1e-30),
        "by_group_median": {g: {"ratio": float(np.median([x[f"ratio_{g}"] for x in per])),
                                "share_of_ce_grad_sq": float(np.median([x[f"share_ce_{g}"] for x in per])),
                                "share_of_aux_grad_sq": float(np.median([x[f"share_aux_{g}"] for x in per]))}
                            for g in ("embedding", "layers", "other")},
        "weight_for_dose": {str(t): t / r for t in (0.0175, 0.05, 0.07, 0.1, 0.28)},
        "ratio_of_mean_gradients_by_group": glob_grp,
        "global_batch_seqs": a.micro * a.measure,
        "k_global_over_median_micro": (sau / sce) / r,
        "lambda_in_run": lam,
        "dose_backbone": None if lam is None else {"global_batch": lam * sau / sce,
                                                   f"median_per_micro_batch_{a.micro}_seqs": lam * r},
        "dose_layers": None if lam is None else {"global_batch": lam * glob_grp.get("layers", float("nan")),
                                                 f"median_per_micro_batch_{a.micro}_seqs":
                                                     lam * float(np.median([x["ratio_layers"] for x in per]))},
        "from_checkpoint": a.from_checkpoint or None,
        "seconds": round(time.time() - t0, 1), "provenance": env_fingerprint(),
        "note": "ratio = |grad aux| / |grad CE| at all backbone parameters (MTP head excluded) with the aux loss at "
                "weight 1; dose = weight * ratio",
    }
    out_dir = Path("reports/e2_lambda_calibration")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{a.model}_{tag}_L{a.layer}{a.suffix}.json"
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("ratio_median_per_micro_batch", "ratio_of_mean_gradients",
                                           "cos_mean_gradients", "k_global_over_median_micro", "dose_backbone",
                                           "dose_layers", "by_group_median", "ratio_of_mean_gradients_by_group")},
                     indent=1))
    print("wrote", p, "in", res["seconds"], "s")


if __name__ == "__main__":
    main()
