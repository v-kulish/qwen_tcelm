"""Generate the E2 screen configs and queue (docs/prereg/E2_screen.md with the amendment of 2026-12-03; planning-agent
decisions 2026-12-03, `reports/E2_design_decisions_2026-12-03.md`). Not launched.

  python scripts/e2_screen_configs.py --lambda-ref L --mtp-weight W

Every run uses the d2.5B protocol (trunk to step 1,907 with a hard stop, 477-step decay branch, full H100 eval suite),
seed 0, LR 4e-3, the dynamics monitor every 250 steps. Target space (decision §2): RMSNorm of the layer-24 state,
running-mean centering, fixed random orthonormal P (k = 256, recorded seed), L2 normalization, no VICReg; heads
d -> d -> 256 (SiLU) from the final hidden state; horizons {1, 2, 4, 8, 16} with weights {1, 1, 1, 1, 0.5};
loss = sum_k w_k mean(1 - cos).

  run 1  MTP control (token t+2), weight matched to the dose 0.07 (w * r_MTP = 0.07 at s0_2.0B_s)
  run 2  shuffled-target control (targets from another sequence), lambda_ref
  run 3  main: multi-horizon, self-target, lambda_ref (dose 0.07 at s0_2.0B_s)
  run 4  main, low dose: lambda_ref / 4
  run 5  main, high dose: 4 * lambda_ref
  run 6  multi-horizon, EMA teacher (EMA of layers <= 24), lambda_ref
  run 7  (conditional) next-state only (k = 1), self-target, lambda_ref
Queue order (owner-approved, planning-agent decisions §5): 3, 1, 5, 2, [gate] 4, 6, [gate] 7. Run 4 runs only if run 5
is worse than run 3 by > 2 SD on either primary metric; run 7 only if the main variant meets promotion rule 3(a)-(b)
within the 55 GPU-h cap (scripts/e2_gate.py; skipped runs get queue markers).
Also writes the pilot config (run 3's config, 300 steps from scratch, full batch).
Writes configs/train/e2/run{n}.yaml, run{n}_d2p5B.yaml, pilot.yaml, configs/queues/e2_screen.queue, e2_pilot.queue.
"""
import argparse
from pathlib import Path

import yaml

LAYER, K, WIDTH, PROJ_SEED = 24, 256, 1024, 20261203
HORIZONS, WEIGHTS = [1, 2, 4, 8, 16], [1.0, 1.0, 1.0, 1.0, 0.5]
EST = {"self": 7.6, "ema": 9.3, "mtp": 8.4}  # GPU-h per run (d2.5B protocol + eval), reports/e2_prep.md §3


def fs_aux(lam: float, warmup: int, target="self", horizons=HORIZONS, weights=WEIGHTS, shuffle=False):
    kw = {"source_layer": LAYER, "proj_dim": K, "l2norm": True, "horizons": horizons, "horizon_weights": weights,
          "predictor_width": WIDTH, "predictor_input": "final", "target": target, "ema_decay": 0.999,
          "source_norm": True, "center": True, "center_decay": 0.99, "proj_init": "orthonormal",
          "proj_seed": PROJ_SEED, "proj_trainable": False, "weight_sum_norm": False,
          "vicreg_var": 0.0, "vicreg_cov": 0.0, "shuffle_targets": shuffle}
    return [{"name": "future_state", "module": "tcelm.e2.future_state:FutureStateLoss", "weight": lam,
             "warmup_steps": warmup, "kwargs": kw}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-ref", type=float, required=True, help="dose 0.07 at s0_2.0B_s (calibrated)")
    ap.add_argument("--mtp-weight", type=float, required=True, help="MTP weight for dose 0.07 at s0_2.0B_s")
    ap.add_argument("--warmup", type=int, default=500)
    a = ap.parse_args()
    out = Path("configs/train/e2")
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("run*.yaml"):
        f.unlink()  # regenerated from scratch (the earlier placeholder screen had a different run list)
    L = a.lambda_ref
    runs = {  # queue order (owner-approved): 3, 1, 5, 2, [gate] 4, 6, [gate] 7
        3: ("main_lref", {"aux": fs_aux(L, a.warmup)}, "self"),
        1: ("mtp_matched", {"model": {"mtp": {"enabled": True, "loss_weight": a.mtp_weight}}}, "mtp"),
        5: ("main_high", {"aux": fs_aux(4 * L, a.warmup)}, "self"),
        2: ("shuffled_target", {"aux": fs_aux(L, a.warmup, shuffle=True)}, "self"),
        4: ("main_low", {"aux": fs_aux(L / 4, a.warmup)}, "self"),
        6: ("ema_teacher", {"aux": fs_aux(L, a.warmup, target="ema")}, "ema"),
        7: ("next_state_k1", {"aux": fs_aux(L, a.warmup, horizons=[1], weights=[1.0])}, "self"),
        # D-053 (2026-12-04): variants at lambda_ref / 4 for runs 6 / 7 and the conditional slot's shuffled control
        "6q": ("ema_teacher_lq", {"aux": fs_aux(L / 4, a.warmup, target="ema")}, "ema"),
        "2q": ("shuffled_target_lq", {"aux": fs_aux(L / 4, a.warmup, shuffle=True)}, "self"),
        "7q": ("next_state_k1_lq", {"aux": fs_aux(L / 4, a.warmup, horizons=[1], weights=[1.0])}, "self"),
    }
    uncond = 2.2 + sum(EST[runs[n][2]] for n in (3, 1, 4, 2, 6))  # pilot (actual) + the unconditional runs
    q = ["# E2 screen on tcelm-a (docs/prereg/E2_screen.md + amendments). Launched 2026-12-04 11:05 on the owner's go;",
         "# order changed by D-053 (2026-12-04 16:55, before run 3's decayed eval existed): 3, 1, 4, 2, [select] 6 or 6q,",
         "# [slot] 2q or 7 or 7q or none. Run 5 only on the owner's request. d2.5B protocol per run, seed 0.",
         f"# lambda_ref = {L:.4g}, MTP weight = {a.mtp_weight:.4g}. Estimate: ~{uncond:.1f} GPU-h incl. the pilot, +{EST['self']}"
         " for the slot; cap 55 GPU-h (owner)."]
    blocks = {}
    for n, (tag, body, _) in runs.items():
        name = f"e2_r{n}_{tag}"
        trunk = {"include": ["../baseline.yaml"], "run": {"name": name},
                 "train": {"export_every_tokens": 0.0, "e2_monitor_every": 250}, **body}
        (out / f"run{n}.yaml").write_text(f"# E2 screen run {n}: {tag} (generated by scripts/e2_screen_configs.py)\n"
                                          + yaml.safe_dump(trunk, sort_keys=False))
        branch = {"include": [f"run{n}.yaml"], "run": {"name": f"{name}_d2p5B", "branch_of": f"{name}@1907"},
                  "train": {"total_steps": 2384, "decay_start": 1907, "ckpt_milestones": [], "ckpt_every": 250,
                            "export_every_tokens": 0.0}}
        (out / f"run{n}_d2p5B.yaml").write_text(f"# E2 screen run {n}, d2.5B decay branch from step 1,907\n"
                                                + yaml.safe_dump(branch, sort_keys=False))
        blocks[n] = [f"configs/train/e2/run{n}.yaml {name} train.stop_at_step=1907",
                     f"configs/train/e2/run{n}_d2p5B.yaml {name}_d2p5B --resume-from runs/{name}/checkpoints/step_001907",
                     f"@cmd eval_{name} scripts/eval_h100.sh {name}_d2p5B 0 e2r{n}",
                     f"@cmd prune_{name} scripts/p6_prune.sh {name} {name}_d2p5B"]
    for n in (3, 1, 4, 2):
        q += blocks[n]
    q += ["@cmd select_run6 scripts/e2_gate.sh select6"] + blocks[6] + blocks["6q"]
    q += ["@cmd select_slot scripts/e2_gate.sh slot"] + blocks["2q"] + blocks[7] + blocks["7q"]
    Path("configs/queues/e2_screen_d053.queue").write_text("\n".join(q) + "\n")  # provisional (D-053 Amendment 1)
    pilot = {"include": ["run3.yaml"], "run": {"name": "e2_pilot"},
             "train": {"stop_after_steps": 300, "e2_monitor_every": 50, "diag_every": 50, "ckpt_milestones": [],
                       "ckpt_every": 0, "ckpt_every_minutes": 0.0, "export_final": False}}
    (out / "pilot.yaml").write_text("# E2 pilot (planning-agent decisions §5.1): run 3's config, 300 steps from scratch,\n"
                                    "# full batch, monitor and diagnostics every 50 steps. Engineering check, not a result.\n"
                                    + yaml.safe_dump(pilot, sort_keys=False))
    Path("configs/queues/e2_pilot.queue").write_text(
        "# E2 pilot on tcelm-a (owner-approved, ~1 GPU-h): 300 steps of run 3 from scratch at full batch\n"
        "configs/train/e2/pilot.yaml e2_pilot\n")
    print(f"wrote {len(runs)} runs + pilot; lambda_ref {L:.4g}, MTP weight {a.mtp_weight:.4g}; ~{uncond:.1f} GPU-h unconditional")


if __name__ == "__main__":
    main()
