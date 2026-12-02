"""P6 checks (TASK_P6_E1 §3.1, §3.3).

  python scripts/p6_checks.py pre             before launch -> reports/p6/pre_checks.json
      - LR of every P6 trunk (seed configs + stop_at_step) at steps 1, 500, 1907, 3815, and of the decay branches at
        their first and last steps, equal seed 0's logged values exactly
      - seed 0's step-0 global-batch hash (the seeds must log the same: same data)
      - the expected step-0 parameter fingerprint of seeds 0-4 (init draws come from a CPU generator, so the
        fingerprint is device independent; each seed's trunk must log exactly its own, and differ from seed 0's)
  python scripts/p6_checks.py post <seed>     after a seed's records are fetched to reports/baseline_s<seed>/
      - data hash, init fingerprint, branch first-step loss == trunk stop probe (exact), trunk resume check
      -> reports/p6/checks_s<seed>.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcelm.config import load_config  # noqa: E402
from tcelm.train.optim import wsd_lr  # noqa: E402
from tcelm.utils import atomic_write_json, env_fingerprint  # noqa: E402

OUT = ROOT / "reports/p6"


def lr_of(cfg, u):
    t = cfg.train
    return wsd_lr(u, t.peak_lr, t.warmup_steps, cfg.decay_start_step(), t.total_steps, t.min_lr, t.decay_shape)


def logged(path):
    return {r["step"]: r for r in map(json.loads, open(path)) if "lr" in r and "event" not in r}


def pre():
    import torch

    from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream
    from tcelm.model.model import TCELM
    from tcelm.train.trainer import batch_sha256
    from tcelm.utils import model_fingerprint

    s0 = logged(ROOT / "reports/baseline_s0/run/metrics.jsonl")
    b25 = logged(ROOT / "reports/baseline_s0/branch_d2p5B/metrics.jsonl")
    b5 = logged(ROOT / "reports/baseline_s0/branch_d5B/metrics.jsonl")
    res = {"lr": {}, "ok": True}
    for k in (1, 2, 3, 4):
        for stop in ((1907, 3815) if k <= 2 else (1907,)):
            cfg = load_config(str(ROOT / f"configs/train/baseline_s{k}.yaml"), [f"train.stop_at_step={stop}"])
            steps = [1, 500, 1907] + ([3815] if stop == 3815 else [])
            rows = {u: {"p6": lr_of(cfg, u), "seed0": s0[u]["lr"], "equal": lr_of(cfg, u) == s0[u]["lr"]}
                    for u in steps}
            res["lr"][f"s{k}_trunk_stop{stop}"] = rows
            res["ok"] &= all(r["equal"] for r in rows.values())
        for name, ref, (a, b) in (("decay_2p5B", b25, (1908, 2384)), ("decay_5B", b5, (3816, 4769))):
            if name == "decay_5B" and k > 2:
                continue
            cfg = load_config(str(ROOT / f"configs/train/branches/{name}.yaml"), [f"train.init_seed={k}"])
            rows = {u: {"p6": lr_of(cfg, u), "seed0": ref[u]["lr"], "equal": lr_of(cfg, u) == ref[u]["lr"]}
                    for u in (a, (a + b) // 2, b)}
            res["lr"][f"s{k}_{name}"] = rows
            res["ok"] &= all(r["equal"] for r in rows.values())
    cfg0 = load_config(str(ROOT / "configs/train/baseline.yaml"))
    src = SequenceSource(TokenStream(ROOT / cfg0.data.train_dir), cfg0.data.seq_len)
    res["seed0_step0_batch_sha256"] = batch_sha256(src, BatchPlan(cfg0.data.global_batch_seqs), 0)
    res["init_param_fingerprint"] = {}
    for k in range(5):
        torch.manual_seed(k)
        res["init_param_fingerprint"][k] = model_fingerprint(TCELM(cfg0.model, init_seed=k))
        print(f"init fingerprint seed {k}: {res['init_param_fingerprint'][k][:16]}", flush=True)
    res["init_fingerprints_distinct"] = len(set(res["init_param_fingerprint"].values())) == 5
    res["ok"] &= res["init_fingerprints_distinct"]
    res["provenance"] = env_fingerprint()
    atomic_write_json(OUT / "pre_checks.json", res)
    print(json.dumps({k: v for k, v in res.items() if k in ("ok", "seed0_step0_batch_sha256",
                                                             "init_fingerprints_distinct")}, indent=1))
    return res["ok"]


def post(k: int):
    pre_res = json.loads((OUT / "pre_checks.json").read_text())
    d = ROOT / f"reports/baseline_s{k}"
    out = {"seed": k, "checks": {}}
    trunk = d / "trunk"
    env0 = json.loads((trunk / "env_step000000.json").read_text())
    c = out["checks"]
    c["same_data"] = env0["data_check"]["step0_batch_sha256"] == pre_res["seed0_step0_batch_sha256"]
    fp = env0["init_param_fingerprint"]
    c["init_matches_expected"] = fp == pre_res["init_param_fingerprint"][str(k)]
    c["init_differs_from_seed0"] = fp != pre_res["init_param_fingerprint"]["0"]
    recs = [json.loads(x) for x in (trunk / "metrics.jsonl").read_text().splitlines()]
    probes = {r["step"]: r["loss"] for r in recs if r.get("event") == "stop_probe"}
    for name, first in (("branch_d2p5B", 1908), ("branch_d5B", 3816)):
        p = d / name / "metrics.jsonl"
        if p.exists():
            b = {r["step"]: r for r in map(json.loads, open(p)) if "loss" in r and "event" not in r}
            c[f"{name}_first_step_equals_probe"] = {"branch": b[first]["loss"], "probe": probes.get(first),
                                                    "equal": b[first]["loss"] == probes.get(first)}
    t1908 = [r for r in recs if r.get("step") == 1908 and "loss" in r and "event" not in r]
    if t1908:  # trunk resumed 1907 -> 3815: its step 1908 must also equal the probe
        c["trunk_resume_step1908_equals_probe"] = {"trunk": t1908[0]["loss"], "probe": probes.get(1908),
                                                   "equal": t1908[0]["loss"] == probes.get(1908)}
    rc = [r for r in recs if r.get("event") == "resume_check"]
    if rc:
        c["trunk_resume_check"] = {k2: rc[-1].get(k2) for k2 in ("step", "lr_match", "data_position_match",
                                                                 "optim_match")}
    flat = []
    for v in c.values():
        flat.append(v["equal"] if isinstance(v, dict) and "equal" in v else
                    all(x for kk, x in v.items() if kk != "step") if isinstance(v, dict) else v)
    out["ok"] = all(flat)
    atomic_write_json(OUT / f"checks_s{k}.json", out)
    print(json.dumps(out, indent=1))
    return out["ok"]


if __name__ == "__main__":
    ok = pre() if sys.argv[1] == "pre" else post(int(sys.argv[2]))
    sys.exit(0 if ok else 1)
