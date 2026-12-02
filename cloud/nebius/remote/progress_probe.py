"""Runs ON the GPU VM (system python3, stdlib only), called by cloud/nebius/progress.sh over SSH.
Prints one JSON object: job service state, queue status and the latest metrics of the run in progress.
  python3 - <job_kind> <job_run> [<queue_file>] < progress_probe.py
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.environ.get("TCELM_REPO", "/mnt/tcelm/repo")  # overridable for local testing
kind, name = sys.argv[1], sys.argv[2]
qfile = sys.argv[3] if len(sys.argv) > 3 else ""


def svc_state():
    try:
        return subprocess.run(["systemctl", "is-active", "tcelm-job.service"], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e})"


def records(run):
    p = os.path.join(ROOT, "runs", run, "metrics.jsonl")
    out = []
    try:
        with open(p) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        return None, None
    return out, time.time() - os.path.getmtime(p)


def run_summary(run, total_steps, job_id=None, lo=0, hi=None, done_marker=None):
    """Summary of one queue entry. A P6 trunk appears twice (stop at 1,907, later 1,907 -> 3,815): each entry only
    sees the records of its own step range (lo, hi]."""
    recs, age = records(run)
    marker = done_marker or os.path.join(ROOT, "runs", run, "DONE")
    s = {"run": job_id or run, "done": os.path.exists(marker), "total_steps": total_steps}
    if recs is None:
        return s
    inr = lambda r: lo < r.get("step", 0) <= (hi if hi else 10**9)  # noqa: E731
    train = [r for r in recs if "loss" in r and "step" in r and "event" not in r and inr(r)]
    vals = [{k: v for k, v in r.items() if k == "step" or k.startswith("val/")} for r in recs
            if any(k.startswith("val/") for k in r) and inr(r)]
    events = [r for r in recs if "event" in r and lo <= r.get("step", 0) <= (hi if hi else 10**9) + 1]
    s.update(metrics_age_s=round(age), vals=vals, events=events[-5:])
    if train:
        last = train[-1]
        tail = train[-20:]
        s["last"] = {k: last.get(k) for k in ("step", "loss", "grad_norm", "lr", "tokens_per_s", "mfu",
                                              "time", "gpu_temp_c")}
        s["mean_step_s"] = sum(r.get("step_time", 0) for r in tail) / len(tail)
        # wall-clock per step over the last 300 steps: includes validation (every 250) and checkpoint pauses
        w = train[-300:]
        if len(w) >= 10 and w[-1]["step"] > w[0]["step"]:
            s["mean_step_s"] = (w[-1]["time"] - w[0]["time"]) / (w[-1]["step"] - w[0]["step"])
        s["first_time"] = train[0].get("time")
    return s


out = {"svc": svc_state(), "kind": kind, "name": name, "time": time.time()}
def planned_steps(cfg_rel, depth=0):
    """total_steps from a config file or its include chain (plain line scan; the VM has no PyYAML)."""
    path = os.path.join(ROOT, cfg_rel)
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return None
    for line in lines:
        t = line.split("#")[0].strip()
        if t.startswith("total_steps:"):
            return int(t.split(":")[1])
    for line in lines:
        t = line.split("#")[0].strip()
        if t.startswith("include:") and depth < 4:
            for inc in t.split(":", 1)[1].strip(" []").split(","):
                inc = inc.strip()
                if inc:
                    n = planned_steps(os.path.normpath(os.path.join(os.path.dirname(cfg_rel), inc)), depth + 1)
                    if n:
                        return n
    return None


CMD_EST_S = {"job0": 2 * 3600, "eval": 25 * 60}  # rough durations of "@cmd" entries for the queue ETA


def resolved_total(run):
    try:
        for line in open(os.path.join(ROOT, "runs", run, "config.resolved.yaml")):
            if line.strip().startswith("total_steps:"):
                return int(line.split(":")[1].split("#")[0])
    except (OSError, ValueError):
        pass
    return None


if kind == "queue":
    qdir = os.path.join(ROOT, "runs", "_queues")
    cur_p = os.path.join(qdir, name + ".current")
    out["current"] = open(cur_p).read().strip() if os.path.exists(cur_p) else None
    out["current_since"] = os.path.getmtime(cur_p) if os.path.exists(cur_p) else None
    out["queue_done"] = os.path.exists(os.path.join(qdir, name + ".DONE"))
    out["jobs"] = []
    last_stop = {}
    try:
        with open(os.path.join(ROOT, qfile)) as f:
            for line in f:
                parts = line.split()
                if not parts or parts[0].startswith("#"):
                    continue
                if parts[0] == "@cmd":  # "@cmd <name> <command>": exports / evaluations, no metrics
                    m = os.path.join(qdir, f"{name}.{parts[1]}.DONE")
                    est = CMD_EST_S["job0"] if parts[1].startswith("job0") else \
                        CMD_EST_S["eval"] if parts[1].startswith("eval") else 60
                    out["jobs"].append({"run": f"cmd:{parts[1]}", "kind": "cmd", "done": os.path.exists(m),
                                        "total_steps": 0, "start_step": 0, "est_s": est})
                    continue
                run, stop, start = parts[1], None, 0
                for x in parts[2:]:
                    if x.startswith("train.stop_at_step="):
                        stop = int(x.split("=", 1)[1])
                if "--resume-from" in parts:
                    ck = parts[parts.index("--resume-from") + 1]
                    start = int(ck.rstrip("/").rsplit("step_", 1)[-1]) if "step_" in ck else 0
                elif run in last_stop:
                    start = last_stop[run]
                total = stop or resolved_total(run) or planned_steps(parts[0])
                marker = os.path.join(ROOT, "runs", run, f"STOPPED_AT_{stop:06d}.json") if stop else None
                j = run_summary(run, total, f"{run}@{stop}" if stop else run, start, stop, marker)
                if stop and os.path.exists(os.path.join(ROOT, "runs", run, "DONE")):
                    j["done"] = True
                j.update(kind="train", start_step=start)
                out["jobs"].append(j)
                if stop:
                    last_stop[run] = stop
    except (OSError, ValueError) as e:
        out["error"] = f"queue file: {e}"
else:
    out["current"] = name
    out["queue_done"] = os.path.exists(os.path.join(ROOT, "runs", name, "DONE"))
    out["jobs"] = [run_summary(name, resolved_total(name))]
    out["jobs"][0]["start_step"] = 0
try:
    log = subprocess.run(["sudo", "-n", "journalctl", "-u", "tcelm-job.service", "-n", "200", "--no-pager", "-o", "cat"],
                         capture_output=True, text=True, timeout=15).stdout.splitlines()
    out["log_errors"] = [l[:200] for l in log if any(w in l for w in ("Traceback", "Error", "error:", "failed",
                                                                         "Killed", "out of memory"))][-3:]
except Exception:  # noqa: BLE001
    out["log_errors"] = []
print(json.dumps(out))
