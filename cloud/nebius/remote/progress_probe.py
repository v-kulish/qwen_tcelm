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


def run_summary(run, total_steps):
    recs, age = records(run)
    s = {"run": run, "done": os.path.exists(os.path.join(ROOT, "runs", run, "DONE")), "total_steps": total_steps}
    if recs is None:
        return s
    train = [r for r in recs if "loss" in r and "step" in r]
    vals = [{k: v for k, v in r.items() if k == "step" or k.startswith("val/")} for r in recs
            if any(k.startswith("val/") for k in r)]
    events = [r for r in recs if "event" in r]
    s.update(metrics_age_s=round(age), vals=vals, events=events[-5:])
    if train:
        last = train[-1]
        tail = train[-20:]
        s["last"] = {k: last.get(k) for k in ("step", "loss", "grad_norm", "lr", "tokens_per_s", "mfu",
                                              "time", "gpu_temp_c")}
        s["mean_step_s"] = sum(r.get("step_time", 0) for r in tail) / len(tail)
        s["first_time"] = train[0].get("time")
    return s


out = {"svc": svc_state(), "kind": kind, "name": name, "time": time.time()}
if kind == "queue":
    jobs = []
    try:
        with open(os.path.join(ROOT, qfile)) as f:
            for line in f:
                parts = line.split()
                if parts and not parts[0].startswith("#"):
                    jobs.append(parts[1])
    except OSError as e:
        out["error"] = f"queue file: {e}"
    cur_p = os.path.join(ROOT, "runs", "_queues", name + ".current")
    out["current"] = open(cur_p).read().strip() if os.path.exists(cur_p) else None
    out["queue_done"] = os.path.exists(os.path.join(ROOT, "runs", "_queues", name + ".DONE"))
    out["jobs"] = [run_summary(j, None) for j in jobs]
else:
    out["current"] = name
    out["queue_done"] = os.path.exists(os.path.join(ROOT, "runs", name, "DONE"))
    out["jobs"] = [run_summary(name, None)]
# total steps from each run's resolved config (written at run start)
for j in out["jobs"]:
    p = os.path.join(ROOT, "runs", j["run"], "config.resolved.yaml")
    try:
        for line in open(p):
            if line.strip().startswith("total_steps:"):
                j["total_steps"] = int(line.split(":")[1].split("#")[0])
                break
    except (OSError, ValueError):
        pass
try:
    log = subprocess.run(["sudo", "-n", "journalctl", "-u", "tcelm-job.service", "-n", "200", "--no-pager", "-o", "cat"],
                         capture_output=True, text=True, timeout=15).stdout.splitlines()
    out["log_errors"] = [l[:200] for l in log if any(w in l for w in ("Traceback", "Error", "error:", "failed",
                                                                         "Killed", "out of memory"))][-3:]
except Exception:  # noqa: BLE001
    out["log_errors"] = []
print(json.dumps(out))
