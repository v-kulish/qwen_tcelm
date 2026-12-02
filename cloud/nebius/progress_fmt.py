"""Formats one progress poll for cloud/nebius/progress.sh. Reads the probe JSON on stdin, keeps what was
already printed in a small state file, prints only new lines. Exit code 3 = the job/queue is finished."""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--vm", required=True)
ap.add_argument("--vm-state", required=True)
ap.add_argument("--every", type=int, default=120)
ap.add_argument("--price-cap", type=float, default=3.0)
a = ap.parse_args()

st_path = Path(a.state)
st = json.loads(st_path.read_text()) if st_path.exists() and st_path.stat().st_size else {}
raw = sys.stdin.read().strip()
try:
    d = json.loads(raw) if raw else {}
except ValueError:
    d = {"error": f"bad probe output: {raw[:120]}"}
now = time.time()
hm = lambda t: time.strftime("%H:%M", time.localtime(t))  # noqa: E731
out = []


def say(msg):
    out.append(f"[{time.strftime('%H:%M')}] {msg}")


def dur(s):
    s = max(0, int(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def short_val(v):
    names = {"val_fwe": "fwe", "val_cosmo": "cosmo", "val_web_raw": "web_raw"}
    parts = []
    for k, val in v.items():
        if k.endswith("/loss"):
            s = k.split("/")[1].replace("_small", "")
            parts.append(f"{names.get(s, s)} {val:.3f}")
    return " ".join(parts)


# ---- VM state changes (STOPPED = preempted or stopped; the watchdog restarts it)
if st.get("vm_state") != a.vm_state:
    if a.vm_state != "RUNNING" or st.get("vm_state"):
        hint = {"STOPPED": " (preempted or stopped; the watchdog restarts it if the job is unfinished)",
                "STARTING": "", "STOPPING": ""}.get(a.vm_state, "")
        say(f"{a.vm} {st.get('vm_state', '?')} -> {a.vm_state}{hint}")
    st["vm_state"] = a.vm_state

if d.get("error"):
    say(f"WARNING {d['error']}")
jobs = d.get("jobs", [])
n_jobs = len(jobs)
total_gpu_s = 0.0
for j in jobs:  # GPU time actually spent in training (first to last metrics record of each run)
    if j.get("last") and j.get("first_time"):
        total_gpu_s += (j["last"]["time"] or 0) - j["first_time"]

# ---- per-run events: new validation results, finished runs
for i, j in enumerate(jobs):
    r = j["run"]
    rs = st.setdefault("runs", {}).setdefault(r, {"val_steps": [], "done": False})
    for v in j.get("vals", []):
        if v["step"] not in rs["val_steps"]:
            rs["val_steps"].append(v["step"])
            if st.get("initialized"):
                say(f"{r} val @{v['step']}: {short_val(v)}")
    if j.get("done") and not rs["done"]:
        rs["done"] = True
        if j.get("kind") == "cmd":
            if st.get("initialized"):
                say(f"{r} ({i + 1}/{n_jobs}) finished")
            continue
        if not st.get("initialized"):
            fin = j["vals"][-1] if j.get("vals") else {}
            say(f"{r} ({i + 1}/{n_jobs}) finished earlier: final {short_val(fin) or '(no val)'}")
        else:
            fin = j["vals"][-1] if j.get("vals") else {}
            took = (j["last"]["time"] - j["first_time"]) if j.get("last") and j.get("first_time") else 0
            say(f"{r} ({i + 1}/{n_jobs}) DONE in {dur(took)}: final {short_val(fin) or '(no val)'}")
    for e in j.get("events", []):
        key = f"{e.get('event')}@{e.get('step')}@{e.get('time')}"
        if key not in rs.setdefault("events", []):
            rs["events"].append(key)
            if st.get("initialized"):
                ev = e.get("event")
                if ev == "stop_probe":
                    say(f"{r} stop probe: step {e.get('step')} loss {e.get('loss'):.7f} (no update)")
                elif ev == "resume_check":
                    say(f"{r} resume check at step {e.get('step')}: lr {e.get('lr_match')}, data position "
                        f"{e.get('data_position_match')}, optimizer state {e.get('optim_match')}")
                else:
                    say(f"{r} event: {ev} at step {e.get('step')} (signal {e.get('signal')})")

# ---- progress line: on the first poll, a new run, every --every steps
cur = d.get("current")
cj = next((j for j in jobs if j["run"] == cur), None)
if cj and cj.get("last"):
    L, T = cj["last"], cj.get("total_steps") or 0
    step = L["step"]
    bucket = step // a.every
    if st.get("cur") != cur or st.get("bucket") != bucket or not st.get("initialized"):
        idx = [j["run"] for j in jobs].index(cur) + 1
        sps = cj.get("mean_step_s") or 0
        eta_run = (T - step) * sps if T else 0
        rest = sum((j.get("total_steps") or T) - (j.get("start_step") or 0) for j in jobs[idx:]
                   if not j.get("done") and j.get("kind") != "cmd")
        eta_q = eta_run + rest * sps + sum(j.get("est_s", 0) for j in jobs[idx:] if not j.get("done"))
        cost = total_gpu_s / 3600 * a.price_cap
        tps = L.get("tokens_per_s") or 0
        line = (f"{cur} ({idx}/{n_jobs}) step {step}/{T or '?'}" + (f" {100 * step / T:.0f}%" if T else "") +
                f" | loss {L['loss']:.3f} gn {L['grad_norm']:.2f} lr {L['lr']:.2e} | {tps / 1e3:.1f}k tok/s"
                f" mfu {L.get('mfu') or 0:.2f} | run ETA {dur(eta_run)} ({hm(now + eta_run)})")
        if n_jobs > 1:
            line += f" · all ETA {dur(eta_q)} ({hm(now + eta_q)})"
        line += f" | GPU {total_gpu_s / 3600:.1f} h (≤ ${cost:.0f} at the ${a.price_cap:g}/h cap)"
        say(line)
        st.update(cur=cur, bucket=bucket)
    age = cj.get("metrics_age_s") or 0
    if a.vm_state == "RUNNING" and age > 600 and not cj.get("done"):
        if st.get("stale_warned") != step:
            say(f"WARNING {cur}: no new metrics for {age // 60} min (last step {step}); check: gpu_vm.sh logs {a.vm}")
            st["stale_warned"] = step
elif a.vm_state == "RUNNING" and d and not d.get("queue_done"):
    if st.get("cur") != cur:
        if cj is not None and cj.get("kind") == "cmd":
            idx = [j["run"] for j in jobs].index(cur) + 1
            say(f"{cur} ({idx}/{n_jobs}) running: exports/evaluations (~{cj.get('est_s', 0) // 60} min)")
        else:
            say(f"{cur or '(no run yet)'} starting (service {d.get('svc')}; compiling/autotuning takes ~2-5 min)")
        st["cur"] = cur

# ---- service / log problems
svc = d.get("svc")
if svc and svc not in ("active", "activating") and not d.get("queue_done") and a.vm_state == "RUNNING":
    if st.get("svc_warned") != svc:
        say(f"WARNING tcelm-job.service is {svc}; check: gpu_vm.sh logs {a.vm}")
        st["svc_warned"] = svc
for e in d.get("log_errors", []):
    if e not in st.setdefault("errors", []):
        st["errors"].append(e)
        if st.get("initialized"):
            say(f"LOG {e}")

if d.get("queue_done") and not st.get("finished"):
    st["finished"] = True
    say(f"{d.get('name')}: all {n_jobs} job(s) finished; GPU {total_gpu_s / 3600:.1f} h"
        f" (≤ ${total_gpu_s / 3600 * a.price_cap:.0f}). The watchdog stops the VM.")
if d:
    st["initialized"] = True
st_path.write_text(json.dumps(st))
if out:
    print("\n".join(out), flush=True)
sys.exit(3 if st.get("finished") else 0)
