"""Abort watch for a head-start screen (docs/prereg/headstart_screens.md, owner amendment 2026-12-06 13:50; D-074).

  .venv/bin/python scripts/hs_abort_watch.py <run> [--vm tcelm-a] [--interval 60] [--dry-run]
  .venv/bin/python scripts/hs_abort_watch.py <run> --check-file <metrics.jsonl>     (offline test of the rule; no VM)

Polls runs/<run>/metrics.jsonl on the VM, reading only the new bytes each time (the link is slow). The rule:
- abort if any training loss is non-finite;
- abort if, after step 50, the arm's 10-step-window mean training loss (steps s-9 .. s) exceeds the 5 baseline seeds'
  maximum 10-step window at the same step by more than 0.5 nats for 100 consecutive steps.
On abort (unless --dry-run):
1. stop the watchdog service (otherwise it restarts a stopped VM whose job is not done);
2. stop the job service on the VM;
3. fetch the records (scripts/e2_fetch.sh <vm>);
4. stop the VM.
It writes runs/_logs/<run>_ABORT.json and prints a line starting with ABORT.
Every 100 steps it prints a summary line (the largest excess so far and the longest run of steps above 0.5). It exits
when the run's STOPPED_AT_* / DONE marker exists on the VM, or when the VM is no longer reachable and its state is
STOPPED.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ["reports/baseline_s0/run/metrics.jsonl"] + [f"reports/baseline_s{k}/trunk/metrics.jsonl" for k in range(1, 5)]
START, MARGIN, RUN_LEN, WIN = 50, 0.5, 100, 10


def train_losses(lines) -> dict:
    """{step: training loss} from metrics.jsonl lines (training rows carry grad_norm; evals and probes do not)."""
    out = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "step" in r and "loss" in r and "grad_norm" in r:
            out[int(r["step"])] = float(r["loss"])
    return out


def window(d: dict, s: int):
    v = [d.get(t) for t in range(s - WIN + 1, s + 1)]
    return None if any(x is None for x in v) else sum(v) / WIN


class Rule:
    def __init__(self):
        self.seeds = [train_losses(open(ROOT / p)) for p in SEEDS]
        self.arm: dict = {}
        self.run, self.longest, self.max_excess, self.max_excess_step = 0, 0, -math.inf, None
        self.next_step = START + 1
        self.nonfinite = None

    def add(self, d: dict) -> str | None:
        """Feed new {step: loss}; returns an abort reason or None."""
        for s, v in d.items():
            if not math.isfinite(v) and self.nonfinite is None:
                self.nonfinite = s
        self.arm.update(d)
        if self.nonfinite is not None:
            return f"non-finite training loss at step {self.nonfinite}"
        while True:
            s = self.next_step
            a = window(self.arm, s)
            if a is None:
                return None
            ms = [w for w in (window(sd, s) for sd in self.seeds) if w is not None]
            excess = a - max(ms)
            if excess > self.max_excess:
                self.max_excess, self.max_excess_step = excess, s
            self.run = self.run + 1 if excess > MARGIN else 0
            self.longest = max(self.longest, self.run)
            self.next_step += 1
            if self.run >= RUN_LEN:
                return (f"10-step-window loss more than {MARGIN} nats above the 5 seeds' maximum for {RUN_LEN} "
                        f"consecutive steps (steps {s - RUN_LEN + 1}-{s})")
            if s % 100 == 0:
                print(f"{time.strftime('%H:%M:%S')} step {s}: largest excess so far {self.max_excess:+.3f} nats "
                      f"(step {self.max_excess_step}); longest run above {MARGIN}: {self.longest} steps", flush=True)


def sh(cmd: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def vm(vm_name: str, remote: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return sh(f"export PATH=$HOME/.nebius/bin:$PATH; source cloud/nebius/lib.sh; vm_ssh {vm_name} {json.dumps(remote)}",
              timeout)


def abort(run: str, vm_name: str, reason: str, rule: Rule, dry: bool):
    rec = {"run": run, "reason": reason, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "last_step": max(rule.arm) if rule.arm else None, "max_excess": rule.max_excess,
           "max_excess_step": rule.max_excess_step, "dry_run": dry, "actions": []}
    print(f"ABORT {run}: {reason}", flush=True)
    steps = [("stop watchdog", "systemctl --user stop tcelm-watchdog-e2"),
             ("stop job", None),
             ("fetch records", f"scripts/e2_fetch.sh {vm_name} < /dev/null"),
             ("stop VM", f"export PATH=$HOME/.nebius/bin:$PATH; cloud/nebius/gpu_vm.sh stop {vm_name}")]
    for name, cmd in steps:
        if dry:
            rec["actions"].append(f"{name}: (dry run)")
            continue
        try:
            r = vm(vm_name, "sudo systemctl stop tcelm-job.service") if cmd is None else sh(cmd, timeout=1800)
            rec["actions"].append(f"{name}: exit {r.returncode}")
        except Exception as e:  # keep going: the VM stop matters most
            rec["actions"].append(f"{name}: {e!r}")
        print(f"ABORT step: {rec['actions'][-1]}", flush=True)
    out = ROOT / "runs/_logs" / f"{run}_ABORT.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"ABORT done: {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--vm", default="tcelm-a")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-file", default="")
    a = ap.parse_args()
    rule = Rule()
    if a.check_file:
        reason = rule.add(train_losses(open(a.check_file)))
        print(f"offline: {reason or 'no abort'}; largest excess {rule.max_excess:+.3f} at step {rule.max_excess_step}; "
              f"longest run above {MARGIN}: {rule.longest} steps; steps read {len(rule.arm)}")
        return 1 if reason else 0
    path = f"/mnt/tcelm/repo/runs/{a.run}/metrics.jsonl"
    offset, buf, fails = 0, "", 0
    print(f"{time.strftime('%H:%M:%S')} watching {a.vm}:{path} (dry run: {a.dry_run})", flush=True)
    while True:
        try:
            r = vm(a.vm, f"test -f {path} && tail -c +{offset + 1} {path} || true")
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            fails = 0
            data = buf + r.stdout
            offset += len(r.stdout.encode())
            lines = data.split("\n")
            buf = lines.pop()  # a partial last line waits for the next poll
            reason = rule.add(train_losses(lines))
            if reason:
                abort(a.run, a.vm, reason, rule, a.dry_run)
                return 2
            m = vm(a.vm, f"ls /mnt/tcelm/repo/runs/{a.run}/ | grep -E '^(STOPPED_AT_|DONE$)' || true")
            if m.returncode == 0 and m.stdout.strip():
                print(f"{time.strftime('%H:%M:%S')} run finished ({m.stdout.strip()}); largest excess "
                      f"{rule.max_excess:+.3f} nats at step {rule.max_excess_step}; longest run above {MARGIN}: "
                      f"{rule.longest} steps. No abort.", flush=True)
                return 0
        else:
            fails += 1
            if fails >= 5:
                st = sh("export PATH=$HOME/.nebius/bin:$PATH; source cloud/nebius/lib.sh; "
                        f"vm_json {a.vm} | jq -r '.status.state // empty'", 120)
                if "STOPPED" in st.stdout:
                    print(f"{time.strftime('%H:%M:%S')} VM {a.vm} is STOPPED; watch ends", flush=True)
                    return 0
                fails = 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
