"""Spark -> cloud upload throughput (swe integration §2.1): stream real, already-compressed release files (the swe_llm
text bundle's zstd parquet shards, so ssh compression cannot inflate the rate) to the VM for a fixed time, with 1 and
with N parallel ssh streams. The VM side discards the bytes (cat > /dev/null): this measures the link, not the
filesystem. A separate short write test on the VM measures the shared filesystem (written to /mnt/tcelm/tmp, then
deleted).

  .venv/bin/python scripts/upload_throughput.py [--vm tcelm-a] [--seconds 600] [--streams 1 4] [--fs-gb 4]
-> reports/ops/upload_throughput_<date>.json (and a line per test on stdout). Writes nothing to the VM except the
   temporary filesystem test file, which it deletes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path.home() / "swe_llm" / "frozen" / "bundle"
CHUNK = 1 << 20


def ssh_cmd(vm: str, remote: str) -> list:
    """The kit's ssh invocation (cloud/nebius/lib.sh vm_ssh), as an argv list for Popen."""
    return ["bash", "-c", f'export PATH=$HOME/.nebius/bin:$PATH; source cloud/nebius/lib.sh; vm_ssh {vm} "{remote}"']


def stream(vm: str, files: list, seconds: float, out: dict, k: int):
    p = subprocess.Popen(ssh_cmd(vm, "cat > /dev/null"), cwd=ROOT, stdin=subprocess.PIPE)
    sent, t0 = 0, time.time()
    try:
        for f in files:
            with open(f, "rb") as fh:
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    p.stdin.write(b)
                    sent += len(b)
                    if time.time() - t0 >= seconds:
                        raise StopIteration
    except StopIteration:
        pass
    p.stdin.close()
    p.wait(timeout=120)
    dt = time.time() - t0
    out[k] = {"bytes": sent, "seconds": dt, "rc": p.returncode}


def run_test(vm: str, n: int, seconds: float) -> dict:
    shards = sorted(BUNDLE.glob("*.parquet"))
    per = [shards[i::n] for i in range(n)]  # disjoint files per stream
    out: dict = {}
    th = [threading.Thread(target=stream, args=(vm, per[i], seconds, out, i)) for i in range(n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    tot = sum(v["bytes"] for v in out.values())
    return {"streams": n, "seconds": wall, "bytes": tot, "MB_per_s": tot / wall / 1e6,
            "per_stream_MB_per_s": [round(v["bytes"] / v["seconds"] / 1e6, 3) for v in out.values()],
            "rc": [v["rc"] for v in out.values()]}


def fs_test(vm: str, gb: int) -> dict:
    remote = (f"mkdir -p /mnt/tcelm/tmp && dd if=/dev/zero of=/mnt/tcelm/tmp/upl_fs_test bs=1M count={gb * 1024} "
              f"oflag=direct conv=fsync 2>&1 | tail -1; rm -f /mnt/tcelm/tmp/upl_fs_test; df -h /mnt/tcelm | tail -1")
    r = subprocess.run(ssh_cmd(vm, remote), cwd=ROOT, capture_output=True, text=True, timeout=1800)
    return {"gb": gb, "dd": r.stdout.strip().splitlines(), "rc": r.returncode}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", default="tcelm-a")
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--fs-gb", type=int, default=4)
    a = ap.parse_args()
    res = {"vm": a.vm, "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": str(BUNDLE), "tests": []}
    out = ROOT / "reports" / "ops" / f"upload_throughput_{time.strftime('%Y-%m-%d_%H%M')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    for n in a.streams:
        r = run_test(a.vm, n, a.seconds)
        res["tests"].append(r)
        print(f"{n} stream(s): {r['MB_per_s']:.2f} MB/s over {r['seconds']:.0f} s ({r['bytes'] / 1e9:.2f} GB); "
              f"per stream {r['per_stream_MB_per_s']}", flush=True)
        out.write_text(json.dumps(res, indent=1))
    if a.fs_gb:
        res["fs_write"] = fs_test(a.vm, a.fs_gb)
        print("filesystem write:", res["fs_write"]["dd"], flush=True)
    best = max(res["tests"], key=lambda r: r["MB_per_s"])
    res["bundle_hours_at_best"] = 29.3e9 / (best["MB_per_s"] * 1e6) / 3600
    out.write_text(json.dumps(res, indent=1))
    print(f"bundle (29.3 GB) at {best['MB_per_s']:.2f} MB/s ({best['streams']} streams): "
          f"{res['bundle_hours_at_best']:.1f} h -> {out}")


if __name__ == "__main__":
    main()
