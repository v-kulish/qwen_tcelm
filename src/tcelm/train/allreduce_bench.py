"""Torch/NCCL all-reduce bandwidth (fallback when nccl-tests' all_reduce_perf is unavailable).
  torchrun --nproc_per_node=N -m tcelm.train.allreduce_bench [--mb 1024]
Prints algorithm and bus bandwidth (nccl-tests convention: busbw = algbw * 2(n-1)/n)."""
import argparse
import os
import time

import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=1024)   # ~ BF16 gradient size of the 477M model is ~0.95 GB
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    dist.init_process_group("nccl")
    r, w = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    x = torch.ones(a.mb * 2**20 // 2, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(a.iters):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = (time.time() - t) / a.iters
    alg = x.numel() * 2 / dt / 1e9
    bus = alg * 2 * (w - 1) / w
    if r == 0:
        print(f"ALLREDUCE size={a.mb}MB world={w} time={dt * 1e3:.1f}ms algbw={alg:.1f}GB/s busbw={bus:.1f}GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
