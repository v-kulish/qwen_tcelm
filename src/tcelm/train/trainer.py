"""Training loop (TASK sections 5, 7). Single process on the Spark; `torchrun` + DDP on multi-GPU.

    python -m tcelm.train.trainer --config configs/train/baseline.yaml [key=value ...]
    torchrun --nproc_per_node 8 -m tcelm.train.trainer --config ... run.resume=auto
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from tcelm.config import Config, load_config, save_config
from tcelm.data.loader import BatchPlan, SequenceSource, TokenStream, TrainLoader, ValStream, manifest_hash, \
    val_micro_batches
from tcelm.hooks.aux import AuxLossRegistry, wsd_cooldown_scale
from tcelm.hooks.flops import accounting_report, peak_flops, staged_flops_factor
from tcelm.model.model import TCELM, mtp_labels_from
from tcelm.train import checkpoint as C
from tcelm.train.optim import apply_hard_freeze, build_optimizer, load_optimizer_state_remapped, param_groups, \
    restore_rows, slow_head_rows, snapshot_rows, staged_wsd_lr, wsd_lr
from tcelm.utils import atomic_write_json, container_digest, git_info, library_versions, model_fingerprint, \
    nvidia_smi_q, optimizer_fingerprint


# ======================================================================================= system stats
class GpuSampler:
    """Background nvidia-smi sampler (temperature, power, SM clock) for thermal-throttle detection."""

    def __init__(self, period: float = 5.0):
        self.latest: dict = {}
        self._stop = False
        self.period = period
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        import subprocess

        q = "temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active"
        while not self._stop:
            try:
                idx = os.environ.get("LOCAL_RANK", "0")
                out = subprocess.check_output(["nvidia-smi", f"--id={idx}", f"--query-gpu={q}",
                                               "--format=csv,noheader,nounits"], timeout=10).decode().strip()
                t, p, c, r = [x.strip() for x in out.split(",")]
                self.latest = {"gpu_temp_c": _num(t), "gpu_power_w": _num(p), "gpu_sm_clock_mhz": _num(c),
                               "gpu_throttle_reasons": r}
            except Exception:
                pass
            time.sleep(self.period)

    def stop(self):
        self._stop = True


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


# ======================================================================================= graceful stop
# SIGTERM (spot preemption: the guest gets ~60 s; systemd/torchrun forward it) or SIGUSR1 request a stop.
# The in-flight step is abandoned (parameters only change at optimizer.step(), so the state after the last
# completed update is exact), that state is checkpointed, and the process exits with EXIT_PREEMPTED.
EXIT_PREEMPTED = 75  # EX_TEMPFAIL: "resume later"
_STOP = {"flag": False, "sig": None}


def _say(msg: str) -> None:
    """print() that never raises (the log pipe may already be gone during a preemption shutdown)."""
    try:
        print(msg, flush=True)
    except (BrokenPipeError, OSError, ValueError):
        pass


def _install_stop_handlers():
    _STOP.update(flag=False, sig=None)

    def _handler(signum, frame):
        _STOP.update(flag=True, sig=signum)
        _say(f"[trainer] signal {signum}: stopping at the next micro-batch boundary and checkpointing")

    for s in (signal.SIGTERM, signal.SIGUSR1):
        try:
            signal.signal(s, _handler)
        except ValueError:  # not in the main thread (e.g. some test runners)
            pass


def _agree(flag: bool, world: int, device) -> bool:
    """True on every rank if any rank says True (one tiny all-reduce)."""
    if world == 1:
        return flag
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


# ======================================================================================= helpers
def setup_dist():
    """torchrun env -> (rank, world, local device). TCELM_DIST_BACKEND=gloo and TCELM_SHARE_DEVICE=1 let
    several ranks share one GPU (tests of the DDP path on a single-GPU machine only)."""
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(os.environ.get("TCELM_DIST_BACKEND", "nccl"))
        rank, world = dist.get_rank(), dist.get_world_size()
        local = 0 if os.environ.get("TCELM_SHARE_DEVICE") == "1" else int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, local


def auto_micro_batch(cfg: Config, world: int) -> int:
    if cfg.data.micro_batch_seqs > 0:
        return cfg.data.micro_batch_seqs
    name = torch.cuda.get_device_name()
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if "GB10" in name:   # DGX Spark: P1 sweep (reports/systems.md) - micro 4 is fastest, 29 GB of unified memory
        per = 4
    else:
        per = 8 if total_gb > 70 else 4 if total_gb > 30 else 2
    G = cfg.data.global_batch_seqs
    while G % (world * per):
        per //= 2
    return max(1, per)


class JsonlLogger:
    def __init__(self, path: Path, enabled: bool):
        self.enabled = enabled
        self.f = open(path, "a") if enabled else None

    def log(self, rec: dict):
        if self.enabled:
            self.f.write(json.dumps(rec, default=_jdefault) + "\n")
            self.f.flush()


def _jdefault(o):
    if isinstance(o, torch.Tensor):
        return o.item() if o.numel() == 1 else o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def export_steps(cfg: Config) -> dict[int, str]:
    """Weights-only exports every `export_every_tokens` (stable/decay phase labelled)."""
    out = {}
    if cfg.train.export_every_tokens > 0:
        tps = cfg.tokens_per_step()
        k = 1
        while True:
            s = round(k * cfg.train.export_every_tokens / tps)
            if s > cfg.train.total_steps:
                break
            out[s] = f"{k * cfg.train.export_every_tokens / 1e9:g}B"
            k += 1
    return out


# ======================================================================================= evaluation
@torch.no_grad()
def evaluate(model, cfg: Config, device, sets: list[str], max_tokens: int = 0, micro: int = 4) -> dict:
    raw = model.module if hasattr(model, "module") else model
    was = raw.training
    raw.eval()
    out = {}
    for name in sets:
        vs = ValStream(cfg.data.val_dir, name, metadata=cfg.model.metadata)
        # swellm R4: <name> with metadata ids 0 (comparable to models without metadata), <name>_meta with the true ids
        for key, use_meta in [(name, False)] + ([(name + "_meta", True)] if vs.meta is not None else []):
            nll_sum, n_tok = 0.0, 0
            for mb in val_micro_batches(vs, cfg.data.seq_len, micro, max_tokens):
                if _STOP["flag"]:  # preemption notice: abandon validation, the stop checkpoint has priority
                    raw.train(was)
                    return None
                mb = mb.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = raw(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen,
                            ce_chunk=cfg.train.ce_chunk_tokens, meta_ids=mb.meta_ids if use_meta else None,
                            input_gaps=mb.input_gaps, target_gaps=mb.target_gaps)
                nll_sum += o.ce.item() * mb.n_tokens
                n_tok += mb.n_tokens
            nbytes = vs.doc_nbytes.sum() if not max_tokens else vs.doc_nbytes.sum() * n_tok / (vs.n_tokens - 1)
            out[key] = {"loss": nll_sum / n_tok, "bpb": nll_sum / math.log(2) / float(nbytes), "tokens": n_tok}
    raw.train(was)
    return out


def clip_gradients(shared_params: list, aux_params: list, max_norm: float, clip_aux: bool = False):
    """-> (grad_norm, grad_norm_aux). grad_norm: clip_grad_norm_ over the backbone (the model's parameters) as before,
    or, with clip_aux (audit item 2, D-085), over the backbone and the auxiliary heads together. grad_norm_aux: the
    auxiliary heads' gradient norm before clipping (None when there are no auxiliary heads)."""
    gn_aux = None
    if aux_params:
        gs = [p.grad.detach().float().norm() for p in aux_params if p.grad is not None]
        gn_aux = torch.stack(gs).norm() if gs else torch.zeros(())
    params = list(shared_params) + list(aux_params) if clip_aux else shared_params
    return torch.nn.utils.clip_grad_norm_(params, max_norm), gn_aux


# ======================================================================================= main loop
def batch_sha256(source: SequenceSource, plan: BatchPlan, step: int) -> str:
    """sha256 of the global batch of 0-based step `step`: every sequence's tokens and document boundaries in
    logical order (independent of world size and micro-batch split). TASK_P6_E1 §3.3: same data for every seed."""
    import hashlib

    h = hashlib.sha256()
    for i in plan.step_sequences(step):
        toks, cu = source.sequence(i)
        h.update(np.ascontiguousarray(toks).tobytes())
        h.update(np.ascontiguousarray(cu).tobytes())
    return h.hexdigest()


class ControlledSchedule:
    """Coefficient of an aux loss with a realized-dose controller:
    warmup factor x optional WSD cooldown factor x the module's current ctrl_lam."""

    def __init__(
        self,
        module,
        warmup_steps: int,
        cooldown_decay: bool = False,
        cooldown_floor: float = 0.0,
    ):
        self.module = module
        self.warmup_steps = int(warmup_steps)
        ctrl = getattr(module, "controller", None) or {}
        self.cooldown_decay = bool(ctrl.get("cooldown_decay", cooldown_decay))
        self.cooldown_floor = float(ctrl.get("cooldown_floor", cooldown_floor))
        self.decay_start = 0
        self.total_steps = 0
        self.peak_lr = 1.0
        self.min_lr = 0.0
        self.decay_shape = "1-sqrt"

    def bind_wsd(
        self,
        decay_start: int,
        total_steps: int,
        peak_lr: float,
        min_lr: float = 0.0,
        decay_shape: str = "1-sqrt",
    ) -> None:
        self.decay_start = int(decay_start)
        self.total_steps = int(total_steps)
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.decay_shape = str(decay_shape)

    def in_cooldown(self, step: int) -> bool:
        return self.cooldown_decay and self.total_steps > 0 and step > self.decay_start

    def cooldown_scale(self, step: int) -> float:
        if not self.cooldown_decay or self.total_steps <= 0:
            return 1.0
        return wsd_cooldown_scale(
            step, self.decay_start, self.total_steps, self.peak_lr, self.min_lr, self.decay_shape, self.cooldown_floor
        )

    def __call__(self, step: int) -> float:
        f_warm = 1.0 if self.warmup_steps <= 0 else min(1.0, step / self.warmup_steps)
        return f_warm * self.cooldown_scale(step) * float(self.module.ctrl_lam)


def _group_sq_mb(params, ga, prev, groups) -> dict:
    """One micro-batch's squared gradient norms per group: {group: (ce_sq, aux_sq)}, from the aux gradient ga of this
    micro-batch and .grad before (prev) and after its backward (logging only; the 1/len(mbs) scale cancels in ratios)."""
    acc: dict = {}
    for p, gg, pv, g in zip(params, ga, prev, groups):
        if p.grad is None:
            continue
        tot = p.grad.float() - (pv.float() if pv is not None else 0.0)
        a = gg.float() if gg is not None else torch.zeros_like(tot)
        ce = tot - a
        for k in ((g,) if g == "mtp_head" else (g, "backbone")):
            s = acc.setdefault(k, [[], []])
            s[0].append(ce.pow(2).sum())
            s[1].append(a.pow(2).sum())
    return {k: (float(torch.stack(v[0]).sum()), float(torch.stack(v[1]).sum())) for k, v in acc.items()}


def meta_ids_for(mb, cfg: Config, update: int):
    """swellm R4: the micro-batch's metadata ids, forced to 0 for updates after train.meta_zero_after."""
    if mb.meta_ids is None or not 0 <= cfg.train.meta_zero_after < update:
        return mb.meta_ids
    return torch.zeros_like(mb.meta_ids)


def train(cfg: Config) -> dict:
    rank, world, local = setup_dist()
    device = torch.device("cuda", local)
    is_main = rank == 0
    if cfg.train.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 matmuls stay fp32; bf16 via autocast
    torch.backends.cudnn.allow_tf32 = False

    run_dir = Path(cfg.run.out_dir) / cfg.run.name
    resume_path = None
    if cfg.run.resume == "auto":
        resume_path = C.latest_checkpoint(run_dir)
    elif cfg.run.resume:
        resume_path = Path(cfg.run.resume)
    if cfg.run.branch_of and resume_path is None:
        raise SystemExit(f"run {cfg.run.name} is a branch of {cfg.run.branch_of} but has no checkpoint to resume "
                         "from; pass --resume <parent milestone checkpoint>")
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, run_dir / "config.resolved.yaml")

    # ------------------------------------------------------------------ data
    if cfg.data.synthetic:
        stream = _synthetic_stream(cfg)
        mhash = "synthetic"
    else:
        stream = TokenStream(cfg.data.train_dir, metadata=cfg.model.metadata)
        mhash = manifest_hash(cfg.data.manifest)
        if cfg.data.tokenizer:  # swe: the stream was packed by data.tokenizer (planner's task 2026-12-09 eve §3.2)
            from tcelm.tokenizer import check_stream_tokenizer

            check_stream_tokenizer(cfg.data.train_dir, cfg.data.tokenizer)
    source = SequenceSource(stream, cfg.data.seq_len)
    plan = BatchPlan(cfg.data.global_batch_seqs, cfg.data.skip_ranges)
    micro = auto_micro_batch(cfg, world)
    accum = cfg.data.global_batch_seqs // (world * micro)

    # ------------------------------------------------------------------ model / optimizer
    torch.manual_seed(cfg.train.init_seed)
    model = TCELM(cfg.model, init_seed=cfg.train.init_seed).to(device)
    if cfg.model.logit_prior.enabled:
        counts = np.load(cfg.model.logit_prior.counts_path)[cfg.model.logit_prior.counts_key]
        model.load_unigram_prior(torch.from_numpy(counts))
    if cfg.model.output_bias.enabled:  # S1: init from log unigram frequency (a resume then restores the trained values)
        counts = np.load(cfg.model.output_bias.counts_path)[cfg.model.output_bias.counts_key]
        model.init_output_bias(torch.from_numpy(counts))
    model.activation_checkpointing = cfg.train.activation_checkpointing
    aux = AuxLossRegistry(cfg.aux, cfg.model).to(device)
    _decay_start_init = cfg.decay_start_step()
    for _name, _m in aux.losses.items():  # round-2 dose controller: the weight is the module's ctrl_lam (D-054)
        _old_sched = aux.schedules[_name]
        if getattr(_m, "controller", None):
            aux.schedules[_name] = ControlledSchedule(
                _m,
                _old_sched.warmup_steps,
                cooldown_decay=_old_sched.cooldown_decay,
                cooldown_floor=_old_sched.cooldown_floor,
            )
        if hasattr(aux.schedules[_name], "bind_wsd"):
            aux.schedules[_name].bind_wsd(
                _decay_start_init,
                cfg.train.total_steps,
                cfg.train.peak_lr,
                cfg.train.min_lr,
                cfg.train.decay_shape,
            )
    if cfg.train.init_from and resume_path is None:  # step-0 weights from an HF export (E2 smoke tests)
        from tcelm.eval.run import export_state_dict

        _missing, _unexpected = model.load_state_dict(export_state_dict(cfg.train.init_from), strict=False)
        if _unexpected or any(not k.startswith(("mtp.", "extra_mlp.", "log_p0", "logit_prior", "genre_emb.",
                                                "era_emb.")) for k in _missing):
            raise SystemExit(f"init_from {cfg.train.init_from}: missing {_missing}, unexpected {_unexpected}")
    for _m in aux.losses.values():  # E2 modules that need the model (EMA teacher, FLOP accounting)
        if hasattr(_m, "bind_accounting"):
            _m.bind_accounting(model)
        if hasattr(_m, "bind"):
            _m.bind(model)
    ss = cfg.train.soft_staging
    resume_peek_step = 0
    if ss.enabled and resume_path is not None and (resume_path / "state.json").exists():
        resume_peek_step = int(json.loads((resume_path / "state.json").read_text()).get("step", 0))
    if ss.enabled and ss.bottom_lr_scale == 0.0 and ss.freeze_layers > 0 and ss.start_step <= resume_peek_step:
        apply_hard_freeze(model, ss.freeze_layers)
    params_view = _ParamsOf(model, aux)
    optimizer = build_optimizer(params_view, cfg.train)
    start_step, lineage = 0, []
    init_fp = model_fingerprint(model) if resume_path is None else None  # step-0 parameters (TASK_P6_E1 §3.3)
    resume_check = None
    if resume_path is not None:
        if ss.enabled or cfg.model.stage_adapter.enabled:
            st = C.load_checkpoint(
                resume_path, model, optimizer, map_location=device,
                allow_missing_optim=ss.allow_fresh_optim,
                allow_missing_model_prefixes=("stage_adapter.",) if cfg.model.stage_adapter.enabled else (),
                optim_loader=(lambda opt, osd: load_optimizer_state_remapped(opt, osd, params_view, cfg.train))
                if ss.enabled else None,
            )
        else:
            st = C.load_checkpoint(resume_path, model, optimizer, map_location=device)
        if len(aux) and "_extra" in st and "aux" in st["_extra"]:  # E2 heads and EMA teacher (absent for the baseline)
            aux.load_state_dict(st["_extra"]["aux"])
            for _n, _m in aux.losses.items():
                if hasattr(_m, "load_extra_state"):
                    _m.load_extra_state(st["_extra"].get("aux_extra", {}).get(_n, {}))
        start_step = st["step"]
        lineage = st.get("lineage", []) + [str(resume_path)]
        if st.get("stream_hash") not in (None, mhash):
            raise SystemExit(f"STOP: checkpoint stream hash {st.get('stream_hash')} != data {mhash}")
        # resume state check (TASK_P6_E1 §3.3): step, LR, data position and optimizer state vs the checkpoint
        ofp = optimizer_fingerprint(optimizer)
        if start_step > 0:
            lr_sched = (staged_wsd_lr(start_step, cfg.train.peak_lr, cfg.train.warmup_steps, cfg.decay_start_step(),
                                      cfg.train.total_steps, cfg.train.min_lr, cfg.train.decay_shape,
                                      branch_step=ss.start_step, rewarm_steps=ss.rewarm_steps)
                        if (ss.enabled and ss.rewarm_steps > 0 and start_step > ss.start_step)
                        else wsd_lr(start_step, cfg.train.peak_lr, cfg.train.warmup_steps, cfg.decay_start_step(),
                                    cfg.train.total_steps, cfg.train.min_lr, cfg.train.decay_shape))
        else:
            lr_sched = 0.0
        optim_loaded = st.get("_optim_loaded", True)
        optim_remapped = st.get("_optim_remapped", False)
        resume_check = {
            "checkpoint": str(resume_path), "step": start_step, "ckpt_step": st.get("step"),
            "ckpt_lr": st.get("lr"), "schedule_lr_at_step": lr_sched,
            "lr_match": st.get("lr") is not None and st.get("lr") == lr_sched,
            "ckpt_next_logical_seq": st.get("next_logical_seq"),
            "data_position_match": st.get("next_logical_seq") == start_step * cfg.data.global_batch_seqs,
            "ckpt_optim_fingerprint": st.get("optim_fingerprint"), "loaded_optim_fingerprint": ofp,
            "optim_match": None if (st.get("optim_fingerprint") is None or not optim_loaded or optim_remapped)
            else st.get("optim_fingerprint") == ofp,
            "model_fingerprint": model_fingerprint(model)}
        if ss.enabled or cfg.model.stage_adapter.enabled:
            resume_check["optim_loaded"] = optim_loaded
            resume_check["optim_remapped"] = optim_remapped
        if resume_check["optim_match"] is False:
            raise SystemExit(f"STOP: optimizer state after loading {resume_path} does not match its checkpoint")
        if is_main:
            print(f"resumed from {resume_path} at step {start_step} (micro={micro}, accum={accum}, world={world})")
            print("resume check: " + json.dumps({k: resume_check[k] for k in ("lr_match", "data_position_match",
                                                                              "optim_match")}))
    if world > 1 and len(aux):
        # AuxLossRegistry is outside DDP; broadcast initial/resumed aux weights & controller buffers from rank 0
        for _p in aux.parameters():
            dist.broadcast(_p.data, src=0)
        for _b in aux.buffers():
            dist.broadcast(_b.data, src=0)
    from tcelm.model.model import set_compile
    set_compile(cfg.train.compile, dynamic=bool(cfg.model.two_clock.enabled or cfg.model.lz_pre.enabled))
    if cfg.train.compile and (len(aux) or cfg.model.mtp.enabled) and (cfg.train.diag_every > 0 or cfg.train.e2_monitor_every > 0):
        # The aux gradient dashboard (diagnostic steps) calls autograd.grad(retain_graph=True) through the compiled
        # backward, which compiled backward functions with donated buffers refuse. Donated buffers only reuse
        # memory (no numerical effect); baseline runs (no aux losses) keep them.
        import torch._functorch.config as _fc
        _fc.donated_buffer = False
    ddp_model = model
    if world > 1:
        ddp_model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False,
                                                              gradient_as_bucket_view=True)
    shared_params = [p for p in model.parameters() if p.requires_grad]
    dose_group_of = ["mtp_head" if n.startswith("mtp.") else "embedding" if n.startswith("embed_tokens") else
                     "layers" if n.startswith("layers.") else "other" for n, p in model.named_parameters() if p.requires_grad]

    # ------------------------------------------------------------------ run metadata
    decay_start = cfg.decay_start_step()
    total = cfg.train.total_steps
    end_step = total if cfg.train.stop_after_steps <= 0 else min(total, start_step + cfg.train.stop_after_steps)
    stop_at = cfg.train.stop_at_step
    if stop_at > 0:
        if stop_at >= total:
            raise SystemExit(f"stop_at_step {stop_at} must be < total_steps {total}")
        if start_step > stop_at:
            raise SystemExit(f"run {cfg.run.name} is at step {start_step}, past stop_at_step {stop_at}")
        end_step = min(end_step, stop_at)
    probe = stop_at > 0 and end_step == stop_at and world == 1  # stop probe: loss of update stop_at+1, no update
    dev_name = torch.cuda.get_device_name()
    acct = accounting_report(model, cfg.data.seq_len, aux)
    if ss.enabled and ss.freeze_layers > 0 and ss.bottom_lr_scale == 0.0:
        acct = dict(acct, staging=staged_flops_factor(model, cfg.data.seq_len, ss.freeze_layers))
    peak = peak_flops(dev_name) * world
    flops_dm = None
    if cfg.train.log_doc_masked_flops:  # audit item 1b (D-085): attention FLOPs at the stream's document-masked context
        from tcelm.hooks.flops import stream_mean_ctx

        probe_steps = sorted({int(x) for x in np.linspace(0, max(total - 1, 0), 16)})
        mc = stream_mean_ctx(source, [i for st in probe_steps for i in plan.step_sequences(st)])
        flops_dm = accounting_report(model, cfg.data.seq_len, aux, mean_ctx=mc)["train_flops_per_token_total"]
        acct = dict(acct, flops_per_token_doc_masked=flops_dm, mean_ctx_doc_masked=mc)
    aux_trainable = [p for p in aux.parameters() if p.requires_grad]  # audit item 2: trained by the optimizer
    masked_rows = slow_head_rows(model) if (cfg.model.slow_heads.enabled and cfg.model.slow_heads.no_decay_masked) \
        else []  # audit item 4
    if is_main:
        env = {"git": git_info(), "container_digest": container_digest(), "libraries": library_versions(),
               "world_size": world, "micro_batch_seqs": micro, "grad_accum": accum, "data_manifest_hash": mhash,
               "accounting": acct, "peak_bf16_flops_total": peak, "argv": sys.argv, "resume_from": str(resume_path),
               "hostname": os.uname().nodename, "start_step": start_step, "end_step": end_step,
               "decay_start": decay_start, "lineage": lineage, "branch_of": cfg.run.branch_of,
               "stop_at_step": stop_at, "init_seed": cfg.train.init_seed, "init_param_fingerprint": init_fp,
               "resume_check": resume_check,
               "data_check": {
                   "step0_batch_sha256": batch_sha256(source, plan, 0),
                   "start_step_batch_sha256": batch_sha256(source, plan, start_step) if start_step < total else None}}
        atomic_write_json(run_dir / f"env_step{start_step:06d}.json", env)
        (run_dir / f"nvidia-smi_step{start_step:06d}.txt").write_text(nvidia_smi_q())
        print(json.dumps({k: env[k] for k in ("world_size", "micro_batch_seqs", "grad_accum", "start_step",
                                              "end_step", "decay_start")}))
    logger = JsonlLogger(run_dir / "metrics.jsonl", is_main)
    if resume_check is not None:
        logger.log({"step": start_step, "event": "resume_check", "time": time.time(),
                    **{k: resume_check[k] for k in ("lr_match", "data_position_match", "optim_match", "ckpt_lr",
                                                    "schedule_lr_at_step", "loaded_optim_fingerprint")}})
    gpu = GpuSampler() if is_main else None
    exports = export_steps(cfg)
    if world > 1:
        dist.barrier()

    loader = TrainLoader(source, plan, rank, world, micro, start_step, end_step + 1 if probe else end_step)
    tps = cfg.tokens_per_step()
    model.train()
    t_last = time.time()
    last_ckpt_time = time.time()
    result = {"steps": [], "preempted": False}
    reached_stop, probe_rec = stop_at > 0 and start_step == stop_at, None
    _install_stop_handlers()

    def aux_extra():
        if not len(aux):
            return None  # baseline: nothing extra in the checkpoint
        return {"aux": aux.state_dict(),
                "aux_extra": {n: m.extra_state() for n, m in aux.losses.items() if hasattr(m, "extra_state")}}

    monitor = None
    if cfg.train.e2_monitor_every > 0 and len(aux) and is_main and any(hasattr(_m, "heads") for _m in aux.losses.values()):
        from tcelm.e2.monitor import E2Monitor

        monitor = E2Monitor(cfg, device)

    def ckpt_state(upd: int, lr_now: float, **extra) -> dict:
        return {"tokens": upd * tps, "next_logical_seq": upd * cfg.data.global_batch_seqs, "stream_hash": mhash,
                "lr": lr_now, "decay_start": decay_start, "total_steps": total, "lineage": lineage,
                "config_name": cfg.run.name, "world_size": world, "micro": micro,
                "optim_fingerprint": optimizer_fingerprint(optimizer), **extra}

    for step, mbs in loader:
        # ---------------- graceful stop (between steps on DDP; also between micro-batches on a single GPU)
        if _agree(_STOP["flag"], world, device):
            aborted = True
        else:
            aborted = False
        update = step + 1  # the update-th optimizer update
        if probe and update == stop_at + 1:
            # ---------------- stop probe (TASK_P6_E1 §3.3): this update's loss with the stopped weights, computed
            # exactly as in training (same forward, micro-batches and reduction) but without a backward pass or an
            # optimizer step. Parameters, optimizer state and the stop checkpoint are untouched.
            diag_p = cfg.train.diag_every > 0 and (update % cfg.train.diag_every == 0 or update == 1)
            ce_p = torch.zeros((), device=device)
            z_p = torch.zeros((), device=device)
            if not aborted:
                model.prepare_weights(torch.bfloat16)
                for i, mb in enumerate(mbs):
                    if _STOP["flag"]:
                        aborted = True
                        break
                    mb = mb.to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = ddp_model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen,
                                        z_coef=cfg.train.z_loss, ce_chunk=cfg.train.ce_chunk_tokens,
                                        collect_diag=diag_p and i == 0,
                                        return_hidden_layers=aux.hidden_layers or None,
                                        mtp_labels=mtp_labels_from(mb.labels, mb.cu_seqlens) if model.mtp else None,
                                        meta_ids=meta_ids_for(mb, cfg, update),
                                        input_gaps=mb.input_gaps, target_gaps=mb.target_gaps)
                    ce_p += out.ce.detach() / len(mbs)
                    z_p += out.z.detach() / len(mbs)
                    del out
                model.release_weights()
            if aborted:  # the stop checkpoint exists; the probe reruns on the next boot
                logger.log({"step": step, "event": "stopped", "signal": _STOP["sig"], "time": time.time()})
                result["preempted"] = True
                break
            probe_rec = {"step": update, "event": "stop_probe", "loss": ce_p.item() + cfg.train.z_loss * z_p.item(),
                         "ce": ce_p.item(), "z_loss": z_p.item(), "time": time.time()}
            logger.log(probe_rec)
            if is_main:
                print(f"stop probe: step {update} loss {probe_rec['loss']:.7f} (no update)", flush=True)
            break
        if ss.enabled and ss.bottom_lr_scale == 0.0 and ss.freeze_layers > 0 and update > ss.start_step \
                and model._frozen_bottom_layers == 0:
            apply_hard_freeze(model, ss.freeze_layers)
            shared_params = [p for p in model.parameters() if p.requires_grad]
            dose_group_of = ["mtp_head" if n.startswith("mtp.") else "embedding" if n.startswith("embed_tokens") else
                             "layers" if n.startswith("layers.") else "other"
                             for n, p in model.named_parameters() if p.requires_grad]
        if ss.enabled and ss.rewarm_steps > 0:
            lr = staged_wsd_lr(update, cfg.train.peak_lr, cfg.train.warmup_steps, decay_start, total,
                               cfg.train.min_lr, cfg.train.decay_shape, branch_step=ss.start_step,
                               rewarm_steps=ss.rewarm_steps)
        else:
            lr = wsd_lr(update, cfg.train.peak_lr, cfg.train.warmup_steps, decay_start, total, cfg.train.min_lr,
                        cfg.train.decay_shape)
        for g in optimizer.param_groups:
            if ss.enabled and g.get("name", "").startswith("bot_"):
                if update > ss.start_step:
                    g["lr"] = lr * float(ss.bottom_lr_scale)
                    if ss.bottom_lr_scale == 0.0:
                        g["weight_decay"] = 0.0
                else:
                    g["lr"] = lr
            else:
                g["lr"] = lr * g.get("lr_scale", 1.0)
        if model.lz_pre is not None:
            model.set_lz_step(update)
        diag_step = cfg.train.diag_every > 0 and (update % cfg.train.diag_every == 0 or update == 1)
        if diag_step:
            w_before = {n: p.detach().clone() for n, p in model.named_parameters()}
        ce_acc = torch.zeros((), device=device)
        z_acc = torch.zeros((), device=device)
        mtp_acc = torch.zeros((), device=device)
        gap_acc = torch.zeros((), device=device)
        has_gap_ce = False
        aux_acc: dict = {}
        aux_coef_used: dict = {}
        aux_items: dict = {}
        aux_item_cnt: dict[str, int] = {}
        lz_acc: dict = {}
        lz_cnt: dict[str, int] = {}
        tc_acc: dict = {}
        tc_cnt: dict[str, int] = {}
        diag, dash = {}, {}
        t0 = time.time()
        model.prepare_weights(torch.bfloat16)  # bf16 weight copies for this step's micro-batches
        # E2 realized-dose logging (TASK_roadmap_2026-12-04 N1): on monitor steps the auxiliary gradient (lambda * aux,
        # or the weighted MTP term) is accumulated separately over the micro-batches, so the ratio is taken on the
        # global-batch mean gradients the optimizer uses; it is added back before clipping (same update up to fp order)
        tc_cfg = cfg.model.two_clock
        has_tc_aux = bool(
            tc_cfg.enabled and tc_cfg.mode == "h3_dynamic" and float(tc_cfg.dyn_rate_loss_weight) > 0.0
        )
        dose_step = (cfg.train.e2_monitor_every > 0 and (len(aux) > 0 or model.mtp is not None or has_tc_aux)
                     and update % cfg.train.e2_monitor_every == 0)
        dose_acc = [torch.zeros_like(p, dtype=torch.float32) for p in shared_params] if dose_step else None
        ctrl_names = [n for n, m in aux.losses.items() if getattr(m, "controller", None)]
        separate_ctrl_dose = bool(
            dose_step and ctrl_names and (len(aux) > 1 or model.mtp is not None or has_tc_aux)
        )
        ctrl_dose_acc = (
            {cn: [torch.zeros_like(p, dtype=torch.float32) for p in shared_params] for cn in ctrl_names}
            if separate_ctrl_dose
            else {}
        )
        dose_rec: dict = {}
        dose_mb: list = []  # per micro-batch {group: (ce_sq, aux_sq)} on dose steps
        # Loop per-step scheduling (Lesson 2: guaranteed k=1 in every optimizer step;
        # Self-Depth Distillation & training-time Last-Loop KV pass are parked/removed from pretraining).
        tc_loop_on = bool(tc_cfg.enabled and int(tc_cfg.loop_max_steps) > 1 and model.tc_loop is not None)
        tc_dyn_cool = bool(
            has_tc_aux
            and (
                bool(getattr(tc_cfg, "dyn_cooldown_decay", False))
                or getattr(tc_cfg, "dyn_version", "v2") == "v4"
            )
        )
        tc_aux_scale = (
            wsd_cooldown_scale(
                update, decay_start, total, cfg.train.peak_lr, cfg.train.min_lr, cfg.train.decay_shape,
                cooldown_floor=0.0,
            )
            if tc_dyn_cool
            else 1.0
        )
        mb_loop_steps: list[int] | None = None
        tc_loop_t1_locked = False
        if tc_loop_on:
            t1_lock_steps = (
                int(getattr(tc_cfg, "loop_t1_warmup_steps", 0))
                if int(getattr(tc_cfg, "loop_t1_warmup_steps", 0)) > 0
                else int(round(float(getattr(tc_cfg, "loop_t1_warmup_frac", 0.0)) * total))
            )
            tc_loop_t1_locked = bool(t1_lock_steps > 0 and update <= t1_lock_steps)
            s_opts = [int(v) for v in (tc_cfg.loop_train_steps or [1])]
            if tc_loop_t1_locked:
                mb_loop_steps = [1] * len(mbs)
                model.set_tc_loop_schedule_info(1, 1.0)
            else:
                cur_max_t = max(s_opts)
                if tc_cfg.loop_one_loop_microbatch:
                    if 1 in s_opts and len(mbs) >= len(s_opts):
                        # Exact balanced rotation across all loop counts: guarantees k=1 in every optimizer step
                        # while preserving exact uniform marginal AND rotating i=0 across T for diag_step.
                        rot = step if (len(mbs) % len(s_opts) == 0) else (step * len(mbs))
                        mb_loop_steps = [s_opts[(rot + j) % len(s_opts)] for j in range(len(mbs))]
                        f_max = (
                            float(mb_loop_steps.count(cur_max_t)) / float(len(mbs))
                            if (len(mbs) % len(s_opts) == 0)
                            else float(s_opts.count(cur_max_t)) / float(max(1, len(s_opts)))
                        )
                    elif len(mbs) >= 2:
                        non_one = [v for v in s_opts if v > 1] or s_opts
                        n_rem = len(mbs) - 1
                        base_off = (step * n_rem) % len(non_one)
                        mb_loop_steps = [1] + [non_one[(base_off + j) % len(non_one)] for j in range(n_rem)]
                        f_max = float(non_one.count(cur_max_t) * n_rem) / float(len(non_one) * len(mbs))
                    elif world > 1 and (step % world) == rank:
                        mb_loop_steps = [1]
                        f_max = float(s_opts.count(cur_max_t)) / float(max(1, len(s_opts)))
                    else:
                        mb_loop_steps = [s_opts[step % len(s_opts)]]
                        f_max = float(s_opts.count(cur_max_t)) / float(max(1, len(s_opts)))
                else:
                    f_max = float(s_opts.count(cur_max_t)) / float(max(1, len(s_opts)))
                model.set_tc_loop_schedule_info(cur_max_t, f_max)
        for i, mb in enumerate(mbs):
            aux_total = None
            parts = {}
            if aborted or (world == 1 and _STOP["flag"]):
                aborted = True
                break
            if tc_loop_on and mb_loop_steps is not None:
                model.set_tc_loop_steps(mb_loop_steps[i])
            mb = mb.to(device)
            last = i == len(mbs) - 1
            sync_ctx = ddp_model.no_sync() if (world > 1 and not last) else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_model(mb.input_ids, mb.cu_seqlens, labels=mb.labels, max_seqlen=mb.max_seqlen,
                                    z_coef=cfg.train.z_loss, ce_chunk=cfg.train.ce_chunk_tokens,
                                    collect_diag=diag_step and i == 0,
                                    return_hidden_layers=aux.hidden_layers or None,
                                    mtp_labels=mtp_labels_from(mb.labels, mb.cu_seqlens) if model.mtp else None,
                                    meta_ids=meta_ids_for(mb, cfg, update),
                                    input_gaps=mb.input_gaps, target_gaps=mb.target_gaps,
                                    tc_aux_scale=tc_aux_scale)
                    loss = out.loss
                    if len(aux):
                        aux_total, parts = aux.compute(out, mb, update)
                        if aux_total is not None:
                            loss = loss + aux_total
                        for k, (li, lam) in parts.items():
                            aux_acc[k] = aux_acc.get(k, 0.0) + li.detach() / len(mbs)
                            aux_coef_used[k] = float(lam)
                        for _n, _m in aux.losses.items():
                            for _k, _v in getattr(_m, "log_items", {}).items():
                                _ak = f"{_n}/{_k}"
                                aux_items[_ak] = aux_items.get(_ak, 0.0) + _v
                                aux_item_cnt[_ak] = aux_item_cnt.get(_ak, 0) + 1
                        if diag_step and i == 0:
                            dash = AuxLossRegistry.grad_dashboard(out.loss, parts, shared_params)
                aux_part = None
                if dose_step:
                    aux_part = aux_total
                    if out.mtp_loss is not None:
                        aux_part = out.mtp_loss if aux_part is None else aux_part + out.mtp_loss
                    if out.tc_aux_loss is not None and out.tc_aux_loss.requires_grad:
                        aux_part = out.tc_aux_loss if aux_part is None else aux_part + out.tc_aux_loss
                ga, prev = None, None
                if aux_part is not None and aux_part.requires_grad:
                    # logging only: the auxiliary gradient at the backbone (does not touch .grad); the update below is
                    # the normal full backward, so dose steps train exactly like other steps
                    ga = torch.autograd.grad(aux_part / len(mbs), shared_params, retain_graph=True, allow_unused=True)
                    for acc, gg in zip(dose_acc, ga):
                        if gg is not None:
                            acc += gg.float()
                    # per-micro-batch ratio (the calibration's convention, D-053): .grad before this backward
                    prev = [p.grad.detach().clone() if p.grad is not None else None for p in shared_params]
                if separate_ctrl_dose:
                    # Isolate each controlled aux loss's own backbone grad so fixed aux losses (e.g. latent_fm)
                    # cannot skew D-062's dose estimate when lowering steady-state target (e.g. target=0.02).
                    for cn in ctrl_names:
                        if cn in parts:
                            li_c, lam_c = parts[cn]
                            if lam_c != 0.0 and li_c.requires_grad:
                                gc = torch.autograd.grad(
                                    (lam_c * li_c) / len(mbs), shared_params, retain_graph=True, allow_unused=True
                                )
                                for acc, gg in zip(ctrl_dose_acc[cn], gc):
                                    if gg is not None:
                                        acc += gg.float()
                (loss / len(mbs)).backward()
                if ga is not None:
                    if world == 1 or not last:
                        dose_mb.append(_group_sq_mb(shared_params, ga, prev, dose_group_of))
                    del ga, prev
            ce_acc += out.ce.detach() / len(mbs)
            z_acc += out.z.detach() / len(mbs)
            if out.mtp_ce is not None:
                mtp_acc += out.mtp_ce.detach() / len(mbs)
            if out.gap_ce is not None:
                gap_acc += out.gap_ce.detach() / len(mbs)
                has_gap_ce = True
            if out.lz_stats:
                for _lk, _lv in out.lz_stats.items():
                    lz_acc[_lk] = lz_acc.get(_lk, 0.0) + float(_lv)
                    lz_cnt[_lk] = lz_cnt.get(_lk, 0) + 1
            if out.tc_stats:
                for _tk, _tv in out.tc_stats.items():
                    tc_acc[_tk] = tc_acc.get(_tk, 0.0) + float(_tv)
                    tc_cnt[_tk] = tc_cnt.get(_tk, 0) + 1
            if diag_step and i == 0:
                diag = out.diag
        if tc_loop_on:
            model.set_tc_loop_steps(None)
            model.set_tc_loop_schedule_info(None)
        if aborted:
            optimizer.zero_grad(set_to_none=True)
            model.release_weights()
            have = (C.ckpt_dir(run_dir, step) / "COMPLETE").exists()
            if is_main and step > 0 and not have:
                lr_prev = (staged_wsd_lr(step, cfg.train.peak_lr, cfg.train.warmup_steps, decay_start, total,
                                         cfg.train.min_lr, cfg.train.decay_shape, branch_step=ss.start_step,
                                         rewarm_steps=ss.rewarm_steps)
                           if (ss.enabled and ss.rewarm_steps > 0 and step > ss.start_step)
                           else wsd_lr(step, cfg.train.peak_lr, cfg.train.warmup_steps, decay_start, total,
                                       cfg.train.min_lr, cfg.train.decay_shape))
                t_s = time.time()
                p = C.save_checkpoint(run_dir, step, model, optimizer, ckpt_state(step, lr_prev, preempted=True),
                                      extra=aux_extra())
                C.prune_checkpoints(run_dir, cfg.train.ckpt_keep)
                _say(f"[trainer] stop checkpoint {p} ({time.time() - t_s:.1f}s); resume with --resume auto")
            elif is_main:
                _say(f"[trainer] stop requested; checkpoint for step {step} already exists")
            if world > 1:
                dist.barrier()
            logger.log({"step": step, "event": "stopped", "signal": _STOP["sig"], "time": time.time()})
            result["preempted"] = True
            break
        if world > 1:
            for t in (ce_acc, z_acc, mtp_acc, gap_acc):
                dist.all_reduce(t, op=dist.ReduceOp.AVG)
            if aux_trainable:
                # AuxLossRegistry lives outside DDP; average trainable aux-head grads across ranks before clip/step
                for _p in aux_trainable:
                    if _p.grad is not None:
                        dist.all_reduce(_p.grad, op=dist.ReduceOp.AVG)
        if dose_step:
            if world > 1:
                for acc in dose_acc:
                    dist.all_reduce(acc, op=dist.ReduceOp.AVG)
                for _cn in ctrl_dose_acc:
                    for acc in ctrl_dose_acc[_cn]:
                        dist.all_reduce(acc, op=dist.ReduceOp.AVG)
            # global-batch mean gradients: |grad aux|, |grad CE|, their ratio and cosine per group (planning-agent
            # decisions 2026-12-04 pm §2; logging only)
            sq = {g: [0.0, 0.0, 0.0] for g in ("embedding", "layers", "other", "backbone", "mtp_head")}
            for p, acc, gname in zip(shared_params, dose_acc, dose_group_of):
                # .grad holds CE + aux (the normal update); the CE part is .grad - aux (logging only)
                ce = (p.grad.float() - acc) if p.grad is not None else torch.zeros_like(acc)
                c2, a2, dt = float(ce.pow(2).sum()), float(acc.pow(2).sum()), float((ce * acc).sum())
                for k in ((gname,) if gname == "mtp_head" else (gname, "backbone")):
                    sq[k][0] += c2
                    sq[k][1] += a2
                    sq[k][2] += dt
            ctrl_ratios: dict[str, float] = {}
            if ctrl_dose_acc and sq["backbone"][0] > 0:
                bb_ce_norm = sq["backbone"][0] ** 0.5
                for _cn, _accs in ctrl_dose_acc.items():
                    _a2 = sum(
                        float(a.pow(2).sum()) for a, gname in zip(_accs, dose_group_of) if gname != "mtp_head"
                    )
                    ctrl_ratios[_cn] = (_a2 ** 0.5) / max(bb_ce_norm, 1e-30)
            dose_rec = {f"dose/ratio_{g}": (v[1] ** 0.5) / max(v[0] ** 0.5, 1e-30) for g, v in sq.items() if v[0] > 0}
            dose_rec.update({f"dose/aux_norm_{g}": v[1] ** 0.5 for g, v in sq.items() if v[0] > 0})
            dose_rec.update({f"dose/ce_norm_{g}": v[0] ** 0.5 for g, v in sq.items() if v[0] > 0})
            dose_rec.update({f"dose/cos_{g}": v[2] / max((v[0] * v[1]) ** 0.5, 1e-30) for g, v in sq.items()
                             if v[0] > 0 and v[1] > 0})
            for _cn, _cr in ctrl_ratios.items():
                dose_rec[f"dose/ratio_ctrl_{_cn}"] = _cr
            for g in ("embedding", "layers", "other", "backbone"):
                r = [m[g][1] ** 0.5 / max(m[g][0] ** 0.5, 1e-30) for m in dose_mb if m.get(g, (0.0, 0.0))[0] > 0]
                if r:
                    dose_rec[f"dose/mb_median_ratio_{g}"] = float(np.median(r))
            dose_acc, ctrl_dose_acc, dose_mb = None, {}, []
            for _name, _m in aux.losses.items():  # D-054: the controller acts on the global-batch backbone dose
                if getattr(_m, "controller", None) and "dose/ratio_backbone" in dose_rec \
                        and update >= aux.schedules[_name].warmup_steps:
                    _sched = aux.schedules[_name]
                    _d_hat = ctrl_ratios.get(_name, dose_rec["dose/ratio_backbone"])
                    if getattr(_sched, "in_cooldown", lambda _s: False)(update):
                        # Freeze ctrl_lam during WSD cooldown so ControlledSchedule scales effective_lambda -> 0
                        # cleanly in lockstep with LR without D-062 fighting the decay.
                        _cscale = _sched.cooldown_scale(update)
                        dose_rec.update({
                            "ctrl/lambda": float(_m.ctrl_lam),
                            "ctrl/effective_lambda": float(_m.ctrl_lam) * _cscale,
                            "ctrl/cooldown_scale": _cscale,
                            "ctrl/d_hat": float(_d_hat),
                            "ctrl/cooldown_frozen": 1.0,
                        })
                    else:
                        _upd = _m.dose_update(_d_hat)
                        _upd["ctrl/effective_lambda"] = float(_m.ctrl_lam)
                        _upd["ctrl/cooldown_scale"] = 1.0
                        _upd["ctrl/cooldown_frozen"] = 0.0
                        dose_rec.update(_upd)
                        if world > 1:
                            dist.broadcast(_m.ctrl_lam, src=0)
                            dist.broadcast(_m.ctrl_rbar, src=0)
        model.release_weights()
        grad_norm, gn_aux = clip_gradients(shared_params, aux_trainable, cfg.train.grad_clip, cfg.train.clip_aux)
        row_snap = snapshot_rows(masked_rows) if masked_rows else None
        optimizer.step()
        if row_snap:
            restore_rows(row_snap)
        optimizer.zero_grad(set_to_none=True)
        if len(aux):
            for _m in aux.losses.values():
                if hasattr(_m, "after_optimizer_step"):
                    _m.after_optimizer_step(model, update)
        torch.cuda.synchronize()
        step_time = time.time() - t0
        wall = time.time() - t_last
        t_last = time.time()

        ce_v, gn_v = ce_acc.item(), grad_norm.item()
        rec = {"step": update, "tokens": update * tps, "lr": lr, "loss": ce_v + cfg.train.z_loss * z_acc.item(),
               "ce": ce_v, "z_loss": z_acc.item(), "grad_norm": gn_v, "step_time": step_time, "wall_time": wall,
               "tokens_per_s": tps / step_time, "mfu": acct["train_flops_per_token_total"] * tps / step_time / peak,
               "mem_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
               "mem_reserved_gb": torch.cuda.memory_reserved() / 2**30, "time": time.time()}
        if gn_aux is not None:
            rec["grad_norm_aux"] = gn_aux.item()
        if has_gap_ce:
            rec["gap_ce"] = gap_acc.item()
        if flops_dm is not None:
            rec["mfu_doc_masked"] = flops_dm * tps / step_time / peak
        if model.mtp is not None:
            rec["mtp_ce"] = mtp_acc.item()
        for k, v in aux_acc.items():
            rec[f"aux/{k}"] = float(v)
            rec[f"aux/{k}_coef"] = aux_coef_used.get(k, aux.schedules[k](update))
        for k, v in aux_items.items():
            rec[f"aux/{k}"] = float(v) / max(1, aux_item_cnt.get(k, 1))
        for k, v in lz_acc.items():
            rec[f"lz/{k}"] = float(v) / max(1, lz_cnt.get(k, 1))
        for k, v in tc_acc.items():
            rec[f"tc/{k}"] = float(v) / max(1, tc_cnt.get(k, 1))
        if tc_loop_on:
            rec["tc/loop_t1_locked"] = 1.0 if tc_loop_t1_locked else 0.0
        if monitor is not None and update % cfg.train.e2_monitor_every == 0:
            for _m in aux.losses.values():
                if hasattr(_m, "heads"):
                    _tm = time.time()
                    rec.update({f"e2_monitor/{k}": v for k, v in monitor(model, _m, update).items()})
                    rec["e2_monitor/seconds"] = time.time() - _tm
        if gpu is not None:
            rec.update(gpu.latest)
        if diag_step:
            rec.update(_diag_record(diag, model, w_before))
            rec.update({f"dash/{k}": v for k, v in dash.items()})
        if dose_rec:
            rec.update(dose_rec)
        if not math.isfinite(ce_v) or not math.isfinite(gn_v):
            rec["nonfinite"] = True
        torch.cuda.reset_peak_memory_stats()

        # ---------------- validation (rank 0; other ranks wait at a barrier)
        do_val = cfg.train.val_every > 0 and (update % cfg.train.val_every == 0 or update == end_step) \
            and not cfg.data.synthetic
        if do_val and is_main:
            tv = time.time()
            ev = evaluate(model, cfg, device, cfg.data.val_sets, cfg.train.val_max_tokens) or {}
            for k, v in ev.items():
                rec[f"val/{k}/loss"] = v["loss"]
                rec[f"val/{k}/bpb"] = v["bpb"]
            rec["val_time"] = time.time() - tv
        if do_val and world > 1:
            dist.barrier()
        logger.log(rec)
        result["steps"].append({"step": update, "loss": rec["loss"], "ce": ce_v})
        if is_main and (update % cfg.train.log_every == 0 or update == 1):
            print(f"step {update:6d} | loss {rec['loss']:.4f} ce {ce_v:.4f} | gn {gn_v:.3f} | lr {lr:.2e} | "
                  f"{rec['tokens_per_s']:,.0f} tok/s | mfu {rec['mfu']:.3f} | {rec['mem_alloc_gb']:.1f} GB"
                  + (f" | val {rec.get('val/' + cfg.data.val_sets[0] + '/loss', float('nan')):.4f}"
                     if 'val_time' in rec else ""), flush=True)

        # ---------------- checkpoints / exports
        milestone = update in set(cfg.train.ckpt_milestones) or update == total or update == stop_at
        periodic = cfg.train.ckpt_every > 0 and update % cfg.train.ckpt_every == 0
        if cfg.train.ckpt_every_minutes > 0:
            periodic = _agree(periodic or time.time() - last_ckpt_time >= 60 * cfg.train.ckpt_every_minutes,
                              world, device)
        is_end = update == end_step
        if is_main and (milestone or periodic or is_end):
            p = C.save_checkpoint(run_dir, update, model, optimizer, ckpt_state(update, lr), extra=aux_extra(),
                                  milestone=milestone)
            C.prune_checkpoints(run_dir, cfg.train.ckpt_keep)
            print(f"  saved {p}", flush=True)
        if milestone or periodic or is_end:
            last_ckpt_time = time.time()
        if is_main and update == total and cfg.train.export_final and update not in exports:
            exports[update] = f"final_{update * tps / 1e9:g}B"
        if is_main and update in exports:
            from tcelm.eval.export_hf import export_state_dict

            phase = "stable" if update <= decay_start else ("decayed" if update == total else "decay")
            export_state_dict(cfg.model, {k: v.detach().cpu() for k, v in model.state_dict().items()},
                              run_dir / "exports" / f"{exports[update]}_{phase}_step{update:06d}",
                              meta={"step": update, "tokens": update * tps, "phase": phase, "run": cfg.run.name},
                              tokenizer=cfg.data.tokenizer)
        if is_main and update == total:
            atomic_write_json(run_dir / "DONE", {"step": update, "tokens": update * tps,
                                                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        if world > 1 and (milestone or periodic or is_end):
            dist.barrier()
        if update == stop_at:
            reached_stop = True
        if not math.isfinite(ce_v):
            if is_main:
                print("STOP: non-finite loss", flush=True)
            break
    loader.close()
    if is_main and reached_stop and not result["preempted"] and (probe_rec is not None or not probe):
        atomic_write_json(run_dir / f"STOPPED_AT_{stop_at:06d}.json",
                          {"step": stop_at, "tokens": stop_at * tps, "stop_probe": probe_rec,
                           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        print(f"stopped at step {stop_at} (stop_at_step); marker STOPPED_AT_{stop_at:06d}.json", flush=True)
    if gpu:
        gpu.stop()
    if world > 1:
        dist.destroy_process_group()
    return result


class _ParamsOf(torch.nn.Module):
    """Optimizer view over model + aux-loss parameters (aux heads are trained, EMA copies are not)."""

    def __init__(self, model, aux):
        super().__init__()
        self.model = model
        self.aux = aux

    def named_parameters(self, *a, **k):
        for n, p in self.model.named_parameters():
            yield n, p
        for n, p in self.aux.named_parameters():
            yield "aux." + n, p


def _param_category(name: str) -> str:
    if "embed_tokens" in name:
        return "embedding"
    if "norm" in name:
        return "norms"
    if "A_log" in name or "dt_bias" in name:
        return "deltanet_decay"
    if "linear_attn" in name:
        return "deltanet"
    if "self_attn" in name:
        return "attention"
    if "mlp" in name:
        return "mlp"
    return "other"


@torch.no_grad()
def _diag_record(diag: dict, model, w_before: dict) -> dict:
    rec = {}
    for layer, d in diag.items():
        for k, v in d.items():
            rec[f"diag/L{layer:02d}/{k}"] = float(v)
    num, den = {}, {}
    for n, p in model.named_parameters():
        if n not in w_before:
            continue
        c = _param_category(n)
        q = w_before[n]
        num[c] = num.get(c, 0.0) + float((p.detach() - q).float().pow(2).sum())
        den[c] = den.get(c, 0.0) + float(q.float().pow(2).sum())
    for c in num:
        rec[f"diag/update_ratio/{c}"] = (num[c] / max(den[c], 1e-30)) ** 0.5
    return rec


def _synthetic_stream(cfg: Config):
    """Tests only: deterministic documents from a sparse random Markov chain over 2,000 symbols
    (learnable structure, so the loss keeps decreasing like on real text) in a temporary memmap."""
    import tempfile

    n = max(64 * cfg.data.seq_len * cfg.data.global_batch_seqs + cfg.data.seq_len + 1, 20_000_000)
    d = Path(tempfile.gettempdir()) / f"tcelm_synth_markov_{cfg.model.vocab_size}_{n}"
    if not (d / "doc_index.npy").exists():
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(1234)
        V = min(2000, cfg.model.vocab_size - 1)
        succ = rng.integers(1, V + 1, size=(V + 1, 4))      # each symbol has 4 likely successors
        p = np.array([0.55, 0.25, 0.1, 0.05])
        choice = rng.choice(5, size=n, p=np.append(p, 0.05))  # 5 = uniform random symbol
        rnd = rng.integers(1, V + 1, size=n)
        toks = np.empty(n, dtype=np.int64)
        toks[0] = 1
        for i in range(1, n):
            c = choice[i]
            toks[i] = succ[toks[i - 1], c] if c < 4 else rnd[i]
        lens = rng.integers(50, 3000, size=n // 50)
        starts = np.concatenate([[0], np.cumsum(lens)])
        starts = starts[starts < n]
        toks[starts[1:] - 1] = 0
        tmp = d / "shard_00000.bin.tmp"
        toks.astype(np.uint16).tofile(tmp)
        os.replace(tmp, d / "shard_00000.bin")
        np.save(d / "doc_index.npy", starts.astype(np.int64))
    return TokenStream(d)


def launch_guard(cfg, allow_dirty: bool, repo_root: Path | None = None) -> dict:
    """Audit item 8 (D-085): refuse to train from a dirty tree unless allowed (--allow-dirty or TCELM_ALLOW_DIRTY=1).
    Dirty = changes to tracked files, or untracked files under src/ or configs/train/ (code a run could import or
    read). When allowed, the run directory gets git_diff.patch (git diff HEAD) and untracked.txt (every untracked,
    not ignored file); a clean tree writes nothing. Returns what was found."""
    import subprocess

    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]

    def git(*args) -> str | None:
        try:
            return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL).decode()
        except Exception:
            return None

    tracked = git("status", "--porcelain", "--untracked-files=no")
    if tracked is None:  # not a git checkout (e.g. an unpacked copy): nothing to check
        return {"git": False}
    untracked = [f for f in (git("ls-files", "--others", "--exclude-standard") or "").splitlines() if f]
    code = [f for f in untracked if f.startswith(("src/", "configs/train/"))]
    dirty = bool(tracked.strip()) or bool(code)
    if dirty and not allow_dirty:
        raise SystemExit("[trainer] refusing to train from a dirty tree (" + (
            f"tracked changes: {len(tracked.splitlines())}" if tracked.strip() else "") + (
            f" untracked code: {code[:5]}" if code else "") + "); commit, or pass --allow-dirty (TCELM_ALLOW_DIRTY=1) "
            "to record the diff in the run directory")
    if dirty and int(os.environ.get("RANK", "0")) == 0:
        run_dir = Path(cfg.run.out_dir) / cfg.run.name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "git_diff.patch").write_text(git("diff", "HEAD") or "")
        (run_dir / "untracked.txt").write_text("\n".join(untracked) + ("\n" if untracked else ""))
    return {"git": True, "dirty": dirty, "tracked_changes": bool(tracked.strip()), "untracked_code": code}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-dirty", action="store_true",
                    help="train from a dirty tree; git_diff.patch and untracked.txt go into the run directory")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    launch_guard(cfg, a.allow_dirty or os.environ.get("TCELM_ALLOW_DIRTY", "") == "1")
    from tcelm.utils import limit_gpu_memory

    frac = limit_gpu_memory()
    if frac:
        print(f"[trainer] PyTorch GPU memory capped at {frac:.0%} of device memory (TCELM_GPU_MEM_FRACTION)")
    res = train(cfg)
    if res.get("preempted"):
        sys.exit(EXIT_PREEMPTED)


if __name__ == "__main__":
    main()
