"""Typed run configuration. YAML files under configs/ are merged into these dataclasses.

Conventions
- A run config is one YAML with top-level keys `model`, `data`, `train`, `aux`, `run`.
- `include:` lists other YAML files merged first (later files and CLI overrides win).
- CLI overrides use dotted keys: `train.peak_lr=2e-3 model.mtp.enabled=true`.
- The fully resolved config is written to runs/<run>/config.resolved.yaml.
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MTPConfig:
    enabled: bool = False
    num_layers: int = 1          # 1-layer MTP head predicting token t+2
    loss_weight: float = 0.3     # only used when enabled (E2 control)


@dataclass
class MimeticAttnConfig:
    """Head-start screen S2 (HS-13; docs/headstart_S2_construction.md): mimetic initialization (Trockman & Kolter
    2023) of the gated-attention layers, adapted to GQA, the gated query, QK-norm and partial RoPE. After the base init,
    from its own RNG stream (init_seed + 4_000_003), it overwrites only the query half of q_proj, k_proj, v_proj and
    o_proj, so that W_Q,h W_K,g^T ~ (a1 Z_h + b1 I) P_g and W_V,g W_O,h ~ P'_g (a2 Z'_h - b2 I) for query head h and its
    KV group g; P_g, P'_g project onto random head_dim-dim subspaces shared by the group's heads and
    (a, b) = (alpha, beta) / |(alpha, beta)|, so only the ratios matter. v_scale / o_scale multiply the baseline's
    value / o_proj init scales. Disabled for the baseline (the init code does not run)."""
    enabled: bool = False
    alpha1: float = 0.9014       # QK noise weight
    beta1: float = 0.4330        # QK identity weight: self-logit gap sqrt(head_dim) * b1 = 6.93 (the paper's sqrt(48))
    alpha2: float = 0.7071       # VO noise weight (alpha2 = beta2, as in the paper)
    beta2: float = 0.7071        # VO negative-identity weight
    v_scale: float = 1.0         # x the baseline's v_proj scale (init_std)
    o_scale: float = 1.0         # x the baseline's o_proj scale (init_std / sqrt(2 n_layers))


@dataclass
class ContextRegisterConfig:
    """A-track A-1 (docs/prereg/A_track.md §3): a slow-context register read from the output of layer `read_layer`
    (1-based), with fixed-half-life causal EMAs (one per `group_dim` group, reset at document starts), written back at
    the input of layer read_layer + 1 through W_out and a scalar sigmoid gate. Disabled for the baseline."""
    enabled: bool = False
    read_layer: int = 14
    half_lives: list = field(default_factory=lambda: [16, 32, 64, 128, 256, 512])
    group_dim: int = 64
    no_memory: bool = False      # A-1c control: every gamma = 0 (the register is the current projected state)


@dataclass
class SlowHeadsConfig:
    """A-track A-2 (H6, docs/prereg/A_track.md §5): protected slow Gated DeltaNet heads. In every Gated DeltaNet layer
    the listed value heads (0-based) get a constant, input-independent decay g = -ln 2 / half_life per token (their
    A_log, dt_bias and in_proj_a rows are then unused) and a capped write strength beta = beta_scale * sigmoid(b).
    Everything else (keys, values, output gate and norm) is unchanged. Disabled for the baseline."""
    enabled: bool = False
    heads: list = field(default_factory=lambda: [6, 7])
    half_life: float = 256.0
    beta_scale: float = 0.1
    # audit item 4 (D-085): the masked heads' in_proj_a rows get no gradient, only AdamW's weight decay; True restores
    # them after each optimizer step, so they stay at their initial values. Off for every existing config.
    no_decay_masked: bool = False


@dataclass
class OutputBiasConfig:
    """Head-start screen S1 (HS-2, D-071): a trainable per-token output (logit) bias, initialized to the mean-centred
    log unigram probability log((c + smoothing) / sum(c + smoothing)) of the training counts. Initialization only: the
    vector trains like any parameter (no weight decay, 1-D). Disabled for the baseline (no parameter is built)."""
    enabled: bool = False
    counts_path: str = "data/unigram_counts.npz"
    counts_key: str = "all"
    smoothing: float = 1.0       # add-one smoothing
    center: bool = True          # subtract the mean over the vocabulary


@dataclass
class LogitPriorConfig:
    """E5 hook: logits += beta * log p0(w); p0 from unigram counts. Disabled for the baseline."""
    enabled: bool = False
    beta: float = 0.0
    learnable: bool = False
    counts_path: str = "data/unigram_counts.npz"
    counts_key: str = "all"
    smoothing: float = 1.0       # add-k smoothing on counts


@dataclass
class StageAdapterConfig:
    """Track 1 S2 (P0.3): zero-init unconstrained residual linear adapter at the input of `layer` (0-based):
      x <- x + W_a RMSNorm(x).
    Disabled for the baseline (no module is built)."""
    enabled: bool = False
    layer: int = 6


@dataclass
class TwoClockConfig:
    """Phase 1 Track 2 (Adaptive Compression Blueprint §3.2, locked from P0.2/P0.4/P0.5)
    plus Phase 1B extensions (docs/twoclock_latent_reasoning_roadmap.md):
    Chunk-rate middle band R over layers [b_lo, b_hi] (inclusive, 0-based) with stride K=4
    and >= 4 prefix sink tokens preserved intact (chunk 0 covers positions 0..K-1 per segment).
    Modes:
      - "h3_dual" (locked primary): synchronized chunk stream c_m + per-token stream x_t;
        chunk-rate GatedAttention in R with zero compounding lag + per-token SwiGLU MLPs.
      - "h1_concat": full chunk-rate R (attention + MLP at L/K) with learned K*d->d / d->K*d pool/unpool.
      - "h2_mean": full chunk-rate R with mean pooling and zero-init gated unpooling.
      - "h3_pyramid": multi-scale pyramidal dual-stream R (e.g. pyramid_strides=[2, 4, 8] across b_lo..b_hi).
      - "h3_dynamic": causal learned+cosine dynamic boundary clock (variable span [dyn_min_span, dyn_max_span],
        rate-regularized toward dyn_target_stride).
    Optional looped slow-clock thinking (Item 2): when loop_max_steps > 1 in h3_dual, R performs
    T_think - 1 chunk-rate recurrent refinement passes before the final dual-stream pass.
    Disabled for the baseline (no modules built)."""
    enabled: bool = False
    mode: str = "h3_dual"       # "h3_dual" | "h1_concat" | "h2_mean" | "h3_pyramid" | "h3_dynamic"
    stride: int = 4             # K=4 locked from P0.4/P0.5
    b_lo: int = 7               # first 0-based layer index in R (inclusive)
    b_hi: int = 10              # last 0-based layer index in R (inclusive)
    sink_tokens: int = 4        # >= 4 prefix sinks preserved per doc segment
    latent_tap: str = "exit"    # "entry" | "exit" chunk latents exposed for TC-C1 (SIGReg + L_curv)
    # Phase 1B extension 1: Pyramidal / multi-scale strides (one per layer in b_lo..b_hi)
    pyramid_strides: list = field(default_factory=list)
    # Phase 1B extension 2 (Item 2): Looped slow-clock thinking in R
    loop_max_steps: int = 1
    loop_train_steps: list = field(default_factory=lambda: [1])
    loop_eval_steps: int = 1
    # Loop v3 (legacy Wave 4 checkpoints) & Loop v4 (clean bounded TwoClockLoopModV4):
    # Default loop_version="v2" preserves 100% bit-exact backwards compatibility with v2 checkpoints.
    loop_version: str = "v2"             # "v2" | "v3" (legacy) | "v4" (bounded attn-only TwoClockLoopModV4)
    loop_cond_dim: int = 64              # conditioning MLP width for (tau_i, kappa)
    loop_delta_gate_rank: int = 64       # v3 legacy only (unused by v4)
    loop_zero_init_exit: bool = False    # False: damp~=0.25 (v4) / beta~=0.5 (v3); True: identity exit (parked Lesson 3)
    loop_damp_init_logit: float = -1.1   # v4 initial layer_damp_logits when zero_init_exit=False (-1.1~=0.25; -3.0~=0.047 for T=1 warmup unlock)
    loop_t1_warmup_frac: float = 0.0     # fraction of total_steps locked at T_think=1 from start (e.g. 0.20)
    loop_t1_warmup_steps: int = 0        # optional explicit step override for initial T_think=1 lock (>0 overrides frac)
    loop_think_mlp: bool = False         # v4: False = pure chunk-attn thinking (no token-MLP pollution / rms explosion)
    loop_rms_cap_ratio: float = 1.5      # v4: soft per-chunk RMS ceiling <= ratio * rms(c_0) across all T (<=0 disables)
    loop_one_loop_microbatch: bool = False  # True: guarantee k=1 inside every optimizer step (zero one-loop tax)
    # PARKED (removed from pretraining after Wave 4 forensics; fields kept for Wave 4 config reload & post-training):
    loop_distill_weight: float = 0.0     # parked: post-training OPD / distillation only (ignored during pretraining)
    loop_distill_temp: float = 1.0       # parked
    loop_distill_mode: str = "ladder"    # parked
    loop_dd_start_frac: float = 0.25     # parked
    loop_dd_ramp_frac: float = 0.10      # parked
    loop_dd_cooldown_decay: bool = False # parked
    loop_last_kv_train_prob: float = 0.0 # parked: training-time LLKV pass removed from pretraining
    loop_last_kv_eval: bool = False      # inference/eval-time Last-Loop KV mode (1x KV cache; zero pretraining cost)
    # Phase 1B extension 3: Dynamic / entropy-gated causal boundaries
    dyn_version: str = "v2"              # "v2" | "v3" | "v4" (crisp c_raw + real gate_c, gate-only aux detach, WSD cooldown)
    dyn_target_stride: float = 4.0
    dyn_min_span: int = 1
    dyn_max_span: int = 12
    dyn_rate_loss_weight: float = 0.05
    dyn_sharpness_weight: float = 0.0    # v3/v4 bimodality E[p*(1-p)] on eligible tokens (recommended 0.10 for v4, 0.02 for v3)
    dyn_clip_penalty_weight: float = 0.0 # v3/v4 push-up penalty on forced max_span clips (recommended 0.10)
    dyn_smooth_chunk: bool = False       # v3 causal 1-step same-doc H-Net chunk smoothing + STE broadcast gate (False in v4)
    dyn_ste_smooth: bool = False         # optional explicit STE chunk smoothing (disabled in v4 due to SIGReg L_curv sign flip)
    dyn_aux_detach_x: bool = False       # v4 (or explicit): detach E's hidden x entering rate/sharp/clip aux loss (gate-only)
    dyn_cooldown_decay: bool = False     # v4 (or explicit): couple tc_aux_loss to WSD LR cooldown schedule (0.0 floor)
    dyn_loop_pb_grad_norm: bool = False  # D1 (Dyn+Loop): scale p_b grad entering init_chunk_state_dynamic by 1/T when T>1
    dyn_span_emb: bool = False           # v3/v4 learned zero-init chunk-length embedding [max_span, d_model]
    dyn_use_triton_scan: bool = False    # v3/v4 on-GPU Triton boundary prefix scan (removes GPU->CPU bool sync)
    dyn_gate_temp: float = 1.0
    dyn_gate_hidden: int = 0    # 0 = linear gate (v1); >0 = 2-layer causal [x_t, x_t - x_{t-1}] MLP (v2/v3/v4)


@dataclass
class LZPreConfig:
    """Phase 1 Track 3B (LZ-Pre, locked from P0.6): strictly causal, prefix-consistent per-doc
    local macro compressor (n4_c2_M512) + INT-style zero-init Hash+Mean EPHN + dynamic augmented
    output head over V_base U D_{a_j} (exact valid lossless UTF-8 bpb, bit-exact causality)."""
    enabled: bool = False
    n_max: int = 4
    c_min: int = 2
    cap_M: int = 512
    n_hash: int = 4
    n_bucket: int = 16384
    hash_dim: int = 64
    ephn_hidden: int = 256
    p_local_warmup_steps: int = 100


@dataclass
class NLTokGapConfig:
    """Phase 1 Track 3C (NL-Tok NL2b): factored dual-head (token_id, gap_k) for crossing-capable
    non-linear tokenization. Computes exact causal joint NLL:
      p(tok_{t+1}, gap_{t+1} | h_t) = p(tok_{t+1} | h_t) * p(gap_{t+1} | h_t, emb(tok_{t+1})),
    adding gap NLL only where target token is arity-1 (target_gap >= 0), and feeds gap_emb(input_gap)
    into the input residual stream. Disabled for all other models (no modules built)."""
    enabled: bool = False
    max_gap: int = 4
    hidden_dim: int = 384
    norm_tok_emb: bool = False  # True (Fix N2): RMSNorm both h and emb(tok_{t+1}) before gap_head (fixes 5.5x scale mismatch)


@dataclass
class SoftStagingConfig:
    """Track 1 S2 (Adaptive Compression Blueprint §3.1): freeze or damp bottom layers `0..freeze_layers-1`
    starting at `start_step` (1-based update index; 0 = active from start / resume).
    Disabled for the baseline."""
    enabled: bool = False
    freeze_layers: int = 6
    start_step: int = 0
    bottom_lr_scale: float = 0.0       # 0.0 = hard freeze (no_grad + zero WD); (0,1) = soft LR scale
    adapter_lr_scale: float = 1.0      # LR multiplier for stage_adapter.* if enabled
    allow_fresh_optim: bool = False    # allow weights-only warm branch when parent optim.pt was stripped (D-092)
    rewarm_steps: int = 0              # linear LR ramp over start_step+1..start_step+rewarm_steps before decay


@dataclass
class ModelConfig:
    vocab_size: int = 49152
    d_model: int = 1024
    n_layers: int = 28
    # one entry per layer in a repeating pattern; "linear" = Gated DeltaNet, "full" = gated attention
    layer_pattern: list = field(default_factory=lambda: ["linear", "linear", "linear", "full"])
    ffn_dim: int = 3072
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    max_seq_len: int = 4096
    # gated attention
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 256
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    # gated deltanet
    dn_num_k_heads: int = 8
    dn_num_v_heads: int = 8
    dn_head_k_dim: int = 128
    dn_head_v_dim: int = 128
    dn_conv_kernel: int = 4
    # init
    init_std: float = 0.02
    dn_A_min: float = 0.01
    dn_A_max: float = 16.0
    dn_dt_min: float = 0.001
    dn_dt_max: float = 0.1
    dn_dt_floor: float = 1e-4
    mimetic_attn: MimeticAttnConfig = field(default_factory=MimeticAttnConfig)  # head-start S2 (HS-13); off = baseline
    # kernels: attention "auto" | "varlen" | "flex" | "sdpa"; deltanet "fla" | "naive" (reference, slow)
    attn_backend: str = "auto"
    dn_backend: str = "fla"
    conv_backend: str = "fla"     # "fla" (varlen triton) | "torch" (per-segment reference)
    gated_norm_backend: str = "fla"  # "fla" fused | "torch"
    mtp: MTPConfig = field(default_factory=MTPConfig)
    logit_prior: LogitPriorConfig = field(default_factory=LogitPriorConfig)
    # E2 control (TASK add-ons §4.1): a residual MLP on the final hidden state (before the LM head) with exactly this
    # many parameters, to match an E2 variant's added parameters. 0 = off (the baseline builds no module).
    extra_mlp_params: int = 0
    # A-track A-1 context register (H4); off for the baseline (no module is built)
    context_register: ContextRegisterConfig = field(default_factory=ContextRegisterConfig)
    # A-track A-2 protected slow DeltaNet heads (H6); off for the baseline
    slow_heads: SlowHeadsConfig = field(default_factory=SlowHeadsConfig)
    # head-start screen S1: trainable output bias initialized from log unigram frequency; off for the baseline
    output_bias: OutputBiasConfig = field(default_factory=OutputBiasConfig)
    # swellm R4 (D-003, D-028): per-token metadata embedding x_t = tok_emb[x_t] + genre_emb[g_d] + era_emb[e_d] for
    # every token of document d (doc_meta.npz genre/era; 0 = none, a fixed zero row). false = the baseline (no tables).
    metadata: bool = False
    meta_genre_rows: int = 12
    meta_era_rows: int = 8
    # Phase 1 Track 1 S2: optional zero-init residual linear boundary adapter (off for baseline)
    stage_adapter: StageAdapterConfig = field(default_factory=StageAdapterConfig)
    # Phase 1 Track 2: Two-Clock chunk-rate middle band R (off for baseline)
    two_clock: TwoClockConfig = field(default_factory=TwoClockConfig)
    # Phase 1 Track 3B: LZ-Pre strictly causal local macro compression + HashMeanEPHN (off for baseline)
    lz_pre: LZPreConfig = field(default_factory=LZPreConfig)
    # Phase 1 Track 3C: NL2b factored dual-head (tok_id, gap_k) (off for baseline)
    nltok_gap: NLTokGapConfig = field(default_factory=NLTokGapConfig)

    def layer_types(self) -> list[str]:
        p = self.layer_pattern
        types = [p[i % len(p)] for i in range(self.n_layers)]
        if self.two_clock.enabled:
            for i in range(self.two_clock.b_lo, self.two_clock.b_hi + 1):
                types[i] = "full"
        return types


@dataclass
class DataConfig:
    train_dir: str = "data/train"
    val_dir: str = "data/val"
    manifest: str = "data/manifest.json"
    seq_len: int = 4096
    global_batch_seqs: int = 256          # 256 x 4096 = 2^20 tokens per step
    micro_batch_seqs: int = 0             # 0 = auto (from memory probe / platform default)
    # list of [start_seq, end_seq) ranges of global sequence indices to skip (instability handling)
    skip_ranges: list = field(default_factory=list)
    val_sets: list = field(default_factory=lambda: ["val_fwe_small", "val_cosmo_small", "val_web_raw_small"])
    synthetic: bool = False               # tests only: random token stream
    # swellm R3: directory of the tokenizer that packed this stream, for the per-document protocol (bytes per token)
    # and HF exports; "" = the reference SmolLM2 tokenizer. tokenizer_loader: "module:function" called with the
    # directory, returning an object with encode(str) -> list[int], decode(ids) -> str and vocab_size (swe_llm:
    # "swellm.tokload:load"); "" = tokenizers.Tokenizer.from_file(<dir>/tokenizer.json), no special tokens added.
    tokenizer: str = ""
    tokenizer_loader: str = ""


@dataclass
class TrainConfig:
    total_steps: int = 9537
    warmup_steps: int = 500
    decay_start: int = -1                 # -1: total_steps - round(decay_frac * total_steps)
    decay_frac: float = 0.2
    decay_shape: str = "1-sqrt"
    peak_lr: float = 2e-3
    min_lr: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    z_loss: float = 1e-4
    ce_chunk_tokens: int = 8192           # chunked cross-entropy chunk size
    init_seed: int = 0
    precision: str = "bf16"               # bf16 autocast matmuls, fp32 master weights/optimizer/loss
    compile: bool = True
    activation_checkpointing: bool = False
    deterministic: bool = False
    # checkpoints
    ckpt_every: int = 250
    ckpt_keep: int = 3
    ckpt_milestones: list = field(default_factory=lambda: [1907, 3815, 7629])
    ckpt_every_minutes: float = 0.0       # additional time-based rolling checkpoints (spot VMs); 0 = off
    export_every_tokens: float = 0.0      # weights-only HF exports every N tokens (seed 0 for E1); 0 = off
    export_final: bool = True             # weights-only HF export of the final (decayed) model
    # logging / eval
    log_every: int = 1
    diag_every: int = 100
    val_every: int = 250
    val_max_tokens: int = 0               # 0 = full *_small set
    wandb: bool = False
    wandb_project: str = "tcelm"
    stop_after_steps: int = 0             # 0 = run to total_steps (used by tests / smoke resume)
    # >0: stop cleanly after this update with a full (milestone) checkpoint and a STOPPED_AT_<step>.json marker.
    # The LR schedule is unchanged (total_steps / decay_start still define it); the next update's loss is then
    # computed without a backward pass or optimizer step ("stop probe"), so a branch resumed from the stop
    # checkpoint can be checked for an exact first-step match (TASK_P6_E1 §3.1, §3.3). P6 trunks.
    stop_at_step: int = 0
    # E2 (TASK add-ons §4): dynamics monitor every N updates (0 = off); weights from an HF export at step 0
    # (e.g. the x86 s0_init export for Spark smoke tests; empty = init from init_seed as usual)
    e2_monitor_every: int = 0
    init_from: str = ""
    # swellm R4: metadata ids forced to 0 for updates after this step (-1 = never), e.g. = decay_start in a decay
    # branch taken before the stream's own metadata-free cooldown
    meta_zero_after: int = -1
    # audit item 2 (D-085): clip the auxiliary heads' gradients together with the backbone's (one global norm). Off:
    # the backbone alone is clipped, as before. grad_norm_aux (the heads' gradient norm) is logged either way.
    clip_aux: bool = False
    # audit item 1b (D-085): also log flops_per_token_doc_masked / mfu_doc_masked, with attention FLOPs from the
    # stream's mean visible context under document masking. Off: only the existing (unmasked) fields.
    log_doc_masked_flops: bool = False
    # Phase 1 Track 1 S2: soft/hard staging of bottom layers during WSD decay; off for baseline
    soft_staging: SoftStagingConfig = field(default_factory=SoftStagingConfig)


@dataclass
class AuxLossSpec:
    name: str = ""
    module: str = ""                      # import path "pkg.mod:Class"
    weight: float = 0.0
    warmup_steps: int = 0
    cap: float = 0.0                      # 0 = weight
    cooldown_decay: bool = False          # optional: anneal weight with WSD LR during final cooldown
    cooldown_floor: float = 0.0           # minimum multiplier at final step when cooldown_decay=True
    kwargs: dict = field(default_factory=dict)


@dataclass
class RunConfig:
    name: str = "debug"
    out_dir: str = "runs"
    resume: str = ""                      # path to a checkpoint dir, or "auto" (latest in run dir)
    branch_of: str = ""                   # lineage: parent run/ckpt for decay branches


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    aux: list = field(default_factory=list)   # list[AuxLossSpec]; empty for the baseline
    run: RunConfig = field(default_factory=RunConfig)

    # ---- derived quantities ----
    def decay_start_step(self) -> int:
        t = self.train
        return t.decay_start if t.decay_start >= 0 else t.total_steps - round(t.decay_frac * t.total_steps)

    def tokens_per_step(self) -> int:
        return self.data.global_batch_seqs * self.data.seq_len


# --------------------------------------------------------------------------------------
def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_with_includes(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text()) or {}
    base: dict = {}
    for inc in raw.pop("include", []) or []:
        p = Path(inc)
        if not p.is_absolute():
            p = (path.parent / inc) if (path.parent / inc).exists() else Path(inc)
        base = _merge(base, _load_with_includes(p))
    return _merge(base, raw)


def _parse_scalar(s: str) -> Any:
    return yaml.safe_load(s)


def apply_overrides(d: dict, overrides: list[str]) -> dict:
    d = copy.deepcopy(d)
    for ov in overrides:
        key, _, val = ov.partition("=")
        cur = d
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _parse_scalar(val)
    return d


def _build(cls, d: dict | None):
    if d is None:
        return cls()
    kw = {}
    names = {f.name: f for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            raise KeyError(f"unknown config key {cls.__name__}.{k}")
        f = names[k]
        ftype = f.type if not isinstance(f.type, str) else eval(f.type, globals())  # noqa: S307
        if is_dataclass(ftype) and isinstance(v, dict):
            kw[k] = _build(ftype, v)
        else:
            kw[k] = _coerce(v, f)
    return cls(**kw)


def _coerce(v, f):
    # YAML reads "1e-3" as a string; coerce numerics by the dataclass default's type
    default = f.default if f.default is not dataclasses.MISSING else None
    if isinstance(default, float) and isinstance(v, (str, int)) and not isinstance(v, bool):
        return float(v)
    if isinstance(default, int) and not isinstance(default, bool) and isinstance(v, str):
        return int(float(v))
    return v


def config_from_dict(d: dict) -> Config:
    d = copy.deepcopy(d)
    aux = [AuxLossSpec(**a) for a in d.pop("aux", []) or []]
    cfg = _build(Config, d)
    cfg.aux = aux
    return cfg


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    d = _load_with_includes(Path(path)) if path else {}
    d = apply_overrides(d, overrides or [])
    return config_from_dict(d)


def config_to_dict(cfg: Config) -> dict:
    return dataclasses.asdict(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
