# Support for the Prelude study (the planner's task 2026-12-09 evening §6)

## 6.1 Spark disk relief: the dry run (nothing deleted; needs the owner's explicit yes)

- **Free disk:** 557 GiB on the Spark at 19:50 (`df -BG`), against 566 GiB at the data agent's last reading.
- **What is on disk:** every TCELM and swe checkpoint in `~/qwen_tcelm/runs` (48), with its size and whether any
  plan continues training from it.
- **The proposal:** strip the optimizer states (`optim.pt`, about 2× the weights) and keep the fp32 weights
  (`model.pt`) and every export. The exception is TCELM seed 0's latest trunk milestone, kept whole.

| Class | checkpoints | weights (GiB) | optimizer states (GiB) | proposal | continued by any plan? |
|---|---|---|---|---|---|
| TCELM smoke | 12 | 21.3 | 42.6 | strip | no |
| TCELM (closed programme) | 18 | 32.0 | 60.4 | strip | no |
| TCELM s0's latest trunk milestone | 1 | 1.8 | 3.6 | keep whole | possibly (the only TCELM continuation point) |
| swe final (decayed) | 6 | 12.2 | 24.4 | strip | no |
| swe trunk (A s1, A s2, the control) | 3 | 6.2 | 12.5 | strip | no (Stage 3 would continue A s0, B128 or B64, whose trunks are on the VM) |
| swe smoke / throughput | 8 | 18.4 | 36.7 | strip | no |

Stripping the optimizer states frees 103.0 GiB (TCELM) + 73.6 GiB (swe) = 176.7 GiB.

Checkpoints, one per line: `a1_smoke/step_000100`; `a2_smoke/step_000100`; `a2_smoke.interrupted1/step_000047`; `baseline_s0/step_001907`; `baseline_s0/step_003815`; `baseline_s0/step_007629`; `baseline_s0/step_009537`; `baseline_s0_d2p5B/step_002384`; `baseline_s0_d5B/step_004769`; `baseline_s1/step_001907`; `baseline_s1/step_003815`; `baseline_s1_d2p5B/step_002384`; `baseline_s1_d5B/step_004769`; `baseline_s2/step_001907`; `baseline_s2/step_003815`; `baseline_s2_d2p5B/step_002384`; `baseline_s2_d5B/step_004769`; `baseline_s3/step_001907`; `baseline_s3_d2p5B/step_002384`; `baseline_s4/step_001907`; `baseline_s4_d2p5B/step_002384`; `e2_h3_smoke/step_000100`; `e2_r3_main_lref/step_001907`; `hs_s1_smoke/step_000100`; `hs_s2_smoke/step_000100`; `smoke/step_000100`; `smoke/step_000150`; `smoke/step_000200`; `smoke/step_000250`; `smoke/step_000286`; `smoke_d125/step_000125`; `swe_A128_s0_d25/step_002364`; `swe_A128_s0_ec/step_002099`; `swe_A128_s0_ec_d/step_002624`; `swe_A128_s1/step_001891`; `swe_A128_s1_d25/step_002364`; `swe_A128_s2/step_001891`; `swe_A128_s2_d25/step_002364`; `swe_B128_s0_d25/step_002624`; `swe_B64_s0_d25/step_002724`; `swe_smoke_a128/step_000100`; `swe_smoke_b64/step_000100`; `swe_smoke_bcap128/step_000100`; `swe_smoke_c_b128/step_000100`; `swe_tput_a128_0p5b/step_000050`; `swe_tput_a128_1b/step_000050`; `swe_tput_b128_0p5b/step_000050`; `swe_tput_b64_0p5b/step_000050`

**Reading the totals:**
- **Without the smokes:** 60.4 GiB (TCELM) and 36.9 GiB (swe finals and trunks), close to the planner's ≈ 70 and ≈ 34.
- **The smokes and throughput runs** add 79 GiB of optimizer state. Their weights are worthless too, but deleting
  them whole is a separate yes.
- **`e2_r3_main_lref/step_001907`** already has no optimizer state.
- **Nothing on the VM is affected.** The trunks that Stage 3 could continue (A s0, B128, B64) and Bm's outputs stay
  there.

## 6.2 HF exports and a manifest for the X-c ladder

`reports/prelude/xc_models_manifest.json` holds, per model, the path, the tokenizer (and how to load it), the
document-start convention and the context length, plus the local copies of SmolLM2 and Qwen3.5. Summary:

| Model | Export (on the Spark) | Tokenizer | Vocabulary |
|---|---|---|---|
| TCELM s0_2.5B_d | `runs/baseline_s0_d2p5B/exports/final_2.49981B_decayed_step002384` | SmolLM2 (carried in the export) | 49,152 |
| TCELM s0_10B_d | `runs/baseline_s0/exports/10B_decayed_step009537` | SmolLM2 | 49,152 |
| swe A s0, decayed | `runs/swe_A128_s0_d25/exports/final_2.47883B_decayed_step002364` | swe:A_128k (tokenizer.json is the encoder) | 128,000 |
| swe B128 s0, decayed | `runs/swe_B128_s0_d25/exports/final_2.75146B_decayed_step002624` | swe:B_128k (encode with TokB, never tokenizer.json) | 128,000 |

**Document starts:**
- In training, documents are packed into 4,096-token sequences with document masking, and EOS (id 0) follows every
  document, so each document's first token is predicted from the previous EOS.
- To mirror that, put EOS before the text. Our per-document protocol instead starts at the first token and scores
  tokens 2..L.

**Local reference models** (`~/.cache/huggingface/hub`, weights present):
- SmolLM2-135M, -360M, -1.7B, and the 135M / 360M intermediate checkpoints (5 and 6 revisions);
- Qwen3.5-0.8B-Base and -2B-Base.

**Logit equivalence against our forward:** H100 job 5, after Bm s0. Result (2026-12-10, `runs/_post/export_logits.json`, not committed: a check log): **pass**. Four exports (TCELM s0 at 2.5B and 10B decayed, swe A128 s0 and B128 s0 decayed), 8 windows of 1,024 tokens each: the HF export's logits against our model's forward have cosine ≥ 0.99998 at every position (mean 0.999997), argmax agreement 99.35–99.48%, largest absolute logit difference 0.31–0.75 (bf16). Criterion: cosine ≥ 0.9999.

## 6.3 Two entry points

1. **The K-3 depth fingerprint from moments:** not built. The Prelude agent reports that its P9b imports our `bw2` and
   `Moments` code directly and no longer needs a separate entry point.
2. **The swe harness for any HF causal LM** (2ab0c2b):
   - **Entry point:** `python -m tcelm.eval.swe_harness --model <dir> --out-dir <dir> [--doc-start eos] [--jobs k0 k5 mp gate]`.
   - **Options:** `--doc-start` puts one token before every context (Prelude: `<eos>` + text), in `tcelm.eval.run
     bench` and `tcelm.eval.minimal_pairs`; it is off by default, so every earlier path is unchanged.
   - **Outputs:** the gated minimal-pair scoring, and per-item output for everything.
   - **Prefix sharing:** lm-eval's logits cache shares a context's forward pass across one-token choices. That is the
     exact form of prefix sharing; longer continuations are scored as full sequences.
   - **Reproduction test on B64's export:** H100 job 5. Result (2026-12-10): **pass**, identical to the queue's own scores item for item (k = 0: 22 / 22 tasks, 21,796 / 21,796 items; swe_blimp registered and gated 2,600 / 2,600; DaLAJ pairs registered and gated 2,054 / 2,054). Tag `swe-harness-v1` at 2ab0c2b (D-094).
   - **The compatibility check:** 32 / 32 on 9745874. These changes only add options whose defaults are the old
     behaviour; the eval CPU tests pass (21).

## 6.4 The shared environment

- **`sentencepiece` 0.2.3** was installed into `~/qwen_tcelm/.venv` from its wheel with `--no-deps`. `pip freeze`
  differs by that one line.
- **TCELM's tokenizer** (SmolLM2) encodes identically with and without it importable (checked on 4 strings).
- **The compatibility check** runs on the GPU, and the Spark GPU is reserved. The VM's environment, where it passed
  32 / 32, is separate and unchanged.
- **Sent to the Prelude agent:**
  - the five tokenizer paths;
  - the warning that B's and Bm's `tokenizer.json` do not encode as their encoders (load them with
    `swellm.tokload.load`, swellm 0.2.0, pinned copy `~/qwen_tcelm/data/swellm_src/561d6b4/src`).

## 6.6 An H100 route for the Prelude GPU programme (estimate only; nothing downloaded or run)

**The ratio.** The only same-code, same-model comparison we have between the two devices is A s1's decayed export
benchmarked on both (D-086's device check). The compute-bound job, the 20 tasks at k = 5, took 1,327 s on the GB10 and
412 s on the H100: **×3.2**. Short jobs are dominated by loading from the shared filesystem and run slower on the H100
(swe_blimp 15 s against 23 s; k = 0 232 s against 280 s), so per-job overhead does not shrink. A 9B model is more
memory-bandwidth-bound than our 0.5B one (H100 HBM3 3.35 TB/s against the GB10's 273 GB/s), so ×3.2 is a conservative
speed-up: H100 hours below are upper bounds.

| Job (post-anneal) | Spark estimate | H100 at ×3.2 (upper bound) |
|---|---|---|
| P2, P3, P4, P8, P5, P7, P9, P11 | ≈ 4 h | ≈ 1.3 h, plus ≈ 1–2 min of model load per job |
| X-a (cap) | 4 h | ≤ 1.3 h |
| X-b (cap) | 6 h | ≤ 1.9 h |
| **Total** | ≈ 14 h | **≤ 4.5 H100-h** |

Each X job is measured first on 20 dev boundaries; the caps above assume the full budget is used.

**Disk on the VM.**
- Post-anneal in BF16: ≈ 18 GB. It goes on `/mnt/tcelm` (the HF cache, `/mnt/tcelm/cache/hf`); the boot disk has 27 GiB
  free after the Bm stream, too little to share with outputs.
- The jobs' outputs: the Prelude agent's per-job sizes are not in my hands; on the Spark the study has written ≈ 18 GB
  during the Bm builds (the data agent's `df`), mostly activations and moments. Planning figure: ≤ 40 GB.
- `/mnt/tcelm` has 160 GiB free now and ≈ 120 GiB after Bm s0 (no prune), so ≈ 60 GB fits with room to spare.
- The same download serves the optional Swedish scorecard (§6.5).

**Download time.** Not measured (no downloads). The Spark → VM uplink is ≈ 11 MB/s (the Bm upload: 10.4 GB in
17 min), so copying from the Spark would take ≈ 30 min; a direct Hugging Face download on the VM is usually far faster
(estimate 2–10 min for 18 GB). Commit 87fcd6ea (`stage2-step_1192093`) to be confirmed with the Prelude agent.

**Interleaving with the swe queue.** The H100 runs one job at a time. Bm_128k s0 and its evaluation hold it until
≈ 04:00 CET (12-10). After that the H100 is idle unless the owner queues something. The Prelude jobs would run as their
own queue file (one `@cmd` per job, resumable, failures recorded), from a checkout pinned to the TCELM commit they import, with
the model in the HF cache. Optional jobs 4, 5 and 7 (≤ 2 GPU-h together) go first if approved, or after.
