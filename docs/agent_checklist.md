# Agent checklist and standing rules (TCELM)

Collected from DECISIONS.md and the owner / planning-agent decisions. A rule's source is in brackets. Add new rules here
when they are decided; never weaken one without a recorded decision.

## Before launching any H100 arm
- [ ] **Prereg committed** before implementation and before any result. Changes go in as dated amendments, never as
      edits to earlier rules.
- [ ] **Unit test against a naive reference** for every new mechanism; the **parameter count** recorded. [A-track §6]
- [ ] **100-step Spark smoke:** finite losses, throughput recorded, the export reloads (cosine > 0.999).
  - The new mechanism must be visibly active: weights move, or constants hold. [A-track §6]
- [ ] **GPU tests as their own queue job,** never chained after a job that may fail first. [2026-12-04: H4's GPU test
      was skipped that way]
- [ ] **Exports:** modules outside the HF layout go to `tcelm_extra.safetensors`.
  - Anything HF cannot reproduce sets `hf_complete: false`, and those benchmarks use the internal path. [D-058]
- [ ] **Queue entries:** trunk with absolute `train.stop_at_step`, never the relative `stop_after_steps` [D-052]; the
      decay branch; eval with its tag; prune; the verdict gate.
  - Fetch patterns and `scripts/te_readout.py`'s `ARMS` must cover the new run and eval names.
- [ ] **Dose-controlled auxiliary targets** [D-062 Q6]:
  1. calibrate the target's own λ_ref (frozen-baseline method, median per 4-sequence micro-batch, all backbone
     parameters, dose 0.07);
  2. measure its own k_cal (256-sequence global ÷ median) at the calibration checkpoint;
  3. set D* = 0.07 × that k_cal;
  4. cap λ at 4 × the target's own λ_ref, never another target's;
  5. run a 300-step controller check before the main run.

- [ ] **Step-0 checks on the full first batch** (256 sequences) or several batches, never on a handful of sequences.
  - S2's 8-sequence check (+7.2% gradient norm) did not predict even the sign on the full batch (−16% at step 1).
    [head-start round, D-076; planner 2026-12-07 §6]
- [ ] **An abort watcher** for every non-baseline initialization or new module, with a preregistered rule.
  - It reads only the new log bytes, and on abort stops the watchdog, then the job, then the VM
    (`scripts/hs_abort_watch.py`). [D-074; planner 2026-12-07 §6]

## Every pre-registered rule
- **State bounds relative to the linear baseline** at matched γ, target and coordinates, not as absolute numbers carried
  over from another setting. K-1's "≤ 0.005" came from A1's residual targets with γ chosen on validation; at the task's
  γ = 0.95 and raw targets the linear increment alone was 4–5 × the bound, so the rule could not pass for any readout.
  [planner answers to the kernel checks, 2026-12-08 §2]
- **A ratio bound applies only where its reference is ≥ 0.001 and ≥ 4 × the reference's seed SD.** Below that, the
  rule uses its absolute bound alone. (K-1′'s k = 8 bound sat on a linear increment of ≈ 0.0002, at the noise level.)
  Prospective; K-1′'s verdict stays as recorded. [planner answers 2026-12-08 noon §A2]
- **Families that choose hyperparameters separately are compared at matched hyperparameters.** For the ratio,
  re-evaluate the reference at each family's chosen value, and report the separately chosen values next to it.
  (K-1′ held the RFF at γ = 0.8 to the linear increment at γ = 0.5.) [planner answers 2026-12-08 noon §A2]

## Every dose number
- Name its **parameter group**, its **batch convention** (per micro-batch of n sequences, median; or the global batch
  of n sequences) and whether **λ is included**. [D-053 standing rule]
- Compare ratios only at the **same batch size**: the global ÷ median ratio grows with the batch size. [2026-12-05
  correction]

## Every arm report [D-057, A-track §2, TE amendments, D-062]
- **Verdict** under D-057: Δ vs the 5-seed mean, vs seed 0, and the place in the seed range.
- **Paired documents vs seed 0** and **per-position bpb** (S-c on the Spark; fetch the export first, by parallel
  chunks).
- **TE readout** with its seed band and the frozen shape descriptor (`scripts/te_readout.py`). A shrinking bpb gap
  across training stages is not catching up; read gaps in token terms.
- **Benchmarks:**
  - per-task rule (z < −2 = regression), with each task also reported as t on 4 df (z / √1.2) and its one-sided p,
    and the cumulative number of task × arm comparisons stated [D-066];
  - the **mean-based flag**: 8-task mean z < −2, or z < −1.5 with ≥ 7 of 8 tasks below the mean
    (`scripts/bench_flag.py`, `--internal` for D-058 exports). A flag, not a gate.
- **Pairing check:** the decay-branch gradient spike at step 2,045.
- **Arm-specific measures** from the prereg.
- **Late-bloomer check** for memory arms (H4, H6): criteria (a) and (b) of the A-track amendment of 2026-12-05 12:59.
- **Seed-range exceedances** [D-074]: with 5 seeds, a sixth model falls outside their [min, max] about one time in
  three per layer by chance. Treat single-layer exceedances as weak evidence; report patterns across layers.
- **Circuit placement** (induction heads, sinks, previous-token heads by layer) is compared against a **seed band**,
  never against seed 0 alone. Small init changes moved seed 0's layer-12 induction head in both S1 and S2.
  [D-076; planner 2026-12-07 §6]
- **Checkpoint comparisons** [D-074, X1]: compare checkpoints within the same LR phase (stable vs stable, decayed vs
  decayed). The decay raises the μ_doc share and lowers the lookahead gain.

## Spark
- **One GPU job at a time, across projects.** Every job runs through `scripts/spark_queue.sh` / `scripts/memguard.sh`,
  which hold `~/.spark_gpu.lock`. [D-024, D-062]
- **Memory:** start only with ≥ 45 GB free for 3 minutes. memguard kills a job below 20 GB available. Jobs run at OOM
  score +300. [owner 2026-12-03, D-049, D-056]
- **Priority:**
  1. anything that gates H100 time (smokes, post-run S-c and TE, the X4 protection check);
  2. E7 phase B;
  3. Prelude jobs;
  4. X1-SmolLM2. [D-062]
- **Never `pkill -f`** with patterns from your own command line.
- **Never edit a running bash script in place:** stage `.new`, then stop, `mv`, restart. A script run fresh per job
  (memguard) can be replaced by `mv` between jobs.
- **Killing the only tmux session kills the server.** The services run as systemd user services. [D-056]
- **After any Spark crash,** check the H100 VM's state first.

## H100 / cloud
- **Never create or rent cloud resources** without the owner's explicit approval. `tcelm-a` is authorized.
- **The kit's CLI profile** is the service account. If a login expires, say so and wait; never open browser sign-in
  tabs. [D-060]
- **Queue switches** (`gpu_vm.sh set-queue`) restart the job service, which resumes exactly from a stop checkpoint.
  Sync the repo first, and never sync a changed queue file you don't intend to activate.
- **Sync only from a clean tree** [D-072]. If a background agent is editing files, restore or exclude its files on the
  VM before setting a queue, and check that the run records `dirty: false`.
- **The H100 → Spark link** can be slow per connection. Pull model exports in parallel chunks with sha256 checks
  (`scripts/pfetch.sh`, also used by the fetch) before the watchdog's final fetch.

## Data and records
- **Deleting data** needs explicit owner approval each time. Set failed-job markers and logs aside by renaming them.
- **Commits:** `git -c user.name=tcelm -c user.email=tcelm@localhost`, with the co-author trailer. Push to `origin
  e0-baseline`. No secrets in git.
- **Store per-document values** in N8-type analyses, so paired CIs are possible. [D-062 Q10]
