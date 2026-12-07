# Storage report: the H100 shared filesystem and the swe_llm runs (2026-12-07)

**For:** the owner's storage decision (`TASK_tcelm_swe_integration.md` §2.2) and the question of where to pack (§2.3).
**Status:**
- The VM inventory was taken 2026-12-07 10:16 (`scripts/vm_storage_report.sh`, read-only; raw output in
  `reports/ops/vm_storage_2026-12-07_1016.txt`).
- The upload throughput is in §5.

Units: GiB = 2^30 bytes (what `du`/`df` print); GB = 10^9.

## 1. The filesystem today (inventory 2026-12-07 10:16)

| | Size | Used | Free |
|---|---|---|---|
| `tcelm-fs` (shared filesystem, `/mnt/tcelm`) | 256 GiB | 222 GiB | **35 GiB** |
| `tcelm-a` boot disk (`/`, managed network SSD, 200 GiB; `config.env` still says 100) | 193 GiB | 22 GiB | **172 GiB** |

**What fills `tcelm-fs`:**

| Area | GiB |
|---|---|
| TCELM data: train stream 20, val 0.6, counts | 21 |
| venv | 6.2 |
| cache, logs, backup | 0.2 |
| runs: **checkpoints** (30, all milestones) | **160.2** |
| runs: exports (every one has a verified Spark copy) | 25.8 |
| runs: other (incl. `runs/_preflight/tcelm-a_20261129_170301`, 5.3 GiB from the 2026-11-29 preflight) | 6.3 |

**The 30 checkpoints:**
- **Closed arms** (the planner's deletion list): 12 checkpoints, ≈ 65 GiB. Each arm has its trunk at step 1,907 and its
  d2.5B end at 2,384:
  - H1 (`e2_r3_main_lref`), H2 (`e2_r4_main_low`), H3 (`e2_h3_r2a_ctrl`), H4 (`a1_ctx_register`), H6 (`a2_slow_heads`);
  - plus S1 and S2 at step 1,000.
- **Baseline seeds:** 18 checkpoints, ≈ 96 GiB. These are kept by the "every milestone is kept" rule:
  - seed 0: steps 1,907, 3,815, 7,629, 9,537, plus the d2.5B and d5B ends;
  - seeds 1 and 2: 1,907, 3,815, d2.5B, d5B;
  - seeds 3 and 4: 1,907, d2.5B.

## 2. What the swe runs need

Measured on the Spark (`du --apparent-size`):

| Item | Size | Kept |
|---|---|---|
| Text bundle (`frozen/bundle`, 1,446 shards) | 27.3 GiB (29.3 GB) | permanently (§2.2), to re-pack |
| Frozen tokenizers incl. B's 3 lexicon pickles | 0.34 GiB | permanently |
| swe_llm repo at the tag (lists 0.5 GiB, meta, checksums) | ≈ 0.6 GiB | permanently |
| Val/test sets per tokenizer (`frozen/eval/<tok>`) | 0.76 GiB (A_128k), 0.82 GiB (B_128k); ≈ 0.75 GiB each for the others | per active tokenizer |
| SAG slice (D-047, approved by the owner 2026-12-07) | 2.3 MiB | full runs only |
| **Stream A_128k / 10B** | **39 GiB** | while A runs |
| **Stream B_128k / 10B** | **43 GiB** | while B runs |
| Stream B_64k / 10B (uint16) | 23 GiB | Stage 2 |
| Stream Acap_128k / 10B | 42 GiB | Stage 2 |
| Stream Bcap_128k / 10B | 46 GiB | Stage 2 |
| Stream A_128k / 20B; B_128k / 20B | 79 GiB; 87 GiB | Stage 4 only |

**Run footprint (swe 0.5B @ 128k, 557M parameters):**
- One checkpoint ≈ 6.4 GiB (scaled from TCELM's 5.5 GiB at 477M); one export ≈ 1.1 GiB.
- A running screen keeps 3 rolling checkpoints plus its trunk checkpoint at 0.8 × s25 (≈ 26 GiB at peak).
- The trunk checkpoint is the one to keep afterwards: an arm that goes on to a full 10B run continues from it
  (addendum §2).
- Seeds 1–2 of A only set the noise floor, so their trunk checkpoints can go after their screens.
- 1B @ 128k: ≈ 13.4 GiB per checkpoint.

**Peak need, Stage 1** (A × 3 seeds + B, run one at a time), split by where each item lives under the
recommendation (§3):

| Item | GiB | Boot disk | `tcelm-fs` |
|---|---|---|---|
| swe_llm repo at the tag, tokenizers, val/test sets A + B | 2.5 | yes | |
| Streams A_128k + B_128k / 10B | 82 | yes | |
| Text bundle (kept, so the cloud can re-pack) | 27.3 | yes | |
| The running screen's checkpoints (3 rolling + trunk, peak) | 26 | | yes |
| Kept trunk checkpoints (A seed 0, B) | 13 | | yes |
| Exports (≈ 1.1 GiB each, 4 screens) | 4.4 | | yes |
| **Total** | **≈ 155** | **112 of 172 free** | **≈ 44 of 35 free** |

**Stage 2:**
- Two streams at a time on the boot disk, swapped per arm. The largest pair is B-cap + A-cap = 88 GiB, which leaves
  room for the bundle.
- `tcelm-fs` gains four more kept trunks (+26 GiB), ≈ 70 GiB at peak.

## 3. Options and recommendation

1. **Training data on the boot disk** (repo at the tag, tokenizers, eval sets, the active streams, the bundle).
   - The boot disk is `tcelm-a`'s managed 200 GiB disk with 172 GiB free. It survives stop/start and preemption.
   - The configs read `data/swe`, which on the VM becomes a symlink to the boot disk's copy.
   - Training reads ≈ 0.4 MB/s (104k tokens/s × 4 bytes), so disk speed does not matter.
   - **Risk:** it is lost if `tcelm-a` is deleted or rebuilt. Everything on it is a verified copy of the Spark's
     release, so it can be re-uploaded (≈ 1.1 h per stream, §5).
2. **Delete the closed TCELM arms' 12 training checkpoints** (≈ 65 GiB: H1, H2, H3, H4, H6 at steps 1,907 and 2,384,
   S1 and S2 at 1,000).
   - Every export has a verified Spark copy. `scripts/vm_export_check.sh` re-checks that, and lists any reference to
     the paths, just before deleting.
   - `tcelm-fs` then has ≈ 100 GiB free, which holds Stages 1 and 2 (peak ≈ 70 GiB).
   - The baseline seeds' 18 milestones (≈ 96 GiB) stay.
   - Optional, another 5.3 GiB: `runs/_preflight/tcelm-a_20261129_170301`, from the first day's preflight.
3. **Enlarge `tcelm-fs`:** not needed for Stages 1–2 under 1 and 2.
   - Without the deletion, Stage 1's checkpoints (≈ 44 GiB) do not fit in 35 GiB unless `ckpt_keep` drops to 1.
   - Stage 3 (three full 10B continuations, each keeping its milestones) and Stage 4 (20B streams of 79–87 GiB, 1B
     checkpoints of 13.4 GiB) need their own storage decision when they are approved.

**Recommendation:** 1 + 2 for Stages 1–2. That means no spend on storage and no new resource; the deletion still needs
the owner's approval.

## 4. Where to pack (§2.3): upload the packed streams instead

The uplink runs at 11 MB/s (§5), so a packed stream takes about as long to upload as the cloud would take to pack it
from the bundle. Uploading needs no new VM, and the same reference checksums verify the result.

| Option | Idle H100-VM time for Stage 1 | Other cost | Needs |
|---|---|---|---|
| **Upload packed streams from the Spark (recommended)** | ≈ 1.1 h (A's stream; B and the bundle upload while A trains) | none | the VM running during the upload |
| Pack on the H100 VM (16 vCPU) | ≈ 0.7 h (bundle upload) + ≈ 2 h per stream (packing) | | |
| Small CPU VM on `tcelm-fs` (planner's option) | 0 | CPU-VM hours; `tcelm-fs` space for the streams (option 2 + growth) | owner approval to create the VM |

**Order under the recommendation:**
1. Upload the repo at the tag, the tokenizers with B's lexicons, the A/B eval sets and stream A_128k (≈ 1.1 h), then
   run `sha256sum -c`.
2. The H100 throughput smokes (0.5B and 1B @ 128k on A).
3. Stage 1 starts (pre-approved once §1's regression and the smokes pass).
4. While A trains, upload B_128k, B_64k (for its throughput smoke) and the bundle; each is checked before use.

## 5. Upload throughput (measured 2026-12-07 10:16–10:37)

| Test | Rate |
|---|---|
| 1 ssh stream, 600 s | **11.07 MB/s** (6.64 GB) |
| 4 ssh streams, 600 s | **11.07 MB/s** in total (3.1 / 3.1 / 2.6 / 2.3) |
| 16 streams | stopped: the VM's sshd refuses that many simultaneous new connections (MaxStartups) |
| Shared filesystem write (4 GiB, direct I/O) | 546 MB/s |

**Method:** `scripts/upload_throughput.py`. Real release files (zstd parquet shards, incompressible) were streamed to
`cat > /dev/null` on the VM. Raw output: `reports/ops/upload_throughput_2026-12-07_1016.json`.

**Reading:** one stream already fills the link (≈ 89 Mbit/s). More streams only split it, so uploads need no
parallelism. The download direction is the one that is limited per connection (≈ 60–70 KB/s per stream, D-062 Q10).

**Times at 11.07 MB/s:**

| Item | Size | Time |
|---|---|---|
| Bundle | 29.3 GB | 0.74 h |
| A_128k | 41.9 GB | 1.05 h |
| B_128k | 46.2 GB | 1.16 h |
| B_64k | 24.7 GB | 0.62 h |
| A-cap | 45.1 GB | 1.13 h |
| B-cap | 49.4 GB | 1.24 h |
| Eval sets A + B and the repo | | ≈ 4 min |

**VM time used for this report:** 10:15–10:37, ≈ 0.37 h.
