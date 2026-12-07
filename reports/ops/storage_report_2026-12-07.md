# Storage report: the H100 shared filesystem and the swe_llm runs (2026-12-07)

**For:** the owner's storage decision (`TASK_tcelm_swe_integration.md` §2.2) and the question of where to pack (§2.3).
**Status:** DRAFT. The sizes of what swe needs are measured on the Spark. The VM side is still the last estimate,
because the H100 VM (`tcelm-a`) is stopped. `scripts/vm_storage_report.sh tcelm-a` fills in the exact inventory: one
`du` pass over the filesystem, read-only, about 5 minutes of VM time. This is planned together with the
upload-throughput test (§2.1).

Units: GiB = 2^30 bytes (what `du`/`df` print); GB = 10^9.

## 1. The filesystem today

| | |
|---|---|
| Filesystem | `tcelm-fs` (Nebius shared filesystem), 256 GiB, mounted at `/mnt/tcelm` on `tcelm-a` |
| Free | **≈ 33 GiB (≈ 35 GB), estimate**: 42 GB measured before S2, minus S2's step-1,000 checkpoint and export |
| Growth | size can only grow (console or `nebius compute filesystem update`); speed does not depend on size (`cloud/nebius/config.env`) |
| GPU VM boot disk | 100 GiB (OS and venv cache; free space to be read in the inventory) |

**What is on it** (by area; exact sizes from the inventory):
- **TCELM data:** the SmolLM2-tokenized 10.5B stream (uint16, ≈ 20 GiB), the val sets, the venv.
- **TCELM runs:**
  - the baseline seeds (seed 0's 10B run with milestones; seeds 1–4 trunks and d2.5B branches);
  - the LR sweep;
  - E2 (pilot, H1–H3 and controls), the A-track (H4, H6) and the head-start screens (S1, S2).
  - Each kept 0.5B checkpoint is ≈ 5.5 GiB (model plus AdamW state). Exports are ≈ 0.9 GiB each.
- **Exports:** every TCELM export on the VM had a byte-identical copy on the Spark at the last check (139 identical,
  24 LR-sweep files fetched afterwards: `reports/ops/vm_export_check_2026-12-06_0309.txt`).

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

**Peak need, Stage 1 (A × 3 seeds + B, run one at a time):**

| | GiB |
|---|---|
| Bundle + tokenizers + repo | 28.2 |
| Streams A_128k + B_128k | 82 |
| Val sets A + B | 1.6 |
| The running screen's checkpoints (peak) | 26 |
| Kept trunk checkpoints (A seed 0, B) | 13 |
| **Total** | **≈ 151** |

**Stage 2:**
- Two streams at a time, swapped per arm: the largest pair is B-cap + A-cap = 88 GiB.
- Four more kept trunks (+26 GiB).
- Peak ≈ 165 GiB, assuming Stage 1's streams are deleted before Stage 2 packs its own.

**Shortfall against ≈ 33 GiB free: ≈ 120 GiB for Stage 1, ≈ 135 GiB for Stage 2.**

## 3. Options

1. **Delete the closed TCELM arms' training checkpoints** (H1–H6, S1, S2; the planner's list).
   - Every export already has a verified Spark copy. `scripts/vm_export_check.sh` re-checks that and lists any
     reference before deleting.
   - What they hold comes from the inventory. By count, H1–H3 + controls, H4, H6, S1 and S2 kept on the order of
     10–15 checkpoints (≈ 55–80 GiB).
   - That alone does not cover Stage 1.
   - The baseline seeds' milestones stay under the "every milestone is kept" rule.
2. **Enlarge `tcelm-fs`** by ≈ 150 GiB (256 → ≈ 400 GiB). Growth is one call, with no downtime and no change in
   speed. The cost is the console price per GiB-month; it cannot be shrunk again.
3. **Both:** delete the closed arms' checkpoints and grow by less (≈ 80–100 GiB).
4. **Reduce the need instead:**
   - (a) Keep the bundle only until the streams in use are packed. Re-upload it when a later stage needs another
     stream: −27 GiB, but each re-upload costs the measured upload time.
   - (b) If the uplink is fast enough, upload packed streams from the Spark instead of the bundle. A_128k / 10B is
     42 GB; packing in the cloud would then be unnecessary.
   - (c) Put the stream in use on the GPU VM's boot disk, if the inventory shows room. This is not shared, but it
     persists across stop/start.

**Recommendation (pending the inventory):** option 3. Delete the closed arms' checkpoints after the export check, and
grow the filesystem by enough to hold Stage 2's peak with a 20% margin. Decide 4(b) after the throughput test: if the
upload runs at ≥ 20 MB/s, uploading the two Stage-1 streams (≈ 88 GB, ≈ 1.2 h) beats creating a CPU VM to pack them.

## 4. Where to pack (§2.3)

| Option | Time | Cost | Needs |
|---|---|---|---|
| Small CPU VM, shared FS attached (planner's recommendation; `cloud/nebius/prep.sh` already creates such a VM) | ≈ 1 h per stream on 32 cores (ROUND3_REPORT §9) | CPU-VM hours | owner approval to create the VM |
| H100 VM while idle | ≈ 1 h per stream (fewer cores: to be read) | GPU-VM hours | nothing new |
| Upload packed streams from the Spark | 42–49 GB per stream at the measured rate | none in the cloud | the throughput test |

`sha256sum -c` against `frozen/checksums/<stream>.sha256` runs before any run uses a stream, whichever path packed or
copied it.
