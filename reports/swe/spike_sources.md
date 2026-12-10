# Where do the swe training spikes come from? (the planner's task 2026-12-09 evening §5; CPU, descriptive)

**Numbers:** `reports/swe/spike_sources.json`, `spike_pd_bins.json`, `spike_pd_docs.json`, `bm/scored_bytes.json`.
**Scripts:** `scripts/swe_spike_sources.py`; the per-batch source shares and the text comparison are short computations
recorded in the JSON files. No text is stored.

## 0. Summary

- **The text causes the spikes, not the tokenizer.** B128 and B64 read A's documents at other steps. Their spike
  batches draw 45% and 41% of their tokens from documents that A reads in its own spike batches. For their other
  batches the share is 0.8% and 1.0%.
- **One source drives them: `swedish_pd`, public-domain Swedish books** (mostly 19th century; median document 461 kB,
  about 130k A tokens).
  - A's 34 shared spike batches (the same batch spiked in all three seeds) have a median `swedish_pd` token share of
    17%, against 0% in random batches (AUC 0.85).
  - **The effect has a threshold:**

    | `swedish_pd` share of the batch | batches (trunk 500–1,890) | shared spikes | rate |
    |---|---|---|---|
    | 0 | 864 | 5 | 0.6% |
    | 0–5% | 165 | 0 | 0 |
    | 5–10% | 94 | 0 | 0 |
    | 10–15% | 119 | 7 | 5.9% |
    | 15–20% | 82 | 12 | 14.6% |
    | > 20% | 67 | 10 | 14.9% |

    29 of the 34 shared spikes are in batches with more than 10% `swedish_pd`. On their own batches, the same holds
    for B128 (35 of 44 spikes) and B64 (39 of 48) (§3).
- **It is not one bad book, and not long documents as such.**
  - The 29 `swedish_pd` documents in spike batches and the 40 in calm `swedish_pd` batches are all different books.
    Their text features are alike: compression 0.44 against 0.41, OCR markers 0.47 against 0.54 per kB, no encoding
    damage, a similar era mix.
  - Batches whose long documents come from other sources spike at 0.7–1.8%. Those sources are Riksdag records, PDFs
    and NCC.
  - What matters is how much of one batch is a run of old-Swedish book text.
- **A candidate rule** (§5), which keeps the data: split `swedish_pd` documents into ≤ 32 kB pieces at paragraph
  boundaries and interleave them through the stream, so no batch holds more than about 5% of it. A plain filter would
  remove 3.35% of the bytes and with them the historical Swedish (`val_sv_old`). Neither is applied: a rebuild is the
  owner's decision and would apply only to later stages.
- **The scored-byte question** (low priority) is solved exactly (§7).

## 1. Method

- **Spikes**, as in `scripts/swe_seed_noise.py`:
  - ce above its centred 51-step rolling median by more than 3 robust SDs (1.4826 × the 201-step rolling median
    absolute residual);
  - trunk steps after the 500 warmup steps, up to the trunk end.
- **Which tokens a step reads.** Logged step s is the s-th update. Its loss is that of 0-based batch s − 1, which reads
  stream tokens [(s − 1)·2^20, s·2^20] (no skip ranges). The batch's documents come from the stream's `doc_index`. Their
  ordinals are the 10B list's, the same in every stream (checked for all 2,249,903 of Bm's).
- **Across tokenizers.** Each document gets A's batch index (the batch where A reads its first token). For each spike
  batch of an arm: the share of its tokens whose documents A reads in an A spike batch. The null is the same share in
  every non-spike batch of that arm (±1 step excluded).
- **Document features** come from A's tokens decoded with A's tokenizer (exact bytes). Per batch:
  - the token-weighted mean and the maximum of each feature;
  - the token share by source and the largest document's share;
  - near-duplicate documents (identical first 200 characters).

  Spike batches are compared with 200 random non-spike A batches by the AUC of each feature (0.5 = no difference).
- **Source shares across all 1,391 trunk batches** (§4) come from `doc_meta` alone, with no decoding.

## 2. Spike batches per run (trunk, after warmup)

| Run | trunk steps after warmup | spikes | clip events | grad-norm p99 |
|---|---|---|---|---|
| A s0 | 1,391 | 36 | 5 | 0.58 |
| A s1 | 1,391 | 37 | 6 | 0.61 |
| A s2 | 1,391 | 35 | 4 | 0.67 |
| B128 s0 | 1,599 | 44 | 6 | 0.71 |
| B64 s0 | 1,679 | 48 | 7 | 0.62 |

A's three seeds share 34 spike batches (within ±1 step). 38 batches spiked in at least one seed. Per trunk step, B128
(2.8%) and B64 (2.9%) spike about as often as A (2.6%); their larger counts come from their longer trunks.

## 3. The text, not the tokenizer

| Arm | spike batches | their tokens from A's spike-batch documents (any seed) | the same in non-spike batches (null) | spike batches with a majority from them | null rate |
|---|---|---|---|---|---|
| A s0 | 36 | 97.9% | 0.16% | 36 | 0.16% |
| A s1 | 37 | 98.0% | 0.08% | 37 | 0.08% |
| A s2 | 35 | 97.9% | 0.24% | 35 | 0.23% |
| B128 s0 | 44 | 44.6% | 0.83% | 24 | 0.88% |
| B64 s0 | 48 | 41.3% | 0.98% | 21 | 1.04% |

- **For A**, the table only restates that the seeds share batches.
- **For B128 and B64** it is the test. Their batches cut the document sequence at different places, so a B spike batch
  can overlap A's spike documents only if the same text triggers it. About half of B's spikes do (21–24 batches, 40–55
  × the null rate).
- **The same source drives B's spikes**, measured on B's own batches (each batch's `swedish_pd` share from its
  stream's `doc_meta`):

  | Arm | spikes | in batches with > 10% `swedish_pd` | spike rate there | rate without `swedish_pd` |
  |---|---|---|---|---|
  | B128 s0 | 44 | 35 | 12.2% (288 batches) | 0.57% (1,048) |
  | B64 s0 | 48 | 39 | 12.8% (304 batches) | 0.45% (1,114) |
  | A (shared) | 34 | 29 | 10.8% (268 batches) | 0.58% (864) |

## 4. What is in the spike batches

**Batch features, A's 34 shared spike batches against 200 random non-spike batches** (medians; AUC > 0.5 = higher in
spike batches):

| Feature | spike | random | AUC |
|---|---|---|---|
| `swedish_pd` token share | 0.171 | 0.000 | **0.849** |
| share of tokens in documents > 50 kB | 0.466 | 0.337 | **0.868** |
| largest document's token share | 0.190 | 0.112 | **0.848** |
| documents in the batch | 733 | 950 | 0.114 |
| largest document (kB) | 733 | 547 | 0.750 |
| OCR markers per kB (mean) | 0.054 | 0.041 | 0.700 |
| table lines (mean) | 0.011 | 0.008 | 0.665 |
| compression ratio (mean) | 0.412 | 0.406 | 0.653 |
| non-letter share (mean) | 0.201 | 0.199 | 0.645 |
| share of tokens with compression < 0.25 (repetition) | 0.0006 | 0.0053 | 0.313 |
| encoding damage per kB (mean) | 0.000 | 0.0002 | 0.338 |
| digit share (mean) | 0.011 | 0.013 | 0.309 |
| near-duplicate documents | 0 | 0 | 0.443 |
| `fineweb2hq_swe` share | 0.259 | 0.322 | 0.139 |
| `wikipedia_sv` share | 0.047 | 0.059 | 0.117 |

Repetition, encoding damage, digits and near-duplicates point the other way or not at all. The signal is `swedish_pd`
and the long documents it brings.

**Across all trunk batches** (§0's table): no shared spike below 10% `swedish_pd`, a rate that rises above it, and 29 of
34 shared spikes above it.

**Long documents from other sources** do not do this:
- Batches without `swedish_pd` whose documents over 200 kB make up more than 10% of the batch: 622 batches, spike
  rate 0.8%. Above 20%: 281 batches, 1.8%.
- The five shared spikes without `swedish_pd` all have 24–51% of their tokens in long Riksdag, PDF or NCC documents.
  So a single very long document can do it too, much more rarely.

**Inside `swedish_pd`:** the books in spike batches are not special.

| | spike batches (29) | calm batches with > 5% (40) |
|---|---|---|
| distinct books | 29 | 40 (none in common) |
| compression ratio | 0.443 | 0.405 |
| OCR markers per kB | 0.47 | 0.54 |
| encoding damage | 0 | 0 |
| era (token share): c19 / none / unknown | 0.56 / 0.30 / 0.14 | 0.65 / 0.19 / 0.16 |

The difference between spiking and calm `swedish_pd` batches is how much of the batch the books fill (§0), not which
books.

## 5. A candidate rule (not applied)

**`swedish_pd` in the screen region:** 852 documents, 379.2 MB, 3.35% of the bytes to `screen_25`. Quartiles of
document size: 144 / 461 / 700 kB (95th percentile 924 kB). Era (bytes): c19 61%, none 23%, unknown 15%, pre-1800 2%.
In the whole 10B list: 3,416 documents, 1.59 GB, 3.42%.

| Rule | What it removes | What changes |
|---|---|---|
| **A. Chunk and interleave** (preferred): split every `swedish_pd` document into ≤ 32 kB pieces at paragraph boundaries, each piece its own document; spread the pieces through the stream by a fixed permutation | nothing: the same bytes | ≈ 12,300 pieces in the screen region instead of 852 documents (+11,400 EOS tokens); the batch-level `swedish_pd` share falls from up to 30% to about its mean, 3–4%, where no shared spike occurred; the stream order changes, so every arm needs the rebuilt stream |
| B. Filter: drop `swedish_pd` | 852 documents, 379.2 MB (3.35%), all Swedish (historical) | removes most of the old-Swedish signal; `val_sv_old` would likely suffer; B128's only subset loss was already Old Swedish (+0.0020) |
| C. Cap document length everywhere (e.g. 64 kB pieces), interleaved | nothing | also covers the five non-`swedish_pd` spikes; touches 3,817 other documents over 200 kB (1.65 GB, 14.5%), so a larger rebuild |

**Expected effect of A:** the 29 shared spikes in batches with more than 10% `swedish_pd` should mostly go. That is
85% of A's shared spikes; for B128 and B64 it is 35 of 44 and 39 of 48.

**Whether that narrows A's seed spread is open.** The spikes are shared across seeds, so they move all seeds together;
the seed spread may come from elsewhere. A lower-LR A seed (decision 11) and rule A answer different questions.

**Nothing is rebuilt.** That is the owner's decision, and it would apply only to later stages.

## 6. Per-token losses (optional H100 job 4)

Queued after Bm s0 (`runs/_queues/swe_post.list`, `scripts/swe_spike_token_losses.py`).
- **What it scores:** 12 of the shared spike batches and their neighbours (b ± 2 that spiked in no seed). Every
  document piece is scored with A s0's decayed export: per-document mean and max NLL, and its share of the batch's
  summed NLL.
- **What it can and cannot show:** a model trained past the spike cannot reproduce the spike. It can show whether the
  `swedish_pd` pieces carry an outsized share of the batch's loss.
- **Run:** H100, 2026-12-10, 10 min (0.16 GPU-h), after the out-of-memory fix (one window per log-softmax; the first
  try ran out of memory after 20 s). Readout: `scripts/swe_spike_losses_readout.py` -> `reports/swe/spike_token_losses.json`.
- **Coverage:** 12 spike batches and 23 control batches (b ± 2; one neighbour of 1876 spiked, so it is left out).

| | spike (12) | control (23) |
|---|---|---|
| mean NLL of the batch (A s0 decayed, nats) | 3.30 | 2.94 |
| top document's share of the batch's summed NLL | 0.25 | 0.10 |
| batches whose top document is `swedish_pd` | **10** | 1 |
| batches with a `swedish_pd` piece ≥ 100k tokens | **10** | 1 |
| share of the summed NLL in the worst 1% of tokens | 0.041 | 0.045 |

- **Result: in 10 of the 12 spike batches, one long `swedish_pd` piece carries a fifth to a third of the batch's loss.**
  - The piece is 141k–230k tokens, 13–22% of the batch.
  - Its mean NLL is 3.7–5.5 nats (mean 4.6), against 2.9 for a control batch. The decayed model still finds these
    books hard.
  - Its share of the batch's summed NLL is 0.19–0.35.
  - The other two spike batches are led by a `dynaword` piece (172k tokens, 5.1 nats) and an `ncc_dan` piece
    (223k, 3.8).
- **The excess is spread over the piece, not concentrated in a few tokens.** The worst 1% of tokens hold the same
  share of the loss in spike and control batches (0.041 against 0.045). Documents with a mean NLL above 6 nats are no
  more common in spike batches: one there, six in the controls (which are twice as many batches).
- **Size alone is not enough.**
  - Control 1225 also holds a 233k-token `swedish_pd` piece and did not spike. Its mean NLL is 3.55, below 8 of the
    10 spike pieces.
  - Control 548 holds a 238k-token `gutenberg_sv` piece at 3.72 nats.
  - So the spike batches pair a long piece with a high per-token loss.
- **Limit:** the model has trained past the spikes, so these are today's losses on the same text, not the losses at the
  spike step. The ranking of documents is what carries over.
- **For the candidate rule (§5):** chunking `swedish_pd` into ≤ 32 kB pieces would make each piece about 7k tokens
  (A's ≈ 4.7 bytes per Swedish token), under 1% of a batch, against the 13–22% seen here. The rule was not applied; deciding is the
  owner's.

## 7. The scored-byte differences between tokenizers (low priority): solved

`reports/swe/bm/scored_bytes.json`. Docval scores tokens 2..L of every 4,096-token window of every document, so:

scored bytes = doc_nbytes − (bytes of each document's first token) − (bytes of the first token of each later window).

The formula reproduces docval exactly for all three tokenizers. On `val` (93,513,613 bytes, 13,574 documents):

| | first-token bytes (mean) | later windows | their first-token bytes | scored bytes |
|---|---|---|---|---|
| A_128k | 47,311 (3.49) | 2,286 | 10,492 | 93,455,810 (= docval) |
| B_128k | 49,268 (3.63) | 2,663 | 10,868 | 93,453,477 (= docval) |
| B_64k | 41,759 (3.08) | 2,797 | 11,235 | 93,460,619 (= docval) |
| Bm_128k | 47,657 (3.51) | 2,317 | 10,416 | 93,455,540 (predicted; Bm's docval since gave 93,455,540, exact) |

- **B64 scores more bytes than A** because its first tokens are shorter (a smaller vocabulary splits the first word
  more). Its extra later windows (it needs more tokens per document) cost less than that saves.
- **B128 scores fewer** because B's seed tokens make the first token longer (a whole stem).
- **Effect on bpb:** ≤ 1e-4. Differences between arms change by less than that.

## 8. Bm s0's spikes: a fourth tokenizer, the same documents (2026-12-10)

`scripts/swe_spike_bm.py`, `reports/swe/spike_bm.json`. Same spike rule; Bm's trunk after warmup, 1,412 steps.

| `swedish_pd` share of the batch's tokens | 0 | (0, 5%] | (5, 10%] | (10, 15%] | (15, 20%] | > 20% |
|---|---|---|---|---|---|---|
| Bm spike batches | 4 | 1 | 1 | 6 | 11 | 14 |
| other Bm trunk batches | 810 | 165 | 87 | 108 | 72 | 60 |
| spike rate | 0.5% | 0.6% | 1.1% | 5.3% | 13.3% | 18.9% |

- **37 spikes** (2.6% of steps; A 2.5–2.7%, B128 2.8%, B64 2.9%). **31 of them sit in batches with more than 10%
  `swedish_pd`**, a group that makes up 18% of the other batches. A: 29 / 34; B128: 35 / 44; B64: 39 / 48.
- **Bm's spike batches carry 43% of their tokens from the documents of A's shared spike batches.** For its other
  batches the share is 1.0%. B128: 45%, B64: 41%.
- So Bm reproduces the finding with a fourth tokenization: the spikes follow the public-domain books, not the
  tokenizer.

