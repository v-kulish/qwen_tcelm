#!/usr/bin/env python3
"""Stage 2 & Stage 3 Neural Pilot Evaluation Suite for Track 3C (NL-Tok).

Evaluates any trained checkpoint from Tier C-NL (B0, B1-MW, NL1-fixed, NL1-fixed+drop15, NL2b) on:
  1. Exact Per-Document Canonical UTF-8 BPB on held-out val_sv and val_en (splitting tok_bpb vs gap_bpb for NL2b).
  2. Free-Running Generation Audit (N continuations x gen_steps):
       - Invalid-decode rate (unclosed_slots, stray_closes, unfilled_holes)
       - Streaming emission buffer lag (mean tokens buffered before surface byte is finalized)
       - Effective generation speed (UTF-8 bytes/step and UTF-8 bytes/sec)
       - Free-sampling discontinuous token firing rate
  3. Gap-Length Stratified Clause BPB (held-out SV & EN sentences grouped by reference NL1-fixed max gap d in {0,1,2,3,4},
     scored as complete UTF-8 strings so every tokenizer faces exact same bytes with zero boundary bias).
  4. Controlled Syntactic Minimal Pairs (512 pairs = 4 suites x 32 templates x 4 filler lengths L in {1, 3, 6, 10}):
       - sv_partikelverb : Swedish V2 split partikelverb across adverbials/negation
       - sv_double_def   : Swedish double definiteness (den/det/de [L adj] ...-en/-et/-na)
       - en_phrasal_corr : English separable phrasal verbs + correlatives (both..and, neither..nor, between..and)
       - balanced_delim  : EN+SV parenthetical / quote balance across L words
     Scored by exact tokenizer-invariant full-sentence joint NLL (token + gap).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tcelm.eval.run import load_model
from tcelm.model.loss import IGNORE
from tcelm.model.model import set_compile
from tcelm.nltok.codec import NLTokenizer
from tcelm.utils import atomic_write_json

LN2 = math.log(2.0)


# ===================================================================== Exact Full-String Scoring
@torch.no_grad()
def score_texts_exact_nll(
    model,
    tok: NLTokenizer,
    texts: list[str],
    eos_id: int,
    device: torch.device,
    seq_len: int = 2048,
    batch_tokens: int = 16384,
) -> tuple[list[float], list[float], list[int], list[int]]:
    """Score exact per-document joint NLL (total_nll, gap_nll, n_tokens, n_utf8_bytes) for each text.

    Prefixes each document with `eos_id` (matching packed training where every document follows the
    previous document's EOS) so EVERY token of the document (including its first token!) is scored
    under an identical, tokenizer-invariant BOS/EOS conditioning!
    """
    is_nl2b = tok.mode == "NL2b"
    streams = tok.encode_batch(texts, derivation_dropout=0.0)

    # Chunk long docs into non-overlapping <= seq_len windows (each prefixed by eos_id for first window)
    windows: list[tuple[int, np.ndarray, np.ndarray | None]] = []
    n_toks_per_doc = [0] * len(texts)
    n_bytes_per_doc = [len(t.encode("utf-8")) for t in texts]

    for doc_i, st in enumerate(streams):
        toks = [eos_id] + list(st.tokens)
        gaps = ([-1] + list(st.gaps)) if (is_nl2b and st.gaps is not None) else None
        n_toks_per_doc[doc_i] = len(st.tokens)
        L = len(toks)
        pos = 0
        while pos < L - 1:
            end = min(L, pos + seq_len + 1)
            t_win = np.asarray(toks[pos:end], dtype=np.int64)
            g_win = np.asarray(gaps[pos:end], dtype=np.int64) if gaps is not None else None
            windows.append((doc_i, t_win, g_win))
            pos = end - 1

    tot_nll = [0.0] * len(texts)
    gap_nll = [0.0] * len(texts)

    i = 0
    while i < len(windows):
        batch = []
        btok = 0
        while i < len(windows) and btok + (len(windows[i][1]) - 1) <= batch_tokens:
            batch.append(windows[i])
            btok += len(windows[i][1]) - 1
            i += 1
        if not batch:
            batch = [windows[i]]
            i += 1

        in_ids = np.concatenate([w[1][:-1] for w in batch])
        lab_ids = np.concatenate([w[1][1:] for w in batch])
        lens = [len(w[1]) - 1 for w in batch]
        cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)

        ids_t = torch.from_numpy(in_ids).to(device)
        lab_t = torch.from_numpy(lab_ids).to(device)
        ig_t = tg_t = None
        if is_nl2b:
            ig_t = torch.from_numpy(np.concatenate([w[2][:-1] for w in batch])).to(device)
            tg_t = torch.from_numpy(np.concatenate([w[2][1:] for w in batch])).to(device)

        use_amp = device.type == "cuda"
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(ids_t, cu, input_gaps=ig_t)
            from tcelm.model.loss import token_logprobs

            tok_nll_t, _, _ = token_logprobs(
                out.hidden, model.output_weight, lab_t, chunk=8192, bias=model.logit_bias()
            )
            g_nll_arr = np.zeros(len(lab_ids), dtype=np.float64)
            if is_nl2b and model.gap_head is not None and tg_t is not None:
                gm = (lab_t != IGNORE) & (tg_t >= 0)
                if gm.any():
                    g_logits = model.predict_gap_logits(out.hidden[gm], lab_t[gm]).float()
                    g_vals = F.cross_entropy(g_logits, tg_t[gm], reduction="none").cpu().numpy()
                    g_nll_arr[gm.cpu().numpy()] = g_vals

        t_arr = tok_nll_t.float().cpu().numpy().astype(np.float64)
        off = 0
        for doc_i, t_win, _ in batch:
            ln = len(t_win) - 1
            tot_nll[doc_i] += float(t_arr[off : off + ln].sum() + g_nll_arr[off : off + ln].sum())
            gap_nll[doc_i] += float(g_nll_arr[off : off + ln].sum())
            off += ln

    return tot_nll, gap_nll, n_toks_per_doc, n_bytes_per_doc


# ===================================================================== Streaming Buffer Lag
def compute_streaming_buffer_lag(tok: NLTokenizer, tokens: list[int], gaps: list[int] | None) -> float:
    """Mean tokens emitted while at least one earlier frame/hole is open (waiting for its closing token)."""
    if tok.mode in ("B0", "B1-MW") or not tok.disc_rules or not tokens:
        return 0.0
    if tok.mode in ("NL1-raw", "NL1-fixed", "NL1-hybrid"):
        stack: list[int | None] = []
        total_depth = 0
        close_id = tok.slot_close_id
        for t in tokens:
            if close_id is not None and t == close_id:
                if stack and stack[-1] is None:
                    stack.pop()
                    while stack and stack[-1] is not None:
                        stack[-1] -= 1
                        if stack[-1] == 0:
                            stack.pop()
                        else:
                            break
            else:
                r = tok._disc_by_id.get(t)
                if r is not None:
                    stack.append(r.fixed_c)
                else:
                    while stack and stack[-1] is not None:
                        stack[-1] -= 1
                        if stack[-1] == 0:
                            stack.pop()
                        else:
                            break
            total_depth += len(stack)
        return total_depth / len(tokens)
    # Open-slot (NL2a / NL2b): count active deferred right-halves waiting for their open slots to fill
    pending_slots: list[int] = []
    total_depth = 0
    for idx, t in enumerate(tokens):
        r = tok._disc_by_id.get(t)
        if r is not None:
            k = int(gaps[idx]) if (gaps is not None and idx < len(gaps) and gaps[idx] >= 0) else 0
            pending_slots = [max(0, p - 1) for p in pending_slots]
            pending_slots = [p for p in pending_slots if p > 0]
            if k > 0:
                pending_slots.append(k)
        else:
            pending_slots = [max(0, p - 1) for p in pending_slots]
            pending_slots = [p for p in pending_slots if p > 0]
        total_depth += len(pending_slots)
    return total_depth / len(tokens)


def _classify_decode_failure(
    tok: NLTokenizer,
    gen_t: list[int],
    gen_g: list[int] | None,
    diag: dict,
    ended_with_eos: bool,
    gen_steps: int,
) -> str:
    """Distinguish artificial `gen_steps` truncation-knife cutoffs from true mid-sequence syntax errors.

    Returns `"tail_cutoff"` or `"mid_seq_invalid"`.
      - Any stray close / malformed gap tag, or premature EOS while holes/slots remain open, is always
        a true `"mid_seq_invalid"` error.
      - For open-slot codecs (`NL2a` / `NL2b`), `_decode_open_slot` always fills the leftmost empty slot
        first (`advance_cur()`), so a pair opened at step `t` with gap `k <= W` is mathematically guaranteed
        to have all `k` preceding slots filled by step `t + k`. Thus every unfilled hole on a non-EOS
        `gen_steps`-truncated sequence (with `stray_closes == 0`) was opened in the final `W` steps.
      - For nested codecs (`NL1-raw` / `NL1-fixed` / `NL1-hybrid`), replay the stack with open step indices:
        any unclosed explicit `</slot>` frame (`fixed_c is None`) opened strictly before `len(gen_t) - W`
        was genuinely forgotten mid-sequence (`"mid_seq_invalid"`); otherwise it is a `"tail_cutoff"`.
    """
    if ended_with_eos or int(diag["stray_closes"]) > 0 or len(gen_t) < int(gen_steps):
        return "mid_seq_invalid"
    if tok.mode in ("NL2a", "NL2b"):
        return "tail_cutoff"
    # Nested codecs: track exact open step index per unclosed stack frame
    w_tail = max(1, int(tok.window_W))
    close_id = tok.slot_close_id
    disc_by_id = tok._disc_by_id
    # stack elements: [remaining_or_None, open_idx]
    stack: list[list[int | None]] = []

    def _finish_one() -> None:
        while stack and stack[-1][0] is not None:
            rem = int(stack[-1][0]) - 1
            stack[-1][0] = rem
            if rem == 0:
                stack.pop()
            else:
                break

    for idx, t in enumerate(gen_t):
        if close_id is not None and t == close_id:
            if stack and stack[-1][0] is None:
                stack.pop()
                _finish_one()
        else:
            r = disc_by_id.get(t)
            if r is not None:
                stack.append([r.fixed_c, idx])
            else:
                _finish_one()

    cutoff = len(gen_t) - w_tail
    for rem, open_idx in stack:
        if rem is None and int(open_idx) < cutoff:
            return "mid_seq_invalid"
    return "tail_cutoff"


# ===================================================================== Free-Running Sampling Audit
@torch.no_grad()
def eval_free_generation(
    model,
    tok: NLTokenizer,
    prompt_docs: list[str],
    eos_id: int,
    device: torch.device,
    n_samples: int = 128,
    prompt_tokens: int = 32,
    gen_steps: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 123,
) -> dict:
    """Autoregressive sampling audit: invalid-decode rate, streaming lag, bytes/sec, and disc firing rate."""
    rng = torch.Generator(device=device).manual_seed(seed)
    is_nl2b = tok.mode == "NL2b"
    disc_ids = set(tok._disc_by_id.keys())

    # Prepare short clean prompts from held-out docs
    prompts: list[tuple[list[int], list[int] | None]] = []
    for doc in prompt_docs:
        st = tok.encode(doc)
        if len(st.tokens) >= prompt_tokens + 4:
            pt = [eos_id] + st.tokens[:prompt_tokens]
            pg = ([-1] + st.gaps[:prompt_tokens]) if (is_nl2b and st.gaps is not None) else None
            prompts.append((pt, pg))
            if len(prompts) >= n_samples:
                break

    if not prompts:
        return {"n_samples": 0}

    n_valid = 0
    n_mid_seq_invalid = 0
    n_tail_cutoff_only = 0
    unclosed_tot = 0
    stray_tot = 0
    unfilled_tot = 0
    gen_bytes_tot = 0
    gen_steps_tot = 0
    gen_disc_tot = 0
    lag_sum = 0.0

    # Batch generation across chunks of 32 prompts for fast GPU execution
    t0 = time.time()
    bs = 32
    use_amp = device.type == "cuda"
    for b0 in range(0, len(prompts), bs):
        sub = prompts[b0 : b0 + bs]
        B = len(sub)
        cur_t = [list(p[0]) for p in sub]
        cur_g = [list(p[1]) for p in sub] if is_nl2b else None
        done = [False] * B

        for _ in range(gen_steps):
            lens = [len(s) for s in cur_t]
            flat_t = torch.tensor([x for s in cur_t for x in s], dtype=torch.long, device=device)
            cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
            flat_g = (
                torch.tensor([x for s in cur_g for x in s], dtype=torch.long, device=device)
                if cur_g is not None
                else None
            )
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_all = model(flat_t, cu, input_gaps=flat_g).hidden
                last_idx = cu[1:].long() - 1
                h_last = h_all[last_idx]
                logits = (h_last.float() @ model.output_weight.float().t())
                bias = model.logit_bias()
                if bias is not None:
                    logits = logits + bias.float()

            # Top-p nucleus sampling
            probs = F.softmax(logits / max(temperature, 1e-5), dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = (cdf - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            pick = torch.multinomial(sorted_p, num_samples=1, generator=rng)
            next_tok = sorted_idx.gather(-1, pick).squeeze(-1)

            next_gap_list = [-1] * B
            if is_nl2b and model.gap_head is not None:
                is_disc_mask = torch.tensor(
                    [int(nt) in disc_ids for nt in next_tok.tolist()], dtype=torch.bool, device=device
                )
                if is_disc_mask.any():
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        g_logits = model.predict_gap_logits(h_last[is_disc_mask], next_tok[is_disc_mask]).float()
                    g_probs = F.softmax(g_logits / max(temperature, 1e-5), dim=-1)
                    g_pick = torch.multinomial(g_probs, num_samples=1, generator=rng).squeeze(-1).tolist()
                    di = 0
                    for j, flag in enumerate(is_disc_mask.tolist()):
                        if flag:
                            next_gap_list[j] = int(g_pick[di])
                            di += 1

            nt_list = next_tok.tolist()
            for j in range(B):
                if done[j]:
                    continue
                if nt_list[j] == eos_id:
                    done[j] = True
                    continue
                cur_t[j].append(int(nt_list[j]))
                if cur_g is not None:
                    cur_g[j].append(int(next_gap_list[j]))
            if all(done):
                break

        # Audit generated continuations (excluding the initial eos_id; decode prompt + continuation
        # together so frames opened near the end of the prompt close properly without stray-close artifacts!)
        for j in range(B):
            p_t = cur_t[j][1 : 1 + prompt_tokens]
            p_g = cur_g[j][1 : 1 + prompt_tokens] if cur_g is not None else None
            gen_t = cur_t[j][1 + prompt_tokens :]
            gen_g = cur_g[j][1 + prompt_tokens :] if cur_g is not None else None
            full_t = p_t + gen_t
            full_g = (p_g + gen_g) if (p_g is not None and gen_g is not None) else None
            full_c_ids, diag = tok.decode_to_contig_ids(full_t, full_g)
            p_c_ids, _ = tok.decode_to_contig_ids(p_t, p_g)
            full_base_ids: list[int] = []
            for cid in full_c_ids:
                full_base_ids.extend(tok.token_to_base_ids(cid))
            p_base_ids: list[int] = []
            for cid in p_c_ids:
                p_base_ids.extend(tok.token_to_base_ids(cid))
            text_full = tok.base_tok.decode(full_base_ids)
            text_prompt = tok.base_tok.decode(p_base_ids)
            gen_bytes = max(0, len(text_full.encode("utf-8")) - len(text_prompt.encode("utf-8")))
            if diag["valid"]:
                n_valid += 1
            else:
                cls = _classify_decode_failure(
                    tok, full_t, full_g, diag, ended_with_eos=done[j], gen_steps=len(p_t) + gen_steps
                )
                if cls == "tail_cutoff":
                    n_tail_cutoff_only += 1
                else:
                    n_mid_seq_invalid += 1
            unclosed_tot += int(diag["unclosed_slots"])
            stray_tot += int(diag["stray_closes"])
            unfilled_tot += int(diag["unfilled_holes"])
            gen_bytes_tot += gen_bytes
            gen_steps_tot += len(gen_t)
            gen_disc_tot += sum(1 for x in gen_t if x in disc_ids)
            lag_sum += compute_streaming_buffer_lag(tok, gen_t, gen_g)

    elapsed = max(1e-6, time.time() - t0)
    n_eval = len(prompts)
    return {
        "n_samples": n_eval,
        "gen_steps_total": gen_steps_tot,
        "gen_bytes_total": gen_bytes_tot,
        "valid_decode_rate_pct": 100.0 * n_valid / max(1, n_eval),
        "invalid_decode_rate_pct": 100.0 * (n_eval - n_valid) / max(1, n_eval),
        "mid_seq_invalid_rate_pct": 100.0 * n_mid_seq_invalid / max(1, n_eval),
        "tail_cutoff_hole_rate_pct": 100.0 * n_tail_cutoff_only / max(1, n_eval),
        "mean_unclosed_slots": unclosed_tot / max(1, n_eval),
        "mean_stray_closes": stray_tot / max(1, n_eval),
        "mean_unfilled_holes": unfilled_tot / max(1, n_eval),
        "mean_buffer_lag_tokens": lag_sum / max(1, n_eval),
        "bytes_per_step": gen_bytes_tot / max(1, gen_steps_tot),
        "bytes_per_sec": gen_bytes_tot / elapsed,
        "disc_firing_rate_pct": 100.0 * gen_disc_tot / max(1, gen_steps_tot),
        "elapsed_s": round(elapsed, 2),
    }


# ===================================================================== Stage 3: Minimal Pairs (SV + EN)
def build_minimal_pairs() -> dict[str, list[dict]]:
    """Construct 512 controlled minimal pairs across filler lengths L in {1, 3, 6, 10}."""
    sv_adv = {
        1: ["inte", "ofta", "aldrig", "alltid"],
        3: ["ju tyvärr inte", "faktiskt nästan aldrig", "trots allt inte", "ganska ofta helt"],
        6: [
            "trots det dåliga vädret faktiskt inte",
            "under hela den långa resan aldrig",
            "enligt den nya rapporten tydligen inte",
            "efter det långa mötet i går inte",
        ],
        10: [
            "trots att alla kollegor i rummet protesterade högt faktiskt inte",
            "under hela den senaste månaden på det stora kontoret aldrig",
            "enligt de nya reglerna som infördes i höstas uppenbarligen inte",
            "efter den långa och mycket komplicerade diskussionen i måndags inte",
        ],
    }
    sv_pv_templates = [
        ("Hon tycker", "om", "av", "kaffe på morgonen."),
        ("Han stängde", "av", "om", "datorn innan han gick."),
        ("De håller", "med", "av", "om det nya förslaget."),
        ("Vi ser", "fram", "ut", "emot den kommande resan."),
        ("Hon gav", "upp", "om", "försöket efter tre timmar."),
        ("Han slog", "på", "med", "lampan i det mörka rummet."),
        ("De lägger", "ner", "fram", "mycket tid på projektet."),
        ("Vi tog", "emot", "av", "gästerna vid huvudingången."),
    ]
    sv_pv_pairs = []
    for L in (1, 3, 6, 10):
        for subj_v, good_p, bad_p, obj in sv_pv_templates:
            for fill in sv_adv[L]:
                sv_pv_pairs.append({
                    "L": L,
                    "good": f"{subj_v} {fill} {good_p} {obj}",
                    "bad": f"{subj_v} {fill} {bad_p} {obj}",
                })

    sv_adj_en = {
        1: ["stora", "gamla", "röda", "nya"],
        3: ["stora mörka tunga", "gamla vackra blå", "nya snabba moderna", "långa smala vita"],
        6: [
            "stora mörka tunga och mycket gamla",
            "nya snabba moderna och extremt dyra",
            "vackra ljusa rena och väl bevarade",
            "långa breda stabila och helt nybyggda",
        ],
        10: [
            "stora mörka tunga gamla men fortfarande oväntat snabba och mycket pålitliga",
            "nya moderna eleganta ljusa tysta men ändå väldigt rymliga och praktiska",
            "gamla slitna historiska välkända och av många besökare mycket uppskattade",
            "höga smala gröna gamla och efter den långa vintern ganska trötta",
        ],
    }
    sv_dd_templates = [
        ("Vi såg den", "bilen", "bilet", "på vägen hem."),
        ("Hon läste den", "boken", "boket", "under semestern."),
        ("De köpte den", "stolen", "stolet", "i den lilla butiken."),
        ("Han öppnade den", "dörren", "dörret", "utan att tveka."),
        ("Vi besökte det", "huset", "husen", "vid den gamla sjön."),
        ("Hon målade det", "bordet", "borden", "i en ljus färg."),
        ("De reparerade det", "taket", "taken", "före den första snön."),
        ("Han lyfte det", "paketet", "paketen", "från golvet."),
    ]
    sv_dd_pairs = []
    for L in (1, 3, 6, 10):
        for prefix, good_n, bad_n, suffix in sv_dd_templates:
            for fill in sv_adj_en[L]:
                sv_dd_pairs.append({
                    "L": L,
                    "good": f"{prefix} {fill} {good_n} {suffix}",
                    "bad": f"{prefix} {fill} {bad_n} {suffix}",
                })

    en_fill = {
        1: ["box", "offer", "plan", "report"],
        3: ["heavy wooden box", "generous new offer", "careful initial plan", "detailed annual report"],
        6: [
            "extremely heavy and awkward wooden box",
            "surprisingly generous and unexpected new offer",
            "carefully drafted and well reviewed plan",
            "long technical and thoroughly edited report",
        ],
        10: [
            "extremely heavy old wooden box sitting right beside the door",
            "surprisingly generous final offer sent directly by the regional director",
            "carefully structured long term plan agreed upon by both committees",
            "detailed fifty page financial report prepared during the late autumn",
        ],
    }
    en_templates = [
        ("She picked the", "up", "of", "before leaving the office."),
        ("He turned the", "down", "at", "after reading every page."),
        ("They put the", "off", "of", "until the following Tuesday."),
        ("We looked the", "over", "under", "during the afternoon break."),
        ("The choice is between the", "and", "or", "the alternative proposal."),
        ("They discussed both the", "and", "nor", "the revised budget."),
        ("He accepted neither the", "nor", "and", "the compromise draft."),
        ("She sent the", "out", "of", "to every team member."),
    ]
    en_pairs = []
    for L in (1, 3, 6, 10):
        for pre, good_p, bad_p, post in en_templates:
            for fill in en_fill[L]:
                en_pairs.append({
                    "L": L,
                    "good": f"{pre} {fill} {good_p} {post}",
                    "bad": f"{pre} {fill} {bad_p} {post}",
                })

    delim_fill_en = {
        1: ["updated", "2024", "draft", "verified"],
        3: ["updated in May", "published last autumn", "verified by experts", "revised twice already"],
        6: [
            "updated earlier this spring by staff",
            "published last autumn in the journal",
            "verified independently by three external reviewers",
            "revised twice before the final release",
        ],
        10: [
            "updated earlier this spring by the engineering team in Stockholm",
            "published last autumn in the annual European machine learning proceedings",
            "verified independently by three external reviewers before the public announcement",
            "revised twice during the summer before the official public release",
        ],
    }
    delim_fill_sv = {
        1: ["2024", "uppdaterad", "preliminär", "godkänd"],
        3: ["uppdaterad i maj", "publicerad förra hösten", "granskad av experter", "reviderad två gånger"],
        6: [
            "uppdaterad tidigt i våras av personalen",
            "publicerad förra hösten i den tidskriften",
            "granskad oberoende av tre externa bedömare",
            "reviderad två gånger före sista inlämningen",
        ],
        10: [
            "uppdaterad tidigt i våras av hela den ansvariga arbetsgruppen i Stockholm",
            "publicerad förra hösten i den årliga nordiska rapporten om språkteknologi",
            "granskad helt oberoende av tre externa bedömare före den officiella lanseringen",
            "reviderad två gånger under sommaren innan styrelsen fattade sitt slutliga beslut",
        ],
    }
    delim_pairs = []
    for L in (1, 3, 6, 10):
        for fill in delim_fill_en[L]:
            delim_pairs.append({"L": L, "good": f"The report ({fill}) was clear.", "bad": f"The report ({fill}] was clear."})
            delim_pairs.append({"L": L, "good": f"Note ({fill}) that results vary.", "bad": f"Note ({fill} that results vary."})
            delim_pairs.append({"L": L, "good": f'They marked it "{fill}" today.', "bad": f'They marked it "{fill}) today.'})
            delim_pairs.append({"L": L, "good": f"See section ({fill}) for details.", "bad": f"See section ({fill}] for details."})
        for fill in delim_fill_sv[L]:
            delim_pairs.append({"L": L, "good": f"Rapporten ({fill}) var tydlig.", "bad": f"Rapporten ({fill}] var tydlig."})
            delim_pairs.append({"L": L, "good": f"Observera ({fill}) att siffrorna varierar.", "bad": f"Observera ({fill} att siffrorna varierar."})
            delim_pairs.append({"L": L, "good": f'De kallade den "{fill}" i texten.', "bad": f'De kallade den "{fill}) i texten.'})
            delim_pairs.append({"L": L, "good": f"Se avsnittet ({fill}) för detaljer.", "bad": f"Se avsnittet ({fill}] för detaljer."})

    return {
        "sv_partikelverb": sv_pv_pairs,
        "sv_double_def": sv_dd_pairs,
        "en_phrasal_corr": en_pairs,
        "balanced_delim": delim_pairs,
    }


def eval_minimal_pairs(model, tok: NLTokenizer, eos_id: int, device: torch.device) -> dict:
    suites = build_minimal_pairs()
    res: dict = {}
    all_acc = []
    all_margin = []
    for sname, pairs in suites.items():
        goods = [p["good"] for p in pairs]
        bads = [p["bad"] for p in pairs]
        g_nll, _, _, _ = score_texts_exact_nll(model, tok, goods, eos_id, device, seq_len=512)
        b_nll, _, _, _ = score_texts_exact_nll(model, tok, bads, eos_id, device, seq_len=512)

        by_L: dict[int, list[tuple[bool, float]]] = {}
        for p, gn, bn in zip(pairs, g_nll, b_nll):
            ok = gn < bn
            margin_bits = (bn - gn) / LN2
            by_L.setdefault(p["L"], []).append((ok, margin_bits))
            all_acc.append(1.0 if ok else 0.0)
            all_margin.append(margin_bits)

        suite_out = {
            "n_pairs": len(pairs),
            "acc": sum(1 for gn, bn in zip(g_nll, b_nll) if gn < bn) / len(pairs),
            "mean_margin_bits": sum((bn - gn) / LN2 for gn, bn in zip(g_nll, b_nll)) / len(pairs),
            "by_L": {
                str(L): {
                    "n": len(vals),
                    "acc": sum(1 for ok, _ in vals if ok) / len(vals),
                    "mean_margin_bits": sum(m for _, m in vals) / len(vals),
                }
                for L, vals in sorted(by_L.items())
            },
        }
        res[sname] = suite_out
    res["overall"] = {
        "n_pairs": len(all_acc),
        "acc": sum(all_acc) / max(1, len(all_acc)),
        "mean_margin_bits": sum(all_margin) / max(1, len(all_margin)),
    }
    return res


# ===================================================================== Stage 3: Gap-Stratified Clauses
def extract_gap_stratified_clauses(
    ref_tok: NLTokenizer,
    docs: list[str],
    max_per_bucket: int = 300,
) -> dict[str, list[str]]:
    """Split held-out docs into clean clauses and bucket by max discontinuous gap d in {0,1,2,3,4}.
    Supports both legacy NL1-fixed (fixed_c) and NL2b / elastic (st.gaps) reference tokenizers."""
    buckets: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: [], 4: []}
    disc_by_id = ref_tok._disc_by_id
    splitter = re.compile(r"(?<=[.!?])\s+")

    for doc in docs:
        for sent in splitter.split(doc):
            s = sent.strip()
            nb = len(s.encode("utf-8"))
            if nb < 32 or nb > 400:
                continue
            st = ref_tok.encode(s)
            max_g = 0
            if st.gaps is not None:
                for g in st.gaps:
                    if g > max_g:
                        max_g = int(g)
            else:
                for tid in st.tokens:
                    r = disc_by_id.get(tid)
                    if r is not None and r.fixed_c is not None and r.fixed_c > max_g:
                        max_g = int(r.fixed_c)
            b = min(4, max_g)
            if len(buckets[b]) < max_per_bucket:
                buckets[b].append(s)
        if all(len(v) >= max_per_bucket for v in buckets.values()):
            break
    return {f"gap_{k}": v for k, v in buckets.items() if v}


def eval_gap_stratified(
    model,
    tok: NLTokenizer,
    ref_nl1f_tok: NLTokenizer,
    val_sv: list[str],
    val_en: list[str],
    eos_id: int,
    device: torch.device,
) -> dict:
    out = {}
    for lang, docs in (("sv", val_sv), ("en", val_en)):
        buckets = extract_gap_stratified_clauses(ref_nl1f_tok, docs, max_per_bucket=250)
        lang_res = {}
        for bname, sents in buckets.items():
            tn, gn, nt, nb = score_texts_exact_nll(model, tok, sents, eos_id, device, seq_len=512)
            tot_n = sum(tn)
            tot_g = sum(gn)
            tot_b = sum(nb)
            tot_t = sum(nt)
            lang_res[bname] = {
                "n_clauses": len(sents),
                "bytes": tot_b,
                "tokens": tot_t,
                "bytes_per_token": tot_b / max(1, tot_t),
                "bpb": tot_n / (LN2 * max(1, tot_b)),
                "gap_bpb": tot_g / (LN2 * max(1, tot_b)),
            }
        out[lang] = lang_res
    return out


def eval_tc_loop_audit(
    model,
    tok: NLTokenizer,
    val_sv: list[str],
    val_en: list[str],
    eos_id: int,
    device: torch.device,
    seq_len: int = 2048,
    loop_steps: tuple[int, ...] = (1, 2, 4, 8),
    fm_extra_path: str | None = None,
) -> dict:
    """Two-Clock manifold geometry (PR, d90, d99, top1_var), optional dynamic boundary stats,
    optional FM world-model rollout audit, and test-time loop sweep T in {1,2,4,8}."""
    if not getattr(getattr(model, "cfg", None), "two_clock", None) or not model.cfg.two_clock.enabled:
        return {}

    is_nl2b = tok.mode == "NL2b"
    use_amp = device.type == "cuda"

    # 1. Chunk latent manifold health on held-out SV+EN subset (up to 12,000 chunks)
    sample_docs = [(("sv" if idx < 64 else "en"), doc) for idx, doc in enumerate(val_sv[:64] + val_en[:64])]
    streams = tok.encode_batch([d for _, d in sample_docs], derivation_dropout=0.0)
    z_parts = []
    cu_parts = [0]
    n_collected = 0
    dyn_acc: dict[str, dict[str, list[float]]] = {"all": {}, "sv": {}, "en": {}}
    for (lang, _), st in zip(sample_docs, streams):
        toks = [eos_id] + list(st.tokens[: seq_len - 1])
        if len(toks) < 8:
            continue
        ids_t = torch.tensor(toks, dtype=torch.long, device=device)
        cu = torch.tensor([0, len(toks)], dtype=torch.int32, device=device)
        ig_t = None
        if is_nl2b and st.gaps is not None:
            ig_t = torch.tensor([-1] + list(st.gaps[: seq_len - 1]), dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(ids_t, cu, input_gaps=ig_t)
        if getattr(out, "tc_stats", None):
            for k, v in out.tc_stats.items():
                dyn_acc["all"].setdefault(k, []).append(float(v))
                dyn_acc[lang].setdefault(k, []).append(float(v))
        if getattr(out, "chunk_latents", None) is not None and out.chunk_latents.shape[0] > 0:
            zc_doc = out.chunk_latents.detach().float().cpu()
            z_parts.append(zc_doc)
            n_collected += int(zc_doc.shape[0])
            cu_parts.append(n_collected)
            if n_collected >= 12000:
                break

    manifold: dict = {"n_chunks": 0}
    if z_parts:
        Z_all = torch.cat(z_parts, dim=0)
        Z = Z_all[:12000]  # [M, d]
        m, d = Z.shape
        raw_rms = float(Z.pow(2).mean().sqrt().item())
        Zn = F.rms_norm(Z, (d,))
        Zc = Zn - Zn.mean(dim=0, keepdim=True)
        C = (Zc.t() @ Zc) / float(m)
        evals = torch.linalg.eigvalsh(C).clamp(min=0.0).flip(0)
        tot = float(evals.sum().item()) + 1e-12
        pr = float((tot * tot) / (evals.pow(2).sum().item() + 1e-12))
        csum = torch.cumsum(evals, dim=0) / tot
        d90 = int((csum < 0.90).sum().item()) + 1
        d99 = int((csum < 0.99).sum().item()) + 1
        top1 = float((evals[0] / tot).item())
        sub = F.normalize(Zn[: min(1024, m)], dim=-1)
        G = sub @ sub.t()
        off = G.abs().sum() - G.diagonal().abs().sum()
        mean_abs_cos = float((off / max(1, sub.shape[0] * (sub.shape[0] - 1))).item())
        manifold = {
            "n_chunks": int(m),
            "d_model": int(d),
            "raw_rms": raw_rms,
            "pr": pr,
            "d90": d90,
            "d99": d99,
            "top1_var_share": top1,
            "mean_abs_pairwise_cos": mean_abs_cos,
        }

    dyn_stats: dict = {}
    if dyn_acc["all"]:
        dyn_stats = {
            split: {k: sum(vs) / len(vs) for k, vs in kv.items()}
            for split, kv in dyn_acc.items()
            if kv
        }

    fm_audit: dict = {}
    if fm_extra_path and Path(fm_extra_path).exists() and z_parts:
        try:
            from tcelm.hooks.latent_fm import load_latent_fm_from_extra

            extra_sd = torch.load(fm_extra_path, map_location="cpu", weights_only=False)
            fm_mod = load_latent_fm_from_extra(extra_sd, model.cfg, device=device)
            if fm_mod is not None:
                Z_dev = Z_all.to(device)
                cu_dev = torch.tensor(cu_parts, dtype=torch.int32, device=device)
                fm_audit = fm_mod.eval_pairs_audit(Z_dev, cu_dev, max_pairs=2048, n_steps=5, k_samples=8, seed=0)
        except Exception as exc:
            fm_audit = {"error": str(exc)}

    # 2. Test-time loop scaling sweep (T_think in loop_steps) on SV+EN subset & all 512 minimal pairs
    #    plus Lesson 5a (Per-Loop KV vs Last-Loop KV at T=4) and Lesson 5b (T=1 -> T=4 self-speculative acceptance).
    sweep: dict = {}
    self_spec: dict = {}
    if getattr(model, "tc_loop", None) is not None:
        sv_sub = val_sv[:400]
        en_sub = val_en[:300]
        has_llkv = hasattr(model, "set_tc_last_kv")
        try:
            for T in loop_steps:
                model.set_tc_loop_steps(int(T))
                if has_llkv:
                    model.set_tc_last_kv(False)
                sv_tn, sv_gn, _, sv_nb = score_texts_exact_nll(model, tok, sv_sub, eos_id, device, seq_len=seq_len)
                en_tn, en_gn, _, en_nb = score_texts_exact_nll(model, tok, en_sub, eos_id, device, seq_len=seq_len)
                sv_bpb = sum(sv_tn) / (LN2 * max(1, sum(sv_nb)))
                en_bpb = sum(en_tn) / (LN2 * max(1, sum(en_nb)))
                comb_bpb = (sum(sv_tn) + sum(en_tn)) / (LN2 * max(1, sum(sv_nb) + sum(en_nb)))
                gap_bpb = (sum(sv_gn) + sum(en_gn)) / (LN2 * max(1, sum(sv_nb) + sum(en_nb)))
                mp = eval_minimal_pairs(model, tok, eos_id, device)
                by_L_acc = {}
                for L_k in ("1", "3", "6", "10"):
                    accs = [mp[s]["by_L"][L_k]["acc"] for s in ("sv_partikelverb", "sv_double_def", "en_phrasal_corr", "balanced_delim")]
                    by_L_acc[L_k] = sum(accs) / len(accs)
                sweep[f"T{T}"] = {
                    "T_think": int(T),
                    "use_last_kv": False,
                    "val_sv_sub_bpb": sv_bpb,
                    "val_en_sub_bpb": en_bpb,
                    "combined_sub_bpb": comb_bpb,
                    "gap_sub_bpb": gap_bpb,
                    "mp_overall_acc": mp["overall"]["acc"],
                    "mp_overall_margin_bits": mp["overall"]["mean_margin_bits"],
                    "mp_by_suite_acc": {
                        s: mp[s]["acc"] for s in ("sv_partikelverb", "sv_double_def", "en_phrasal_corr", "balanced_delim")
                    },
                    "mp_by_L_acc": by_L_acc,
                }
            # Lesson 5a: Last-Loop KV (1x KV memory) check at T=4
            if has_llkv and 4 in loop_steps:
                model.set_tc_loop_steps(4)
                model.set_tc_last_kv(True)
                sv_tn, sv_gn, _, sv_nb = score_texts_exact_nll(model, tok, sv_sub, eos_id, device, seq_len=seq_len)
                en_tn, en_gn, _, en_nb = score_texts_exact_nll(model, tok, en_sub, eos_id, device, seq_len=seq_len)
                sv_bpb = sum(sv_tn) / (LN2 * max(1, sum(sv_nb)))
                en_bpb = sum(en_tn) / (LN2 * max(1, sum(en_nb)))
                comb_bpb = (sum(sv_tn) + sum(en_tn)) / (LN2 * max(1, sum(sv_nb) + sum(en_nb)))
                gap_bpb = (sum(sv_gn) + sum(en_gn)) / (LN2 * max(1, sum(sv_nb) + sum(en_nb)))
                mp = eval_minimal_pairs(model, tok, eos_id, device)
                by_L_ll = {}
                for L_k in ("1", "3", "6", "10"):
                    accs = [mp[s]["by_L"][L_k]["acc"] for s in ("sv_partikelverb", "sv_double_def", "en_phrasal_corr", "balanced_delim")]
                    by_L_ll[L_k] = sum(accs) / len(accs)
                sweep["T4_last_kv"] = {
                    "T_think": 4,
                    "use_last_kv": True,
                    "val_sv_sub_bpb": sv_bpb,
                    "val_en_sub_bpb": en_bpb,
                    "combined_sub_bpb": comb_bpb,
                    "gap_sub_bpb": gap_bpb,
                    "delta_vs_per_loop_bpb": comb_bpb - sweep["T4"]["combined_sub_bpb"],
                    "mp_overall_acc": mp["overall"]["acc"],
                    "mp_overall_margin_bits": mp["overall"]["mean_margin_bits"],
                    "mp_by_suite_acc": {
                        s: mp[s]["acc"] for s in ("sv_partikelverb", "sv_double_def", "en_phrasal_corr", "balanced_delim")
                    },
                    "mp_by_L_acc": by_L_ll,
                }
            # Lesson 5b: Held-out T=1 -> T=4 self-speculative acceptance rate on 40 SV+EN docs
            from tcelm.model.twoclock_infer import eval_self_spec_agreement

            spec_docs = val_sv[:20] + val_en[:20]
            spec_streams = tok.encode_batch(spec_docs, derivation_dropout=0.0)
            spec_batches = []
            for st in spec_streams:
                toks = [eos_id] + list(st.tokens[: seq_len - 1])
                if len(toks) < 8:
                    continue
                ids_t = torch.tensor(toks[:-1], dtype=torch.long, device=device)
                lab_t = torch.tensor(toks[1:], dtype=torch.long, device=device)
                cu_t = torch.tensor([0, len(toks) - 1], dtype=torch.int32, device=device)
                ig_t = tg_t = None
                if is_nl2b and st.gaps is not None:
                    gaps = [-1] + list(st.gaps[: seq_len - 1])
                    ig_t = torch.tensor(gaps[:-1], dtype=torch.long, device=device)
                    tg_t = torch.tensor(gaps[1:], dtype=torch.long, device=device)
                spec_batches.append({
                    "input_ids": ids_t, "cu_seqlens": cu_t, "labels": lab_t,
                    "max_seqlen": len(toks) - 1, "input_gaps": ig_t, "target_gaps": tg_t,
                })
            if spec_batches:
                self_spec["T1_to_T4_per_loop"] = eval_self_spec_agreement(
                    model, spec_batches, T_verify=4, draft_len=4, use_last_kv_verify=False
                )
                if has_llkv:
                    self_spec["T1_to_T4_last_kv"] = eval_self_spec_agreement(
                        model, spec_batches, T_verify=4, draft_len=4, use_last_kv_verify=True
                    )
        finally:
            model.set_tc_loop_steps(None)
            if has_llkv:
                model.set_tc_last_kv(None)

    return {
        "manifold": manifold,
        "loop_sweep": sweep,
        **({"self_speculative": self_spec} if self_spec else {}),
        **({"dyn_stats": dyn_stats} if dyn_stats else {}),
        **({"fm_world_model": fm_audit} if fm_audit else {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Checkpoint dir or HF export dir")
    ap.add_argument("--tokenizer", required=True, help="NLTokenizer directory (contains nltok.json)")
    ap.add_argument("--ref-nl1f-tokenizer", default="", help="Optional reference tokenizer dir for gap buckets (default: evaluated tokenizer)")
    ap.add_argument("--raw-val-dir", default="data/nltok_pilot_128k/raw_val")
    ap.add_argument("--eos-id", type=int, default=127999)
    ap.add_argument("--gen-samples", type=int, default=128)
    ap.add_argument("--gen-steps", type=int, default=128)
    ap.add_argument("--tc-loop-audit", action="store_true", help="Also run chunk manifold PR/d99 + T_think/Dyn/FM audit")
    ap.add_argument("--fm-extra", default="", help="Optional final extra.pt path for LatentWorldFMLoss rollout audit")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.ckpt, device=device)
    set_compile(False)
    tok = NLTokenizer.load(args.tokenizer)
    ref_tok = NLTokenizer.load(args.ref_nl1f_tokenizer) if (args.ref_nl1f_tokenizer and args.ref_nl1f_tokenizer != "self") else tok

    val_sv = json.loads((Path(args.raw_val_dir) / "val_sv.json").read_text())
    val_en = json.loads((Path(args.raw_val_dir) / "val_en.json").read_text())

    print(f"[eval_nltok] Loaded {args.ckpt} (mode={tok.mode}, gap_head={model.gap_head is not None})", flush=True)

    # 1. Exact per-document canonical UTF-8 BPB on val_sv & val_en
    val_res = {}
    comb_nll = comb_gap = comb_tok = comb_bytes = 0.0
    for name, docs in (("val_sv", val_sv), ("val_en", val_en)):
        tn, gn, nt, nb = score_texts_exact_nll(model, tok, docs, args.eos_id, device, seq_len=cfg.data.seq_len)
        s_nll, s_gap, s_tok, s_bytes = sum(tn), sum(gn), sum(nt), sum(nb)
        comb_nll += s_nll
        comb_gap += s_gap
        comb_tok += s_tok
        comb_bytes += s_bytes
        val_res[name] = {
            "n_docs": len(docs),
            "n_tokens": int(s_tok),
            "n_bytes": int(s_bytes),
            "bytes_per_token": s_bytes / max(1, s_tok),
            "total_bpb": s_nll / (LN2 * max(1, s_bytes)),
            "token_bpb": (s_nll - s_gap) / (LN2 * max(1, s_bytes)),
            "gap_bpb": s_gap / (LN2 * max(1, s_bytes)),
            "mean_nll_per_tok": s_nll / max(1, s_tok),
        }
        print(f"  {name}: bpb={val_res[name]['total_bpb']:.5f} (gap={val_res[name]['gap_bpb']:.5f}, B/tok={val_res[name]['bytes_per_token']:.3f})", flush=True)
    val_res["combined"] = {
        "n_tokens": int(comb_tok),
        "n_bytes": int(comb_bytes),
        "bytes_per_token": comb_bytes / max(1, comb_tok),
        "total_bpb": comb_nll / (LN2 * max(1, comb_bytes)),
        "token_bpb": (comb_nll - comb_gap) / (LN2 * max(1, comb_bytes)),
        "gap_bpb": comb_gap / (LN2 * max(1, comb_bytes)),
    }

    # 2. Free-running generation audit (50% SV + 50% EN prompts)
    mixed_prompts = []
    for a, b in zip(val_sv, val_en):
        mixed_prompts.append(a)
        mixed_prompts.append(b)
    gen_res = eval_free_generation(
        model, tok, mixed_prompts, args.eos_id, device,
        n_samples=args.gen_samples, gen_steps=args.gen_steps,
    )
    print(
        f"  gen: valid={gen_res.get('valid_decode_rate_pct', 0):.2f}% "
        f"(mid_inv={gen_res.get('mid_seq_invalid_rate_pct', 0):.2f}%, "
        f"tail_cut={gen_res.get('tail_cutoff_hole_rate_pct', 0):.2f}%), "
        f"lag={gen_res.get('mean_buffer_lag_tokens', 0):.3f} tok, "
        f"B/step={gen_res.get('bytes_per_step', 0):.3f}, "
        f"disc={gen_res.get('disc_firing_rate_pct', 0):.2f}%",
        flush=True,
    )

    # 3. Gap-length stratified clauses
    gap_res = eval_gap_stratified(model, tok, ref_tok, val_sv, val_en, args.eos_id, device)

    # 4. Syntactic minimal pairs (SV partikelverb, SV double definiteness, EN phrasal/correlatives, balanced delim)
    mp_res = eval_minimal_pairs(model, tok, args.eos_id, device)
    print(
        f"  minimal_pairs overall: acc={100*mp_res['overall']['acc']:.2f}%, "
        f"margin={mp_res['overall']['mean_margin_bits']:+.3f} bits",
        flush=True,
    )

    tc_audit = None
    if args.tc_loop_audit:
        tc_audit = eval_tc_loop_audit(
            model, tok, val_sv, val_en, args.eos_id, device,
            seq_len=cfg.data.seq_len, fm_extra_path=args.fm_extra or None,
        )
        mf = tc_audit.get("manifold", {})
        if mf.get("n_chunks", 0) > 0:
            print(
                f"  tc_manifold: PR={mf['pr']:.1f}, d90={mf['d90']}, d99={mf['d99']}/{mf['d_model']}, "
                f"top1={mf['top1_var_share']:.4f}, |cos|={mf['mean_abs_pairwise_cos']:.4f}",
                flush=True,
            )
        ds = tc_audit.get("dyn_stats", {}).get("all", {})
        if "dyn_mean_span" in ds:
            print(
                f"  tc_dyn: mean_span={ds.get('dyn_mean_span', 0):.3f}, "
                f"clipped={100*ds.get('dyn_clipped_frac', 0):.2f}%, "
                f"prob={ds.get('dyn_prob_mean', 0):.3f}",
                flush=True,
            )
        fm = tc_audit.get("fm_world_model", {})
        if fm and "det_h1_cos" in fm:
            k8_str = (
                f", k8_mean={fm['fm_ode5_k8_mean_cos']:.4f}, k8_best={fm['fm_ode5_k8_best_cos']:.4f}, "
                f"k8_div={fm['fm_ode5_k8_pair_cos']:.4f}"
                if "fm_ode5_k8_mean_cos" in fm
                else ""
            )
            print(
                f"  tc_fm ({fm.get('fm_version', 'v2')}): persist_h1_cos={fm['persistence_h1_cos']:.4f}, "
                f"det_h1_cos={fm['det_h1_cos']:.4f}, det_h2_cos={fm['det_h2_cos']:.4f}, "
                f"fm_ode5_h1_cos={fm['fm_ode5_h1_cos']:.4f}{k8_str}",
                flush=True,
            )
        for tk, tv in tc_audit.get("loop_sweep", {}).items():
            l10 = tv.get("mp_by_L_acc", {}).get("10")
            l10_s = f", L10={100*l10:.1f}%" if l10 is not None else ""
            print(
                f"  loop {tk}: comb_sub={tv['combined_sub_bpb']:.5f}, "
                f"mp_acc={100*tv['mp_overall_acc']:.2f}% (margin={tv['mp_overall_margin_bits']:+.3f}b{l10_s})",
                flush=True,
            )

    payload = {
        "ckpt": str(args.ckpt),
        "tokenizer": str(args.tokenizer),
        "mode": tok.mode,
        "val": val_res,
        "free_generation": gen_res,
        "gap_stratified": gap_res,
        "minimal_pairs": mp_res,
        **({"tc_loop_audit": tc_audit} if tc_audit is not None else {}),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_write_json(args.out, payload)
    print(f"[eval_nltok] Wrote {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
