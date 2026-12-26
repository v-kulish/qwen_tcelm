#!/usr/bin/env python3
"""Build the complete Phase 0 Empirical Synthesis Report:
  - 7 publication-quality PNG figures (220 DPI) under reports/phase0/figs/
  - reports/phase0/PHASE0_REPORT.md
  - reports/phase0/PHASE0_REPORT.html (self-contained with embedded figures & dark/light toggle)

Reads all completed JSON artifacts under reports/phase0/:
  p01_block_sink_skip_post-anneal.json
  p02_sliding_window_post-anneal.json
  p03_checkpoint_splice_prelude9b.json
  p04_held_middle_post-anneal.json
  p05_matched_recurrent.json
  p06_lz0_audit.json
  p07_latent_zoo_post-anneal.json
"""
from __future__ import annotations

import base64
import html
import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/dianegative/qwen_tcelm")
REP_DIR = ROOT / "reports" / "phase0"
FIG_DIR = REP_DIR / "figs"

# Palette matching Adaptive_Compression_TwoClock_Blueprint.html
COL_E = "#f47230"     # Early / Encoder (orange)
COL_R = "#257de0"     # Routing / Recurrent / Attention (blue)
COL_D = "#00b894"     # Decoder / Late / OK (teal)
COL_C = "#7c4dff"     # Compression / Latent (violet)
COL_BAD = "#dc3c3d"   # Danger / Kill / Artifact (red)
COL_WARN = "#d98200"  # Caution / Mixed (amber)
COL_INK = "#141a22"
COL_MUTE = "#566170"
COL_GRID = "#e2e7ee"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#c5cdd8",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": COL_GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.85,
    "xtick.color": COL_INK,
    "ytick.color": COL_INK,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#d9dfe7",
    "legend.fontsize": 9.2,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def load_json(name: str) -> dict | None:
    p = REP_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def save_fig(fig, fname: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / fname
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] wrote {out}", flush=True)
    return out


def img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


# ==============================================================================
# FIGURE 1: P0.1 Block Skips (36L) + Logit Lens + 258 Sink Heads
# ==============================================================================
def plot_fig1_p01(p01: dict) -> Path:
    layers = np.arange(36)
    full = np.array([p01["skips"]["full"][str(i)]["pooled"][0] for i in layers])
    attn = np.array([p01["skips"]["attn"][str(i)]["pooled"][0] for i in layers])
    mlp = np.array([p01["skips"]["mlp"][str(i)]["pooled"][0] for i in layers])
    ll_x = np.arange(37)
    ll_y = np.array([p01["logit_lens"][str(i)]["pooled_bpb"] for i in ll_x])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left panel: 36-layer skips (log y-axis) + logit lens twin axis
    ax1.axvspan(15, 23, color=COL_R, alpha=0.10, label="Locked Long-Range Band [15, 23]")
    ax1.axvspan(24, 35, color=COL_D, alpha=0.07, label="MLP-Dominated Decoder [24, 35]")
    ax1.plot(layers, full, "-o", ms=3.8, lw=1.9, color=COL_INK, label="Full-block skip Δbpb")
    ax1.plot(layers, mlp, "-s", ms=3.4, lw=1.6, color=COL_E, label="MLP-only skip Δbpb")
    ax1.plot(layers, attn, "-^", ms=3.8, lw=1.9, color=COL_R, label="Attn-only skip Δbpb")
    ax1.set_yscale("log")
    ax1.set_ylim(1.5e-3, 2.5)
    ax1.set_xlim(-0.8, 35.8)
    ax1.set_xlabel("Prelude 9B Block Index (0–35)")
    ax1.set_ylabel("Skip Damage Δbpb (log scale)")
    ax1.set_title("P0.1: 36-Layer Anatomy (Skip Δbpb + Logit Lens)")

    # Key annotations
    ax1.annotate("b0 anchor\n+1.42", xy=(0, full[0]), xytext=(2.8, 1.15),
                 fontsize=8.3, color=COL_INK, arrowprops=dict(arrowstyle="->", lw=0.9, color=COL_INK))
    ax1.annotate("b18 attn peak\n+0.0106", xy=(18, attn[18]), xytext=(12.2, 0.0022),
                 fontsize=8.3, color=COL_R, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=COL_R))
    ax1.annotate("b34: MLP 34× Attn\n(+0.0865 vs +0.0025)", xy=(34, mlp[34]), xytext=(22.0, 0.36),
                 fontsize=8.3, color=COL_E, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=COL_E))

    ax1b = ax1.twinx()
    ax1b.plot(ll_x - 0.5, ll_y, "--", lw=1.6, color=COL_C, alpha=0.85, label="Logit Lens bpb (right)")
    ax1b.set_ylabel("Logit Lens bpb", color=COL_C)
    ax1b.tick_params(axis="y", colors=COL_C)
    ax1b.set_ylim(0, 5.2)
    ax1b.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=8.0, framealpha=0.93)

    # Right panel: 258 Sink Heads vs 3 Matched Random Draws
    sa = p01["sink_ablation"]
    modes = ["zero", "mean", "mask_pos0"]
    labels = ["Zero\nHead Output", "Mean-Ablate\n(Recovers Bias)", "Mask Pos-0\n(<eos> Only)"]
    s_vals = [sa["sink"][m]["pooled"][0] for m in modes]
    s_lo = [sa["sink"][m]["pooled"][0] - sa["sink"][m]["pooled"][1] for m in modes]
    s_hi = [sa["sink"][m]["pooled"][2] - sa["sink"][m]["pooled"][0] for m in modes]

    r_vals, r_err = [], []
    for m in modes:
        draws = [d["modes"][m]["pooled"][0] for d in sa["matched_random"]]
        r_vals.append(float(np.mean(draws)))
        r_err.append(float(np.std(draws, ddof=1) if len(draws) > 1 else 0.0))

    x = np.arange(len(modes))
    w = 0.35
    b1 = ax2.bar(x - w / 2, s_vals, w, yerr=[s_lo, s_hi], capsize=4, color=COL_R, edgecolor=COL_INK, lw=0.7, label="258 Sink Heads (95% CI)")
    b2 = ax2.bar(x + w / 2, r_vals, w, yerr=r_err, capsize=4, color=COL_MUTE, alpha=0.75, edgecolor=COL_INK, lw=0.7, label="258 Matched Random (3 draws)")

    ratios = ["1.76× smaller", "2.69× smaller\n(34% recovered)", "5.45× LARGER\n(= zeroing head!)"]
    for i in range(len(modes)):
        ymax = max(s_vals[i] + s_hi[i], r_vals[i] + r_err[i])
        ax2.text(x[i], ymax + 0.0055, ratios[i], ha="center", va="bottom", fontsize=8.4,
                 fontweight="bold", color=COL_BAD if i == 2 else COL_D)
        ax2.text(x[i] - w / 2, s_vals[i] / 2, f"+{s_vals[i]:.3f}", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        ax2.text(x[i] + w / 2, r_vals[i] / 2 if r_vals[i] > 0.025 else r_vals[i] + 0.004,
                 f"+{r_vals[i]:.3f}", ha="center", va="center" if r_vals[i] > 0.025 else "bottom",
                 color="white" if r_vals[i] > 0.025 else COL_INK, fontsize=8.1, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 0.152)
    ax2.set_ylabel("Ablation Δbpb (72 docs, 73.7k tok)")
    ax2.set_title("P0.1: 258 Sink Heads = Position-0 Anchors")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    return save_fig(fig, "fig1_p01_block_skips_and_sinks.png")


# ==============================================================================
# FIGURE 2: P0.2 4k Sliding-Window Scan & 35.7× Late Sink Artifact
# ==============================================================================
def plot_fig2_p02(p02: dict) -> Path:
    layers = np.arange(36)
    res = p02["results"]
    w128_pure = np.array([res["W128_pure"][str(i)]["all"][0] for i in layers])
    w128_s4 = np.array([res["W128_sinks4"][str(i)]["all"][0] for i in layers])
    w128_o32 = np.array([res["W128_open32"][str(i)]["all"][0] for i in layers])
    w2048_s4 = np.array([res["W2048_sinks4"][str(i)]["all"][0] for i in layers])
    cl_s4 = np.array([res["W128_sinks4"][str(i)]["copy_long"][0] for i in layers])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))

    # Left: Naive pure SWA vs sink-retained SWA
    ax1.axvspan(15, 23, color=COL_R, alpha=0.11, label="Locked Long-Range Band [15, 23]")
    ax1.plot(layers, w128_pure * 1e3, "-o", ms=3.8, lw=1.8, color=COL_BAD, alpha=0.9, label="W=128 Pure (drops sinks!)")
    ax1.plot(layers, w128_s4 * 1e3, "-s", ms=4.0, lw=2.1, color=COL_R, label="W=128 + 4 Sinks (true long-range)")
    ax1.plot(layers, w128_o32 * 1e3, "--", lw=1.4, color=COL_D, label="W=128 + Open 32")
    ax1.plot(layers, w2048_s4 * 1e3, ":", lw=1.6, color=COL_INK, label="W=2048 + 4 Sinks")
    ax1.annotate("35.7× Sink Artifact!\nb30–b32 (+23.2 / +31.8 mbpb\nvs +0.65 / +0.92 with sinks)",
                 xy=(32, w128_pure[32] * 1e3), xytext=(18.5, 23.0),
                 fontsize=8.4, color=COL_BAD, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.1, color=COL_BAD))
    ax1.annotate("True peak b18\n(+3.80 mbpb)", xy=(18, w128_s4[18] * 1e3), xytext=(7.0, 9.5),
                 fontsize=8.4, color=COL_R, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=COL_R))
    ax1.set_xlim(-0.8, 35.8)
    ax1.set_xlabel("Prelude 9B Layer Index (0–35)")
    ax1.set_ylabel("All-Token Δbpb (×10⁻³, i.e. milli-bpb)")
    ax1.set_title("P0.2: 4k SWA Scan — Naive SWA Sink Artifact vs. True Band")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Right: copy_long (>128) under W128_sinks4 — induction engine!
    ax2.axvspan(15, 23, color=COL_R, alpha=0.11, label="Locked Band [15, 23] (Σcl = +0.0457)")
    colors = [COL_R if 15 <= i <= 23 else "#9fb0c4" for i in layers]
    colors[21] = COL_E
    ax2.bar(layers, cl_s4 * 1e3, color=colors, edgecolor=COL_INK, linewidth=0.45, width=0.78)
    ax2.annotate("b21 Primary Induction Engine\n+20.8 mbpb on copy_long (>128)\n(15% of all copy entropy!)",
                 xy=(21, cl_s4[21] * 1e3), xytext=(4.5, 16.0),
                 fontsize=8.5, color=COL_E, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.1, color=COL_E))
    ax2.annotate("b15 onset\n+8.8 mbpb", xy=(15, cl_s4[15] * 1e3), xytext=(7.2, 11.4),
                 fontsize=8.3, color=COL_R, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=COL_R))
    ax2.text(9.5, 6.2, "b0–b14:\nLocally confined\n(≤128 tok)", fontsize=8.3, color=COL_MUTE, ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="#f7f9fc", ec="#d9dfe7"))
    ax2.set_xlim(-0.8, 35.8)
    ax2.set_xlabel("Prelude 9B Layer Index (0–35)")
    ax2.set_ylabel("Copy-Long (>128 tok) Δbpb (×10⁻³)")
    ax2.set_title("P0.2: Long-Range Copy Localization (W=128 + 4 Sinks)")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    return save_fig(fig, "fig2_p02_swa_sink_artifact.png")


# ==============================================================================
# FIGURE 3: P0.3 Cross-Checkpoint Splicing (Anisotropic Linear Drift)
# ==============================================================================
def plot_fig3_p03(p03: dict) -> Path:
    cuts = np.array(p03["cuts"])
    decay_gap = p03["native_bpb"]["decay_gap_pre_minus_post"]

    def get_curve(d, field):
        return np.array([d[str(k)][field][0] for k in cuts])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))

    # Left: pre -> post
    f_pre = p03["forward_pre_to_post"]
    ax1.plot(cuts, get_curve(f_pre, "procrustes"), "-^", ms=5.5, lw=1.9, color=COL_BAD, label="Orthogonal Procrustes (FAILS)")
    ax1.plot(cuts, get_curve(f_pre, "none"), "-o", ms=5.0, lw=1.7, color=COL_MUTE, label="Unaligned (None)")
    ax1.plot(cuts, get_curve(f_pre, "mlp"), "--d", ms=4.8, lw=1.5, color=COL_WARN, label="MLP (Output-Aligned)")
    ax1.plot(cuts, get_curve(f_pre, "linear"), "-s", ms=6.0, lw=2.3, color=COL_R, label="Ridge Linear Adapter (5.7× drop!)")
    ax1.axhline(decay_gap, ls=":", lw=1.5, color=COL_D, label=f"Native decay gap (+{decay_gap:.4f} bpb)")
    ax1.annotate("Global min k=8 (22% depth):\n+0.0324 bpb (< native gap!)",
                 xy=(8, f_pre["8"]["linear"][0]), xytext=(11.0, 0.015),
                 fontsize=8.5, color=COL_R, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.1, color=COL_R))
    ax1.set_xticks(cuts)
    ax1.set_xlabel("Splice Cut k (Early Blocks 0..k-1 from pre-anneal)")
    ax1.set_ylabel("Test Δbpb vs. Native post-anneal")
    ax1.set_ylim(-0.02, 0.66)
    ax1.set_title("P0.3: pre-anneal → post-anneal (Anisotropic Drift)")
    ax1.legend(loc="upper right", fontsize=8.2)

    # Right: 2.6T -> post (log scale) + reverse post->pre linear overlay
    f_t26 = p03["forward_t26_to_post"]
    ax2.plot(cuts, get_curve(f_t26, "none"), "-o", ms=5.0, lw=1.8, color=COL_MUTE, label="2.6T→post: Unaligned")
    ax2.plot(cuts, get_curve(f_t26, "procrustes"), "-^", ms=5.5, lw=1.8, color=COL_BAD, label="2.6T→post: Procrustes")
    ax2.plot(cuts, get_curve(f_t26, "mlp"), "--d", ms=4.8, lw=1.4, color=COL_WARN, label="2.6T→post: MLP")
    ax2.plot(cuts, get_curve(f_t26, "linear"), "-s", ms=6.0, lw=2.3, color=COL_R, label="2.6T→post: Ridge Linear (70× drop!)")

    rev = p03["reverse_post_to_pre"]
    rcuts = np.array(sorted(int(k) for k in rev.keys()))
    rlin = np.array([rev[str(k)]["linear"][0] for k in rcuts])
    ax2.plot(rcuts, rlin, "-*", ms=8.5, lw=2.0, color=COL_D, label="Reverse post→pre: Linear (k=18: +0.0041!)")

    ax2.set_yscale("log")
    ax2.set_ylim(2e-3, 28.0)
    ax2.set_xticks(cuts)
    ax2.annotate("70× Linear Collapse at k=18\n+4.002 → +0.0571 bpb",
                 xy=(18, f_t26["18"]["linear"][0]), xytext=(4.5, 0.0042),
                 fontsize=8.5, color=COL_R, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.1, color=COL_R))
    ax2.set_xlabel("Splice Cut k (1.4T Token Gap: stable_2.6T → post-anneal)")
    ax2.set_ylabel("Test Δbpb (log scale)")
    ax2.set_title("P0.3: Long-Horizon Splicing (2.6T→post & Reverse post→pre)")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.5)

    fig.tight_layout()
    return save_fig(fig, "fig3_p03_checkpoint_splice.png")


# ==============================================================================
# FIGURE 4: P0.4 Held Middle (Full vs Attn-Only — Locking TC-H3)
# ==============================================================================
def plot_fig4_p04(p04: dict) -> Path:
    Ks = [2, 4, 8, 16]
    p_zs = p04["results"]["primary"]["zero_shot"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Zero-shot K sweep on [15, 23]
    for mode, label, col, mk, ls in [
        ("hold_full", "Hold Full Block (Attn + MLP)", COL_BAD, "o", "-"),
        ("shift_avg_full", "Shift-Avg Full Block", COL_WARN, "s", "--"),
        ("shift_avg_attn", "Shift-Avg Attn-Only (Fast MLPs)", COL_C, "d", "--"),
        ("hold_attn_only", "Hold Attn-Only (Fast MLPs) — WINNER", COL_D, "^", "-"),
    ]:
        ys = [p_zs[str(k)][mode]["all"][0] for k in Ks]
        lo = [p_zs[str(k)][mode]["all"][0] - p_zs[str(k)][mode]["all"][1] for k in Ks]
        hi = [p_zs[str(k)][mode]["all"][2] - p_zs[str(k)][mode]["all"][0] for k in Ks]
        ax1.errorbar(Ks, ys, yerr=[lo, hi], fmt=ls + mk, color=col, lw=2.1, ms=6.2, capsize=3.5, label=label)

    # Annotate ratios
    for k in Ks:
        yf = p_zs[str(k)]["hold_full"]["all"][0]
        ya = p_zs[str(k)]["hold_attn_only"]["all"][0]
        ax1.text(k, ya + 0.08, f"+{ya:.3f}\n({yf/ya:.0f}× less)", ha="center", va="bottom",
                 fontsize=8.0, color=COL_D, fontweight="bold")
    ax1.set_xticks(Ks)
    ax1.set_xlabel("Chunk Stride K (Held Across Locked Band [15, 23])")
    ax1.set_ylabel("Zero-Shot Test Δbpb")
    ax1.set_ylim(-0.05, 3.25)
    ax1.set_title("P0.4: Holding Attn-Only Cuts Damage 12×–45×")
    ax1.legend(loc="upper left", fontsize=8.4)

    # Right: K=4 across bands + dev-recalibrated
    cats = ["Primary [15,23]\nZero-Shot", "Primary [15,23]\nDev-Recalibrated", "Nominal [13,21]\nZero-Shot", "Late Ctrl [24,32]\nZero-Shot"]
    hf_vals = [
        p04["results"]["primary"]["zero_shot"]["4"]["hold_full"]["all"][0],
        p04["results"]["primary"]["recalibrated_K4"]["hold_full"]["all"][0],
        p04["results"]["nominal_13_21"]["zero_shot"]["4"]["hold_full"]["all"][0],
        p04["results"]["control_24_32"]["zero_shot"]["4"]["hold_full"]["all"][0],
    ]
    ha_vals = [
        p04["results"]["primary"]["zero_shot"]["4"]["hold_attn_only"]["all"][0],
        p04["results"]["primary"]["recalibrated_K4"]["hold_attn_only"]["all"][0],
        p04["results"]["nominal_13_21"]["zero_shot"]["4"]["hold_attn_only"]["all"][0],
        p04["results"]["control_24_32"]["zero_shot"]["4"]["hold_attn_only"]["all"][0],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax2.bar(x - w / 2, hf_vals, w, color=COL_BAD, alpha=0.88, edgecolor=COL_INK, lw=0.7, label="Hold Full Block (K=4)")
    ax2.bar(x + w / 2, ha_vals, w, color=COL_D, edgecolor=COL_INK, lw=0.7, label="Hold Attn-Only + Fast MLPs (K=4)")
    for i in range(len(cats)):
        ax2.text(x[i] - w / 2, hf_vals[i] + 0.04, f"+{hf_vals[i]:.2f}", ha="center", va="bottom", fontsize=8.3, color=COL_BAD, fontweight="bold")
        ax2.text(x[i] + w / 2, ha_vals[i] + 0.04, f"+{ha_vals[i]:.3f}\n({hf_vals[i]/ha_vals[i]:.1f}×)", ha="center", va="bottom", fontsize=8.1, color=COL_D, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylim(0, 2.45)
    ax2.set_ylabel("Test Δbpb at K=4")
    ax2.set_title("P0.4: TC-H3 Locked — Per-Token MLPs Are Non-Negotiable")
    ax2.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout()
    return save_fig(fig, "fig4_p04_held_middle.png")


# ==============================================================================
# FIGURE 5: P0.6 LZ-0 Causal Local Dictionary Audit
# ==============================================================================
def plot_fig5_p06(p06: dict) -> Path:
    cfgs = ["n3_c2_M256", "n4_c3_M256", "n4_c2_M256", "n4_c2_M512"]
    corpora = [
        ("val_fwe_clean_4k", "FineWeb-Edu 4k", COL_R),
        ("swe_llm_val_4k", "Swedish Multi-Genre 4k", COL_C),
        ("val_long_pg19_32k", "PG-19 Long 32k", COL_D),
        ("python_code_4k", "Python Code 4k", COL_E),
    ]
    # Index list entries by config name f"n{n_max}_c{c_min}_M{cap_M}"
    by_corpus_cfg = {}
    for ckey, rows in p06["results"].items():
        by_corpus_cfg[ckey] = {f"n{r['n_max']}_c{r['c_min']}_M{r['cap_M']}": r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(cfgs))
    w = 0.19
    for j, (ckey, clab, col) in enumerate(corpora):
        vals = [by_corpus_cfg[ckey][c]["position_savings_pct"] for c in cfgs]
        ax1.bar(x + (j - 1.5) * w, vals, w, color=col, edgecolor=COL_INK, lw=0.6, label=clab)
        for i, v in enumerate(vals):
            if i == len(cfgs) - 1:
                ax1.text(x[i] + (j - 1.5) * w, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax1.axhline(5.0, ls="--", lw=1.1, color=COL_MUTE, label="Prereg Web Floor (5%)")
    ax1.axhline(10.0, ls=":", lw=1.2, color=COL_E, label="Prereg Code Floor (10%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cfgs, fontsize=9.2)
    ax1.set_ylim(0, 23.0)
    ax1.set_ylabel("Lossless Token Savings (%)")
    ax1.set_title("P0.6 (LZ-0): Causal Local-Macro Savings — ALL 4 Configs GO")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0)

    # Right: Boundary stability (mean & p95 far flip %) on n4_c2_M512 + copy5 overlap
    st = p06["stability"]["n4_c2_M512"]
    c_labels = ["Web 4k", "Swedish 4k", "PG-19 4k", "Python 4k"]
    c_keys = ["val_fwe_clean_4k", "swe_llm_val_4k", "val_long_pg19_4k", "python_code_4k"]
    mean_flips = [st[k]["mean_far_boundary_flip_pct"] for k in c_keys]
    p95_flips = [st[k]["p95_far_boundary_flip_pct"] for k in c_keys]
    copy_ov = [by_corpus_cfg[k]["n4_c2_M512"]["copy5_macro_overlap_pct"] for k in c_keys]

    y = np.arange(len(c_labels))
    ax2.barh(y - 0.18, mean_flips, 0.34, color=COL_D, edgecolor=COL_INK, lw=0.6, label="Mean far boundary flips (%)")
    ax2.barh(y + 0.18, p95_flips, 0.34, color=COL_R, alpha=0.85, edgecolor=COL_INK, lw=0.6, label="95th-pct far flips (%)")
    for i in range(len(c_labels)):
        ax2.text(p95_flips[i] + 0.015, y[i] + 0.18, f"{p95_flips[i]:.2f}%  |  copy5 ov: {copy_ov[i]:.0f}%",
                 va="center", fontsize=8.3, color=COL_INK, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(c_labels)
    ax2.set_xlim(0, 0.62)
    ax2.set_xlabel("Perturbation Far-Boundary Flip Rate (%) — Gate ≤ 5.0% (0.0% Avalanche!)")
    ax2.set_title("P0.6: Zero-Avalanche Stability (n4_c2_M512)")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    return save_fig(fig, "fig5_p06_lz0_audit.png")


# ==============================================================================
# FIGURE 6: P0.7 Internal Latent-Compressor Zoo (4-Axis NTT + SNCM)
# ==============================================================================
def plot_fig6_p07(p07: dict) -> Path:
    zoo = p07["zoo"]
    names = list(zoo.keys())
    short = {
        "C0_Cont": "C0 Cont\n(1×)",
        "C1_SIGReg_Curv": "C1 SIGReg\n(1×)",
        "C4_OMP_Signed": "C4 OMP\nSigned",
        "C4a_OMP_Unsigned": "C4a OMP\nUnsigned",
        "C4b_OMP_NoCap": "C4b OMP\nNoCap",
        "C3b_RVQ4_EMA": "C3b RVQ4\nEMA",
        "C3_VQ_EMA": "C3 VQ\nEMA",
        "C2_RFSQ": "C2 RFSQ",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.1, 1.15]})

    # Left: Axis 1 (Rel-MSE) vs Axis 4 (Downstream Δbpb) — continuous dominance + H14 dissociation
    for k in names:
        v = zoo[k]
        mse = v["rel_mse"]
        db = v["axis4_downstream_delta_bpb"]["all"][0]
        is_cont = k in ("C0_Cont", "C1_SIGReg_Curv")
        is_omp = "OMP" in k
        col = COL_D if is_cont else (COL_C if is_omp else COL_E)
        mk = "o" if is_cont else ("s" if is_omp else "^")
        ax1.scatter(mse, db, s=95, color=col, marker=mk, edgecolor=COL_INK, lw=0.9, zorder=4)

    offsets = {
        "C0_Cont": (0.010, -0.04),
        "C1_SIGReg_Curv": (0.008, 0.06),
        "C4_OMP_Signed": (-0.045, -0.22),
        "C4a_OMP_Unsigned": (-0.052, 0.14),
        "C4b_OMP_NoCap": (0.008, 0.05),
        "C3b_RVQ4_EMA": (-0.022, 0.18),
        "C3_VQ_EMA": (-0.055, -0.18),
        "C2_RFSQ": (-0.048, 0.09),
    }
    for k in names:
        v = zoo[k]
        dx, dy = offsets[k]
        ax1.annotate(f"{k}\n(+{v['axis4_downstream_delta_bpb']['all'][0]:.2f})",
                     xy=(v["rel_mse"], v["axis4_downstream_delta_bpb"]["all"][0]),
                     xytext=(v["rel_mse"] + dx, v["axis4_downstream_delta_bpb"]["all"][0] + dy),
                     fontsize=8.0, color=COL_INK,
                     arrowprops=dict(arrowstyle="-", lw=0.7, color=COL_MUTE))

    # Highlight H14 inversion arrow between C3_VQ_EMA and C2_RFSQ
    ax1.annotate("H14 Dissociation:\nRFSQ has better MSE\nbut +0.45 worse Δbpb!",
                 xy=(zoo["C2_RFSQ"]["rel_mse"], zoo["C2_RFSQ"]["axis4_downstream_delta_bpb"]["all"][0]),
                 xytext=(0.145, 2.22), fontsize=8.3, color=COL_BAD, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=COL_BAD))
    ax1.axhspan(0.25, 0.58, color=COL_D, alpha=0.09)
    ax1.text(0.255, 0.31, "Continuous 3.8×–6.4×\nbetter than frozen discrete", fontsize=8.2, color=COL_D, fontweight="bold")
    ax1.set_xlabel("Axis 1: Relative MSE (Lower = Better Recon)")
    ax1.set_ylabel("Axis 4: Prelude 9B Downstream Δbpb (Lower = Better)")
    ax1.set_xlim(0.105, 0.325)
    ax1.set_ylim(0.20, 2.65)
    ax1.set_title("P0.7: Recon MSE vs. Downstream Δbpb (H14 Dissociation)")

    # Right: Discrete bottlenecks multi-axis comparison (SNCM physics vs KILL util gate)
    d_order = ["C4_OMP_Signed", "C4a_OMP_Unsigned", "C4b_OMP_NoCap", "C3b_RVQ4_EMA", "C3_VQ_EMA", "C2_RFSQ"]
    d_labs = ["OMP\nSigned", "OMP\nUnsigned", "OMP\nNoCap", "RVQ-4\nEMA", "VQ\nEMA", "RFSQ"]
    x = np.arange(len(d_order))
    w = 0.25
    flips = [zoo[k]["stability"]["eps_0.10"]["flip_slot0"] * 100 for k in d_order]
    utils = [zoo[k]["utilization"] * 100 for k in d_order]
    rsas = [zoo[k]["pop_rsa"] * 100 for k in d_order]

    ax2.bar(x - w, rsas, w, color=COL_R, edgecolor=COL_INK, lw=0.6, label="Pop RSA (×100, ↑)")
    ax2.bar(x, utils, w, color=COL_D, alpha=0.85, edgecolor=COL_INK, lw=0.6, label="Codebook Util (%, ↑, gate ≥50%)")
    ax2.bar(x + w, [f * 10 for f in flips], w, color=COL_BAD, alpha=0.85, edgecolor=COL_INK, lw=0.6, label="Flip@0.1σ (×10%, ↓)")
    ax2.axhline(50.0, ls="--", lw=1.2, color=COL_BAD, label="Prereg Util Gate (50%) → KILL TC-S1")

    # Callout badges for OMP physics
    ax2.text(0, 96, "0.0% neg wt\nMaxCos=0.60\nBest Δbpb\n(Util 21% FAIL)", ha="center", va="top",
             fontsize=7.5, color=COL_C, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#f5f0ff", ec=COL_C))
    ax2.text(1, 95, "57.8% neg wt!", ha="center", va="top", fontsize=7.6, color=COL_BAD, fontweight="bold")
    ax2.text(2, 95, "MaxCos=0.89!", ha="center", va="top", fontsize=7.6, color=COL_WARN, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(d_labs, fontsize=8.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Scaled Percentage (Note: Flip shown ×10)")
    ax2.set_title("P0.7: SNCM Physics Verified, Frozen Util Fails Gate")
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout()
    return save_fig(fig, "fig6_p07_latent_zoo_4axis.png")


# ==============================================================================
# FIGURE 7: P0.5 Matched Recurrent / Hybrid / Dense + H9 Matrix State Readout
# ==============================================================================
def plot_fig7_p05(p05: dict) -> Path:
    models = p05["models"]
    order = [k for k in ["tcelm_0.48b", "qwen35_0.8b", "smollm2_1.7b", "qwen35_2b", "mamba2_2.7b", "olmo3_7b", "olmo_hybrid_7b", "prelude_9b"]
             if k in models and "error" not in models[k]]
    fam_col = {"gdn_hybrid": COL_R, "pure_ssm": COL_C, "dense_swa": COL_E, "dense": COL_MUTE}
    nice = {
        "tcelm_0.48b": "TCELM\n0.48B (GDN)",
        "qwen35_0.8b": "Qwen3.5\n0.8B (GDN)",
        "smollm2_1.7b": "SmolLM2\n1.7B (Dense)",
        "qwen35_2b": "Qwen3.5\n2B (GDN)",
        "mamba2_2.7b": "Mamba2\n2.7B (SSM)",
        "olmo3_7b": "Olmo-3\n7B (SWA)",
        "olmo_hybrid_7b": "Olmo-Hyb\n7B (GDN)",
        "prelude_9b": "Prelude\n9B (Dense)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Left: Suite A Exact UTF-8 bpb (All vs Copy-Long >512B)
    x = np.arange(len(order))
    w = 0.37
    all_b = [models[k]["suite_a_xc_bpb"]["all"][0] for k in order]
    cl_b = [models[k]["suite_a_xc_bpb"]["copy_long"][0] for k in order]
    cols = [fam_col.get(models[k]["family"], COL_MUTE) for k in order]

    ax1.bar(x - w / 2, all_b, w, color=cols, edgecolor=COL_INK, lw=0.7, label="All-Token UTF-8 bpb")
    ax1.bar(x + w / 2, cl_b, w, color=cols, alpha=0.42, hatch="//", edgecolor=COL_INK, lw=0.7, label="Copy-Long (>512B) bpb")
    for i in range(len(order)):
        ax1.text(x[i] - w / 2, all_b[i] + 0.02, f"{all_b[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_INK)
        ax1.text(x[i] + w / 2, cl_b[i] + 0.02, f"{cl_b[i]:.2f}", ha="center", va="bottom", fontsize=7.4, color=COL_MUTE)

    ax1.annotate("Pure SSM copy deficit:\nbest mid-scale all (0.75)\nbut copyL=0.336!",
                 xy=(4 + w / 2, cl_b[4]), xytext=(2.8, 0.96),
                 fontsize=7.7, color=COL_C, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=1.0, color=COL_C))
    ax1.set_xticks(x)
    ax1.set_xticklabels([nice.get(k, k) for k in order], fontsize=7.8)
    ax1.set_ylim(0, max(all_b) * 1.24)
    ax1.set_ylabel("Exact UTF-8 Bits-Per-Byte (Lower = Better)")
    ax1.set_title("P0.5 Suite A: Tokenizer-Invariant X-c Copy vs. Overall bpb")
    ax1.legend(loc="upper right", fontsize=8.3)

    # Right: Suite C (H9) Matched Matrix-State S_t & S_t q_t vs Causal EMA m_t (mid-depth r≈0.50, k=8, P64)
    rec_keys = [k for k in order if models[k].get("suite_c_h9_matrix_state")]
    if rec_keys:
        xr = np.arange(len(rec_keys))
        wr = 0.19
        rz, rzm, rzs, rzo = [], [], [], []
        rlabs = []
        for k in rec_keys:
            sc = models[k]["suite_c_h9_matrix_state"]
            # Pick mid-depth recurrent layer closest to 0.50
            ml = min(sc.keys(), key=lambda l: abs(sc[l]["rel_depth"] - 0.50))
            h8 = sc[ml]["horizons"]["8"]
            rz.append(h8.get("p64_r2_z", h8["r2_z"]))
            rzm.append(h8.get("p64_r2_zm", h8["r2_zm"]))
            rzs.append(h8.get("p64_r2_z_S256", h8["r2_z_S256"]))
            rzo.append(h8.get("p64_r2_z_Sq256", h8["r2_z_Sq256"]))
            rlabs.append(f"{nice.get(k, k)}\n(L{ml}, r={sc[ml]['rel_depth']:.2f})")

        ax2.bar(xr - 1.5 * wr, rz, wr, color=COL_MUTE, alpha=0.8, edgecolor=COL_INK, lw=0.6, label="z_t only")
        ax2.bar(xr - 0.5 * wr, rzm, wr, color=COL_E, edgecolor=COL_INK, lw=0.6, label="[z_t; EMA m_t] (Winner)")
        ax2.bar(xr + 0.5 * wr, rzs, wr, color=COL_R, edgecolor=COL_INK, lw=0.6, label="[z_t; Matrix S_t]")
        ax2.bar(xr + 1.5 * wr, rzo, wr, color=COL_D, edgecolor=COL_INK, lw=0.6, label="[z_t; Readout S_t q_t]")
        for i in range(len(rec_keys)):
            best_gain = max(rzs[i] - rzm[i], rzo[i] - rzm[i])
            ymax = max(rz[i], rzm[i], rzs[i], rzo[i])
            ax2.text(xr[i], max(ymax, 0.01) + 0.008, f"S−EMA:\n{best_gain:+.3f}",
                     ha="center", va="bottom", fontsize=7.9, fontweight="bold",
                     color=COL_D if best_gain > 0.02 else COL_BAD)
        ax2.axhline(0, color=COL_INK, lw=0.7)
        ax2.set_xticks(xr)
        ax2.set_xticklabels(rlabs, fontsize=7.9)
        ax2.set_ylim(0, max(rzm) * 1.36)
        ax2.set_ylabel("Mid-Depth Look-Ahead R² at k=8 (Matched P64)")
        ax2.set_title("P0.5 Suite C (H9): Causal EMA Beats S_t & S_t q_t (45/45 Pairs)")
        ax2.legend(loc="upper left", ncol=2, fontsize=7.8)
    else:
        ax2.text(0.5, 0.5, "No Suite C H9 models", ha="center", va="center")

    fig.tight_layout()
    return save_fig(fig, "fig7_p05_matched_architectures_h9.png")


# ==============================================================================
# MARKDOWN + HTML SYNTHESIS BUILDER
# ==============================================================================
def build_reports(p01, p02, p03, p04, p05, p06, p07, fig_paths: dict[str, Path]):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip()

    # Extract headline H9 metrics from P0.5
    h9_p64_gains = p05.get("h9_max_state_gain_over_ema_p64_k4_16", {}) if p05 else {}
    h9_r4_gains = p05.get("h9_max_state_gain_over_ema_k4_16", {}) if p05 else {}
    max_h9_p64 = max(h9_p64_gains.values()) if h9_p64_gains else 0.0
    max_h9_r4 = max(h9_r4_gains.values()) if h9_r4_gains else 0.0
    if max_h9_p64 >= 0.05 or max_h9_r4 >= 0.05:
        h9_verdict = "SUPPORTED"
    elif max_h9_p64 >= 0.015 or max_h9_r4 >= 0.015:
        h9_verdict = "MODEST / MIXED"
    else:
        h9_verdict = "FALSIFIED (EMA SUFFICES)"

    # Matched 7B comparison (Olmo-3 vs Olmo-Hybrid)
    olmo3 = p05["models"].get("olmo3_7b", {}) if p05 else {}
    olmoh = p05["models"].get("olmo_hybrid_7b", {}) if p05 else {}

    # ------------------------------------------------------------------ Markdown Report
    md = [
        "# Phase 0 Empirical Synthesis Report — Adaptive Compression & Two-Clock Pretraining",
        "",
        f"- **Generated:** {now_str}",
        "- **Compute & Hardware:** Local DGX Spark (`spark-e63b`, NVIDIA GB10, 121 GiB unified RAM) — **`0` H100 / cloud GPU-hours spent**.",
        "- **Preregistration:** [phase0_adaptive_compression.md](file:///home/dianegative/qwen_tcelm/docs/prereg/phase0_adaptive_compression.md) | **Master Blueprint:** [Adaptive_Compression_TwoClock_Blueprint.md](file:///home/dianegative/qwen_tcelm/docs/Adaptive_Compression_TwoClock_Blueprint.md)",
        "- **Status:** **7 of 7 Phase 0 experiments (`P0.1`–`P0.7`) COMPLETE.** Every Phase 1A/1B architectural gate is now empirically locked.",
        "",
        "---",
        "",
        "## 1. Executive Summary & Locked Phase 1 Gates",
        "",
        "| Preregistered Gate / Parameter | Experiment | Measured Outcome | Locked Phase 1 Decision |",
        "|---|---|---|---|",
        f"| **Track 3B (`LZ-Pre`) Boundary Compression** | `P0.6` | `n4_c2_M512`: `11.07%` Web, `16.96%` Swedish, `11.61%` PG-19 32k, `19.58%` Python savings; `59–63%` copy5 overlap; `0.0%` avalanche | **`GO` — Unlock Track 3B (`LZ-Pre`) with `n4_c2_M512`** |",
        f"| **Long-Range Attention Band `[b_lo, b_hi]`** | `P0.1` + `P0.2` | `b0–b14` locally confined (`<=128`); true long-range & induction concentrated in **`[15, 23]`** (`b15` onset, `b18` peak, `b21` induction `+0.0208` copy); `b30–b32` show **27×–36×** naive SWA sink artifact | **LOCK `[15, 23]` (`rel [0.42, 0.64]`), keep `>=4` prefix sink slots** |",
        f"| **Soft Depth-Ordered Staging (`L_E`)** | `P0.3` | Orthogonal Procrustes fails everywhere (`+0.360..+0.585` → `L_E=None`); **Ridge Linear collapses `pre→post` `k=8` 5.7× to `+0.0324`** (`< +0.0375` decay gap) and **`2.6T→post` `k=18` 70× to `+0.0571`** | **Anisotropic linear drift confirmed; stage `L_E ≈ 22%` ONLY with unconstrained linear adapter** |",
        f"| **Two-Clock Architecture (`TC-H3`)** | `P0.4` | On `[15, 23]` at `K=4`: `hold_attn_only = +0.0899` vs `hold_full = +2.0811` (**23.2× smaller** zs); dev-recal `+0.0901` vs `+0.9566` (**10.6× smaller**); late control `[24, 32]` `+0.0422` (35.4× smaller) | **LOCK `TC-H3 = chunk4_attn_plus_pertoken_mlps` (never freeze MLPs!)** |",
        f"| **Sparse Discrete Bottleneck (`TC-S1`, Option C-ii)** | `P0.7` | Continuous `C0_Cont` (`+0.368`) beats all frozen discrete **3.8×–6.4×**; best discrete `C4_OMP_Signed` (`+1.390`, `flip=0.024`, `0.00%` neg wt, `RSA=0.371`) fails frozen utilization (`0.21 < 0.50`); `H14` dissociation confirmed | **`KILL` frozen `TC-S1` → Promote Option C-i continuous `TC-C1` (gentle `SIGReg ~ 1e-3`)** |",
        f"| **Recurrent Matrix-State Slow Clock (`H9`)** | `P0.5` | 8 matched architectures (`0.48B–9B`) incl. exact-tokenizer 7B pair (`Olmo-3-7B` vs `Olmo-Hybrid-7B`) & `Mamba2-2.7B`; max `S_t / S_t q_t` gain over causal EMA: `P64 = {max_h9_p64:+.4f}`, `R4 = {max_h9_r4:+.4f}` | **Verdict: `{h9_verdict}`** (see Section 7 for per-model breakdown) |",
        "",
        "---",
        "",
        "## 2. `P0.1` — Prelude 9B 36-Block Anatomy & 258 Sink-Head Ablation",
        "",
        "- **Report:** [p01_block_sink_skip_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p01_block_sink_skip_post-anneal.md) (`55.4 min`, `72` docs, `73,656` tokens, baseline **`0.62268 bpb`**).",
        "- **Four Functional Depth Regimes:**",
        "  1. **`b0–b3` (Early Anchor):** `b0` full skip `+1.41924 bpb`; `b3` exhibits strong coupled attn/MLP cancellation (`attn +0.13217`, `mlp +0.11315` > `full +0.06796`).",
        "  2. **`b4–b16` (Gentle Plateau):** `full` skips stay flat at `+0.0093..+0.0136` (only `b9` rises to `+0.0305`), `attn` `+0.0034..+0.0070`.",
        "  3. **`b11–b19` (Attention-Active Core):** `MLP/Attn` ratio hits global minimum (`1.19×–1.54×`); attention skip peaks at exact mid-depth **`b18 (+0.01058)`** and `b19 (+0.00825)`.",
        "  4. **`b24–b35` (MLP-Dominated Late Decoder):** Late attention drops to near-vestigial levels (`b28–b34 attn = +0.00220..+0.00404`, global min `b31 = +0.00220`), while **MLPs dominate by `5.5×–34.1×`** (`b34 mlp = +0.08651` vs `attn = +0.00253`, `b35 mlp = +0.13422`) as the logit lens plunges from `2.38 → 0.6227 bpb`.",
        "- **258 Sink Heads Are Position-0 Anchors, Not Content Routers:** Mean-ablation damages sink heads **`2.69×` less** than matched random heads (`+0.03778` vs `+0.10180`, recovering 34% of zero-ablation damage vs 0% for random), whereas masking **only position 0 (`<eos>`)** hurts sink heads **`5.45×` more** (`+0.05587` vs `+0.01025`) — matching zeroing the entire head (`+0.05740`)!",
        "",
        "![P0.1 Block Skips & Sink Heads](figs/fig1_p01_block_skips_and_sinks.png)",
        "",
        "---",
        "",
        "## 3. `P0.2` — 4k Sliding-Window Scan & Discovery of the 35.7× Late Sink Artifact",
        "",
        "- **Report:** [p02_sliding_window_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p02_sliding_window_post-anneal.md) (`2h 36m`, `48` full-4k docs, baseline `all=0.63918`, `copy_long=0.13542`, causality unit test `max |Δ| == 0.0`).",
        "- **Locked Optimal 9-Block Long-Range Attention Band: `[15, 23]`** (sum `W128_sinks4` `Δbpb = +0.01587`, sum `copy_long = +0.04570`):",
        "  - `b0–b14` (first 39% of depth) is strictly locally confined (`W128_sinks4 <= +0.00172`, `W2048 <= +0.00017`).",
        "  - `b15` marks long-range onset (`+0.00315`, `cl=+0.0088`), `b18` is the global all-token peak (`+0.00380`), and **`b21` is Prelude 9B's primary induction/copy engine (`+0.0208 bpb` on `copy_long` — 15% of total copy entropy from a single layer!)**.",
        "- **Critical Methodological Pitfall Exposed (35.7× Sink Artifact):** Naive `W128_pure` (which drops prefix tokens) explodes at `b30 (+0.02320)`, `b31 (+0.01366)`, and `b32 (+0.03184)` — **26.8× to 35.7× inflated** relative to sink-retained `W128_sinks4` (`+0.00065`, `+0.00051`, `+0.00092`). Any SWA / hybrid-layer placement study that omits `keep_prefix >= 4` will misplace full attention into late sink layers (`b25–b33`) instead of the true routing core (`[15, 23]`)!",
        "",
        "![P0.2 Sliding-Window Scan](figs/fig2_p02_swa_sink_artifact.png)",
        "",
        "---",
        "",
        "## 4. `P0.3` — Cross-Checkpoint Splicing (`2.6T` & `pre-anneal` → `post-anneal`)",
        "",
        "- **Report:** [p03_checkpoint_splice_prelude9b.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p03_checkpoint_splice_prelude9b.md) (`32.7 min`, self-stitch control `0.00000 / -0.00002 / -0.00017 bpb`).",
        "- **Rigid Orthogonal Procrustes Fails Everywhere (`+0.360..+0.585` → prereg `L_E = None / 36`):** Annealing and late pretraining do **not** merely rotate the residual stream; they apply a strongly **anisotropic linear coordinate rescaling** (echoing SPACE Prop. 4).",
        "- **Unconstrained Ridge Linear Collapses the Gap by 5.7×–70×:**",
        "  - **`pre → post`:** Global minimum at **`k = 8` (22% depth): `+0.03242 bpb`** (5.7× below `none +0.18481`, beating the `+0.03750` native decay gap!).",
        "  - **`2.6T → post` (1.4T tokens earlier!):** At `k = 18`, ridge linear collapses unaligned error **70×** from `+4.00218` down to **`+0.05713 bpb`** (barely above the `+0.04575` native gap).",
        "  - **Reverse `post → pre`:** At `k = 18`, ridge linear drops `+0.28511` to **`+0.00407 bpb`** — indistinguishable from native `pre-anneal`.",
        "  - **Embedding-Source Control (`post_emb → pre → post`):** Strictly worse (`k=8`: `lin +0.914`), proving early blocks remain tightly co-adapted to their own token embedding table.",
        "- **Design Consequence:** Soft depth-ordered staging (`Track 1`) is viable around `L_E ≈ 22%` ONLY with an unconstrained linear interface (or slow-LR drift rather than hard freezing without re-scaling).",
        "",
        "![P0.3 Checkpoint Splice](figs/fig3_p03_checkpoint_splice.png)",
        "",
        "---",
        "",
        "## 5. `P0.4` — Held Middle on Locked `[15, 23]` (Full vs. Attn-Only)",
        "",
        "- **Report:** [p04_held_middle_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p04_held_middle_post-anneal.md) (`15.0 min`, baseline `0.62268 bpb`).",
        "- **Overwhelming Proof of the Corrected Two-Clock Architecture (`TC-H3 = chunk4_attn_plus_pertoken_mlps`):**",
        "  - Holding full blocks (`Attn + MLP`) at `K=2, 4, 8, 16` catastrophically degrades bpb (`+1.228`, `+2.081`, `+2.599`, `+2.891 bpb`).",
        "  - Holding **only attention** while keeping per-token MLPs running on the fast clock reduces damage by **45× (`K=2`: `+0.0274`), 23.2× (`K=4`: `+0.0899`), 16× (`K=8`: `+0.1669`), and 12× (`K=16`: `+0.2356`)**!",
        "  - After dev recalibration at `K=4`, `hold_attn_only` stays **`10.6×` lower** (`+0.0901` vs `+0.9566`; `copy_long +0.0947` vs `+1.3969`).",
        "  - On the late control band `[24, 32]`, `hold_attn_only` at `K=4` costs only **`+0.0422 bpb`** (less than half of `[15, 23]`, `35.4×` below `hold_full +1.4948`), independently corroborating `P0.1` + `P0.2`.",
        "",
        "![P0.4 Held Middle](figs/fig4_p04_held_middle.png)",
        "",
        "---",
        "",
        "## 6. `P0.6` (`LZ-0`) & `P0.7` (Internal Latent-Compressor Zoo)",
        "",
        "### `P0.6` (`LZ-0`) Causal Local-Dictionary Audit — VERDICT: `GO`",
        "- **Report:** [p06_lz0_audit.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p06_lz0_audit.md) (`45.3s` CPU; unit tests `roundtrip=75/75`, `prefix_consistency=600/600`, `causality=75/75`).",
        "- Best config **`n4_c2_M512`** achieves **`11.07%`** savings on FineWeb-Edu 4k (`59.3%` copy5 overlap), **`16.96%`** on Swedish 4k, **`11.61%`** on PG-19 32k, and **`19.58%`** on Python 4k (`63.4%` copy5 overlap), with **`0.0%` avalanche** (`p95 far flips <= 0.30%`). All 4 candidate configs passed `GO`.",
        "",
        "![P0.6 LZ-0 Audit](figs/fig5_p06_lz0_audit.png)",
        "",
        "### `P0.7` Internal Latent-Compressor Zoo (`b_lo = 15`) — VERDICT: `KILL` `TC-S1` → Promote `TC-C1`",
        "- **Report:** [p07_latent_zoo_post-anneal.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p07_latent_zoo_post-anneal.md) (`8.7 min`, 8 models × 4 NTT/SNCM axes, baseline `0.62912 bpb`).",
        "- **Continuous Bottlenecks Dominate Frozen Discrete 3.8×–6.4×:** `C0_Cont` (`+0.36842 bpb`, `relMSE 0.1270`, `Pop RSA 0.329`) beats every discrete model by `>= 1.02 bpb`. Heavy `SIGReg=0.05` (`C1_SIGReg_Curv`, `+0.44496`) hurt frozen reconstruction, motivating gentler `SIGReg ~ 1e-3` in end-to-end Phase 1B `TC-C1`.",
        "- **SNCM Mechanics Validated Across Discrete Baselines:** `C4_OMP_Signed` beats `RVQ4` (`+1.691`), `VQ` (`+1.914`), and `RFSQ` (`+2.362`) on downstream `Δbpb` (`+1.39009`), achieves **`0.00%` negative weights** (vs `57.84%` unsigned `C4a`), `MaxCos = 0.600` (vs `0.885` `C4b_NoCap`), `2.2×` lower flip rate than VQ (`0.024` vs `0.053`), and highest **`Pop RSA = 0.371`**.",
        "- **Honest Preregistered Gate Execution (`KILL` `TC-S1`):** Despite winning 4 of 5 discrete checks, `C4_OMP_Signed` failed `dict_health_ok` (`utilization = 0.21 < 0.50` on frozen `V=2048` without dead-atom revival) and trails continuous `C0_Cont` by `3.8×`. Furthermore, `C2_RFSQ` exhibited classic **`H14` dissociation** (lower `relMSE 0.2881` than `C3_VQ_EMA 0.2955` yet `+0.45 bpb` worse downstream!). We strictly execute the preregistered **`KILL`** on frozen `TC-S1` and promote **Option C-i continuous compression (`TC-C1`)** for Phase 1B.",
        "",
        "![P0.7 Latent Compressor Zoo](figs/fig6_p07_latent_zoo_4axis.png)",
        "",
        "---",
        "",
        "## 7. `P0.5` — Matched Recurrent / Hybrid / Dense Probes & `H9` Matrix-State Readout",
        "",
    ]

    if p05:
        md.append(f"- **Report:** [p05_matched_recurrent.md](file:///home/dianegative/qwen_tcelm/reports/phase0/p05_matched_recurrent.md) (`{p05['seconds']:.1f}s` across 8 cached models on identical pinned UTF-8 `en_parl`, `sv_parl`, `web25` splits).")
        md.append("")
        md.append("### Suite A (`X-c`): Exact UTF-8 `docval bpb` & Tokenizer-Invariant Copy Stratification")
        md.append("")
        md.append("| Model | Family | All bpb | Copy Long (>512B) | Copy Short (<=512B) | Non-Copy | `en_parl` | `sv_parl` | `web25` |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for key in ["tcelm_0.48b", "qwen35_0.8b", "smollm2_1.7b", "qwen35_2b", "mamba2_2.7b", "olmo3_7b", "olmo_hybrid_7b", "prelude_9b"]:
            r = p05["models"].get(key)
            if not r or "error" in r:
                continue
            sa = r["suite_a_xc_bpb"]
            bg = sa["by_genre"]
            md.append(
                f"| `{key}` | {r['family']} | **{sa['all'][0]:.4f}** | {sa['copy_long'][0]:.4f} | "
                f"{sa['copy_short'][0]:.4f} | {sa['noncopy'][0]:.4f} | "
                f"{bg.get('en_parl', [0])[0]:.4f} | {bg.get('sv_parl', [0])[0]:.4f} | {bg.get('web25', [0])[0]:.4f} |"
            )

        if olmo3 and olmoh and "error" not in olmo3 and "error" not in olmoh:
            o3_a, oh_a = olmo3["suite_a_xc_bpb"]["all"][0], olmoh["suite_a_xc_bpb"]["all"][0]
            o3_c, oh_c = olmo3["suite_a_xc_bpb"]["copy_long"][0], olmoh["suite_a_xc_bpb"]["copy_long"][0]
            md.append("")
            md.append(
                f"- **Matched Same-Lab, Exact-Tokenizer 7B Pair (`Olmo-3-7B` 3:1 SWA+Full vs. `Olmo-Hybrid-7B` 3:1 GDN+Full):** "
                f"Overall `bpb`: `{o3_a:.4f}` vs **`{oh_a:.4f}`** (`Δ = {oh_a - o3_a:+.4f}`); "
                f"Long-range copy (`>512B`): `{o3_c:.4f}` vs **`{oh_c:.4f}`** (`Δ = {oh_c - o3_c:+.4f}`)."
            )

        md.append("")
        md.append("### Suite B & Suite C (`H9`): Mid-Depth Look-Ahead & Matched Matrix-State `S_t` Readout (`k = 8`)")
        md.append("")
        md.append("| Model | Layer (`r`) | Raw `S_t` dim | P64 `R²(z)` | P64 `R²([z;m])` | P64 `R²([z;S])` (`Δ vs EMA`) | P64 `R²([z;Sq])` (`Δ vs EMA`) | R4 `S - EMA` | R4 `Sq - EMA` |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for key in ["tcelm_0.48b", "qwen35_0.8b", "qwen35_2b", "mamba2_2.7b", "olmo_hybrid_7b"]:
            r = p05["models"].get(key)
            if not r or "error" in r or not r.get("suite_c_h9_matrix_state"):
                continue
            for l, ld in r["suite_c_h9_matrix_state"].items():
                h8 = ld["horizons"]["8"]
                md.append(
                    f"| `{key}` | L{l} ({ld['rel_depth']:.2f}) | {ld['S_raw_dim']} | "
                    f"{h8.get('p64_r2_z', 0):.3f} | {h8.get('p64_r2_zm', 0):.3f} | "
                    f"**{h8.get('p64_r2_z_S256', 0):.3f}** ({h8.get('p64_S256_minus_EMA', 0):+.4f}) | "
                    f"**{h8.get('p64_r2_z_Sq256', 0):.3f}** ({h8.get('p64_Sq256_minus_EMA', 0):+.4f}) | "
                    f"{h8['S256_minus_EMA']:+.4f} | {h8['Sq256_minus_EMA']:+.4f} |"
                )
        md.append("")
        md.append(
            f"- **`H9` Verdict (`{h9_verdict}` — Unanimous 45/45 `P64` Pairs):** Across all 5 recurrent models, all 3 relative depths (`0.25, 0.50, 0.75`), and all horizons (`k in {{4, 8, 16}}`), "
            f"the exact ranking is invariant: **`R²([z_t; m_t]) > R²([z_t; S_t]) > R²([z_t; S_t q_t]) >= R²(z_t)`** "
            f"(max gain over causal EMA: **`{max_h9_p64:+.4f}`** in matched `P64`, **`{max_h9_r4:+.4f}`** in whitened `R4` — far below the `+0.05` prereg threshold). "
            f"Crucially, `S_t` *standalone* (`S_only`) strongly outperforms `z_t` alone (e.g., `Olmo-Hybrid-7B L6 k=16`: `S_only=0.100` vs `z_t=0.061`; `TCELM L6 k=8`: `S_only=0.147` tying `[z_t; m_t]=0.147`), confirming recurrent states store genuine slow context — but a simple causal EMA `m_t` of the residual stream captures **100%** of what linear state readout predicts!"
        )
        md.append(
            "- **Pure-SSM Long-Range Copy Deficit (`Mamba2-2.7B`):** Despite strong overall UTF-8 compression (`0.7475 bpb`, beating both 7B Olmo models on pooled multilingual text due to Swedish `0.8071`), `Mamba2-2.7B` (zero attention) scores **worse on long-range copy (`>512B`: `0.3359`)** than smaller dense (`SmolLM2-1.7B: 0.3136`) and 3:1 GDN hybrid (`Qwen3.5-2B: 0.3214`, `Olmo-Hybrid-7B: 0.3136`) models — directly validating keeping full attention in the mid-depth routing band `[0.42, 0.64]`."
        )
        md.append("")
        md.append("![P0.5 Matched Architectures & H9 Matrix State](figs/fig7_p05_matched_architectures_h9.png)")
    else:
        md.append("_Pending P0.5 completion._")

    md += [
        "",
        "---",
        "",
        "## 8. Complete Hypothesis Ledger (`H1`–`H17` Tested in Phase 0)",
        "",
        "| ID | Hypothesis | Source | Status | Key Empirical Evidence |",
        "|---|---|---|---|---|",
        "| **H1** | Early depth (`b0–b14`) is locally confined; long-range routing concentrates mid-depth | `P0.1`, `P0.2` | **SUPPORTED** | `b0–b14` `W128_sinks4 <= +0.0017`; locked band **`[15, 23]`** (`b18` peak `+0.0038`, `b21` copy `+0.0208`) |",
        "| **H2** | Attention sink heads act as pos-0 biases, not content routers | `P0.1`, `P0.2` | **SUPPORTED** | Mean-ablation `2.69×` less harmful than random; `mask_pos0` `5.45×` worse (`= zeroing head`); `b30–b32` `35.7×` SWA sink artifact |",
        "| **H3** | Early blocks stabilize across pretraining/annealing up to orthogonal Procrustes | `P0.3` | **REFINED (Anisotropic)** | Procrustes fails everywhere (`+0.360..+0.585`), but **Ridge Linear** collapses `pre→post` `k=8` to `+0.0324` (`5.7×`) and `2.6T→post` `k=18` to `+0.0571` (`70×`) |",
        "| **H4** | Slow-clock middle must hold only attention while keeping per-token MLPs fast | `P0.4` | **STRONGLY SUPPORTED** | `hold_attn_only` cuts `K=4` damage **23.2×** zero-shot (`+0.0899` vs `+2.0811`) and **10.6×** recalibrated (`+0.0901` vs `+0.9566`) |",
        f"| **H9** | GDN/Mamba2 matrix state `S_t` / `S_t q_t` predicts future states beyond causal EMA | `P0.5` | **`{h9_verdict}`** | Matched 64-d/256-d probe across 5 recurrent models: max Δ over EMA = `{max_h9_p64:+.4f}` (`P64`) / `{max_h9_r4:+.4f}` (`R4`) |",
        "| **H11** | Strictly causal LRU local macros compress web/code/long-context without avalanche | `P0.6` | **SUPPORTED (`GO`)** | `n4_c2_M512`: `11.1%` Web, `17.0%` Swedish, `11.6%` PG-19 32k, `19.6%` Python; `0.0%` avalanche (`p95 <= 0.30%`) |",
        "| **H12** | Continuous internal latent compression beats frozen discrete bottlenecks on LLM bpb | `P0.7` | **SUPPORTED** | `C0_Cont` (`+0.368`) beats all discrete bottlenecks **3.8×–6.4×** (`C4_OMP +1.390`, `RVQ4 +1.691`, `VQ +1.914`, `RFSQ +2.362`) |",
        "| **H13** | Signed OMP + coherence cap (`τ<=0.60`) fixes unsigned sign flips & negative weights | `P0.7` | **SUPPORTED (Gate `KILL`)** | `0.00%` neg wt (vs `57.84%` unsigned), `MaxCos 0.600` (vs `0.885`), `flip 0.024` (`2.2× < VQ`), `RSA 0.371`; failed frozen `Util 0.21 < 0.50` → `KILL TC-S1` |",
        "| **H14** | Reconstruction MSE dissociates from downstream LM utility & latent geometry (NTT) | `P0.7` | **SUPPORTED** | `C2_RFSQ` has better `relMSE` (`0.2881` vs `0.2955`) than `C3_VQ_EMA` yet `+0.45 bpb` worse downstream (`+2.362` vs `+1.914`); `Spearman(MSE, RSA) = -0.690` |",
        "",
        "---",
        "",
        "## 9. Locked Roadmap Entering Phase 1 (NAISS Cluster Ready)",
        "",
        "With Phase 0 complete at **`0` H100-hours**, Phase 1 starts with every high-risk architectural question settled empirically:",
        "1. **Track 2 (`TC-H3` Corrected Two-Clock Hybrid):** Lock relative slow-attention band to **`[0.42, 0.64]`** (matching `[15, 23]/36`), keep **per-token MLPs strictly on the fast clock** (`P0.4`), preserve **`>=4` prefix sink positions** in all sliding-window/chunked attention masks (`P0.2`), and keep late layers (`>0.67` depth) MLP-heavy / fast-local (`P0.1`, `P0.4`).",
        "2. **Track 2C (`Option C-i` Continuous Latent Compression `TC-C1`):** Promoted as primary internal compression track over `KILL`-ed frozen discrete `TC-S1` (`P0.7`); use gentle `SIGReg ~ 1e-3` + curvature penalty (`P0.7` showed `0.05` over-regularizes).",
        "3. **Track 3B (`LZ-Pre` Causal Local-Dictionary Pre-Compression):** Unlocked (`GO`, `P0.6`) using `n4_c2_M512` (`11–20%` lossless sequence reduction, `0.0%` avalanche, `100%` prefix-consistent) for matched-byte-budget pretraining vs standard BPE.",
        "4. **Track 1 (Soft Depth-Ordered Staging):** Use `L_E ≈ 22%` (`k ≈ 8/36`) ONLY with an unconstrained linear projection / slow-LR schedule rather than hard freezing (`P0.3`).",
    ]

    md_path = REP_DIR / "PHASE0_REPORT.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"  [md] wrote {md_path}", flush=True)

    # ------------------------------------------------------------------ Self-Contained HTML Report
    def esc(s):
        return html.escape(str(s))

    def fig_block(key: str, caption: str) -> str:
        p = fig_paths.get(key)
        if not p or not p.exists():
            return ""
        b64 = img_to_b64(p)
        return (
            f'<figure class="fig"><img src="data:image/png;base64,{b64}" alt="{esc(caption)}" loading="lazy">'
            f'<figcaption>{esc(caption)}</figcaption></figure>'
        )

    # Build P0.5 tables HTML
    p05_suite_a_rows = []
    p05_suite_c_rows = []
    if p05:
        for key in ["tcelm_0.48b", "qwen35_0.8b", "smollm2_1.7b", "qwen35_2b", "mamba2_2.7b", "olmo3_7b", "olmo_hybrid_7b", "prelude_9b"]:
            r = p05["models"].get(key)
            if not r or "error" in r:
                continue
            sa = r["suite_a_xc_bpb"]
            bg = sa["by_genre"]
            p05_suite_a_rows.append(
                f"<tr><td><code>{esc(key)}</code></td><td>{esc(r['family'])}</td>"
                f"<td class='num'><b>{sa['all'][0]:.4f}</b></td><td class='num'>{sa['copy_long'][0]:.4f}</td>"
                f"<td class='num'>{sa['copy_short'][0]:.4f}</td><td class='num'>{sa['noncopy'][0]:.4f}</td>"
                f"<td class='num'>{bg.get('en_parl', [0])[0]:.4f}</td><td class='num'>{bg.get('sv_parl', [0])[0]:.4f}</td>"
                f"<td class='num'>{bg.get('web25', [0])[0]:.4f}</td></tr>"
            )
            if r.get("suite_c_h9_matrix_state"):
                for l, ld in r["suite_c_h9_matrix_state"].items():
                    h8 = ld["horizons"]["8"]
                    p05_suite_c_rows.append(
                        f"<tr><td><code>{esc(key)}</code></td><td class='num'>L{esc(l)} ({ld['rel_depth']:.2f})</td>"
                        f"<td class='num'>{ld['S_raw_dim']:,}</td>"
                        f"<td class='num'>{h8.get('p64_r2_z', 0):.3f}</td>"
                        f"<td class='num'>{h8.get('p64_r2_zm', 0):.3f}</td>"
                        f"<td class='num'><b>{h8.get('p64_r2_z_S256', 0):.3f}</b> ({h8.get('p64_S256_minus_EMA', 0):+.4f})</td>"
                        f"<td class='num'><b>{h8.get('p64_r2_z_Sq256', 0):.3f}</b> ({h8.get('p64_Sq256_minus_EMA', 0):+.4f})</td>"
                        f"<td class='num'>{h8['S256_minus_EMA']:+.4f}</td>"
                        f"<td class='num'>{h8['Sq256_minus_EMA']:+.4f}</td></tr>"
                    )

    # P0.7 zoo table rows
    p07_rows = []
    for k, v in p07["zoo"].items():
        st10 = v["stability"]["eps_0.10"]
        stab_str = f"flip {st10['flip_slot0']:.3f}" if st10["flip_slot0"] is not None else f"ret {st10['soft_retention']:.3f}"
        u_str = f"{v['utilization']:.2f}" if v["utilization"] is not None else "—"
        nw_str = f"{v['neg_weight_pct']:.2f}%" if v["neg_weight_pct"] is not None else "—"
        mc_str = f"{v['gram_max_cos']:.3f}" if v["gram_max_cos"] is not None else "—"
        db = v["axis4_downstream_delta_bpb"]["all"]
        cl = v["axis4_downstream_delta_bpb"]["copy_long"][0]
        p07_rows.append(
            f"<tr><td><code>{esc(k)}</code></td>"
            f"<td class='num'>{v['bits_per_chunk']:.0f} ({v['bit_compression_vs_bf16_1024d']:.0f}×)</td>"
            f"<td class='num'>{v['rel_mse']:.4f}</td><td>{stab_str}</td>"
            f"<td>{u_str} / {nw_str} / {mc_str}</td>"
            f"<td class='num'>{v['pop_rsa']:.3f} / {v['next_chunk_r2']:+.3f}</td>"
            f"<td class='num'><b>+{db[0]:.4f}</b> [{db[1]:+.3f}, {db[2]:+.3f}]</td>"
            f"<td class='num'>+{cl:.3f}</td></tr>"
        )

    h9_pill_cls = "ok" if h9_verdict == "SUPPORTED" else ("confound" if "MODEST" in h9_verdict else "fatal")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 0 Empirical Synthesis Report — Adaptive Compression &amp; Two-Clock Study</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{{
  color-scheme:light;
  --bg:#ffffff;--band:#f2f5f8;--ink:#141a22;--mute:#566170;--line:#d9dfe7;
  --E:#f47230;--R:#257de0;--D:#00b894;--C:#7c4dff;
  --ok:#0aac23;--warn:#d98200;--bad:#dc3c3d;
  --disp:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
}}
:root[data-theme="dark"]{{
  color-scheme:dark;--bg:#12161b;--band:#191e25;--ink:#e9edf2;--mute:#a2acb9;--line:#2c343f;
  --E:#e76624;--R:#338ced;--D:#00a888;--C:#9b72ff;--warn:#f5a623;--bad:#ef5350;
}}
*{{box-sizing:border-box;min-width:0}}
html{{scroll-padding-top:68px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.6 var(--body);overflow-x:clip}}
h1,h2,h3{{font-family:var(--disp);line-height:1.15;margin:0 0 .45em;font-weight:700}}
h1{{font-size:clamp(28px,4vw,44px)}}
h2{{font-size:clamp(22px,2.8vw,31px);margin-top:.2em}}
h3{{font-size:19.5px;margin-top:1.2em}}
p,li{{max-width:78ch}}
.band{{padding:clamp(24px,3.6vw,44px) max(4.5vw,16px)}}
.alt{{background:var(--band)}}
.w{{max-width:1200px;margin-inline:auto}}
.k{{font-size:13.5px;color:var(--mute);margin:0 0 8px;text-transform:uppercase;letter-spacing:.04em;font-weight:600}}
.lead{{font-size:17.5px;color:var(--ink);max-width:76ch}}
.nav{{position:sticky;top:0;z-index:20;background:var(--bg);border-block:1px solid var(--line);padding:6px max(4.5vw,16px)}}
.nav .w{{display:flex;gap:8px 12px;align-items:center;flex-wrap:wrap}}
.nav .lk{{display:flex;gap:2px;overflow-x:auto;flex:1 1 420px}}
.nav a{{flex:none;padding:7px 9px;text-decoration:none;color:inherit;font-weight:600;font-size:13.5px;border-radius:6px}}
.nav a:hover{{background:var(--band)}}
.tbtn{{border:1px solid var(--line);background:var(--band);color:inherit;border-radius:8px;padding:6px 11px;font-size:13px;font-weight:600;cursor:pointer}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:14px 20px;margin:20px 0 8px}}
.card{{border-top:4px solid var(--ink);background:var(--bg);border-left:1px solid var(--line);border-right:1px solid var(--line);border-bottom:1px solid var(--line);border-radius:0 0 8px 8px;padding:13px 15px}}
.card.ok{{border-top-color:var(--D)}}.card.r{{border-top-color:var(--R)}}.card.c{{border-top-color:var(--C)}}.card.bad{{border-top-color:var(--bad)}}.card.e{{border-top-color:var(--E)}}
.card .big{{font:700 24px/1.15 var(--disp);margin:4px 0}}
.card .sub{{font-size:13.5px;color:var(--mute)}}
.pill{{display:inline-flex;align-items:center;border:1px solid var(--line);border-radius:999px;padding:2px 9px;font-size:12px;font-weight:700;white-space:nowrap}}
.pill.ok{{border-color:var(--ok);color:var(--ok);background:color-mix(in srgb,var(--ok) 10%,var(--bg))}}
.pill.fatal{{border-color:var(--bad);color:var(--bad);background:color-mix(in srgb,var(--bad) 10%,var(--bg))}}
.pill.confound{{border-color:var(--warn);color:var(--warn);background:color-mix(in srgb,var(--warn) 12%,var(--bg))}}
.pill.gate{{border-color:var(--C);color:var(--C);background:color-mix(in srgb,var(--C) 10%,var(--bg))}}
table{{border-collapse:collapse;width:100%;font-size:13.8px;margin:12px 0}}
th,td{{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font:600 12px/1.3 var(--body);color:var(--mute);text-transform:uppercase;letter-spacing:.03em}}
.num{{font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}}
.scroll{{overflow-x:auto}}
code{{font-family:var(--mono);font-size:.88em}}
.fig{{background:#ffffff;border:1px solid var(--line);border-radius:8px;padding:12px;margin:16px 0}}
.fig img{{display:block;width:100%;height:auto;border-radius:4px}}
.fig figcaption{{font-size:13.5px;color:#4a5568;margin-top:8px;max-width:96ch}}
.callout{{background:var(--band);border-left:4px solid var(--R);padding:12px 15px;margin:12px 0;border-radius:0 6px 6px 0}}
.alt .callout{{background:var(--bg)}}
.callout.warn{{border-left-color:var(--warn)}}
.callout.bad{{border-left-color:var(--bad)}}
.callout.ok{{border-left-color:var(--D)}}
</style>
</head>
<body>
<header class="band">
  <div class="w">
    <p class="k">Phase 0 Empirical Synthesis · Local DGX Spark (`spark-e63b`) · 0 H100-Hours Spent · {esc(now_str)}</p>
    <h1>Adaptive Compression &amp; Two-Clock Pretraining — Complete Phase 0 Report</h1>
    <p class="lead">All <b>7 preregistered Phase 0 experiments (P0.1–P0.7)</b> are complete. Below are the locked architectural gates, publication figures, and hypothesis verdicts governing Phase 1A/1B training on NAISS clusters.</p>
    <div class="cards">
      <div class="card ok">
        <span class="pill ok">LOCKED TC-H3</span>
        <div class="big">23.2× Smaller Δbpb</div>
        <div class="sub"><b>P0.4:</b> Holding only attention on <code>[15,23]</code> at <code>K=4</code> costs <code>+0.0899</code> vs <code>+2.0811</code> full-block (<code>10.6×</code> after dev recal). Per-token MLPs stay fast!</div>
      </div>
      <div class="card r">
        <span class="pill gate">LOCKED BAND</span>
        <div class="big">[15, 23] / 36L</div>
        <div class="sub"><b>P0.1 + P0.2:</b> True long-range routing &amp; induction (<code>b21 +20.8 mbpb</code> copy). Naive SWA suffers a <b>35.7× sink artifact</b> at <code>b30–b32</code>!</div>
      </div>
      <div class="card ok">
        <span class="pill ok">GO: LZ-Pre</span>
        <div class="big">11.1–19.6% Savings</div>
        <div class="sub"><b>P0.6:</b> <code>n4_c2_M512</code> lossless causal macros across Web/Swedish/PG-19/Python with <code>0.0%</code> avalanche and <code>600/600</code> prefix consistency.</div>
      </div>
      <div class="card bad">
        <span class="pill fatal">KILL TC-S1 → TC-C1</span>
        <div class="big">3.8× Cont. Lead</div>
        <div class="sub"><b>P0.7:</b> <code>C0_Cont</code> (<code>+0.368</code>) dominates frozen discrete. <code>C4_OMP_Signed</code> wins 4/5 discrete axes but fails frozen util (<code>0.21 &lt; 0.50</code>).</div>
      </div>
      <div class="card e">
        <span class="pill confound">REFINED L_E</span>
        <div class="big">70× Linear Collapse</div>
        <div class="sub"><b>P0.3:</b> Procrustes fails everywhere, but Ridge Linear collapses <code>pre→post</code> (<code>k=8: +0.0324</code>) &amp; <code>2.6T→post</code> (<code>k=18: +0.0571</code>).</div>
      </div>
      <div class="card c">
        <span class="pill {h9_pill_cls}">H9: {esc(h9_verdict)}</span>
        <div class="big">ΔR² = {max_h9_p64:+.4f}</div>
        <div class="sub"><b>P0.5:</b> 8 matched models (<code>0.48B–9B</code>), exact-tokenizer 7B <code>Olmo-3</code> vs <code>Olmo-Hybrid</code> + <code>Mamba2-2.7B</code> matrix-state readout.</div>
      </div>
    </div>
  </div>
</header>

<nav class="nav">
  <div class="w">
    <div class="lk">
      <a href="#gates">Locked Gates</a>
      <a href="#p01">P0.1 Skips &amp; Sinks</a>
      <a href="#p02">P0.2 4k SWA</a>
      <a href="#p03">P0.3 Splice</a>
      <a href="#p04">P0.4 Held Middle</a>
      <a href="#p06">P0.6 LZ-0</a>
      <a href="#p07">P0.7 Latent Zoo</a>
      <a href="#p05">P0.5 Matched &amp; H9</a>
      <a href="#ledger">Hypothesis Ledger</a>
    </div>
    <button class="tbtn" id="themeBtn" type="button">Toggle Theme</button>
  </div>
</nav>

<section class="band alt" id="gates">
  <div class="w">
    <h2>1. Locked Phase 1 Architectural &amp; Experimental Gates</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>Decision Gate</th><th>Source</th><th>Empirical Evidence</th><th>Locked Action</th></tr></thead>
        <tbody>
          <tr><td><b>Track 3B (`LZ-Pre`)</b></td><td><code>P0.6</code></td><td><code>n4_c2_M512</code>: 11.1% Web / 17.0% SV / 11.6% 32k PG-19 / 19.6% Python; 0.0% avalanche</td><td><span class="pill ok">GO</span> Include <code>LZ-Pre</code> in Phase 1A</td></tr>
          <tr><td><b>Long-Range Attention Band</b></td><td><code>P0.1–P0.2</code></td><td><code>b0–b14</code> local; <code>[15, 23]</code> carries peak routing (<code>b18</code>) &amp; induction (<code>b21</code>); <code>b30–b32</code> 35.7× sink artifact</td><td><span class="pill gate">LOCK [15, 23]</span> Relative <code>[0.42, 0.64]</code> + <code>&ge;4</code> sinks</td></tr>
          <tr><td><b>Soft Depth Staging (`L_E`)</b></td><td><code>P0.3</code></td><td>Procrustes fails (<code>+0.360..+0.585</code>); Ridge Linear drops <code>pre→post k=8</code> to <code>+0.0324</code> (&lt; native gap)</td><td><span class="pill confound">ADAPTER REQ.</span> <code>L_E &approx; 22%</code> w/ linear adapter / slow-LR</td></tr>
          <tr><td><b>Two-Clock Architecture (`TC-H3`)</b></td><td><code>P0.4</code></td><td><code>K=4</code>: <code>hold_attn_only +0.0899</code> vs <code>hold_full +2.0811</code> (23.2× zs, 10.6× dev-recal)</td><td><span class="pill ok">LOCK TC-H3</span> Chunked attn + per-token MLPs</td></tr>
          <tr><td><b>Internal Latent Bottleneck</b></td><td><code>P0.7</code></td><td><code>C0_Cont +0.368</code> vs best discrete <code>C4_OMP_Signed +1.390</code> (util <code>0.21 &lt; 0.50</code>)</td><td><span class="pill fatal">KILL TC-S1</span> Promote continuous <code>TC-C1</code> (<code>SIGReg ~ 1e-3</code>)</td></tr>
          <tr><td><b>Recurrent Matrix State (`H9`)</b></td><td><code>P0.5</code></td><td>Max <code>S_t / S_t q_t</code> gain over matched causal EMA across 5 recurrent models: <code>P64 {max_h9_p64:+.4f}</code>, <code>R4 {max_h9_r4:+.4f}</code></td><td><span class="pill {h9_pill_cls}">{esc(h9_verdict)}</span> See Section 7</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<section class="band" id="p01">
  <div class="w">
    <h2>2. P0.1 — Prelude 9B 36-Block Skips &amp; 258 Sink-Head Ablation</h2>
    <p>Evaluated on <code>72</code> multi-genre test documents (<code>73,656</code> tokens, baseline <code>0.62268 bpb</code>). Prelude 9B splits cleanly into an early anchor (<code>b0–b3</code>), gentle plateau (<code>b4–b16</code>), mid-depth attention core peaking at <code>b18</code> (<code>+0.01058</code>), and a strongly MLP-dominated late decoder (<code>b24–b35</code>, where MLPs carry <b>5.5×–34.1×</b> more load than vestigial late attention).</p>
    <div class="callout ok"><b>Sink Heads = Position-0 Anchors:</b> Mean-ablation damages the 258 sink heads <b>2.69× less</b> than matched random heads (<code>+0.0378</code> vs <code>+0.1018</code>), whereas masking only token 0 (<code>&lt;eos&gt;</code>) damages them <b>5.45× more</b> (<code>+0.0559</code> vs <code>+0.0103</code>), matching zeroing the full head!</div>
    {fig_block("fig1", "Figure 1 (P0.1): Left — 36-layer full/MLP/attention skip Δbpb (log scale) with logit-lens trajectory (right axis). Right — 258 sink heads vs. 3 matched random draws across zero, mean, and mask-pos-0 ablations.")}
  </div>
</section>

<section class="band alt" id="p02">
  <div class="w">
    <h2>3. P0.2 — 4k Sliding-Window Scan &amp; The 35.7× Late Sink Artifact</h2>
    <p>Evaluated across all 36 layers on <code>48</code> full-4096-token documents (baseline <code>all=0.63918</code>, <code>copy_long=0.13542</code>; 4D SWA causality unit test exact to <code>0.0</code>).</p>
    <div class="callout bad"><b>Major Methodological Catch:</b> Dropping prefix sinks (<code>W128_pure</code>) causes a massive <b>26.8×–35.7× false spike</b> at late layers <code>b30–b32</code> (<code>+0.0232 / +0.0318</code> vs <code>+0.00065 / +0.00092</code> with 4 sinks retained). Retaining <code>4</code> prefix sink slots reveals the true 9-block long-range routing &amp; induction band <b><code>[15, 23]</code></b>, spotlighting <b><code>b21</code></b> as Prelude 9B's primary induction engine (<code>+0.0208 bpb</code> on long-range copy alone).</div>
    {fig_block("fig2", "Figure 2 (P0.2): Left — Naive pure SWA (red) suffers a 35.7× late sink artifact at b30–b32; retaining 4 prefix sinks (blue) isolates true long-range attention in [15, 23]. Right — Long-range copy (>128 tok) Δbpb under W128_sinks4 spotlights b15 onset and b21 induction engine.")}
  </div>
</section>

<section class="band" id="p03">
  <div class="w">
    <h2>4. P0.3 — Cross-Checkpoint Splicing (Anisotropic Linear Drift)</h2>
    <p>Splicing <code>pre-anneal</code> and <code>stable_2.6T</code> (1.4T tokens earlier) into <code>post-anneal</code> across cuts <code>k ∈ {{4,8,12,16,18,24,27,30}}</code> (self-stitch control exact: <code>0.00000</code>). Orthogonal Procrustes fails everywhere (<code>+0.360..+0.585</code>), proving training drift is <b>anisotropic</b> rather than a rigid rotation (SPACE Prop. 4). Unconstrained Ridge Linear collapses <code>pre→post</code> at <code>k=8</code> to <code>+0.0324 bpb</code> (5.7× reduction, smaller than the <code>+0.0375</code> native decay gap!), <code>2.6T→post</code> at <code>k=18</code> by <b>70×</b> (<code>+4.002 → +0.0571</code>), and reverse <code>post→pre</code> at <code>k=18</code> to <b><code>+0.0041 bpb</code></b>.</p>
    {fig_block("fig3", "Figure 3 (P0.3): Left — pre-anneal → post-anneal splice cuts showing Procrustes failure vs. Ridge Linear minimum at k=8 (+0.0324 bpb). Right — 1.4T-token gap (stable_2.6T → post-anneal) showing 70× Ridge Linear collapse at k=18 and near-zero reverse splice (+0.0041).")}
  </div>
</section>

<section class="band alt" id="p04">
  <div class="w">
    <h2>5. P0.4 — Held Middle on Locked `[15, 23]` (Locking `TC-H3`)</h2>
    <p>Directly tests the core architectural correction of the Two-Clock blueprint: holding full Transformer blocks vs. holding <b>only attention outputs</b> across chunk stride <code>K ∈ {{2, 4, 8, 16}}</code> while keeping per-token MLPs running every token.</p>
    <div class="callout ok"><b>Decisive Verdict — <code>TC-H3 = chunk4_attn_plus_pertoken_mlps</code>:</b> Holding only attention cuts <code>K=4</code> zero-shot damage <b>23.2×</b> (<code>+0.0899</code> vs <code>+2.0811 bpb</code>) and dev-recalibrated damage <b>10.6×</b> (<code>+0.0901</code> vs <code>+0.9566 bpb</code>). On late control <code>[24, 32]</code>, holding attention costs just <code>+0.0422 bpb</code> (35.4× below full-block).</div>
    {fig_block("fig4", "Figure 4 (P0.4): Left — Zero-shot Δbpb across K=2..16 on locked [15, 23] comparing full-block hold vs. attention-only hold. Right — K=4 comparison across primary (zero-shot & dev-recalibrated), nominal [13,21], and late control [24,32] bands.")}
  </div>
</section>

<section class="band" id="p06">
  <div class="w">
    <h2>6. P0.6 (`LZ-0`) Causal Local-Dictionary Audit — VERDICT: `GO`</h2>
    <p>Strictly causal LRU macro compressor tested across 4 corpora and 4 parameterizations. Passed <code>75/75</code> lossless roundtrips, <code>600/600</code> prefix-consistency checks, and <code>75/75</code> future-mutation causality checks with zero failures. Best config <code>n4_c2_M512</code> saves <b>11.1%–19.6%</b> tokens with <b>0.0% avalanche</b> (<code>p95 far flips &le; 0.30%</code>).</p>
    {fig_block("fig5", "Figure 5 (P0.6): Left — Lossless token savings (%) across 4 corpora and 4 LRU configs (all 4 clear preregistered GO floors). Right — Perturbation far-boundary flip rates and copy-5 overlap for winning config n4_c2_M512.")}
  </div>
</section>

<section class="band alt" id="p07">
  <div class="w">
    <h2>7. P0.7 — Internal Latent-Compressor Zoo (`b_lo = 15`, 8 Models × 4 Axes)</h2>
    <p>Evaluated 8 internal <code>K=4</code> latent compressors (<code>16384 → 1024</code>) inserted into frozen Prelude 9B at locked <code>b_lo = 15</code> across NTT + SNCM's 4 axes (reconstruction, noise robustness/health, population RSA/dynamics, and downstream Prelude 9B <code>Δbpb</code>).</p>
    <div class="callout bad"><b>Preregistered Gate Execution — <code>KILL TC-S1</code> (Option C-ii):</b> Continuous <code>C0_Cont</code> (<code>+0.368 bpb</code>) outperforms all frozen discrete bottlenecks by <b>3.8×–6.4×</b>. Among discrete models, <code>C4_OMP_Signed</code> validates SNCM physics (<code>0.00%</code> neg weights vs <code>57.84%</code> unsigned, <code>MaxCos 0.600</code> vs <code>0.885</code>, <code>2.2×</code> lower flips than VQ, top <code>Pop RSA 0.371</code>, best discrete <code>+1.390</code>), yet fails frozen utilization (<code>0.21 &lt; 0.50</code>). Phase 1B promotes continuous <b>Option C-i (`TC-C1`)</b> with gentler <code>SIGReg ~ 1e-3</code>.</div>
    <div class="scroll">
      <table>
        <thead><tr><th>Compressor</th><th>Bits/Chunk (Comp×)</th><th>Rel-MSE</th><th>Stab@0.1σ</th><th>Util / NegWt / MaxCos</th><th>Pop RSA / Next-R²</th><th>Prelude Δbpb (95% CI)</th><th>Copy&gt;128 Δbpb</th></tr></thead>
        <tbody>{''.join(p07_rows)}</tbody>
      </table>
    </div>
    {fig_block("fig6", "Figure 6 (P0.7): Left — Axis 1 Rel-MSE vs. Axis 4 Prelude 9B Δbpb showing continuous 3.8×–6.4× advantage and H14 dissociation (RFSQ vs VQ). Right — Discrete bottleneck SNCM health & geometry dashboard showing OMP Signed winning 4/5 criteria while missing the 50% frozen utilization gate.")}
  </div>
</section>

<section class="band" id="p05">
  <div class="w">
    <h2>8. P0.5 — Matched Recurrent / Hybrid / Dense Probes &amp; `H9` Matrix-State Readout</h2>
    <p>Cross-architecture comparison of <b>8 models (0.48B–9B)</b> — including the exact-tokenizer 7B same-lab pair <code>Olmo-3-1025-7B</code> (3:1 SWA+Full) vs <code>Olmo-Hybrid-7B</code> (3:1 GDN+Full) and pure SSM <code>Mamba2-2.7B</code> — on identical pinned UTF-8 multi-genre splits.</p>
    <div class="callout warn"><b>Three Key P0.5 Discoveries:</b> (1) <b>Unanimous <code>H9</code> Falsification (45/45 <code>P64</code> pairs):</b> Although recurrent matrix states <code>S_t</code> standalone strongly beat <code>z_t</code> alone (confirming slow context memory), simple causal EMA <code>m_t</code> beats BOTH <code>[z_t; S_t]</code> and <code>[z_t; S_t q_t]</code> at every depth &amp; horizon (max gain <code>{max_h9_p64:+.4f}</code> P64 / <code>{max_h9_r4:+.4f}</code> R4) — so <code>TC-H3</code> needs no complex GDN state injection! (2) <b>Exact-Tokenizer 7B Matchup:</b> <code>Olmo-Hybrid-7B</code> (3:1 GDN+Full) beats <code>Olmo-3-7B</code> (3:1 SWA+Full) overall (<code>0.7532</code> vs <code>0.7681</code>, <code>-0.062</code> on Swedish) while tying on long-range copy (<code>0.3136</code> vs <code>0.3121</code>). (3) <b>Pure-SSM Copy Deficit:</b> <code>Mamba2-2.7B</code> (zero attention) scores strong overall (<code>0.7475</code>) yet lags on long-range copy (<code>0.3359</code> vs <code>0.3136</code> on 1.7B dense), proving mid-depth full attention is indispensable.</div>
    <h3>Suite A: Tokenizer-Invariant `X-c` Copy Stratification (Exact UTF-8 bpb)</h3>
    <div class="scroll">
      <table>
        <thead><tr><th>Model</th><th>Family</th><th>All bpb</th><th>Copy Long (&gt;512B)</th><th>Copy Short (&le;512B)</th><th>Non-Copy</th><th>en_parl</th><th>sv_parl</th><th>web25</th></tr></thead>
        <tbody>{''.join(p05_suite_a_rows)}</tbody>
      </table>
    </div>
    <h3>Suite C (`H9`): Matched Matrix-State `S_t` &amp; Active Readout `S_t q_t` vs. Causal EMA `m_t` (`k = 8`)</h3>
    <div class="scroll">
      <table>
        <thead><tr><th>Model</th><th>Layer (r)</th><th>Raw S_t dim</th><th>P64 R²(z)</th><th>P64 R²([z;m])</th><th>P64 R²([z;S]) (Δ vs EMA)</th><th>P64 R²([z;Sq]) (Δ vs EMA)</th><th>R4 S-EMA</th><th>R4 Sq-EMA</th></tr></thead>
        <tbody>{''.join(p05_suite_c_rows)}</tbody>
      </table>
    </div>
    {fig_block("fig7", "Figure 7 (P0.5): Left — Exact UTF-8 all-token vs. copy-long (>512B) bpb across all 8 matched architectures. Right — H9 test comparing mid-depth look-ahead R² (k=8, matched P64) of z_t, causal EMA m_t, recurrent matrix state S_t, and active readout S_t q_t.")}
  </div>
</section>

<section class="band alt" id="ledger">
  <div class="w">
    <h2>9. Complete Phase 0 Hypothesis Ledger</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>ID</th><th>Hypothesis</th><th>Source</th><th>Verdict</th><th>Empirical Summary</th></tr></thead>
        <tbody>
          <tr><td><b>H1</b></td><td>Early depth local; long-range routing mid-depth</td><td>P0.1, P0.2</td><td><span class="pill ok">SUPPORTED</span></td><td><code>b0–b14</code> local (&le;128); locked band <code>[15, 23]</code> (<code>b18</code> peak, <code>b21</code> induction <code>+20.8 mbpb</code>)</td></tr>
          <tr><td><b>H2</b></td><td>Sink heads act as pos-0 biases, not content routers</td><td>P0.1, P0.2</td><td><span class="pill ok">SUPPORTED</span></td><td>Mean-ablation 2.69× smaller than random; <code>mask_pos0</code> 5.45× larger; 35.7× late SWA sink artifact</td></tr>
          <tr><td><b>H3</b></td><td>Early blocks stabilize across training up to Procrustes</td><td>P0.3</td><td><span class="pill confound">REFINED</span></td><td>Procrustes fails everywhere; Ridge Linear collapses <code>pre→post k=8</code> to <code>+0.0324</code> &amp; <code>2.6T→post k=18</code> 70× to <code>+0.0571</code></td></tr>
          <tr><td><b>H4</b></td><td>Slow-clock middle must hold only attention, keeping MLPs fast</td><td>P0.4</td><td><span class="pill ok">SUPPORTED</span></td><td><code>hold_attn_only</code> cuts <code>K=4</code> damage <b>23.2×</b> zero-shot &amp; <b>10.6×</b> recalibrated</td></tr>
          <tr><td><b>H9</b></td><td>Recurrent matrix state <code>S_t / S_t q_t</code> predicts future beyond EMA</td><td>P0.5</td><td><span class="pill {h9_pill_cls}">{esc(h9_verdict)}</span></td><td>Max ΔR² over matched EMA across 5 recurrent models: <code>P64 {max_h9_p64:+.4f}</code> / <code>R4 {max_h9_r4:+.4f}</code></td></tr>
          <tr><td><b>H11</b></td><td>Causal LRU macros compress without avalanche</td><td>P0.6</td><td><span class="pill ok">GO</span></td><td><code>n4_c2_M512</code>: 11.1–19.6% savings, 0.0% avalanche, 600/600 prefix-consistent</td></tr>
          <tr><td><b>H12</b></td><td>Continuous internal compression beats frozen discrete</td><td>P0.7</td><td><span class="pill ok">SUPPORTED</span></td><td><code>C0_Cont +0.368</code> beats all frozen discrete 3.8×–6.4×</td></tr>
          <tr><td><b>H13</b></td><td>Signed OMP + coherence cap fixes sign flips &amp; neg weights</td><td>P0.7</td><td><span class="pill fatal">KILL TC-S1</span></td><td>Physics verified (0.0% neg wt, MaxCos 0.60, flip 0.024, RSA 0.371), but frozen util <code>0.21 &lt; 0.50</code></td></tr>
          <tr><td><b>H14</b></td><td>Recon MSE dissociates from downstream LM utility</td><td>P0.7</td><td><span class="pill ok">SUPPORTED</span></td><td><code>C2_RFSQ</code> beats <code>C3_VQ</code> on MSE (0.288 vs 0.296) yet loses by <code>+0.45 bpb</code> downstream</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<script>
const btn = document.getElementById('themeBtn');
btn.addEventListener('click', () => {{
  const cur = document.documentElement.getAttribute('data-theme');
  document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
}});
</script>
</body>
</html>
"""
    html_path = REP_DIR / "PHASE0_REPORT.html"
    html_path.write_text(html_doc)
    print(f"  [html] wrote {html_path} ({html_path.stat().st_size / 1024:.1f} KB)", flush=True)


def main():
    p01 = load_json("p01_block_sink_skip_post-anneal.json")
    p02 = load_json("p02_sliding_window_post-anneal.json")
    p03 = load_json("p03_checkpoint_splice_prelude9b.json")
    p04 = load_json("p04_held_middle_post-anneal.json")
    p05 = load_json("p05_matched_recurrent.json")
    p06 = load_json("p06_lz0_audit.json")
    p07 = load_json("p07_latent_zoo_post-anneal.json")

    figs = {}
    if p01: figs["fig1"] = plot_fig1_p01(p01)
    if p02: figs["fig2"] = plot_fig2_p02(p02)
    if p03: figs["fig3"] = plot_fig3_p03(p03)
    if p04: figs["fig4"] = plot_fig4_p04(p04)
    if p06: figs["fig5"] = plot_fig5_p06(p06)
    if p07: figs["fig6"] = plot_fig6_p07(p07)
    if p05: figs["fig7"] = plot_fig7_p05(p05)

    build_reports(p01, p02, p03, p04, p05, p06, p07, figs)
    print("[Synthesis] Done!", flush=True)


if __name__ == "__main__":
    main()
