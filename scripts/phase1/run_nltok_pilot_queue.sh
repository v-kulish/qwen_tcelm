#!/usr/bin/env bash
# Sequential DGX Spark queue for Track 3C Tier C-NL (110M, V=128k bilingual SV+EN pilot).
# Runs all 5 arms (B0, B1-MW, NL1-fixed, NL1-fixed+drop15, NL2b) at matched Iso-FLOP (1242 steps = 325.6M tok)
# AND matched Iso-Data (1.60 GB exact UTF-8 bytes, 20% 1-sqrt decay branch from each arm's 80% milestone),
# evaluates every final export on exact per-doc SV/EN UTF-8 BPB, free-running decode validity/lag/speed,
# gap-stratified clause BPB, and 512 controlled SV+EN syntactic minimal pairs, then prunes optimizer checkpoints.
set -euo pipefail

cd /home/dianegative/qwen_tcelm
export PYTHONPATH=src
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=".venv/bin/python"
OUT_DIR="reports/phase1_local/nltok_pilot"
REF_TOK="data/nltok_pilot_128k/tokenizers/nl1f"
mkdir -p "$OUT_DIR"

# Format: arm|tokenizer_dir|iso_milestone|iso_total
ARMS=(
  "b0|data/nltok_pilot_128k/tokenizers/b0|0|1242"
  "b1mw|data/nltok_pilot_128k/tokenizers/b1mw|870|1087"
  "nl1f|data/nltok_pilot_128k/tokenizers/nl1f|859|1074"
  "nl1f_drop15|data/nltok_pilot_128k/tokenizers/nl1f|861|1076"
  "nl2b|data/nltok_pilot_128k/tokenizers/nl2b|866|1082"
)

find_final_export() {
  local run_dir="$1"
  ls -1d "${run_dir}"/exports/final_* 2>/dev/null | sort | tail -n 1
}

for entry in "${ARMS[@]}"; do
  IFS='|' read -r arm tok_dir iso_ms iso_tot <<< "$entry"
  run_name="nltok_110m_${arm}"
  cfg="configs/train/phase1/${run_name}.yaml"
  run_dir="runs/${run_name}"

  echo "================================================================"
  echo "[$(date '+%F %T')] [Track 3C] Arm=${arm} (Iso-FLOP 1242 steps)"
  echo "================================================================"

  if [[ ! -f "${run_dir}/DONE" ]]; then
    "$PY" -m tcelm.train.trainer --config "$cfg" run.resume=auto
  else
    echo "[Track 3C] ${run_name} already DONE; skipping training."
  fi

  eval_isoflop="${OUT_DIR}/${run_name}_isoflop.json"
  if [[ ! -f "$eval_isoflop" ]]; then
    exp_dir="$(find_final_export "$run_dir")"
    echo "[$(date '+%F %T')] Evaluating Iso-FLOP export: ${exp_dir}"
    "$PY" scripts/phase1/eval_nltok_pilot.py \
      --ckpt "$exp_dir" \
      --tokenizer "$tok_dir" \
      --ref-nl1f-tokenizer "$REF_TOK" \
      --out "$eval_isoflop"
  fi

  # Short matched 20% 1-sqrt Iso-Data decay branch (1.60 GB raw UTF-8) for compressed arms
  if [[ "$iso_ms" -gt 0 ]]; then
    iso_run="${run_name}_isodata"
    iso_dir="runs/${iso_run}"
    ms_pad="$(printf '%06d' "$iso_ms")"
    ms_ckpt="${run_dir}/checkpoints/step_${ms_pad}"

    echo "----------------------------------------------------------------"
    echo "[$(date '+%F %T')] [Track 3C] Arm=${arm} Iso-Data branch (${iso_ms} -> ${iso_tot})"
    echo "----------------------------------------------------------------"

    if [[ ! -f "${iso_dir}/DONE" ]]; then
      if [[ -d "${iso_dir}/checkpoints" ]] && ls -1d "${iso_dir}"/checkpoints/step_* >/dev/null 2>&1; then
        resume_arg="run.resume=auto"
      else
        resume_arg="run.resume=${ms_ckpt}"
      fi
      "$PY" -m tcelm.train.trainer --config "$cfg" \
        "run.name=${iso_run}" \
        "run.branch_of=${run_name}@${iso_ms}" \
        "$resume_arg" \
        "train.total_steps=${iso_tot}" \
        "train.decay_start=${iso_ms}" \
        "train.ckpt_milestones=[]"
    else
      echo "[Track 3C] ${iso_run} already DONE; skipping training."
    fi

    eval_isodata="${OUT_DIR}/${run_name}_isodata.json"
    if [[ ! -f "$eval_isodata" ]]; then
      exp_dir="$(find_final_export "$iso_dir")"
      echo "[$(date '+%F %T')] Evaluating Iso-Data export: ${exp_dir}"
      "$PY" scripts/phase1/eval_nltok_pilot.py \
        --ckpt "$exp_dir" \
        --tokenizer "$tok_dir" \
        --ref-nl1f-tokenizer "$REF_TOK" \
        --out "$eval_isodata"
    fi

    # Prune heavy optimizer checkpoints after both exports & evals exist
    rm -rf "${iso_dir}/checkpoints"
  fi

  rm -rf "${run_dir}/checkpoints"
  echo "[$(date '+%F %T')] Pruned checkpoints for ${arm}; disk free: $(df -h /home/dianegative/qwen_tcelm | awk 'NR==2 {print $4}')"
done

echo "================================================================"
echo "[$(date '+%F %T')] Compiling Track 3C Tier C-NL Summary Table"
echo "================================================================"
"$PY" - << 'PY'
import json
from pathlib import Path

out_dir = Path("reports/phase1_local/nltok_pilot")
arms = ["b0", "b1mw", "nl1f", "nl1f_drop15", "nl2b"]

def load(name):
    p = out_dir / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None

summary = {"isoflop": {}, "isodata": {}}
for arm in arms:
    d_f = load(f"nltok_110m_{arm}_isoflop")
    if d_f:
        summary["isoflop"][arm] = d_f
    d_d = load(f"nltok_110m_{arm}_isodata") or (d_f if arm == "b0" else None)
    if d_d:
        summary["isodata"][arm] = d_d

(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

lines = ["# Track 3C Tier C-NL (110M, V=128k SV+EN) Pilot Summary\n"]
for regime in ("isoflop", "isodata"):
    lines.append(f"## Regime: {regime.upper()}\n")
    lines.append("| Arm | SV BPB | EN BPB | Comb BPB | Gap BPB | B/tok | Valid Gen % | Lag (tok) | Gen B/step | MP Acc % | MP Margin (bits) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        d = summary[regime].get(arm)
        if not d:
            continue
        v = d["val"]
        g = d["free_generation"]
        mp = d["minimal_pairs"]["overall"]
        lines.append(
            f"| {arm} | {v['val_sv']['total_bpb']:.5f} | {v['val_en']['total_bpb']:.5f} | "
            f"{v['combined']['total_bpb']:.5f} | {v['combined']['gap_bpb']:.5f} | "
            f"{v['combined']['bytes_per_token']:.3f} | {g.get('valid_decode_rate_pct', 0):.2f}% | "
            f"{g.get('mean_buffer_lag_tokens', 0):.3f} | {g.get('bytes_per_step', 0):.3f} | "
            f"{100*mp['acc']:.2f}% | {mp['mean_margin_bits']:+.3f} |"
        )
    lines.append("")

(out_dir / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))
PY

echo "[$(date '+%F %T')] ALL TRACK 3C TIER C-NL RUNS & EVALUATIONS COMPLETE!"
