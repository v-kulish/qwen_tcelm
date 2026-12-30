"""Export to Hugging Face `Qwen3_5ForCausalLM` (weights-only, BF16 by default).

Our parameter names equal the HF names without the `model.` prefix, so conversion is a prefix plus a
config. The MTP head (if any) is written under `mtp.*`, which HF ignores on load.
swellm R4: the metadata tables (genre_emb, era_emb) are dropped. With all metadata ids 0 (their rows are fixed zeros)
the model is exactly a plain causal LM, so the export is the metadata-free model.

Usage:
  python -m tcelm.eval.export_hf --ckpt runs/<run>/checkpoints/step_XXXXXX --out exports/<name>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tcelm.config import ModelConfig, load_config

TOKENIZER = ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49")


def hf_config(mc: ModelConfig, eos_id: int = 0):
    from transformers import Qwen3_5TextConfig

    types = ["linear_attention" if t == "linear" else "full_attention" for t in mc.layer_types()]
    return Qwen3_5TextConfig(
        vocab_size=mc.vocab_size, hidden_size=mc.d_model, intermediate_size=mc.ffn_dim,
        num_hidden_layers=mc.n_layers, num_attention_heads=mc.n_heads, num_key_value_heads=mc.n_kv_heads,
        head_dim=mc.head_dim, hidden_act="silu", max_position_embeddings=max(32768, mc.max_seq_len),
        rms_norm_eps=mc.norm_eps, tie_word_embeddings=mc.tie_embeddings, attention_bias=False,
        linear_conv_kernel_dim=mc.dn_conv_kernel, linear_key_head_dim=mc.dn_head_k_dim,
        linear_value_head_dim=mc.dn_head_v_dim, linear_num_key_heads=mc.dn_num_k_heads,
        linear_num_value_heads=mc.dn_num_v_heads, layer_types=types,
        rope_parameters={"rope_type": "default", "rope_theta": mc.rope_theta,
                         "partial_rotary_factor": mc.partial_rotary_factor},
        bos_token_id=None, eos_token_id=eos_id, pad_token_id=eos_id, use_cache=True,
    )


# modules outside the HF Qwen3.5 layout: saved to tcelm_extra.safetensors next to the HF weights (HF ignores the file;
# tcelm.eval.run.load_model reads it). FORWARD_EXTRAS change the next-token forward pass, so an export holding them is
# not complete as an HF model (tcelm_export.json "hf_complete": false; benchmarks then go through our model code).
EXTRA_PREFIXES = ("mtp.", "ctx_register.", "output_bias", "stage_adapter.", "two_clock.", "tc_loop.", "tc_dyn_gate.", "lz_pre.", "gap_emb.", "gap_head.")
EXTRA_SUFFIXES = (".chunk_norm.weight", ".c_in_proj.weight", ".offset_in", ".offset_out", ".span_emb")
FORWARD_EXTRAS = ("ctx_register.", "output_bias", "stage_adapter.", "two_clock.", "tc_loop.", "tc_dyn_gate.", "lz_pre.", "gap_emb.", "gap_head.")  # changes next-token forward (hf_complete=false)


def _is_extra(k: str) -> bool:
    return k.startswith(EXTRA_PREFIXES) or k.endswith(EXTRA_SUFFIXES)


def to_hf_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if _is_extra(k):
            out[k] = v
        elif k in ("log_p0", "logit_prior_beta", "logit_prior_beta_buf") or k.startswith(("genre_emb.", "era_emb.")):
            continue
        else:
            out["model." + k] = v
    return out


def build_hf_model(mc: ModelConfig, sd: dict, dtype=torch.bfloat16, attn_impl: str = "sdpa"):
    from transformers import Qwen3_5ForCausalLM

    cfg = hf_config(mc)
    cfg._attn_implementation = attn_impl
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    hsd = {k: v for k, v in to_hf_state_dict(sd).items() if not _is_extra(k)}
    hsd["lm_head.weight"] = hsd["model.embed_tokens.weight"]
    model.load_state_dict(hsd, strict=True, assign=True)
    model.tie_weights()
    # non-persistent buffers (rotary inv_freq) were created on meta: rebuild them
    rot = model.model.rotary_emb
    inv, _ = rot.compute_default_rope_parameters(cfg, device="cpu")
    rot.inv_freq = inv
    rot.original_inv_freq = inv.clone()
    return model.to(dtype)


def export(ckpt: str | Path, out: str | Path, dtype=torch.bfloat16, extra_meta: dict | None = None) -> Path:
    ckpt, out = Path(ckpt), Path(out)
    run_dir = ckpt.parent.parent
    cfg = load_config(str(run_dir / "config.resolved.yaml"))
    sd = torch.load(ckpt / "model.pt", map_location="cpu", weights_only=True)
    return export_state_dict(cfg.model, sd, out, dtype, {"source_checkpoint": str(ckpt), **(extra_meta or {})},
                             tokenizer=cfg.data.tokenizer)


def export_state_dict(mc: ModelConfig, sd: dict, out: str | Path, dtype=torch.bfloat16,
                      meta: dict | None = None, tokenizer: str = "") -> Path:
    """tokenizer (swellm R3, data.tokenizer): copy <dir>/tokenizer.json (+ tokenizer_config.json) into the export
    instead of the SmolLM2 tokenizer. For swellm's tokenizer B that file decodes every id exactly but does not
    reproduce TokB's encoder, so text encoded by HF tools (lm-eval) differs from the training stream."""
    import shutil

    from transformers import AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_hf_model(mc, sd, dtype)
    model.save_pretrained(out, safe_serialization=True)
    if tokenizer:  # swellm R3: the stream's own tokenizer instead of SmolLM2's ("swe:<name>" or a directory)
        from tokenizers import Tokenizer

        from tcelm.tokenizer import resolve_tokenizer_dir

        tdir = resolve_tokenizer_dir(tokenizer)
        if tdir.is_file() or (tdir / "nltok.json").exists():  # Track 3C NL-Tok file or directory
            if tdir.is_file():
                shutil.copy(tdir, out / "nltok.json")
                meta = {**(meta or {}), "nltok_file": "nltok.json"}
            else:
                dst = out / "nltok"
                dst.mkdir(exist_ok=True)
                for fname in ("nltok.json", "base_tokenizer.json"):
                    if (tdir / fname).exists():
                        shutil.copy(tdir / fname, dst / fname)
                meta = {**(meta or {}), "nltok_dir": "nltok"}
        else:
            shutil.copy(tdir / "tokenizer.json", out / "tokenizer.json")
            tc = tdir / "tokenizer_config.json"
            eos = Tokenizer.from_file(str(tdir / "tokenizer.json")).id_to_token(0)
            (out / "tokenizer_config.json").write_text(tc.read_text() if tc.exists() else json.dumps(
                {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": None, "eos_token": eos,
                 "pad_token": eos, "model_max_length": mc.max_seq_len}, indent=2))
            if (tdir / "tokbm_state.json").exists():  # Bm (planner's task 2026-12-09 eve §3.6): the export carries its encoder
                import hashlib

                from tcelm.tokenizer import SweTokenizer

                SweTokenizer(tdir)  # asserts the encoder's class (TokBm), so the copied directory is known to load
                dst = out / "tokenizer_swe"
                dst.mkdir(exist_ok=True)
                tok_files = {}
                for f in sorted(tdir.iterdir()):
                    if f.is_file():
                        shutil.copy(f, dst / f.name)
                        tok_files[f.name] = hashlib.sha256((dst / f.name).read_bytes()).hexdigest()
                meta = {**(meta or {}), "tokenizer_dir": "tokenizer_swe", "tokenizer_files_sha256": tok_files}
    else:
        AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1]).save_pretrained(out)
    extras = {k: v.detach().to(dtype).contiguous() for k, v in sd.items() if _is_extra(k)}
    if extras:
        from safetensors.torch import save_file

        save_file(extras, str(out / "tcelm_extra.safetensors"))
    # H6 slow heads, Two-Clock, LZ-Pre, and NL2b gap head change forward semantics beyond HF Qwen3.5
    hf_complete = (
        not any(k.startswith(FORWARD_EXTRAS) or k.endswith(EXTRA_SUFFIXES) for k in extras)
        and not getattr(getattr(mc, "slow_heads", None), "enabled", False)
        and not getattr(getattr(mc, "two_clock", None), "enabled", False)
        and not getattr(getattr(mc, "lz_pre", None), "enabled", False)
        and not getattr(getattr(mc, "nltok_gap", None), "enabled", False)
    )
    # TCELM exports (tokenizer "") keep their exact key set; swe exports add "tokenizer"
    (out / "tcelm_export.json").write_text(json.dumps({"dtype": str(dtype), "hf_complete": hf_complete,
                                                       "extra_keys": len(extras),
                                                       **({"tokenizer": tokenizer} if tokenizer else {}),
                                                       **(meta or {})}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    a = ap.parse_args()
    p = export(a.ckpt, a.out, getattr(torch, a.dtype))
    print(f"exported to {p}")


if __name__ == "__main__":
    main()
