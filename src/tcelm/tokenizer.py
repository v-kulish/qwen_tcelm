"""One tokenizer interface for TCELM and the swe_llm release tokenizers (swe integration §1.3).

  from tcelm.tokenizer import get_tokenizer
  tok = get_tokenizer("")                                   # TCELM: SmolLM2 (pinned revision), as before
  tok = get_tokenizer("/path/frozen/tokenizers/B_128k")     # swe_llm release tokenizer
  tok.encode(text) -> list[int]; tok.encode_batch(texts); tok.decode(ids); tok.vocab_size; tok.token_bytes()
  tok.hf_tokenizer()  -> a transformers PreTrainedTokenizerFast for lm-eval's HFLM whose encoding is tok.encode

Swe tokenizers (`SweTokenizer`): encoding goes through swe_llm's own offline encoder, the code that packed the streams
(`swellm.tokload.load`: tokenizer B's `TokB` for B / B-cap, swellm 0.2.0's `TokBm` for Bm (D-059 in swe_llm's log), the
case-marker wrapper for A-cap, the plain HF tokenizer.json for A), so evaluation-time encodings equal the packed training
and validation tokens. For the B family (B, B-cap, Bm) tokenizer.json decodes every id exactly but is not the encoder:
the encoder's class is asserted wherever one is loaded (`assert_encoder`). Decoding goes
through the directory's tokenizer.json (HF ByteLevel, exact for every id), with the case markers re-applied for the
cap tokenizers. swe_llm's src/ is found through $SWELLM_SRC, else ~/swe_llm/src (the repository at tag swe-data-v1;
`provenance()` records its commit).

Byte accounting (`token_bytes`): the UTF-8 bytes of every id, exact also for ids holding part of a multi-byte
character (one ByteLevel vocabulary character = one byte); special tokens (EOS, the case markers) count 0. This is the
count docval uses for swe runs (R3), and it adds up to each document's doc_nbytes.

TCELM (`get_tokenizer("")`): the SmolLM2 tokenizer exactly as the TCELM code loads it, so every TCELM path is
unchanged. Its `token_bytes(legacy=True)` keeps TCELM's historical docval rule (`convert_tokens_to_string`, which counts
a partial-UTF-8 token as 3 bytes, U+FFFD); `legacy=False` gives the exact count (see reports/swe/compat notes).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SWE_MARKERS = (34, 35)  # <|cap|>, <|allcaps|> (special layout v2)


REPO = Path(__file__).resolve().parents[2]


def swellm_root() -> Path:
    """The swe_llm repository (at tag swe-data-v1): $SWELLM_ROOT, else this repo's data/swe (a per-machine symlink:
    ~/swe_llm on the Spark, /mnt/tcelm/swe_llm on the VM; data/ is gitignored), else ~/swe_llm."""
    if os.environ.get("SWELLM_ROOT"):
        return Path(os.environ["SWELLM_ROOT"])
    if (REPO / "data" / "swe").exists():
        return (REPO / "data" / "swe").resolve()
    return Path.home() / "swe_llm"


def swellm_src() -> Path:
    return Path(os.environ.get("SWELLM_SRC") or swellm_root() / "src")


def resolve_tokenizer_dir(spec: str | os.PathLike) -> Path:
    """data.tokenizer / tcelm_export.json "tokenizer": "swe:<name>" = <swellm_root>/frozen/tokenizers/<name> (the same
    config works on the Spark and the VM); "frozen/tokenizers/<name>" (as swe_llm's stream_meta.json records it) is
    resolved against swellm_root too; anything else is a path."""
    s = str(spec)
    if s.startswith("swe:"):
        return swellm_root() / "frozen" / "tokenizers" / s[4:]
    if s.startswith("frozen/tokenizers/") and not Path(s).exists():
        return swellm_root() / s
    return Path(s)


# The B family's encoders (planner's task 2026-12-09 eve §3.2): a directory with this state file must load as this class;
# its tokenizer.json encodes differently. Bm (swellm 0.2.0) is additive: A's and B's paths are unchanged.
B_FAMILY = {"tokb_state.json": ("swellm.tokb.encoder", "TokB"), "tokbm_state.json": ("swellm.tokb.bm", "TokBm")}


def is_swe_tokenizer_dir(path: str | os.PathLike) -> bool:
    p = resolve_tokenizer_dir(path)
    return (p / "tokenizer.json").exists() and any((p / f).exists() for f in (
        "tokb_state.json", "tokbm_state.json", "case_markers.json", "swellm_meta.json"))


def b_family_encoder(path: str | os.PathLike) -> tuple[str, str] | None:
    """(module, class) of the encoder a B-family directory must load as; None for A / A-cap / TCELM."""
    p = resolve_tokenizer_dir(path)
    for f in ("tokbm_state.json", "tokb_state.json"):  # Bm first: its directory holds no tokb_state.json, but be explicit
        if (p / f).exists():
            return B_FAMILY[f]
    return None


def assert_encoder(path: str | os.PathLike, enc) -> None:
    """Raise unless `enc` is the encoder a B-family directory needs (no-op for other directories)."""
    want = b_family_encoder(path)
    if want is None:
        return
    got = (type(enc).__module__, type(enc).__name__)
    if got != want:
        raise TypeError(f"{path}: B-family tokenizer loaded as {got[0]}.{got[1]}, expected {want[0]}.{want[1]} "
                        f"(tokenizer.json is not this tokenizer's encoder)")


def exact_token_bytes(tokenizer_json: str | os.PathLike, vocab_size: int) -> np.ndarray:
    """Exact UTF-8 bytes per id from a byte-level BPE tokenizer.json; special (added) tokens and id 0 count 0."""
    j = json.loads(Path(tokenizer_json).read_text())
    if (j.get("decoder") or {}).get("type") != "ByteLevel":
        raise ValueError(f"{tokenizer_json}: not a ByteLevel tokenizer")
    out = np.zeros(vocab_size, dtype=np.int64)
    for t, i in j["model"]["vocab"].items():
        if i < vocab_size:
            out[i] = len(t)
    out[[a["id"] for a in j.get("added_tokens", []) if a["special"] and a["id"] < vocab_size] + [0]] = 0
    return out


def check_stream_tokenizer(train_dir: str | os.PathLike, spec: str) -> None:
    """Training reads token ids only, so it loads no encoder; the guard there is that the stream was packed by the
    configured tokenizer (its stream_meta.json names the directory). No-op for streams that name none (TCELM)."""
    sm = Path(train_dir) / "stream_meta.json"
    if not spec or not sm.exists():
        return
    packed = json.loads(sm.read_text()).get("tokenizer")
    if packed and resolve_tokenizer_dir(packed).resolve() != resolve_tokenizer_dir(spec).resolve():
        raise SystemExit(f"data.tokenizer {spec} is not the tokenizer that packed {train_dir} ({packed})")


class SweTokenizer:
    def __init__(self, path: str | os.PathLike, src: str | os.PathLike | None = None):
        self.spec = str(path)
        self.path = resolve_tokenizer_dir(path).resolve()
        self.src = Path(src) if src else swellm_src()
        if str(self.src) not in sys.path:
            sys.path.insert(0, str(self.src))
        from tokenizers import Tokenizer

        from swellm.tokload import load

        self.inner = load(self.path)
        assert_encoder(self.path, self.inner)
        self.hf = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.vocab_size = int(self.inner.vocab_size)
        self.kind = ("Bm" if (self.path / "tokbm_state.json").exists() else
                     "B" if (self.path / "tokb_state.json").exists() else
                     "A-cap" if (self.path / "case_markers.json").exists() else "A")
        st = self.path / ("tokbm_state.json" if self.kind == "Bm" else "tokb_state.json")
        self.case_markers = (self.kind == "A-cap" or (self.kind in ("B", "Bm") and bool(json.loads(
            st.read_text()).get("case_markers", False))))
        self.eos_id = 0
        self.special_ids = sorted({i for i, a in self.hf.get_added_tokens_decoder().items() if a.special} | {0})
        self._bytes = None

    def encode(self, text: str) -> list[int]:
        return list(self.inner.encode(text))

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [list(x) for x in self.inner.encode_batch(list(texts))]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        ids = [int(i) for i in ids]
        if skip_special_tokens:  # drop EOS and other specials, keep the case markers (they carry case, not text)
            drop = set(self.special_ids) - set(SWE_MARKERS if self.case_markers else ())
            ids = [i for i in ids if i not in drop]
        return self.inner.decode(ids)

    def token_bytes(self, legacy: bool = False) -> np.ndarray:
        if self._bytes is None:
            self._bytes = exact_token_bytes(self.path / "tokenizer.json", self.vocab_size)
        return self._bytes

    def provenance(self) -> dict:
        files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(self.path.iterdir())
                 if f.is_file() and f.suffix in (".json", ".pkl")}
        pin = self.src.parent / "SWELLM_COMMIT"  # a pinned copy of swellm's src/ (not a git checkout) names its commit
        try:
            commit = pin.read_text().split()[0] if pin.exists() else subprocess.run(
                ["git", "-C", str(self.src), "describe", "--tags", "--always", "--dirty"],
                capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001 (provenance only)
            commit = ""
        return {"tokenizer": str(self.path), "kind": self.kind, "case_markers": self.case_markers,
                "vocab_size": self.vocab_size, "files_sha256_16": files, "swellm_src": str(self.src),
                "swellm_commit": commit}

    def hf_tokenizer(self, model_max_length: int = 4096):
        return make_hf_tokenizer(self, model_max_length)


class SmolLM2Tokenizer:
    """TCELM's tokenizer, loaded exactly as before (export_hf.TOKENIZER: name and pinned revision)."""

    def __init__(self):
        from transformers import AutoTokenizer

        from tcelm.eval.export_hf import TOKENIZER

        self.tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
        self.path, self.kind, self.case_markers, self.eos_id = TOKENIZER[0], "SmolLM2", False, 0
        self.vocab_size = len(self.tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def token_bytes(self, legacy: bool = True) -> np.ndarray:
        """legacy=True: TCELM's docval rule (unchanged); legacy=False: exact ByteLevel bytes."""
        if legacy:
            out = np.array([len(self.tok.convert_tokens_to_string([t]).encode("utf-8")) for t in
                            self.tok.convert_ids_to_tokens(list(range(len(self.tok))))], dtype=np.int64)
            out[0] = 0
            return out
        from huggingface_hub import hf_hub_download

        from tcelm.eval.export_hf import TOKENIZER

        return exact_token_bytes(hf_hub_download(TOKENIZER[0], "tokenizer.json", revision=TOKENIZER[1]),
                                 self.vocab_size)

    def provenance(self) -> dict:
        from tcelm.eval.export_hf import TOKENIZER

        return {"tokenizer": TOKENIZER[0], "revision": TOKENIZER[1], "kind": "SmolLM2"}

    def hf_tokenizer(self, model_max_length: int = 4096):
        return self.tok


def get_tokenizer(spec: str | os.PathLike = ""):
    """"" -> TCELM's SmolLM2 tokenizer; a swe_llm tokenizer directory -> SweTokenizer."""
    if not spec:
        return SmolLM2Tokenizer()
    if is_swe_tokenizer_dir(spec):
        return SweTokenizer(spec)
    raise ValueError(f"{spec}: not a swe_llm tokenizer directory (tokenizer.json + tokb_state.json / "
                     f"case_markers.json / swellm_meta.json)")


def make_hf_tokenizer(swe: SweTokenizer, model_max_length: int = 4096):
    """A PreTrainedTokenizerFast built from the directory's tokenizer.json (vocabulary, specials, padding machinery)
    whose text -> ids path is the swe encoder. lm-eval's HFLM uses encode() (loglikelihood requests), __call__ (batched
    generation) and decode(); all three go through `swe`. Our tokenizers add no BOS/EOS when encoding."""
    import torch
    from transformers import BatchEncoding, PreTrainedTokenizerFast

    eos = swe.hf.id_to_token(0)

    class SweHFTokenizer(PreTrainedTokenizerFast):
        def encode(self, text, text_pair=None, add_special_tokens=True, **kw):
            if text_pair is not None:
                raise NotImplementedError("text pairs")
            return swe.encode(text)

        def __call__(self, text=None, text_pair=None, add_special_tokens=True, padding=False, truncation=False,
                     max_length=None, return_tensors=None, return_attention_mask=None, **kw):
            if text_pair is not None:
                raise NotImplementedError("text pairs")
            single = isinstance(text, str)
            ids = swe.encode_batch([text] if single else list(text))
            if truncation and max_length:
                ids = [x[-max_length:] if self.truncation_side == "left" else x[:max_length] for x in ids]
            masks = [[1] * len(x) for x in ids]
            if padding in (True, "longest", "max_length") and not single:
                L = max_length if padding == "max_length" and max_length else max(len(x) for x in ids)
                pid = self.pad_token_id
                for k, x in enumerate(ids):
                    n = L - len(x)
                    if self.padding_side == "left":
                        ids[k], masks[k] = [pid] * n + x, [0] * n + masks[k]
                    else:
                        ids[k], masks[k] = x + [pid] * n, masks[k] + [0] * n
            data = {"input_ids": ids[0] if single else ids}
            if return_attention_mask is not False:
                data["attention_mask"] = masks[0] if single else masks
            if return_tensors == "pt":
                data = {k: torch.tensor(v) for k, v in data.items()}
            return BatchEncoding(data)

        def decode(self, token_ids, skip_special_tokens=False, **kw):
            if isinstance(token_ids, torch.Tensor):
                token_ids = token_ids.tolist()
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            return swe.decode(token_ids, skip_special_tokens=skip_special_tokens)

        def batch_decode(self, sequences, skip_special_tokens=False, **kw):
            return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in sequences]

    t = SweHFTokenizer(tokenizer_file=str(swe.path / "tokenizer.json"), eos_token=eos, pad_token=eos, bos_token=None,
                       model_max_length=model_max_length, name_or_path=str(swe.path), clean_up_tokenization_spaces=False)
    return t
