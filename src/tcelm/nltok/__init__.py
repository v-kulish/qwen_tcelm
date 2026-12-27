"""Track 3C (NL-Tok): Non-Linear / Discontinuous Tokenization (Skip-BPE & Open-Slot Codecs)."""

from .codec import (
    DiscontinuousRule,
    EncodedStream,
    NLTokenizer,
    train_nl_tokenizer,
)
from .metrics import (
    compute_ngram_bpb,
    compute_pbp_audit,
    compute_renyi_efficiency,
    evaluate_tokenizer_suite,
)

__all__ = [
    "DiscontinuousRule",
    "EncodedStream",
    "NLTokenizer",
    "train_nl_tokenizer",
    "compute_ngram_bpb",
    "compute_pbp_audit",
    "compute_renyi_efficiency",
    "evaluate_tokenizer_suite",
]
