"""Tokenizer Bm (swellm 0.2.0, swe_llm D-059) through the adapter (planner's task 2026-12-09 eve §3.2): the directory is
recognized, loads as TokBm, and a B-family directory loaded with the wrong encoder (its tokenizer.json) is refused.
A's and B's kinds are unchanged. Skipped where swe_llm 0.2.0 and the Bm tokenizers are not on the machine."""
import pytest

from tcelm.tokenizer import assert_encoder, b_family_encoder, check_stream_tokenizer, is_swe_tokenizer_dir, \
    resolve_tokenizer_dir


def _have(name):
    return (resolve_tokenizer_dir(f"swe:{name}") / "tokenizer.json").exists()


@pytest.mark.parametrize("name,kind,enc", [("Bm_128k", "Bm", ("swellm.tokb.bm", "TokBm")),
                                           ("B_128k", "B", ("swellm.tokb.encoder", "TokB")),
                                           ("A_128k", "A", None)])
def test_kinds(name, kind, enc):
    if not _have(name):
        pytest.skip(f"{name} not on this machine")
    assert is_swe_tokenizer_dir(f"swe:{name}")
    assert b_family_encoder(f"swe:{name}") == enc


def test_wrong_encoder_refused():
    if not _have("Bm_128k"):
        pytest.skip("Bm_128k not on this machine")
    from tokenizers import Tokenizer

    hf = Tokenizer.from_file(str(resolve_tokenizer_dir("swe:Bm_128k") / "tokenizer.json"))
    with pytest.raises(TypeError):
        assert_encoder("swe:Bm_128k", hf)
    assert_encoder("swe:A_128k", hf) if _have("A_128k") else None  # A's encoder is its tokenizer.json


def test_bm_loads_as_tokbm():
    if not _have("Bm_128k"):
        pytest.skip("Bm_128k not on this machine")
    try:
        from tcelm.tokenizer import get_tokenizer

        t = get_tokenizer("swe:Bm_128k")
    except ImportError:
        pytest.skip("swellm 0.2.0 not on the path")
    assert t.kind == "Bm" and type(t.inner).__name__ == "TokBm" and t.vocab_size == 128000 and not t.case_markers
    ids = t.encode(" regeringen sjukskrivningarna")
    assert t.decode(ids) == " regeringen sjukskrivningarna" and len(ids) == 3


def test_stream_tokenizer_guard(tmp_path):
    (tmp_path / "stream_meta.json").write_text('{"tokenizer": "frozen/tokenizers/Bm_128k"}')
    check_stream_tokenizer(tmp_path, "swe:Bm_128k")
    with pytest.raises(SystemExit):
        check_stream_tokenizer(tmp_path, "swe:B_128k")
    check_stream_tokenizer(tmp_path / "nonexistent", "swe:B_128k")  # TCELM streams name no tokenizer
