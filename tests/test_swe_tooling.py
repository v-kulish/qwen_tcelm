"""swe integration §1.3-1.4: tokenizer adapter, byte accounting, byte-equivalent TE, byte-position bins, the stream's own
unigram counts, and the state analyses on 128k / 64k vocabularies with uint32 streams. TCELM defaults stay unchanged.
Tests that need the swe_llm release (~/swe_llm or $SWELLM_ROOT) skip without it."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tcelm.tokenizer import resolve_tokenizer_dir, swellm_root

ROOT = Path(__file__).resolve().parents[1]
HAVE_RELEASE = (swellm_root() / "frozen" / "tokenizers" / "B_128k" / "tokb_state.json").exists()
release = pytest.mark.skipif(not HAVE_RELEASE, reason="swe_llm release not on this machine")


# ------------------------------------------------------------------------------------------------ tokenizer adapter
@release
@pytest.mark.parametrize("name", ["A_128k", "Acap_128k", "B_64k", "Bcap_128k"])
def test_adapter_matches_packed_val_and_hf_wrapper(name):
    import pyarrow.parquet as pq

    from tcelm.data.loader import ValStream
    from tcelm.eval.run import load_tokenizer, token_bytes

    vdir = swellm_root() / "frozen" / "eval" / name
    vs = ValStream(vdir, "val")
    assert vs.dtype == np.dtype(np.uint16 if name.endswith("64k") else np.uint32)
    tok = load_tokenizer(f"swe:{name}")  # docval's loader -> the adapter
    hf = tok.hf_tokenizer()
    tb = token_bytes(f"swe:{name}", tok)
    texts = pq.read_table(vdir / "val.texts.parquet", columns=["text"]).column("text").to_pylist()[:40]
    ends = np.append(vs.doc_starts[1:], vs.n_tokens)
    for d, t in enumerate(texts):
        packed = vs.read(int(vs.doc_starts[d]), int(ends[d] - vs.doc_starts[d])).astype(np.int64).tolist()
        assert tok.encode(t) + [0] == packed
        assert hf.encode(t, add_special_tokens=False) == packed[:-1]
        assert int(tb[packed].sum()) == int(vs.doc_nbytes[d])
        assert hf.decode(packed[:-1]) == t
    # batched, padded call (lm-eval's generation path), both padding sides, and left truncation
    for side in ("left", "right"):
        hf.padding_side = side
        enc = hf(texts[:4], padding="longest", return_tensors="pt")
        for k in range(4):
            assert enc["input_ids"][k][enc["attention_mask"][k].bool()].tolist() == tok.encode(texts[k])
    hf.truncation_side = "left"
    assert hf([texts[0]], truncation=True, max_length=7)["input_ids"][0] == tok.encode(texts[0])[-7:]
    assert tb[0] == 0 and (not tok.case_markers or tb[34] == tb[35] == 0)


@release
def test_case_markers_survive_skip_special_tokens():
    from tcelm.tokenizer import get_tokenizer

    tok = get_tokenizer("swe:Acap_128k")
    ids = tok.encode("Hej Sverige, SVT och NATO.") + [0]
    assert tok.decode(ids, skip_special_tokens=True) == "Hej Sverige, SVT och NATO."
    assert tok.decode(ids).endswith("<|endoftext|>")


def test_resolve_tokenizer_dir():
    assert resolve_tokenizer_dir("swe:B_128k") == swellm_root() / "frozen" / "tokenizers" / "B_128k"
    assert resolve_tokenizer_dir("/x/y") == Path("/x/y")


@pytest.mark.skipif(not (Path.home() / ".cache/huggingface").exists(), reason="no HF cache")
def test_tcelm_default_tokenizer_bytes_unchanged():
    """get_tokenizer('') reproduces TCELM's docval byte table exactly (legacy rule), so TCELM numbers do not move."""
    from transformers import AutoTokenizer

    from tcelm.eval.export_hf import TOKENIZER
    from tcelm.tokenizer import get_tokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    old = np.array([len(tok.convert_tokens_to_string([t]).encode("utf-8")) for t in
                    tok.convert_ids_to_tokens(list(range(len(tok))))], dtype=np.int64)
    old[0] = 0
    new = get_tokenizer("")
    assert np.array_equal(new.token_bytes(legacy=True), old)
    exact = new.token_bytes(legacy=False)
    assert exact.shape == old.shape and (exact <= old).all()  # the legacy rule only over-counts (U+FFFD = 3 bytes)


# ------------------------------------------------------------------------------------------------ byte-equivalent TE
def _stream(d: Path, lens, nbytes):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "doc_index.npy", np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64))
    np.savez(d / "doc_meta.npz", n_bytes=np.asarray(nbytes, np.int64))
    (d.parent / "manifest.json").write_text(json.dumps({"train": {"n_tokens": int(np.sum(lens))}}))
    return d


def test_stream_bytes_and_parity(tmp_path):
    from tcelm.analysis.te_bytes import StreamBytes

    nb = [400, 1000, 250]
    a = StreamBytes(_stream(tmp_path / "A" / "train", [100, 250, 50], nb))   # 4.0 / 4.0 / 5.0 bytes per token
    b = StreamBytes(_stream(tmp_path / "B" / "train", [125, 250, 125], nb))  # same documents, more tokens
    assert a.bytes_at([0, 100, 225, 400]).tolist() == [0, 400, 900, 1650]
    assert b.bytes_at([125, 375, 500]).tolist() == [400, 1400, 1650]          # document boundaries: equal bytes


def test_te_bytes_known_shift():
    """Reference bpb = f(log bytes); an arm that reaches each bpb with 1/1.25 of the bytes has TE_bytes = 1.25."""
    from tcelm.analysis.te_bytes import loo_band, te_bytes

    xs = np.geomspace(1e9, 1e10, 9)
    f = lambda b: 3.0 - 0.4 * np.log(b / 1e9)  # noqa: E731
    ref = [(xs, f(xs) + e) for e in (-0.001, 0.0, 0.001)]
    arm_b = np.geomspace(1.5e9, 7e9, 5)
    rows = te_bytes(ref, arm_b, f(arm_b * 1.25))
    assert all(abs(r["te_bytes"] - 1.25) < 1e-9 for r in rows)
    assert len(loo_band(ref)) == 3


# ------------------------------------------------------------------------------------------------ byte-position bins
def test_byte_offsets_and_bins():
    from tcelm.analysis.doc_bpb import BYTE_BINS, bin_labels, byte_offsets

    tb = np.array([0, 1, 2, 3, 200])
    assert byte_offsets(np.array([1, 2, 3, 4, 2, 0]), tb).tolist() == [0, 1, 3, 6, 206, 208]
    assert bin_labels(BYTE_BINS) == ["[0, 128)", "[128, 512)", "[512, 2048)", "[2048, end)"]


# ------------------------------------------------------------------------------------------------ vocabulary statistics
def test_counts_path(tmp_path):
    from tcelm.analysis.vocab import TCELM_COUNTS, counts_path

    assert counts_path(ROOT / "data" / "train") == Path(TCELM_COUNTS)  # TCELM stream: unchanged
    np.savez(tmp_path / "unigram_counts.npz", all=np.ones(5))
    assert counts_path(tmp_path, "swe:B_128k") == tmp_path / "unigram_counts.npz"
    with pytest.raises(FileNotFoundError):
        counts_path(tmp_path / "none", "swe:B_128k")  # never a silent fall back to SmolLM2 counts


# ------------------------------------------------------------------------------------------------ state analyses
TINY = dict(d_model=256, ffn_dim=512, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=64, dn_num_k_heads=2,
            dn_num_v_heads=2, dn_head_k_dim=64, dn_head_v_dim=64)


@pytest.mark.gpu
@pytest.mark.parametrize("vocab,dtype", [(128000, "uint32"), (64000, "uint16")])
def test_state_analyses_large_vocab(tmp_path, vocab, dtype):
    """N7 / X2 (states, running means, ridge dynamics), X4 (exact DeltaNet retention) and X5 (influence by distance) on a
    model with a 128k / 64k vocabulary, reading a uint32 / uint16 val stream: ids above 65,535 survive, all finite."""
    from tcelm.analysis import extract as X
    from tcelm.analysis import jacobians as J
    from tcelm.analysis import retention as R
    from tcelm.analysis import two_timescale as N7
    from tcelm.config import ModelConfig
    from tcelm.data.loader import ValStream
    from tcelm.model.model import TCELM

    L, nd = 128, 6
    vdir = tmp_path / "val"
    vdir.mkdir()
    rng = np.random.default_rng(0)
    toks = rng.integers(1, vocab, size=nd * L).astype(dtype)
    toks[L - 1::L] = 0
    if vocab > 65536:
        toks[5] = vocab - 1
    toks.tofile(vdir / "val.bin")
    np.savez(vdir / "val.idx.npz", doc_starts=np.arange(0, nd * L + 1, L), doc_nbytes=np.full(nd, 4 * L))
    (vdir / "stream_meta.json").write_text(json.dumps({"dtype": dtype, "vocab_size": vocab}))
    vs = ValStream(vdir, "val")
    from tcelm.utils import stream_dtype

    arr = np.zeros((nd, L), dtype=stream_dtype(vdir))  # extract.build_probe_sets' token array
    for i in range(nd):
        arr[i] = vs.read(int(vs.doc_starts[i]), L)
    assert int(arr.max()) == int(toks.max()) and (vocab < 65536 or int(arr.max()) == vocab - 1)
    mc = ModelConfig(**{**ModelConfig().__dict__, **TINY, "vocab_size": vocab})
    model = TCELM(mc, init_seed=0).cuda().eval()
    tokens = torch.from_numpy(arr.astype(np.int64))
    with torch.no_grad():
        S = X.forward_states(model, tokens, layers=range(mc.n_layers + 1))  # [docs, L, layers, d]
    assert S.shape == (nd, L, mc.n_layers + 1, mc.d_model) and torch.isfinite(S.float()).all()
    # N7 / X2: running mean, ridge fit and eigenvalue populations on the states (vocabulary-free algebra)
    z = S[:, :, 2].float().cpu()
    m = N7.running_mean(z, 0.9)
    x, y = N7.pairs(z[:4], z[:4], 1)
    xv, yv = N7.pairs(z[4:], z[4:], 1)
    B, r2v = N7.ridge(x, y, xv, yv)
    pops = N7.eig_pops(B)
    assert torch.isfinite(m).all() and np.isfinite(r2v) and pops["n_real_slow"] + pops["n_complex"] == mc.d_model
    # X4: exact gates captured from the model's own DeltaNet calls, then the retention recurrence
    with R.capture_gates(model) as store, torch.no_grad():
        X.forward_states(model, tokens[:2], layers=[0])
    li, q, k, v, g, beta, cu = store[0]
    kk = R.normalize_keys(k.reshape(2, L, *k.shape[-2:]))
    curves = R.retention_curves(kk, g.reshape(2, L, -1).float().exp(), beta.reshape(2, L, -1).float(), [16], L)
    assert torch.isfinite(curves[16][0]).all()
    # X5: influence by distance from the embedding output
    fn = J.model_fn(model, tokens[0].cuda(), layers=[mc.n_layers])
    e0 = model.embed_tokens(tokens[0].cuda()).float().detach()
    res = J.influence_from_fn(fn, e0, targets=[L - 1], distances=[0, 1, 4, 16], R=2, layers=[mc.n_layers])
    assert np.isfinite(res[mc.n_layers]).all() and res[mc.n_layers][0, 0] > 0


def test_write_per_item_records(tmp_path):
    """Per-item benchmark records (swe prereg amendment 2): one line per item, choice log-likelihoods in order, the gold
    index and lm-eval's per-item metrics; lm-eval's (ll, is_greedy) tuples and bare floats both read."""
    import gzip

    from tcelm.eval.run import write_per_item

    out = {"samples": {
        "swe_swerec": [{"doc_id": 0, "doc": {"id": "r0", "key": "k0", "gold": 2}, "target": 2,
                        "filtered_resps": [(-3.5, False), (-2.0, True), (-1.25, False)],
                        "metrics": ["acc", "acc_norm"], "acc": 1.0, "acc_norm": 0.0}],
        "swe_winogrande": [{"doc_id": 3, "doc": {"id": "w3", "gold": 1}, "target": "x",
                            "filtered_resps": [-7.0, -6.5], "metrics": ["acc"], "acc": 1.0}]}}
    r = write_per_item(str(tmp_path / "p.jsonl.gz"), out)
    rows = [json.loads(l) for l in gzip.open(r["path"], "rt", encoding="utf-8")]
    assert r["items"] == 2 and [x["task"] for x in rows] == ["swe_swerec", "swe_winogrande"]
    assert rows[0] == {"task": "swe_swerec", "doc_id": 0, "id": "r0", "key": "k0", "gold": 2,
                       "ll": [-3.5, -2.0, -1.25], "acc": 1.0, "acc_norm": 0.0}
    assert rows[1]["ll"] == [-7.0, -6.5] and rows[1]["gold"] == 1 and "acc_norm" not in rows[1]
    assert write_per_item(str(tmp_path / "e.jsonl.gz"), {"results": {}})["items"] == 0
