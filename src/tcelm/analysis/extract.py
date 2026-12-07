"""E1 inputs and hidden-state extraction (TASK_P6_E1 §6, §8.2).

- Probe sets (deterministic from e1_seed): probe_id (2,000 docs, fwe/cosmo 50/50, <= 50% 13-gram overlap with
  training), probe_ood (1,000 val_web_raw docs, same filter), probe_fmt (200 probe_id eval-half docs); first 512
  tokens of each document; document-level splits fit/eval (50/50) and probe-train/val/test (60/15/25), stratified
  by source.
- Models: BF16 HF exports loaded into our model code (the loader is checked, P3 / P6 job 0); s0_init is built from
  the config with init_seed 0, its fingerprint checked against reports/p6/pre_checks.json, and rounded to BF16 like
  an export.
- Forward: each document is its own sequence starting at position 0, no EOS before it, no packing across
  documents (varlen batches with one segment per document are equivalent: document masking and position restarts,
  D-007, T2/T3). States: residual stream at index 0 (embedding output) and 1..28 (decoder layer outputs, before the
  final norm), BF16.
- R6: b_l(w) = layer-l state of the single-token sequence [w] at position 0, for all 49,152 tokens.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch

from tcelm.data.loader import ValStream
from tcelm.utils import load_yaml, stream_dtype

N_LAYERS = 29


def load_cfg(path="configs/e1.yaml") -> dict:
    return load_yaml(path)


def rng_for(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(tag.encode())])


# ===================================================================================== probe sets
def _doc_lens(vdir: Path, name: str) -> np.ndarray:
    st = np.load(vdir / f"{name}.idx.npz")["doc_starts"]
    return np.diff(st) - 1  # without EOS


def build_probe_sets(cfg: dict) -> dict:
    """Document choice and splits (no model involved). Returns a dict of numpy arrays plus a JSON-able summary."""
    seed, vdir = cfg["e1_seed"], Path(cfg["data"]["val_dir"])
    ov = np.load(cfg["data"]["overlap"])
    omax = cfg["data"]["overlap_max"]
    ps = cfg["probe_sets"]
    L = ps["probe_id"]["tokens"]
    base = np.load(ps["probe_id"]["base"])
    summary = {"overlap_max": omax, "tokens_per_doc": L}
    src_list, doc_list = [], []
    for src in ps["probe_id"]["sources"]:
        lens, frac = _doc_lens(vdir, src), ov[f"{src}_frac"]
        base_ids = np.sort(base["doc"][base["val_set"] == src])
        keep = base_ids[frac[base_ids] <= omax]
        need = ps["probe_id"]["n_docs"] // len(ps["probe_id"]["sources"]) - len(keep)
        pool = np.setdiff1d(np.flatnonzero((lens >= L) & (frac <= omax)), base_ids)
        add = np.sort(rng_for(seed, f"probe_id/topup/{src}").choice(pool, size=need, replace=False))
        ids = np.sort(np.concatenate([keep, add]))
        summary[f"probe_id/{src}"] = {"base_docs": int(len(base_ids)), "dropped_overlap": int(len(base_ids) - len(keep)),
                                      "topped_up": int(need), "n": int(len(ids))}
        src_list += [src] * len(ids)
        doc_list += list(ids)
    pid_src, pid_doc = np.array(src_list), np.array(doc_list, dtype=np.int64)
    # splits, stratified by source
    n = len(pid_doc)
    fit_eval = np.empty(n, dtype="<U4")
    probe_split = np.empty(n, dtype="<U5")
    for src in ps["probe_id"]["sources"]:
        idx = np.flatnonzero(pid_src == src)
        p = rng_for(seed, f"split/fit_eval/{src}").permutation(idx)
        h = int(round(ps["splits"]["fit_eval"][0] * len(p)))
        fit_eval[p[:h]], fit_eval[p[h:]] = "fit", "eval"
        q = rng_for(seed, f"split/probe/{src}").permutation(idx)
        a, b, _ = ps["splits"]["probe"]
        na, nb = int(round(a * len(q))), int(round(b * len(q)))
        probe_split[q[:na]], probe_split[q[na:na + nb]], probe_split[q[na + nb:]] = "train", "val", "test"
    # probe_ood
    src = ps["probe_ood"]["sources"][0]
    lens, frac = _doc_lens(vdir, src), ov[f"{src}_frac"]
    pool = np.flatnonzero((lens >= L) & (frac <= omax))
    ood_doc = np.sort(rng_for(seed, "probe_ood").choice(pool, size=ps["probe_ood"]["n_docs"], replace=False))
    summary["probe_ood"] = {"source": src, "pool": int(len(pool)), "n": int(len(ood_doc))}
    # probe_fmt: from the probe_id eval half, balanced by source
    fmt = []
    for s in ps["probe_id"]["sources"]:
        idx = np.flatnonzero((pid_src == s) & (fit_eval == "eval"))
        fmt.append(np.sort(rng_for(seed, f"probe_fmt/{s}").choice(idx, size=ps["probe_fmt"]["n_docs"] // 2,
                                                                     replace=False)))
    fmt_idx = np.concatenate(fmt)
    # tokens (first L tokens of each document)
    def tokens(srcs, docs):
        out = np.zeros((len(docs), L), dtype=stream_dtype(vdir))  # uint16 (TCELM) or uint32 (swe 128k)
        streams = {}
        for i, (s, d) in enumerate(zip(srcs, docs)):
            vs = streams.setdefault(s, ValStream(vdir, s))
            out[i] = vs.read(int(vs.doc_starts[d]), L)
        return out
    res = {"pid_src": pid_src, "pid_doc": pid_doc, "pid_fit_eval": fit_eval, "pid_probe_split": probe_split,
           "pid_tokens": tokens(pid_src, pid_doc), "ood_doc": ood_doc,
           "ood_tokens": tokens([src] * len(ood_doc), ood_doc), "fmt_idx": fmt_idx.astype(np.int64)}
    summary["splits"] = {k: {v: int((res[a] == v).sum()) for v in np.unique(res[a])}
                         for k, a in (("fit_eval", "pid_fit_eval"), ("probe", "pid_probe_split"))}
    summary["probe_fmt"] = {"n": int(len(fmt_idx)), "from": "probe_id eval half"}
    res["summary"] = summary
    return res


def probe_sets(cfg: dict, rebuild: bool = False) -> dict:
    """Cached probe sets (analysis_cache/e1/probe_sets.npz) + a JSON record of the choice in reports/."""
    cache = Path(cfg["cache_dir"]) / "probe_sets.npz"
    if cache.exists() and not rebuild:
        d = dict(np.load(cache, allow_pickle=False))
        d["summary"] = json.loads(str(d.pop("summary_json")))
        return d
    d = build_probe_sets(cfg)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, summary_json=json.dumps(d["summary"]), **{k: v for k, v in d.items() if k != "summary"})
    rec = {"summary": d["summary"], "e1_seed": cfg["e1_seed"],
           "probe_id": [{"src": s, "doc": int(x), "fit_eval": f, "probe_split": p}
                        for s, x, f, p in zip(d["pid_src"], d["pid_doc"], d["pid_fit_eval"], d["pid_probe_split"])],
           "probe_ood": {"src": "val_web_raw", "docs": [int(x) for x in d["ood_doc"]]},
           "probe_fmt_idx": [int(x) for x in d["fmt_idx"]]}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/E1_probe_sets.json").write_text(json.dumps(rec))
    return d


# ===================================================================================== models
def resolve_export(spec: dict) -> str:
    if "export" in spec:
        return spec["export"]
    import glob

    c = sorted(glob.glob(spec["export_glob"]))
    if not c:
        raise FileNotFoundError(f"no export matches {spec['export_glob']}")
    return c[-1]


def load_model(cfg: dict, model_id: str, device="cuda"):
    """Our TCELM model for an E1 model id, in eval mode, weights as BF16 values (FP32 storage, autocast)."""
    spec = cfg["models"][model_id]
    if "init_seed" in spec:
        from tcelm.config import load_config
        from tcelm.model.model import TCELM
        from tcelm.utils import model_fingerprint

        mc = load_config(spec["config"])
        torch.manual_seed(spec["init_seed"])
        model = TCELM(mc.model, init_seed=spec["init_seed"])
        fp = model_fingerprint(model)
        pre = json.loads(Path("reports/p6/pre_checks.json").read_text()) if spec.get("check_fingerprint", True) else {}
        expect = pre["init_param_fingerprint"][str(spec["init_seed"])] if spec.get("check_fingerprint", True) else fp
        if fp != expect:
            raise RuntimeError(f"{model_id}: init fingerprint {fp} != expected {expect}")
        with torch.no_grad():  # BF16 values, as in every HF export
            for p in model.parameters():
                p.copy_(p.to(torch.bfloat16).float())
        model = model.to(device).eval()
    else:
        from tcelm.eval.run import load_model as load_export

        exp = resolve_export(spec)
        if "init_seed_check" in spec:  # an exported step-0 model: its FP32 fingerprint must be the run's init (D-035)
            meta = json.loads((Path(exp) / "tcelm_export.json").read_text())
            pre = json.loads(Path("reports/p6/pre_checks.json").read_text())
            if meta.get("init_param_fingerprint_fp32") != pre["init_param_fingerprint"][str(spec["init_seed_check"])]:
                raise RuntimeError(f"{model_id}: export fingerprint does not match the training init")
        model, _ = load_export(exp, device=device, config=spec["config"])
    from tcelm.model.model import set_compile

    set_compile(False)
    return model


@torch.no_grad()
def forward_states(model, tokens: torch.Tensor, seg_len: int | None = None, layers=range(N_LAYERS)) -> torch.Tensor:
    """tokens [B, L] (each row one document from position 0) -> states [B, L, len(layers), d] (BF16)."""
    B, L = tokens.shape
    seg_len = seg_len or L
    ids = tokens.reshape(-1).to("cuda", torch.long)
    cu = torch.arange(0, B * L + 1, seg_len, dtype=torch.int32, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(ids, cu, max_seqlen=seg_len, return_hidden_layers=list(layers))
    return torch.stack([out.hidden_layers[l].to(torch.bfloat16) for l in layers], 1).reshape(B, L, len(layers), -1)


@torch.no_grad()
def r6_table(model, vocab: int = 49152, batch: int = 8192) -> torch.Tensor:
    """b[w, l, :] = layer-l state of the one-token document [w] at position 0 (BF16, [vocab, 29, d], on CPU)."""
    out = []
    for s in range(0, vocab, batch):
        ids = torch.arange(s, min(vocab, s + batch), device="cuda")
        out.append(forward_states(model, ids[:, None], seg_len=1)[:, 0].cpu())
    return torch.cat(out)


def doc_batches(tokens: np.ndarray, idx: np.ndarray, batch_docs: int = 32):
    """Yields (doc indices, tokens tensor [b, L]) in a fixed order."""
    for s in range(0, len(idx), batch_docs):
        sel = idx[s:s + batch_docs]
        yield sel, torch.from_numpy(tokens[sel].astype(np.int64))
