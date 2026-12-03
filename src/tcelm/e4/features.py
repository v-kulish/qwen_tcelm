"""E4 features (docs/prereg/E4.md §3): per model, the contextual state s and the context-free state b(x) (E1's R6
table) at every unit position, for layers 0, 2, 4, 6, 8, 12, 16, 20, 24, 26, 28. Probes standardize their inputs, so
the E1 R1 centering is not needed: S = s, B = b, D = s - b (any common centering cancels), ST = [s ; b at layer 0] (the
token embedding), D^f is built at probe time.

  python -m tcelm.e4.features <model>    -> analysis_cache/e4/<model>/feats.npz (fp16) + done marker
Span units (discourse) store the mean over the span; pair units store both positions.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tcelm.analysis import extract as X

LAYERS = [0, 2, 4, 6, 8, 12, 16, 20, 24, 26, 28]
OUT = Path("analysis_cache/e4")
PACK = 16384  # tokens per packed forward


@torch.no_grad()
def run(model_id: str):
    t0 = time.time()
    data = pickle.load(open(OUT / "data.pkl", "rb"))
    cfg = X.load_cfg()
    model = X.load_model(cfg, model_id)
    r6 = torch.load(Path(cfg["cache_dir"]) / model_id / "r6.pt", map_location="cpu", weights_only=False)
    r6 = r6 if isinstance(r6, torch.Tensor) else r6["b"]
    out = {}
    for fam, exs in data.items():
        # unique sequences in order; unit index -> (seq id, position or span)
        seqs, refs = [], []
        for e in exs:
            sids = []
            for s in e["seqs"]:
                seqs.append(np.asarray(s, dtype=np.int64))
                sids.append(len(seqs) - 1)
            if e["kind"] == "span":
                refs.append([(sids[0], e["span"])])
            else:
                refs.append([(sids[u[0]], [u[1]]) for u in e["units"]])
        n_pos = max(len(r) for r in refs)
        S = np.zeros((len(exs), n_pos, len(LAYERS), model.cfg.d_model), dtype=np.float16)
        B = np.zeros_like(S)
        TOK = np.full((len(exs), n_pos), -1, dtype=np.int64)
        need = {}
        for i, r in enumerate(refs):
            for j, (sid, pos) in enumerate(r):
                need.setdefault(sid, []).append((i, j, pos))
        order = list(range(len(seqs)))
        s = 0
        while s < len(order):
            batch, tot = [], 0
            while s < len(order) and tot + len(seqs[order[s]]) <= PACK:
                batch.append(order[s]); tot += len(seqs[order[s]]); s += 1
            if not batch:
                batch, s = [order[s]], s + 1
            ids = torch.from_numpy(np.concatenate([seqs[b] for b in batch])).cuda()
            lens = [len(seqs[b]) for b in batch]
            cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(ids, cu, max_seqlen=max(lens), return_hidden_layers=LAYERS)
            H = torch.stack([o.hidden_layers[l] for l in LAYERS], 1).float()  # [N, L, d]
            for k, b in enumerate(batch):
                base = int(cu[k])
                for (i, j, pos) in need.get(b, []):
                    p = torch.as_tensor(pos, device="cuda") + base
                    S[i, j] = H[p].mean(0).half().cpu().numpy()
                    tk = seqs[b][pos]
                    B[i, j] = r6[torch.as_tensor(tk)][:, LAYERS].float().mean(0).half().numpy()
                    TOK[i, j] = int(tk[-1])
        y = np.asarray([e["label"] for e in exs])
        sp = np.asarray([e["split"] for e in exs])
        extra = {"label2": np.asarray([e.get("label2", "") for e in exs])} if fam == "syntax" else {}
        out[fam] = {"S": S, "B": B, "tok": TOK, "y": y, "split": sp, **extra}
        print(f"{model_id} {fam}: {len(exs)} units, {len(seqs)} sequences", flush=True)
    d = OUT / model_id
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "feats.pkl", "wb") as f:
        pickle.dump(out, f, protocol=4)
    (d / "features.done").write_text(f"{time.time() - t0:.0f} s\n")
    print(f"{model_id}: features in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    run(sys.argv[1])
