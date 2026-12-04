"""N10 cross-model checkpoints (TASK_roadmap_2026-12-04 §2.4; downloads approved by the owner). Pinned revisions,
weights + config + tokenizer only, into the HF cache; one line per model in data/external/download_log.jsonl."""
import json
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

MODELS = {"HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
          "HuggingFaceTB/SmolLM2-360M": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
          "HuggingFaceTB/SmolLM2-1.7B": "effd688a12921b4cc83e3312b6feb579f70f9c71",
          "Qwen/Qwen3.5-0.8B-Base": "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
          "Qwen/Qwen3.5-2B-Base": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"}
PATTERNS = ["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE", "README.md"]

api = HfApi()
log = Path("data/external/download_log.jsonl")
for rid, rev in MODELS.items():
    t0 = time.time()
    path = snapshot_download(rid, revision=rev, allow_patterns=PATTERNS)
    info = api.model_info(rid, revision=rev)
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    rec = {"item": "n10_model", "repo": rid, "revision": rev, "license": (info.card_data or {}).get("license"),
           "path": path, "bytes": size, "seconds": round(time.time() - t0, 1), "date": time.strftime("%F %T")}
    with log.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
