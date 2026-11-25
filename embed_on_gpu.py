"""Embed exported chunks on a GPU (Kaggle/Colab), for build_knowledge.py's offload commands.

  python build_knowledge.py export-missing missing.jsonl            # locally, not during a build
  # in the notebook:  !python embed_on_gpu.py /kaggle/input/.../missing.jsonl /kaggle/working/emb_out
  #   -> emb_out/missing_000.npy + missing_000_keys.json, missing_001..., PART_ROWS chunks per part
  python build_knowledge.py import-vectors emb_out                  # locally (folder of parts), then build

Vectors are computed and saved in float16 (as BAAI's own FlagEmbedding does by default): half the download,
and cosine scores move by ~1e-3, far below what changes a ranking. import-vectors widens them to float32.
Parts already written are skipped, so a rerun after an interrupted session resumes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"  # must match build_knowledge.EMBED_MODEL
PART_ROWS = 160_000  # ~120 MB of float16 per part

src = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
out.mkdir(parents=True, exist_ok=True)
with open(src, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]
model = SentenceTransformer(MODEL)  # uses CUDA automatically when available
if model.device.type == "cuda":
    model.half()
for n, s in enumerate(range(0, len(rows), PART_ROWS)):
    stem = out / f"{src.stem}_{n:03d}"
    if Path(f"{stem}_keys.json").exists():
        continue
    part = rows[s:s + PART_ROWS]
    vecs = model.encode([r["text"] for r in part], batch_size=256, normalize_embeddings=True,
                        show_progress_bar=True)
    np.save(f"{stem}.npy", vecs.astype(np.float16))
    with open(f"{stem}_keys.json", "w") as f:  # written last: its presence marks the part as done
        json.dump({"model": MODEL, "keys": [r["key"] for r in part]}, f)
    print(f"{len(part)} vectors -> {stem}.npy")
print(f"done: {len(rows)} vectors in {out}")
