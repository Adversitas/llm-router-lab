"""Embed MMLU validation + test questions with multilingual-e5-small (CPU is enough)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from routerlab.embed import embed_frame  # noqa: E402

root = Path(__file__).resolve().parents[1]
meta = {}
for split in ("validation", "test"):
    df = pd.read_parquet(root / "data" / f"mmlu_{split}.parquet")
    emb, secs = embed_frame(df)
    np.save(root / "results" / f"emb_{split}.npy", emb.astype(np.float16))
    meta[split] = {"n": len(df), "seconds_cpu": round(secs, 1)}
    print(split, meta[split], flush=True)
(root / "results" / "embed_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
