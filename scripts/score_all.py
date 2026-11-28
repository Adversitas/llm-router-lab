"""Score MMLU validation + test with the three Qwen2.5 sizes (run once, on GPU).

Writes results/scores_<split>_<size>.parquet and results/scoring_meta.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from routerlab.scoring import score_frame  # noqa: E402

MODELS = {
    "0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 32),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 16),
    "3b": ("Qwen/Qwen2.5-3B-Instruct", 4),
}

root = Path(__file__).resolve().parents[1]
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
out = root / ("results_smoke" if limit else "results")
out.mkdir(exist_ok=True)
meta_path = out / "scoring_meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

for split in ("validation", "test"):
    df = pd.read_parquet(root / "data" / f"mmlu_{split}.parquet")
    if limit:
        df = df.head(limit)
    for size, (name, bs) in MODELS.items():
        target = out / f"scores_{split}_{size}.parquet"
        if target.exists() and not limit:
            print(f"skip {target.name}", flush=True)
            continue
        print(f"scoring {split} with {name}", flush=True)
        r = score_frame(df, name, batch_size=bs)
        frame = pd.DataFrame(r.probs, columns=["pA", "pB", "pC", "pD"])
        frame["letter_mass"] = r.letter_mass
        frame["prompt_tokens"] = r.prompt_tokens
        frame.to_parquet(target)
        meta[f"{split}_{size}"] = {
            "model": name,
            "n_params": r.n_params,
            "n_questions": len(df),
            "seconds": round(r.seconds, 2),
            "prompt_tokens": int(r.prompt_tokens.sum()),
            "accuracy": float((r.probs.argmax(1) == df["answer"].to_numpy()).mean()),
        }
        print(json.dumps(meta[f"{split}_{size}"]), flush=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
