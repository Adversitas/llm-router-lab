"""Question embeddings for the pre-router (no LLM call needed to route)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .prompts import build_question

E5_MODEL = "intfloat/multilingual-e5-small"


def embed_frame(
    df: pd.DataFrame, model_name: str = E5_MODEL, batch_size: int = 64, device: str = "cpu"
) -> tuple[np.ndarray, float]:
    """Mean-pooled, L2-normalised e5 embeddings of the full question text."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    texts = [
        "query: " + build_question(q, list(c), s)
        for q, c, s in zip(df["question"], df["choices"], df["subject"], strict=False)
    ]
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            enc = tok(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out[start : start + len(pooled)] = pooled.cpu().numpy()
    return out, time.perf_counter() - t0
