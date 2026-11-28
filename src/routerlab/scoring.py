"""Score MMLU questions with a local causal LM.

Only the logits of the first answer token are computed (``logits_to_keep=1``), so a
question costs one forward pass over its prompt. The four option letters are read
from that distribution and renormalised into a 4-way probability vector.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prompts import LETTERS, build_question


@dataclass
class ScoreResult:
    probs: np.ndarray  # (n, 4) renormalised option probabilities
    letter_mass: np.ndarray  # (n,) probability mass the model put on the 4 letters
    prompt_tokens: np.ndarray  # (n,) prompt length in tokens
    seconds: float  # wall-clock GPU time for the whole split
    n_params: int


def _letter_ids(tokenizer) -> list[int]:
    ids = []
    for letter in LETTERS:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"letter {letter!r} is not a single token: {toks}")
        ids.append(toks[0])
    return ids


def score_frame(
    df: pd.DataFrame,
    model_name: str,
    batch_size: int = 16,
    device: str = "cuda",
    log_every: int = 50,
) -> ScoreResult:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    letter_ids = _letter_ids(tok)

    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": build_question(q, list(c), s)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q, c, s in zip(df["question"], df["choices"], df["subject"], strict=False)
    ]
    lengths = np.array([len(tok(t, add_special_tokens=False).input_ids) for t in texts])
    order = np.argsort(-lengths)  # longest first: fail fast on memory, tight batches

    probs = np.zeros((len(df), len(LETTERS)), dtype=np.float32)
    mass = np.zeros(len(df), dtype=np.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(order), batch_size)):
            idx = order[start : start + batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            out = model(**enc, logits_to_keep=1)
            full = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
            sel = full[:, letter_ids]
            mass[idx] = sel.sum(-1).cpu().numpy()
            probs[idx] = (sel / sel.sum(-1, keepdim=True)).cpu().numpy()
            if log_every and b % log_every == 0:
                print(f"  {model_name}: {start + len(idx)}/{len(order)}", flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    del model
    torch.cuda.empty_cache()
    return ScoreResult(probs, mass, lengths, seconds, n_params)
