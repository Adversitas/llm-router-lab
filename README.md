# routerlab: when can a small LLM answer, and when must the request go to a bigger one?

[![CI](https://github.com/Adversitas/llm-router-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Adversitas/llm-router-lab/actions/workflows/ci.yml)

An LLM platform that sends every request to its largest model pays for capability most requests do not need. A platform that always uses the smallest model loses accuracy on the hard requests. **Model routing** sits in between: answer with a cheap model when it is probably right, and escalate when it is probably wrong.

`routerlab` measures how much routing actually saves, on real data, with three open-weight models on one consumer GPU:

- **Ladder evaluated:** Qwen2.5-0.5B-Instruct → Qwen2.5-1.5B-Instruct (fp16, RTX 4060 8 GB). The code supports a 3-tier ladder with Qwen2.5-3B; in this run 3B was scored on the validation split only (64.1 %, vs 59.3 % for 1.5B), its test pass was stopped to keep the run short, so every test number below is for the two-model ladder.
- **Data:** MMLU (57 subjects, 4-option questions). Routers are fitted and their thresholds chosen on the **1,531 validation questions**; everything reported below is measured on the **14,042 test questions**, never used for tuning.
- **Policies compared:**
  1. **Always one model** (the three baselines).
  2. **Cascade on raw confidence:** run 0.5B; if its top option probability is below a threshold, run 1.5B; if that is still unsure, run 3B. Each escalation pays for every model already run.
  3. **Cascade on learned confidence:** same ladder, but the stop/escalate decision uses a logistic regression that predicts "this tier's answer is right" from the tier's probabilities (max, margin, entropy, mass on the option letters) and, at tier 2, whether the 0.5B and 1.5B answers agree.
  4. **Pre-router on the question embedding** (implemented and unit-tested, not in this run's results: only the validation embeddings were computed): a logistic regression on multilingual-e5-small embeddings predicts, *before* any LLM call, which model is needed.
  5. **Oracle:** the cheapest model that is right (an upper bound no real router reaches).
- **Operating points:** for each policy, the cheapest thresholds that keep **99 %** (and **97 %**) of the largest model's validation accuracy, chosen on out-of-fold validation predictions, then applied unchanged to the test set. Accuracy differences and savings have 95 % bootstrap intervals over test questions (2,000 resamples).
- **Cost unit:** parameters × prompt tokens (proportional to forward-pass FLOPs; the three models share one tokenizer, so this is the parameter ratio), normalised so that always-largest = 1.0. Measured GPU time per question is reported as a second view.

## Results (MMLU test, 14,042 questions, never used for tuning)

| model | test accuracy | ECE of top probability | mass on the 4 letters | GPU time / question |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 42.7 % | 0.234 | 0.87 | 13.8 ms |
| Qwen2.5-1.5B-Instruct | 58.7 % | 0.320 | 0.97 | 31.2 ms |
| Qwen2.5-3B-Instruct (validation only, 1,531 q.) | 64.1 % | | | |

Operating points chosen on validation, applied to test (cost 1.0 = always 1.5B; the 0.5B pass costs 0.32 in parameter units, 0.44 in measured GPU time):

| policy | operating point | test accuracy | Δ vs always 1.5B (95 % CI) | mean cost | saving (95 % CI) | answered by 0.5B |
|---|---|---|---|---|---|---|
| always 0.5B | - | 42.7 % | -16.0 | 0.320 | +68 % | 100 % |
| always 1.5B | - | 58.7 % | - | 1.000 | - | 0 % |
| cascade, raw max-probability | 99 % target (thr 1.00) | 58.7 % | +0.0 | 1.320 | -32.0 % | 0 % |
| cascade, raw max-probability | 97 % target (thr 0.92) | 57.6 % | -1.1 [-1.3, -0.9] | 1.155 | -15.5 % [-16.1, -14.9] | 16 % |
| cascade, learned confidence | 99 % target (thr 0.72) | 58.4 % | -0.3 [-0.4, -0.2] | 1.245 | -24.5 % [-25.0, -24.1] | 7 % |
| cascade, learned confidence | 97 % target (thr 0.60) | 57.7 % | -1.0 [-1.3, -0.8] | 1.161 | -16.1 % [-16.7, -15.5] | 16 % |
| oracle (cheapest correct model) | - | 68.3 % | +9.6 | 0.494 | +51 % | - |

What the numbers say:

- **On this ladder, a cascade does not pay.** To stay within 1 to 3 points of always-1.5B, the cascade can keep only 7 to 16 % of the questions at 0.5B, while it pays the 0.5B pass on *every* question. The result costs 16 to 25 % **more** than simply always using 1.5B, with a slightly lower accuracy. Below the 1.5B cost line, the best cascade found reaches 54.6 % (learned confidence, threshold 0.4, cost 0.94): 4 points worse than always-1.5B for a 6 % saving.
- **The learned confidence is better than the raw probability**, but not enough to change the verdict. At low cost the two are about equal (48.9 % at cost 0.63 raw vs 49.0 % at 0.67 learned); near the top it matters: at the 99 % target the learned score keeps 7 % of questions at 0.5B (58.4 %), where the raw threshold has to send everything to 1.5B. The models are badly calibrated (ECE 0.23 and 0.32), which is why a fitted correction helps.
- **The headroom is real, the signal is not.** The oracle shows that 0.5B is right on many questions 1.5B misses or does not need (68.3 % at half the cost), but neither the 0.5B's own probability nor a logistic model on it can tell which ones. When 0.5B is very sure (top probability ≥ 0.9, 20 % of questions) it is right only 69 % of the time, and 1.5B is right on 59 % overall.
- **Rule of thumb this gives:** a cascade pays only when the cheap model is much cheaper than the expensive one *and* close to it in accuracy on a large share of requests. With a 3x cost ratio and a 16-point accuracy gap, it does not. With the 3B model on top (0.5B = 0.16 of its cost, 1.5B = 0.50), the same code would test the more favourable 1.5B → 3B step; that run is the obvious next step.

Full numbers: [`results/summary.json`](results/summary.json), [`results/report.md`](results/report.md), [`results/scoring_meta.json`](results/scoring_meta.json).


## Architecture

```mermaid
flowchart LR
    Q[MMLU question] --> E5[e5-small embedding]
    E5 --> PR{Pre-router<br/>P(0.5B right), P(1.5B right)}
    PR -->|cheapest model above threshold| ANS[Answer]
    Q --> S[Qwen2.5-0.5B<br/>one forward pass,<br/>last-token logits]
    S --> C1{Confident?<br/>raw or learned score}
    C1 -->|yes| ANS
    C1 -->|no| M[Qwen2.5-1.5B]
    M --> C2{Confident?<br/>+ agreement with 0.5B}
    C2 -->|yes| ANS
    C2 -->|no| L[Qwen2.5-3B] --> ANS
    subgraph offline[Offline, once]
      SC[scoring.py: probabilities for every model x question] --> EV[evaluate.py: fit on validation,<br/>pick thresholds, report on test]
    end
```

Every question is scored once by every model (a single forward pass with `logits_to_keep=1`; the 4 option-letter probabilities are read from the first answer token). All routing policies are then simulated offline on these probabilities, which makes a full threshold sweep cost nothing and keeps the comparison exact: each policy sees the same model outputs.

## Project layout

```
src/routerlab/
  prompts.py    zero-shot MMLU prompt (answer with one letter)
  scoring.py    one forward pass per question, last-token logits only (GPU)
  embed.py      mean-pooled multilingual-e5-small embeddings (CPU is enough)
  routers.py    single model, n-tier cascade, pre-router, oracle, tier features
  metrics.py    ECE, Pareto front, area under the front, bootstrap CI
  evaluate.py   fit on validation (5-fold out-of-fold), pick thresholds, test report + plot
  cli.py        `routerlab score | evaluate | demo`
scripts/        score_all.py and embed_all.py (the exact runs behind the results)
results/        summary.json, report.md, scoring_meta.json, per-model scores (parquet)
tests/          unit tests on hand-built ladders (no model needed)
```

## How to run

```bash
pip install -e ".[models,dev]"
python -c "from datasets import load_dataset; d=load_dataset('cais/mmlu','all'); [d[s].to_parquet(f'data/mmlu_{s}.parquet') for s in ('validation','test')]"
python scripts/score_all.py          # 0.5B + 1.5B on both splits took ~11 min on an RTX 4060; 3B is slower
python scripts/embed_all.py          # e5-small embeddings, CPU
routerlab evaluate                   # writes results/summary.json and report.md (+ frontier.png if matplotlib is installed)
routerlab demo                       # synthetic example, no download (runs in CI)
pytest -q && ruff check . && ruff format --check .
```

## Limitations

- **Multiple choice only.** Confidence comes from a 4-way distribution read in one forward pass. For free-text generation the same idea needs other signals (sequence log-probability, self-consistency, a verifier), and costs include output tokens.
- **Simulated latency.** Cascades are simulated from stored scores. In a live service, escalation also adds latency (two or three sequential calls), which this cost unit does not capture; the GPU-time view only counts compute.
- **One benchmark, one model family.** Router weights are fitted on MMLU validation; on another task or another model ladder they must be refitted (the code does it in seconds once scores exist).
- **Zero-shot prompt, fp16, no batching effects across models.** Absolute accuracies depend on the prompt; the comparison between policies uses the same prompt for all.
- The cost unit ignores memory: keeping three models loaded costs more VRAM than one.

## En bref (FR)

`routerlab` mesure, sur des données réelles (MMLU, 14 042 questions de test), si le **routage entre petits et grands LLM** fait vraiment économiser : on répond avec Qwen2.5-0.5B quand il est sûr de lui, sinon on passe à Qwen2.5-1.5B (« cascade »), avec un seuil sur la probabilité brute ou sur une confiance apprise (régression logistique). Les seuils sont choisis sur la validation, puis appliqués tels quels au test, avec des intervalles de confiance bootstrap.

Résultat honnête : **sur cette échelle 0,5B → 1,5B, la cascade ne rapporte rien**. Pour rester à 1-3 points de « toujours 1,5B » (58,7 %), elle ne peut garder que 7 à 16 % des questions au petit modèle et coûte 16 à 25 % de plus. La confiance apprise fait mieux que la probabilité brute, mais pas assez. L'oracle (68,3 % pour la moitié du coût) montre que le potentiel existe, mais le signal de confiance du petit modèle ne permet pas de le capter. Le code gère déjà une échelle à trois modèles avec Qwen2.5-3B (64,1 % en validation) et un pré-routeur sur embeddings e5.

## License

MIT (code). MMLU is distributed under the MIT license by its authors (Hendrycks et al., 2021). Qwen2.5 models: Apache 2.0 (0.5B, 1.5B) and the Qwen Research license (3B), used here for evaluation only.
