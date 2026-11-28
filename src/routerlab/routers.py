"""Routing policies over a ladder of models, from cheapest to most capable.

Every policy returns a :class:`Routing`: which model answered each question and what
it cost. Two families are compared:

* **Cascades** run the cheap model first and escalate when a confidence signal is
  low. Escalating costs the cheap call *plus* the larger call.
* **Pre-routers** look only at the question (an embedding) and send it straight to
  one model. They never pay twice, but they cannot see the model's own doubt.

Costs are relative units (e.g. parameter count x prompt tokens, normalised so that
the largest model costs 1.0 per question).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import entropy, margin, max_prob


@dataclass
class Routing:
    choice: np.ndarray  # (n,) index of the model whose answer is kept
    cost: np.ndarray  # (n,) cost paid for the question
    pred: np.ndarray  # (n,) predicted option index

    def accuracy(self, y: np.ndarray) -> float:
        return float((self.pred == y).mean())

    def mean_cost(self) -> float:
        return float(self.cost.mean())

    def share(self, k: int) -> np.ndarray:
        return np.bincount(self.choice, minlength=k) / len(self.choice)


def single(probs: list[np.ndarray], costs: list[float], m: int) -> Routing:
    n = len(probs[m])
    return Routing(
        choice=np.full(n, m), cost=np.full(n, costs[m], dtype=float), pred=probs[m].argmax(1)
    )


def cascade(
    probs: list[np.ndarray],
    costs: list[float],
    scores: list[np.ndarray],
    thresholds: list[float],
) -> Routing:
    """Generic cascade: stop at tier ``k`` when ``scores[k] >= thresholds[k]``.

    ``scores[k]`` is a per-question confidence that the tier-k answer is right (the raw
    max probability, or a learned estimate). The last tier always answers, so
    ``len(thresholds) == len(probs) - 1``.
    """
    k_models = len(probs)
    if len(thresholds) != k_models - 1 or len(scores) < k_models - 1:
        raise ValueError("need one threshold and one score per non-final tier")
    n = len(probs[0])
    choice = np.full(n, k_models - 1)
    cost = np.zeros(n, dtype=float)
    open_ = np.ones(n, dtype=bool)
    for k in range(k_models):
        cost[open_] += costs[k]
        if k == k_models - 1:
            break
        stop = open_ & (scores[k] >= thresholds[k])
        choice[stop] = k
        open_ &= ~stop
    pred = np.stack([p.argmax(1) for p in probs], axis=1)[np.arange(n), choice]
    return Routing(choice=choice, cost=cost, pred=pred)


def pre_route(
    probs: list[np.ndarray],
    costs: list[float],
    p_correct: list[np.ndarray],
    threshold: float,
    router_cost: float = 0.0,
) -> Routing:
    """Send each question to the cheapest model whose predicted P(correct) >= threshold."""
    k_models = len(probs)
    n = len(probs[0])
    choice = np.full(n, k_models - 1)
    decided = np.zeros(n, dtype=bool)
    for k in range(k_models - 1):
        take = ~decided & (p_correct[k] >= threshold)
        choice[take] = k
        decided |= take
    cost = np.asarray(costs, dtype=float)[choice] + router_cost
    pred = np.stack([p.argmax(1) for p in probs], axis=1)[np.arange(n), choice]
    return Routing(choice=choice, cost=cost, pred=pred)


def oracle(probs: list[np.ndarray], costs: list[float], y: np.ndarray) -> Routing:
    """Cheapest model that answers correctly (cheapest overall when none does)."""
    correct = np.stack([p.argmax(1) == y for p in probs], axis=1)
    any_ok = correct.any(1)
    choice = np.where(any_ok, correct.argmax(1), 0)
    cost = np.asarray(costs, dtype=float)[choice]
    pred = np.stack([p.argmax(1) for p in probs], axis=1)[np.arange(len(y)), choice]
    return Routing(choice=choice, cost=cost, pred=pred)


# ---- features for learned cascades -------------------------------------------------


def confidence_features(probs: np.ndarray, letter_mass: np.ndarray | None = None) -> np.ndarray:
    cols = [max_prob(probs), margin(probs), entropy(probs)]
    if letter_mass is not None:
        cols.append(letter_mass)
    return np.column_stack(cols)


def tier_features(probs: list[np.ndarray], masses: list[np.ndarray] | None, k: int) -> np.ndarray:
    """Features available at cascade tier ``k``: its own confidence plus the confidence
    of every cheaper model already run, and whether their answers agree with tier k."""
    feats = []
    for j in range(k + 1):
        feats.append(confidence_features(probs[j], None if masses is None else masses[j]))
    for j in range(k):
        feats.append((probs[j].argmax(1) == probs[k].argmax(1)).astype(float)[:, None])
        # probability the cheaper model gives to tier k's answer
        feats.append(probs[j][np.arange(len(probs[k])), probs[k].argmax(1)][:, None])
    return np.hstack(feats)


def sweep_cascade(
    probs: list[np.ndarray],
    costs: list[float],
    scores: list[np.ndarray],
    grid: np.ndarray,
) -> list[tuple[tuple[float, ...], Routing]]:
    """All threshold combinations from ``grid`` for a 2- or 3-model cascade."""
    k = len(probs)
    out = []
    if k == 2:
        for t in grid:
            out.append(((float(t),), cascade(probs, costs, scores, [t])))
    elif k == 3:
        for t1 in grid:
            for t2 in grid:
                out.append(((float(t1), float(t2)), cascade(probs, costs, scores, [t1, t2])))
    else:
        raise ValueError("sweep_cascade supports 2 or 3 models")
    return out
