"""Metrics for routed predictions: accuracy, cost, calibration, Pareto fronts, bootstrap."""

from __future__ import annotations

import numpy as np


def max_prob(probs: np.ndarray) -> np.ndarray:
    return probs.max(axis=1)


def margin(probs: np.ndarray) -> np.ndarray:
    """Top-1 minus top-2 probability."""
    s = np.sort(probs, axis=1)
    return s[:, -1] - s[:, -2]


def entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width ECE of a confidence score against 0/1 correctness."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def pareto_front(costs: np.ndarray, accs: np.ndarray) -> np.ndarray:
    """Indices of points not dominated (lower-or-equal cost and higher-or-equal accuracy).

    Returned sorted by cost.
    """
    costs = np.asarray(costs, dtype=float)
    accs = np.asarray(accs, dtype=float)
    order = np.lexsort((-accs, costs))
    keep = []
    best = -np.inf
    for i in order:
        if accs[i] > best + 1e-12:
            keep.append(i)
            best = accs[i]
    return np.array(keep, dtype=int)


def area_under_front(costs: np.ndarray, accs: np.ndarray, c_min: float, c_max: float) -> float:
    """Mean accuracy of the step-wise Pareto front over the cost interval [c_min, c_max].

    Between two front points the achievable accuracy is that of the cheaper point
    (no interpolation is assumed). Below the cheapest point the accuracy counts as 0.
    """
    idx = pareto_front(costs, accs)
    c, a = np.asarray(costs)[idx], np.asarray(accs)[idx]
    grid = np.linspace(c_min, c_max, 2001)
    pos = np.searchsorted(c, grid, side="right") - 1
    vals = np.where(pos >= 0, a[np.clip(pos, 0, None)], 0.0)
    return float(vals.mean())


def bootstrap_ci(
    stat_fn, n: int, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile CI of ``stat_fn(index_array)`` over question-level resamples."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(n_boot)])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
