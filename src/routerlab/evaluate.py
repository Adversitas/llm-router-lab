"""End-to-end evaluation: fit routers on MMLU validation, choose operating points on
validation, report them on the 14,042 test questions with bootstrap intervals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import area_under_front, bootstrap_ci, expected_calibration_error, pareto_front
from .routers import (
    Routing,
    cascade,
    oracle,
    pre_route,
    single,
    sweep_cascade,
    tier_features,
)

ALL_SIZES = ("0.5b", "1.5b", "3b")
SIZES = ALL_SIZES  # the ladder actually evaluated; set by run()
GRID = np.round(np.linspace(0.0, 1.0, 51), 4)


@dataclass
class Split:
    y: np.ndarray
    subject: np.ndarray
    probs: list[np.ndarray]
    masses: list[np.ndarray]
    emb: np.ndarray | None


def load_split(root: Path, split: str) -> Split:
    df = pd.read_parquet(root / "data" / f"mmlu_{split}.parquet")
    probs, masses = [], []
    for s in SIZES:
        sc = pd.read_parquet(root / "results" / f"scores_{split}_{s}.parquet")
        probs.append(sc[["pA", "pB", "pC", "pD"]].to_numpy(dtype=float))
        masses.append(sc["letter_mass"].to_numpy(dtype=float))
    emb_path = root / "results" / f"emb_{split}.npy"
    emb = np.load(emb_path).astype(np.float32) if emb_path.exists() else None
    return Split(df["answer"].to_numpy(), df["subject"].to_numpy(), probs, masses, emb)


def _logreg(c: float = 1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def _oof_and_full(x_val: np.ndarray, t_val: np.ndarray, x_test: np.ndarray, c: float = 1.0):
    """Out-of-fold P(correct) on validation (for honest threshold choice) and test
    predictions from a model fitted on all validation rows."""
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(t_val))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x_val, t_val):
        m = _logreg(c).fit(x_val[tr], t_val[tr])
        oof[te] = m.predict_proba(x_val[te])[:, 1]
    full = _logreg(c).fit(x_val, t_val)
    return oof, full.predict_proba(x_test)[:, 1]


def learned_cascade_scores(val: Split, test: Split) -> tuple[list[np.ndarray], list[np.ndarray]]:
    sv, st = [], []
    for k in range(len(SIZES) - 1):
        xv = tier_features(val.probs, val.masses, k)
        xt = tier_features(test.probs, test.masses, k)
        tv = (val.probs[k].argmax(1) == val.y).astype(int)
        oof, pt = _oof_and_full(xv, tv, xt)
        sv.append(oof)
        st.append(pt)
    return sv, st


def pre_router_scores(val: Split, test: Split) -> tuple[list[np.ndarray], list[np.ndarray]]:
    sv, st = [], []
    for k in range(len(SIZES) - 1):
        tv = (val.probs[k].argmax(1) == val.y).astype(int)
        oof, pt = _oof_and_full(val.emb, tv, test.emb, c=0.5)
        sv.append(oof)
        st.append(pt)
    return sv, st


def pick_operating_point(
    candidates: list[tuple[tuple[float, ...], Routing]], y: np.ndarray, target_acc: float
) -> tuple[float, ...] | None:
    """Cheapest thresholds whose (validation) accuracy reaches ``target_acc``."""
    best = None
    for thr, r in candidates:
        if r.accuracy(y) >= target_acc - 1e-12 and (
            best is None or r.mean_cost() < best[1].mean_cost()
        ):
            best = (thr, r)
    return None if best is None else best[0]


def run(root: Path, n_boot: int = 2000, sizes: tuple[str, ...] | None = None) -> dict:
    """Evaluate the ladder ``sizes`` (default: every model scored on both splits)."""
    global SIZES
    meta0 = json.loads((root / "results" / "scoring_meta.json").read_text(encoding="utf-8"))
    SIZES = sizes or tuple(
        s for s in ALL_SIZES if f"test_{s}" in meta0 and f"validation_{s}" in meta0
    )
    top = SIZES[-1]
    meta = json.loads((root / "results" / "scoring_meta.json").read_text(encoding="utf-8"))
    val, test = load_split(root, "validation"), load_split(root, "test")
    params = [meta[f"test_{s}"]["n_params"] for s in SIZES]
    costs = [p / params[-1] for p in params]  # same prompt tokens for all three models
    sec = [meta[f"test_{s}"]["seconds"] / meta[f"test_{s}"]["n_questions"] for s in SIZES]
    gpu_costs = [s / sec[-1] for s in sec]
    e5_params = 117_653_760  # multilingual-e5-small
    router_cost = e5_params / params[-1]

    out: dict = {
        "ladder": list(SIZES),
        "top_model": top,
        "n_val": len(val.y),
        "n_test": len(test.y),
        "relative_cost_params": costs,
    }
    out["relative_cost_gpu_time"] = gpu_costs
    out["models"] = {}
    for k, s in enumerate(SIZES):
        p = test.probs[k]
        ok = p.argmax(1) == test.y
        out["models"][s] = {
            "accuracy": float(ok.mean()),
            "ece_maxprob": expected_calibration_error(p.max(1), ok),
            "mean_letter_mass": float(test.masses[k].mean()),
            "ms_per_question": 1000 * sec[k],
        }

    families = {}
    # raw max-probability cascade
    raw_v = [p.max(1) for p in val.probs[:-1]]
    raw_t = [p.max(1) for p in test.probs[:-1]]
    families["cascade_maxprob"] = (raw_v, raw_t, "cascade")
    lv, lt = learned_cascade_scores(val, test)
    families["cascade_learned"] = (lv, lt, "cascade")
    if val.emb is not None and test.emb is not None:
        pv, pt = pre_router_scores(val, test)
        families["prerouter_embedding"] = (pv, pt, "pre")

    def candidates(split: Split, scores, kind):
        if kind == "cascade":
            return sweep_cascade(split.probs, costs, scores, GRID)
        return [((float(t),), pre_route(split.probs, costs, scores, t, router_cost)) for t in GRID]

    acc3_val = float((val.probs[-1].argmax(1) == val.y).mean())
    acc3_test = out["models"][top]["accuracy"]
    ref = single(test.probs, costs, len(SIZES) - 1)
    orc = oracle(test.probs, costs, test.y)
    out["oracle"] = {"accuracy": orc.accuracy(test.y), "mean_cost": orc.mean_cost()}

    fronts = {}
    out["policies"] = {}
    for name, (sv, st, kind) in families.items():
        cand_val = candidates(val, sv, kind)
        cand_test = candidates(test, st, kind)
        c_arr = np.array([r.mean_cost() for _, r in cand_test])
        a_arr = np.array([r.accuracy(test.y) for _, r in cand_test])
        idx = pareto_front(c_arr, a_arr)
        fronts[name] = (c_arr[idx], a_arr[idx])
        entry = {"area_under_front_test": area_under_front(c_arr, a_arr, 0.0, 1.0)}
        for label, frac in (("match_99", 0.99), ("match_97", 0.97)):
            thr = pick_operating_point(cand_val, val.y, frac * acc3_val)
            if thr is None:
                entry[label] = None
                continue
            r = (
                cascade(test.probs, costs, st, list(thr))
                if kind == "cascade"
                else pre_route(test.probs, costs, st, thr[0], router_cost)
            )
            ok_r = (r.pred == test.y).astype(float)
            ok_3 = (ref.pred == test.y).astype(float)
            d_lo, d_hi = bootstrap_ci(
                lambda i, a=ok_r, b=ok_3: a[i].mean() - b[i].mean(), len(ok_r), n_boot
            )
            s_lo, s_hi = bootstrap_ci(lambda i, c=r.cost: 1 - c[i].mean(), len(ok_r), n_boot)
            gpu = float(
                np.mean(
                    [
                        sum(gpu_costs[: c + 1]) if kind == "cascade" else gpu_costs[c]
                        for c in r.choice
                    ]
                )
            )
            entry[label] = {
                "thresholds": list(thr),
                "accuracy": r.accuracy(test.y),
                "delta_vs_top": r.accuracy(test.y) - acc3_test,
                "delta_ci95": [d_lo, d_hi],
                "mean_cost": r.mean_cost(),
                "cost_saving": 1 - r.mean_cost(),
                "cost_saving_ci95": [s_lo, s_hi],
                "mean_gpu_time_cost": gpu,
                "share_by_model": dict(
                    zip(SIZES, r.share(len(SIZES)).round(4).tolist(), strict=False)
                ),
            }
        out["policies"][name] = entry

    out["singles"] = {
        s: {"accuracy": single(test.probs, costs, k).accuracy(test.y), "mean_cost": costs[k]}
        for k, s in enumerate(SIZES)
    }
    _plot(root / "results" / "frontier.png", fronts, out, costs)
    return out


def _plot(path: Path, fronts: dict, out: dict, costs: list[float]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # plotting is optional
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {
        "cascade_maxprob": "Cascade, raw max-probability",
        "cascade_learned": "Cascade, learned confidence",
        "prerouter_embedding": "Pre-router on question embedding",
    }
    for name, (c, a) in fronts.items():
        ax.step(c, 100 * a, where="post", label=styles.get(name, name))
    for s, v in out["singles"].items():
        ax.scatter(v["mean_cost"], 100 * v["accuracy"], color="black", zorder=3)
        ax.annotate(
            f"Qwen2.5-{s.upper()}",
            (v["mean_cost"], 100 * v["accuracy"]),
            textcoords="offset points",
            xytext=(5, -12),
            fontsize=8,
        )
    ax.scatter(
        out["oracle"]["mean_cost"],
        100 * out["oracle"]["accuracy"],
        marker="*",
        s=120,
        color="grey",
        label="Oracle (upper bound)",
    )
    ax.set_xlabel(f"Mean cost per question (1.0 = always Qwen2.5-{out['top_model'].upper()})")
    ax.set_ylabel("MMLU test accuracy (%)")
    ax.set_xlim(0, max(1.2, max(costs) * 1.6))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Accuracy vs cost on MMLU test (14,042 questions), Pareto fronts")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
