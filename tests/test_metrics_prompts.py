import numpy as np
import pytest

from routerlab.cli import demo, report_markdown
from routerlab.metrics import (
    area_under_front,
    bootstrap_ci,
    entropy,
    expected_calibration_error,
    margin,
    pareto_front,
)
from routerlab.prompts import build_question, readable_subject


def test_confidence_stats():
    p = np.array([[0.7, 0.2, 0.1, 0.0], [0.25, 0.25, 0.25, 0.25]])
    assert margin(p).tolist() == pytest.approx([0.5, 0.0])
    assert entropy(p)[1] == pytest.approx(np.log(4))
    assert entropy(p)[0] < entropy(p)[1]


def test_ece_perfect_and_bad():
    conf = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(conf, np.array([1, 1, 0, 0])) == 0.0
    assert expected_calibration_error(np.full(4, 0.9), np.zeros(4)) == pytest.approx(0.9)


def test_pareto_front_drops_dominated():
    costs = np.array([0.1, 0.2, 0.3, 0.25, 1.0])
    accs = np.array([0.5, 0.6, 0.55, 0.7, 0.7])
    assert pareto_front(costs, accs).tolist() == [0, 1, 3]


def test_area_under_front_step():
    # one point at cost 0.5 with acc 0.8: zero below, 0.8 above -> mean ~0.4
    assert area_under_front(np.array([0.5]), np.array([0.8]), 0.0, 1.0) == pytest.approx(
        0.4, abs=1e-3
    )


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(1).normal(2.0, 1.0, 500)
    lo, hi = bootstrap_ci(lambda i: x[i].mean(), len(x), n_boot=300)
    assert lo < x.mean() < hi


def test_prompt_format():
    q = build_question("What is 2+2?", ["1", "2", "3", "4"], "elementary_mathematics")
    assert "about elementary mathematics" in q
    assert "D. 4" in q and q.endswith("Answer with the letter of the correct option only.")
    assert readable_subject("high_school_physics") == "high school physics"
    with pytest.raises(ValueError):
        build_question("q", ["a", "b"], "x")


def test_demo_runs():
    out = demo()
    assert "always largest model" in out and "oracle router" in out


def test_report_markdown():
    summary = {
        "singles": {"0.5b": {"accuracy": 0.4, "mean_cost": 0.16}},
        "policies": {
            "cascade_maxprob": {
                "match_99": {
                    "thresholds": [0.9, 0.8],
                    "accuracy": 0.64,
                    "delta_vs_top": -0.005,
                    "delta_ci95": [-0.01, 0.0],
                    "mean_cost": 0.7,
                    "cost_saving": 0.3,
                    "cost_saving_ci95": [0.29, 0.31],
                    "share_by_model": {"0.5b": 0.2, "1.5b": 0.3, "3b": 0.5},
                },
                "match_97": None,
            }
        },
        "oracle": {"accuracy": 0.8, "mean_cost": 0.3},
    }
    md = report_markdown(summary)
    assert "cascade_maxprob" in md and "not reachable" in md and "oracle" in md
