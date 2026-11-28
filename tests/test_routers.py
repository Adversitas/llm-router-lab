import numpy as np
import pytest

from routerlab.routers import (
    cascade,
    confidence_features,
    oracle,
    pre_route,
    single,
    sweep_cascade,
    tier_features,
)


def onehot(idx, conf):
    """Probability rows that put ``conf`` on ``idx`` and spread the rest."""
    n = len(idx)
    p = np.full((n, 4), 0.0)
    rest = (1 - np.asarray(conf)) / 3
    p += rest[:, None]
    p[np.arange(n), idx] = conf
    return p


@pytest.fixture
def ladder():
    y = np.array([0, 1, 2, 3])
    small = onehot(np.array([0, 0, 0, 0]), np.array([0.9, 0.4, 0.3, 0.95]))  # right on q0 only
    mid = onehot(np.array([0, 1, 0, 0]), np.array([0.9, 0.8, 0.5, 0.9]))  # right on q0, q1
    big = onehot(np.array([0, 1, 2, 0]), np.array([0.9, 0.9, 0.9, 0.6]))  # right on q0-q2
    return y, [small, mid, big], [0.2, 0.5, 1.0]


def test_single_costs_and_accuracy(ladder):
    y, probs, costs = ladder
    r = single(probs, costs, 2)
    assert r.accuracy(y) == 0.75
    assert r.mean_cost() == 1.0


def test_cascade_pays_every_tier_it_runs(ladder):
    y, probs, costs = ladder
    scores = [p.max(1) for p in probs[:-1]]
    r = cascade(probs, costs, scores, [0.85, 0.85])
    # q0: small 0.9 -> stop; q1: small 0.4, mid 0.8 -> big; q2: -> big; q3: small 0.95 stop
    assert r.choice.tolist() == [0, 2, 2, 0]
    assert r.cost.tolist() == pytest.approx([0.2, 1.7, 1.7, 0.2])
    assert r.accuracy(y) == 0.75  # q3 is wrong (small confidently wrong)


def test_cascade_threshold_zero_is_always_small(ladder):
    y, probs, costs = ladder
    scores = [p.max(1) for p in probs[:-1]]
    r = cascade(probs, costs, scores, [0.0, 0.0])
    assert (r.choice == 0).all()
    assert r.mean_cost() == pytest.approx(0.2)


def test_cascade_threshold_above_one_is_full_ladder(ladder):
    y, probs, costs = ladder
    scores = [p.max(1) for p in probs[:-1]]
    r = cascade(probs, costs, scores, [1.01, 1.01])
    assert (r.choice == 2).all()
    assert r.mean_cost() == pytest.approx(1.7)


def test_cascade_rejects_wrong_threshold_count(ladder):
    _, probs, costs = ladder
    with pytest.raises(ValueError):
        cascade(probs, costs, [p.max(1) for p in probs[:-1]], [0.5])


def test_pre_route_picks_cheapest_confident_model(ladder):
    y, probs, costs = ladder
    p_correct = [np.array([0.9, 0.1, 0.1, 0.1]), np.array([0.9, 0.9, 0.1, 0.1])]
    r = pre_route(probs, costs, p_correct, 0.5, router_cost=0.01)
    assert r.choice.tolist() == [0, 1, 2, 2]
    assert r.cost.tolist() == pytest.approx([0.21, 0.51, 1.01, 1.01])
    assert r.accuracy(y) == 0.75


def test_oracle_is_cheapest_correct(ladder):
    y, probs, costs = ladder
    r = oracle(probs, costs, y)
    assert r.choice.tolist() == [0, 1, 2, 0]  # q3: nobody right -> cheapest
    assert r.accuracy(y) == 0.75


def test_sweep_sizes(ladder):
    _, probs, costs = ladder
    scores = [p.max(1) for p in probs[:-1]]
    grid = np.linspace(0, 1, 5)
    assert len(sweep_cascade(probs, costs, scores, grid)) == 25
    assert len(sweep_cascade(probs[1:], costs[1:], scores[1:], grid)) == 5


def test_features_shapes(ladder):
    _, probs, _ = ladder
    masses = [np.ones(4)] * 3
    assert confidence_features(probs[0]).shape == (4, 3)
    assert tier_features(probs, masses, 0).shape == (4, 4)
    # tier 1: two confidence blocks (4 each) + agreement + cross-probability
    assert tier_features(probs, masses, 1).shape == (4, 10)
