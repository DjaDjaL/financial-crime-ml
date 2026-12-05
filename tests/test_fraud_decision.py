"""Tests for step 6 of project 2A: decisions by expected cost under a daily review capacity.

What must hold: without a binding capacity the policy is exactly the cheapest action per payment; the daily
capacity is never exceeded and goes to the largest savings; the block threshold falls when the amount rises;
realised costs follow the stated assumptions.
"""

import numpy as np

from fincrime.fraud.decision import (
    ACCEPT,
    BLOCK,
    REVIEW,
    Costs,
    choose_block_floor,
    decide,
    expected_costs,
    realised_cost,
    top_share_review,
)


def _data(n=3_000, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.3, 6, n)
    amount = rng.gamma(1.5, 80, n)
    day = np.repeat(np.arange(10), n // 10)
    return p, amount, day


def test_without_capacity_limit_the_cheapest_action_is_taken():
    p, amount, day = _data()
    costs = Costs(daily_review_capacity_share=1.0)
    assert np.array_equal(decide(p, amount, day, costs), expected_costs(p, amount, costs).argmin(axis=1))


def test_daily_capacity_is_respected_and_goes_to_largest_savings():
    p, amount, day = _data()
    costs = Costs(daily_review_capacity_share=0.01)
    actions = decide(p, amount, day, costs)
    for d in np.unique(day):
        assert (actions[day == d] == REVIEW).sum() <= int(0.01 * (day == d).sum())
    exp = expected_costs(p, amount, costs)
    saving = np.minimum(exp[:, ACCEPT], exp[:, BLOCK]) - exp[:, REVIEW]
    reviewed, others = saving[actions == REVIEW], saving[(actions != REVIEW) & (day == 0)]
    assert reviewed.min() > 0
    d0 = (actions == REVIEW) & (day == 0)
    assert saving[d0].min() >= others.max() or others.max() <= 0


def test_block_threshold_falls_with_amount():
    costs = Costs(daily_review_capacity_share=0.0)  # no review possible: accept or block only
    p = np.array([0.05, 0.05])
    actions = decide(p, np.array([50.0, 5_000.0]), np.array([0, 0]), costs)
    assert actions[0] == ACCEPT and actions[1] == BLOCK  # 0.05 x 5,000 = 250 > 0.95 x 20 = 19


def test_realised_cost_and_reference_policy():
    costs = Costs(review=5, false_block_fixed=20)
    y = np.array([1, 0, 1, 0, 1, 0])
    amount = np.array([100.0, 100, 100, 100, 100, 100])
    actions = np.array([ACCEPT, ACCEPT, REVIEW, REVIEW, BLOCK, BLOCK])
    assert realised_cost(y, amount, actions, costs).tolist() == [100, 0, 5, 5, 0, 20]
    score = np.arange(200.0)
    ref = top_share_review(score, np.repeat([0, 1], 100), 0.05)
    assert (ref == REVIEW).sum() == 10 and ref[95:100].tolist() == [REVIEW] * 5


def test_costs_from_repository_config_and_scaling():
    costs = Costs.from_yaml()
    assert costs.review > 0 and 0 < costs.daily_review_capacity_share < 1
    assert costs.scaled(review=2.0).review == 2 * costs.review
    assert costs.scaled(review=2.0).false_block_fixed == costs.false_block_fixed


def test_block_floor_limits_good_customers_blocked():
    p, amount, day = _data()
    rng = np.random.default_rng(2)
    y = (rng.random(len(p)) < p).astype(int)
    costs = Costs(max_good_block_share=0.002)
    floor, table = choose_block_floor(p, y, amount, day, costs)
    assert table.loc[floor, "good_block_share"] <= 0.002
    assert table["good_blocked"].is_monotonic_decreasing  # a higher floor never blocks more good payments
    actions = decide(p, amount, day, costs, block_floor=floor)
    assert np.all(p[actions == BLOCK] >= floor)
