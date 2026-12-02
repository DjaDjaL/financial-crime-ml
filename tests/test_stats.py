import numpy as np

from fincrime.common.stats import (
    clopper_pearson,
    cluster_bootstrap,
    rule_of_three_sample_size,
    zero_event_upper_bound,
)


def test_rule_of_three():
    assert rule_of_three_sample_size(0.01) == 300
    assert abs(zero_event_upper_bound(300) - 0.01) < 0.0005


def test_clopper_pearson_zero_events_one_sided_matches():
    lo, hi = clopper_pearson(0, 300, alpha=0.10)  # two-sided 90 % = one-sided 95 %
    assert lo == 0.0 and abs(hi - zero_event_upper_bound(300)) < 1e-9


def test_cluster_bootstrap_shape():
    groups = np.repeat(np.arange(50), 4)
    y = np.random.default_rng(1).random(200)
    out = cluster_bootstrap(groups, lambda idx: float(y[idx].mean()), n_boot=50)
    assert out.shape == (50,) and 0 < out.mean() < 1
