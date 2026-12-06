"""Tests for step 8 of project 2A: online decision rule, drift (PSI), the packaged scorer and the API.

What must hold: the online rule never blocks under the floor and reviews only above the saving threshold; the
threshold sends about the target share of payments to review; PSI is 0 for identical data and reacts to a shifted
distribution, to more missing values and to new category shares; the scorer gives the same answer after being
saved and reloaded, with its reasons; the API answers /health and /score.
"""

import numpy as np
import pandas as pd
import pytest

from fincrime.fraud.decision import BLOCK, REVIEW, Costs
from fincrime.serving.monitoring import drift_table, psi_column
from fincrime.serving.scorer import (
    choose_saving_threshold,
    online_actions,
    platt_transform,
    rolling_thresholds,
    saving_of_review,
)


def _data(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.beta(0.3, 6, n), rng.gamma(1.5, 80, n)


def test_online_rule_respects_floor_threshold_and_share():
    p, amount = _data()
    costs = Costs(daily_review_capacity_share=0.01)
    thr = choose_saving_threshold(p, amount, costs, block_floor=0.8)
    actions = online_actions(p, amount, costs, block_floor=0.8, saving_threshold=thr)
    assert np.all(p[actions == BLOCK] >= 0.8)
    assert np.all(saving_of_review(p, amount, costs, 0.8)[actions == REVIEW] >= thr)
    assert 0.008 <= (actions == REVIEW).mean() <= 0.012


def test_rolling_threshold_uses_only_past_days():
    saving = np.r_[np.full(100, 10.0), np.full(100, 50.0), np.full(100, 1000.0)]
    day = np.repeat([1, 2, 3], 100)
    thr = rolling_thresholds(saving, day, target_days=[2, 3, 4], share=0.01, window=1)
    assert thr == {2: 10.0, 3: 50.0, 4: 1000.0}  # day 3 never sees its own (huge) savings
    assert rolling_thresholds(saving, day, [1], share=0.01)[1] == np.inf  # no history: nobody reviewed


def test_platt_identity_and_monotone():
    s = np.linspace(0.01, 0.99, 50)
    assert np.allclose(platt_transform(s, 1.0, 0.0), s)
    assert np.all(np.diff(platt_transform(s, 0.8, 0.3)) > 0)


def test_psi_reacts_to_shift_missing_and_categories():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=20_000))
    assert psi_column(x, x) < 1e-9
    assert psi_column(x, x + 1.0) > 0.25
    more_missing = x.where(rng.random(len(x)) > 0.3)  # 30 % of values become missing
    assert psi_column(x, more_missing) > 0.1
    cat_ref = pd.Series(rng.choice(["gmail", "yahoo", "other"], 5_000, p=[0.6, 0.3, 0.1]))
    cat_new = pd.Series(rng.choice(["gmail", "yahoo", "other"], 5_000, p=[0.3, 0.3, 0.4]))
    assert psi_column(cat_ref, cat_new) > 0.25 and psi_column(cat_ref, cat_ref) < 1e-9
    assert psi_column(pd.Series(np.ones(100)), pd.Series(np.ones(100))) < 1e-9  # constant column: no crash
    table = drift_table(pd.DataFrame({"a": x, "b": x}), pd.DataFrame({"a": x, "b": x + 1}), ["a", "b"])
    assert list(table.index) == ["b", "a"] and table.loc["b", "level"] == "major"


def _tiny_scorer(tmp_path):
    pytest.importorskip("lightgbm")
    from fincrime.fraud.models import train_lgbm
    from fincrime.serving.scorer import FraudScorer, ScorerConfig

    rng = np.random.default_rng(0)
    n = 3_000
    df = pd.DataFrame({"TransactionAmt": rng.gamma(1.5, 80, n), "C1": rng.poisson(2, n).astype(float),
                       "ProductCD": rng.choice(["W", "H", "C"], n)})
    y = ((df["C1"] > 3) & (df["ProductCD"] == "C") | (rng.random(n) < 0.02)).astype(int).to_numpy()
    cats = {"ProductCD": ["C", "H", "W"]}
    x = df.assign(ProductCD=df["ProductCD"].astype(pd.CategoricalDtype(cats["ProductCD"])))
    booster, _ = train_lgbm(x[:2000], y[:2000], x[2000:], y[2000:],
                            params={"objective": "binary", "verbose": -1, "metric": "average_precision", "seed": 0})
    config = ScorerConfig(columns=list(df.columns), categories=cats, platt_a=1.0, platt_b=0.0,
                          costs={"review": 5.0, "false_block_fixed": 20.0, "false_block_share_of_amount": 0.0,
                                 "daily_review_capacity_share": 0.01, "max_good_block_share": 0.001},
                          block_floor=0.8, review_saving_threshold=5.0, n_reasons=2)
    scorer = FraudScorer(booster, config)
    scorer.save(tmp_path)
    return scorer, df


def test_scorer_roundtrip_and_reasons(tmp_path):
    scorer, df = _tiny_scorer(tmp_path)
    from fincrime.serving.scorer import FraudScorer

    again = FraudScorer.load(tmp_path)
    a = scorer.score(df.iloc[:50], reasons_for_alerts_only=False)
    b = again.score(df.iloc[:50], reasons_for_alerts_only=False)
    assert np.allclose(a["p_fraud"], b["p_fraud"]) and (a["action"] == b["action"]).all()
    reasons = a["reasons"].iloc[0]
    assert len(reasons) == 2 and abs(reasons[0]["contribution"]) >= abs(reasons[1]["contribution"])
    # numpy fast path = LightGBM's own pandas path
    x = again.inputs(df.iloc[:50])
    assert np.allclose(again.booster.predict(again.numeric_inputs(x)), again.booster.predict(x))
    alerts_only = again.score(df.iloc[:50])
    for action, r in zip(alerts_only["action"], alerts_only["reasons"], strict=True):
        assert (len(r) == 0) == (action == "accept")
    unseen = df.iloc[:1].assign(ProductCD="Z")  # category never seen in training -> treated as missing, no crash
    assert 0 <= again.score(unseen)["p_fraud"].iloc[0] <= 1


def test_api_health_and_score(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    _, df = _tiny_scorer(tmp_path)
    from fastapi.testclient import TestClient

    from fincrime.serving import api

    monkeypatch.setenv("MODEL_URI", str(tmp_path))
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        body = {"payments": [{"TransactionID": 1, "fields": {"TransactionAmt": 250.0, "C1": 5, "ProductCD": "C"}},
                             {"TransactionID": 2, "fields": {"TransactionAmt": 12.5}}]}
        res = client.post("/score", json=body)
        assert res.status_code == 200
        out = res.json()["results"]
        assert [r["TransactionID"] for r in out] == [1, 2]
        assert out[0]["action"] in {"accept", "review", "block"}
        assert sum(res.json()["summary"].values()) == 2
        assert client.post("/score", json={"payments": []}).status_code == 422  # validated by pydantic
