"""Ranking metrics for rare-event detection (fraud, money laundering).

Why these metrics and not accuracy
----------------------------------
With 3.5 % fraud, a model that says "never fraud" is 96.5 % accurate and useless. What matters is how well the model
RANKS transactions: are the frauds at the top of the list that analysts will look at?
- PR-AUC (average precision, `sklearn.metrics.average_precision_score`): area under the precision-recall curve.
  Its value for a random score equals the fraud rate (here ~0.035), so it must always be read next to that
  "random" level. It focuses on the top of the ranking, which is where the business acts.
- ROC-AUC: probability that a random fraud is scored above a random legitimate transaction. Easy to read
  (0.5 = random, 1 = perfect) but flattered by the huge number of easy negatives; reported for comparison only.
- recall and precision at a fixed alert rate (here 1 % of transactions): the operational view. If analysts can
  review 1 % of transactions, what share of the frauds do they see (recall), and what share of their reviews
  are frauds (precision)? The best possible recall at 1 % is min(1, 1 % / fraud rate) (~0.29 here).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _top_k(score: np.ndarray, rate: float) -> np.ndarray:
    """Indices of the top `rate` share of scores. Ties are broken by position (stable sort), never randomly."""
    k = max(1, int(np.floor(rate * len(score))))
    return np.argsort(-score, kind="stable")[:k]


def recall_at_alert_rate(y: np.ndarray, score: np.ndarray, rate: float = 0.01) -> float:
    """Share of positives captured in the top `rate` share of scores."""
    return float(y[_top_k(score, rate)].sum() / max(1, y.sum()))


def precision_at_alert_rate(y: np.ndarray, score: np.ndarray, rate: float = 0.01) -> float:
    """Share of positives among the top `rate` share of scores (the analysts' hit rate)."""
    return float(y[_top_k(score, rate)].mean())


def ranking_metrics(y: np.ndarray, score: np.ndarray, rate: float = 0.01) -> dict[str, float]:
    """All the metrics above in one dictionary, plus the base rate (= PR-AUC of a random score)."""
    y = np.asarray(y)
    score = np.asarray(score, dtype="float64")
    both_classes = 0 < y.sum() < len(y)
    return {
        "n": float(len(y)),
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y, score)) if both_classes else float("nan"),
        f"recall@{rate:.0%}": recall_at_alert_rate(y, score, rate),
        f"precision@{rate:.0%}": precision_at_alert_rate(y, score, rate),
        f"max_recall@{rate:.0%}": float(min(1.0, rate * len(y) / max(1, y.sum()))),
    }


def f1_at_alert_rate(y: np.ndarray, score: np.ndarray, rate: float) -> float:
    """F1 of the positive class when the top `rate` share of scores is flagged.

    F1 = 2 x precision x recall / (precision + recall): the harmonic mean, low as soon as either is low. It is the
    metric of IBM's AML benchmark ("minority-class F1"), so we report it to compare with their published numbers.
    Choosing the flagged share is choosing a threshold: it must be chosen on validation, then applied to test.
    """
    y = np.asarray(y)
    p = precision_at_alert_rate(y, score, rate)
    r = recall_at_alert_rate(y, score, rate)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def best_rate_by_f1(y: np.ndarray, score: np.ndarray, rates: tuple[float, ...]) -> tuple[float, float]:
    """(rate, F1) of the alert rate that maximises F1 among `rates`. Call it on VALIDATION data only."""
    scores = [(r, f1_at_alert_rate(y, score, r)) for r in rates]
    return max(scores, key=lambda x: x[1])
