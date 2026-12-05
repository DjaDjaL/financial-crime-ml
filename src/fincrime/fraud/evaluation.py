"""Evaluation helpers for project 2A: customer segments and confidence intervals.

Why segments (decided after step 1)
-----------------------------------
Step 1 measured that once a customer (uid) has a fraud, 44.7 % of their later transactions are labelled fraud,
against 1.4 % otherwise (Vesta labels later linked transactions as fraud too). A model can therefore score well
just by recognising customers who already had a fraud. A single global number hides this, so every model is also
evaluated on three segments of the evaluation block, defined from the TRAINING block only:
- "new":              the uid never appears in training (the real challenge: first-time fraud);
- "known_no_fraud":   the uid appears in training with no fraud;
- "known_with_fraud": the uid had at least one fraud in training (the "contaminated" customers).
Only training labels are used: at scoring time the bank only knows frauds from the past (and, in reality, only those
already reported by chargeback; the buffer between blocks is a rough proxy for that delay).

Why a cluster bootstrap for intervals
-------------------------------------
A PR-AUC computed on one month is a single draw. To know whether 0.30 vs 0.33 is a real difference, we resample the
test month many times and look at the spread. Customers are resampled as whole units because their transactions are
correlated (see fincrime.common.stats.cluster_bootstrap).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fincrime.common.metrics import ranking_metrics
from fincrime.common.stats import cluster_bootstrap

SEGMENTS = ("new", "known_no_fraud", "known_with_fraud")


def customer_segment(
    eval_df: pd.DataFrame, train_df: pd.DataFrame, key: str = "uid", target: str = "isFraud"
) -> pd.Series:
    """Segment of every row of `eval_df`, computed from `train_df` only (keys and labels)."""
    frauds_in_train = train_df.groupby(key)[target].sum()
    known = eval_df[key].isin(frauds_in_train.index)
    had_fraud = eval_df[key].map(frauds_in_train).fillna(0) > 0
    seg = np.where(~known, "new", np.where(had_fraud, "known_with_fraud", "known_no_fraud"))
    return pd.Series(seg, index=eval_df.index, name="segment")


def metrics_table(y: np.ndarray, scores: dict[str, np.ndarray], rate: float = 0.01) -> pd.DataFrame:
    """One row per model: ranking metrics on the same labels."""
    table = pd.DataFrame({name: ranking_metrics(y, s, rate) for name, s in scores.items()}).T
    return table.astype({"n": int})


def metrics_by_segment(y: np.ndarray, score: np.ndarray, segment: pd.Series, rate: float = 0.01) -> pd.DataFrame:
    """Ranking metrics inside each segment. Each segment has its own base rate: read PR-AUC against it."""
    rows = {}
    seg = segment.to_numpy()
    for name in SEGMENTS:
        m = seg == name
        if m.sum() > 0:
            rows[name] = ranking_metrics(y[m], score[m], rate)
    return pd.DataFrame(rows).T.astype({"n": int})


def metric_interval(
    y: np.ndarray,
    score: np.ndarray,
    groups: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_boot: int = 300,
    seed: int = 0,
) -> tuple[float, float]:
    """95 % interval of any metric(y, score) by customer-level bootstrap (2.5th and 97.5th percentiles)."""

    def stat(idx: np.ndarray) -> float:
        yy = y[idx]
        return float(metric(yy, score[idx])) if 0 < yy.sum() < len(yy) else np.nan

    draws = cluster_bootstrap(groups, stat, n_boot=n_boot, seed=seed)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def pr_auc_interval(
    y: np.ndarray, score: np.ndarray, groups: np.ndarray, n_boot: int = 300, seed: int = 0
) -> tuple[float, float]:
    """95 % interval of the PR-AUC by customer-level bootstrap (kept for step 2)."""
    return metric_interval(y, score, groups, average_precision_score, n_boot, seed)


def difference_interval(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    groups: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_boot: int = 300,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and 95 % interval of metric(B) - metric(A), PAIRED: both models are scored on the same
    resampled customers in every draw. Pairing removes the noise common to both models, so a real but small gain
    shows up even when the two separate intervals overlap. If the interval excludes 0, B is better (or worse)."""

    def stat(idx: np.ndarray) -> float:
        yy = y[idx]
        if not 0 < yy.sum() < len(yy):
            return np.nan
        return float(metric(yy, score_b[idx]) - metric(yy, score_a[idx]))

    draws = cluster_bootstrap(groups, stat, n_boot=n_boot, seed=seed)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(metric(y, score_b) - metric(y, score_a)), float(lo), float(hi)
