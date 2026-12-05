"""Project 2A, step 5: are the model's scores real probabilities? (calibration)

What calibration means
----------------------
A score is CALIBRATED when, among all payments that receive a score of about 0.6, about 60 % are frauds. The
ranking metrics of steps 2-4 (PR-AUC, recall at 1 %) only look at the ORDER of the scores; they would not change if
every score were squared. Step 6 needs more than an order: it compares the expected loss of accepting a payment,
p x amount, with the cost of a review, so p must be a real probability.

Why LightGBM may be off
-----------------------
- No class weights were used (step 4), so the log-loss it minimises pushes scores towards true frequencies; the
  scores should be roughly calibrated on the TRAINING period.
- But: (1) boosting with many trees tends to push scores towards 0 and 1 (over-confidence); (2) the fraud rate and
  the fraud patterns drift between periods (3.5 % in train, 3.4 % in validation); (3) label contamination (step 1)
  makes training labels partly "memorised". Only a measurement on later data can tell.

How it is measured
------------------
- Reliability table: payments are cut into 10 bins of equal size by score (quantiles); for each bin, the mean score
  is compared with the observed fraud rate. Quantile bins rather than fixed-width bins (0-0.1, 0.1-0.2, ...): with
  3.5 % fraud almost all payments sit in the first fixed-width bin, and the other bins would hold a handful of rows.
  Because most bins are then near 0, a second table with 10 bins on the top 5 % of scores shows where decisions are
  taken.
- Brier score: mean of (p - y)^2. Lower is better; it mixes calibration and ranking. A model that always says the
  base rate b scores b(1-b) (~0.033 here), the reference to beat.
- Log-loss: mean of -[y log p + (1-y) log(1-p)], the quantity LightGBM minimises; very sensitive to confident
  mistakes (p = 0.99 on a legitimate payment).
- ECE (expected calibration error): average over the bins of |mean score - observed rate|, weighted by bin size.
  Easy to read ("scores are off by 0.4 points on average") but depends on the binning.

How it is corrected
-------------------
A calibrator is a one-dimensional map from the raw score to a probability, learned on data the model did NOT train
on (here the validation block). Two classic choices (scikit-learn `CalibratedClassifierCV` implements both):
- Platt scaling: a logistic regression on logit(raw score), 2 parameters: p = 1 / (1 + exp(-(a logit(s) + b))).
  Smooth, needs little data, but can only stretch and shift: it cannot fix a bend in the middle.
- Isotonic regression: the best non-decreasing step function from score to fraud rate (pool-adjacent-violators
  algorithm). Fixes any monotone distortion, but needs more data (it can overfit small samples) and creates ties
  (flat steps), which may slightly change PR-AUC.
Both keep the ORDER of the scores (strictly for Platt, up to ties for isotonic), so the ranking metrics of step 4
are essentially unchanged: calibration changes what the numbers MEAN, not who gets alerted.
The choice between "none", Platt and isotonic is made inside the validation block, by time: fit on its first half
(days 124-137), measure the Brier score on its second half (days 138-150). Then the chosen calibrator is refitted on
the whole validation block and applied ONCE to test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6  # probabilities are clipped to [EPS, 1 - EPS] before any log (log(0) = -infinity)


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)


def logit(p: np.ndarray) -> np.ndarray:
    """log(p / (1 - p)): the log-odds scale on which LightGBM adds its trees."""
    p = _clip(p)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------------------------------------------------


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype="float64") - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10, top_share: float = 1.0) -> pd.DataFrame:
    """Mean score vs observed fraud rate in `n_bins` equal-size bins (by score), optionally on the top scores only.

    top_share = 0.05 keeps the 5 % highest scores before binning (the zone where step-6 decisions are taken).
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype="float64")
    order = np.argsort(-p, kind="stable")
    keep = order[: max(n_bins, int(round(top_share * len(p))))]
    yk, pk = y[keep], p[keep]
    # equal-size bins on the rank (not on the value): ties cannot produce empty bins
    rank = np.argsort(np.argsort(pk, kind="stable"), kind="stable")
    bins = (rank * n_bins) // len(pk)
    frame = pd.DataFrame({"bin": bins, "y": yk, "p": pk})
    table = frame.groupby("bin").agg(n=("y", "size"), mean_score=("p", "mean"), fraud_rate=("y", "mean"),
                                     min_score=("p", "min"), max_score=("p", "max"))
    table.index = [f"bin {i + 1}" for i in table.index]
    return table


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    table = reliability_table(y, p, n_bins)
    return float(np.sum(table["n"] * (table["mean_score"] - table["fraud_rate"]).abs()) / table["n"].sum())


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Brier, log-loss and ECE, plus the mean score next to the observed rate (calibration 'in the large')."""
    y = np.asarray(y)
    return {
        "n": float(len(y)),
        "fraud_rate": float(y.mean()),
        "mean_score": float(np.mean(p)),
        "brier": brier(y, p),
        "brier_base_rate": float(y.mean() * (1 - y.mean())),  # a constant score equal to the fraud rate
        "log_loss": log_loss(y, p),
        "ece": expected_calibration_error(y, p),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Calibrator:
    """kind = 'none' | 'platt' | 'isotonic'. fit() on (raw score, label), transform() raw score -> probability."""

    kind: str = "isotonic"

    def fit(self, score: np.ndarray, y: np.ndarray) -> Calibrator:
        if self.kind == "platt":
            # C very large = (almost) no penalty: we want the plain maximum-likelihood fit of a and b
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(logit(score).reshape(-1, 1), y)
        elif self.kind == "isotonic":
            # out_of_bounds="clip": a test score above the largest validation score gets the top step's rate
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(score, y)
        elif self.kind != "none":
            raise ValueError(f"unknown calibrator: {self.kind}")
        return self

    def transform(self, score: np.ndarray) -> np.ndarray:
        score = np.asarray(score, dtype="float64")
        if self.kind == "platt":
            return self.model_.predict_proba(logit(score).reshape(-1, 1))[:, 1]
        if self.kind == "isotonic":
            return self.model_.predict(score)
        return score


def choose_calibrator(
    score: np.ndarray, y: np.ndarray, day: np.ndarray, kinds: tuple[str, ...] = ("none", "platt", "isotonic")
) -> tuple[str, pd.DataFrame, np.ndarray]:
    """Pick the calibrator by time inside the block: fit on the first half of the days, Brier on the second half.

    Returns (chosen kind, comparison table, out-of-fold calibrated scores of the chosen kind). Out-of-fold: each
    half is calibrated by a calibrator fitted on the OTHER half, so these probabilities can be used to study
    decisions on the same block (step 6) without the optimism of an in-sample fit.
    """
    days = np.unique(day)
    first = np.isin(day, days[: len(days) // 2])
    rows, oof = {}, {}
    for kind in kinds:
        cal_a = Calibrator(kind).fit(score[first], y[first])  # first half -> second half
        cal_b = Calibrator(kind).fit(score[~first], y[~first])  # second half -> first half
        late = cal_a.transform(score[~first])
        rows[kind] = {"brier_2nd_half": brier(y[~first], late), "log_loss_2nd_half": log_loss(y[~first], late),
                      "ece_2nd_half": expected_calibration_error(y[~first], late)}
        both = np.empty(len(score))
        both[~first], both[first] = late, cal_b.transform(score[first])
        oof[kind] = both
    table = pd.DataFrame(rows).T
    chosen = str(table["brier_2nd_half"].idxmin())
    return chosen, table, oof[chosen]
