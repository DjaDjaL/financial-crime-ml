"""Project 2A, step 2: reference models ("baselines") that every later model must beat.

Why baselines first
-------------------
A PR-AUC of 0.50 means nothing on its own. It is good if simple rules reach 0.08, and poor if they reach 0.45.
Three references, from the dumbest to the simplest real model:
1. random score: its PR-AUC equals the fraud rate (no computation needed, shown for the record);
2. transparent RULES: a handful of yes/no red flags, counted. This is what a fraud team without a model would run,
   and what a model must clearly beat to justify its opacity;
3. LOGISTIC REGRESSION: a linear model on a curated set of columns. It is the classic, explainable statistical
   baseline: each coefficient says how a column pushes the log-odds of fraud, all else equal.
LightGBM (step 4) is then judged against the best of these.

The fit / apply discipline (no leakage)
---------------------------------------
Everything that is LEARNED from data (amount threshold, list of risky e-mail providers, medians used to fill missing
values, means and standard deviations used to scale, list of categories) is learned on the TRAINING block only, then
applied unchanged to validation and test. This is the scikit-learn pattern `fit(train)` then `transform(other)`, and
the rule scorer follows it too (`fit` then `flags` / `score`). Tests in tests/test_fraud_baselines.py check that the
learned values do not move when validation or test rows change.

What is NOT learned (row-wise transforms, safe to apply anywhere): log of the amount, sine/cosine of the hour,
signed log of counts and deltas. They use the row only, like everything in step 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fincrime.fraud.data import AMOUNT_COL, MISSING_TOKEN, TARGET

# ---------------------------------------------------------------------------------------------------------------------
# Row-wise model inputs
# ---------------------------------------------------------------------------------------------------------------------
# - log_amt = log(1 + amount): amounts range from 0.25 to 31 937 with a long right tail. A linear model on the raw
#   amount would be driven by a few huge payments; the log turns "x2" into "+0.69" whatever the level.
# - hour_sin / hour_cos: the hour is a CYCLE (23 h is next to 0 h). As a plain number, the logistic regression would
#   treat 23 and 0 as far apart. Placing the hour on a circle (sin, cos of 2*pi*hour/24) keeps neighbours together.
#   LightGBM does not need this (trees can cut the hour anywhere), so it is only used here.
# - categorical columns: missing becomes the explicit "missing" category and the type becomes plain Python objects,
#   which is what scikit-learn's OneHotEncoder expects (pandas' own string type with pd.NA is not always accepted).

CATEGORICAL = ["ProductCD", "card4", "card6", "M4", "p_email_provider", "DeviceType", "os_family", "browser_family"]
FLAGS = ["has_identity", "amt_has_sub_cent", "M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9"]
COUNTS_AND_DELTAS = [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)] + ["dist1", "dist2"]
PLAIN_NUMERIC = ["log_amt", "hour_sin", "hour_cos"] + FLAGS


def add_model_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise inputs used by the baselines (new columns; the input is not modified)."""
    out = df.copy()
    out["log_amt"] = np.log1p(out[AMOUNT_COL].astype("float64"))
    angle = 2 * np.pi * out["hour"].astype("float64") / 24
    out["hour_sin"], out["hour_cos"] = np.sin(angle), np.cos(angle)
    for col in CATEGORICAL:
        out[col] = out[col].astype("object").where(out[col].notna(), MISSING_TOKEN)
    return out


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|): compresses long tails, keeps the sign (some D columns are negative), keeps NaN."""
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------------------------------------------------------------
# Baseline 2: transparent rules
# ---------------------------------------------------------------------------------------------------------------------
# Five yes/no red flags; the score is the number of flags raised (0 to 5). Ties (many transactions with the same count)
# are broken by amount, so that among equally suspicious transactions the largest sums come first: a business choice
# (money at risk), stated here because it changes the ranking. The prototype used three of these flags; the two
# added ones (new card, risky provider) are classic fraud-team rules.
# Thresholds are LEARNED ON TRAIN ONLY (fit), then applied unchanged (flags / score):
# - high_amount: amount above the 95th percentile of training amounts;
# - has_identity: device data present (7.9 % fraud vs 2.1 % in step 1);
# - sub_cent_amount: more than 2 decimals, i.e. probable currency conversion (11.7 % vs 2.5 % in step 1);
# - new_card: card relationship started at most `new_card_max_days` days ago (D1 small). Missing D1 -> not flagged;
# - risky_email_provider: purchaser e-mail provider whose TRAINING fraud rate is at least `provider_lift` times the
#   training base rate, among providers with at least `provider_min_rows` training rows (rare providers would give
#   unstable rates). "missing" is a provider like any other here.


@dataclass
class RuleScorer:
    amount_quantile: float = 0.95
    new_card_max_days: float = 1.0
    provider_lift: float = 2.0
    provider_min_rows: int = 1000
    amount_threshold_: float = field(init=False, default=np.nan)
    risky_providers_: list[str] = field(init=False, default_factory=list)

    def fit(self, train: pd.DataFrame) -> RuleScorer:
        self.amount_threshold_ = float(train[AMOUNT_COL].quantile(self.amount_quantile))
        base = train[TARGET].mean()
        stats = train.groupby("p_email_provider", observed=True)[TARGET].agg(["mean", "size"])
        risky = stats[(stats["size"] >= self.provider_min_rows) & (stats["mean"] >= self.provider_lift * base)]
        self.risky_providers_ = sorted(str(p) for p in risky.index)
        return self

    def flags(self, df: pd.DataFrame) -> pd.DataFrame:
        if np.isnan(self.amount_threshold_):
            raise RuntimeError("RuleScorer.fit() must be called on the training block first.")
        return pd.DataFrame(
            {
                "high_amount": df[AMOUNT_COL] > self.amount_threshold_,
                "has_identity": df["has_identity"] == 1,
                "sub_cent_amount": df["amt_has_sub_cent"] == 1,
                "new_card": df["D1"] <= self.new_card_max_days,  # NaN <= x is False: missing D1 is not flagged
                "risky_email_provider": df["p_email_provider"].astype("object").isin(self.risky_providers_),
            },
            index=df.index,
        ).astype("int8")

    def score(self, df: pd.DataFrame) -> np.ndarray:
        n_flags = self.flags(df).sum(axis=1).to_numpy(dtype="float64")
        # tie-break: + a tiny multiple of log(amount), far too small to change the number of flags (max ~11 * 1e-3)
        return n_flags + 1e-3 * np.log1p(df[AMOUNT_COL].to_numpy(dtype="float64"))


# ---------------------------------------------------------------------------------------------------------------------
# Baseline 3: logistic regression
# ---------------------------------------------------------------------------------------------------------------------
# Inputs (about 60 columns before encoding): amount (log), hour (circle), flags (identity, sub-cent, M checks),
# counts C, deltas D, distances, and 8 low-cardinality categories. Left out ON PURPOSE:
# - the 339 V columns: unknown meaning, many missing, strongly correlated with each other; they are the job of the
#   tree model (and step 4 compares models with and without them);
# - card1, card2, card3, card5, addr1, addr2: numeric CODES, not quantities ("card1 = 9500" is not "more" than
#   "card1 = 4000"); a linear model would misuse them, and as categories they have thousands of levels;
# - uid and D1n: customer keys / calendar dates, which would let the model memorise customers (step 1).
# Processing, all fitted on train only:
# - counts / deltas / distances: signed log (row-wise), then median imputation + "was missing" indicator columns,
#   then standardisation (mean 0, std 1) so that coefficients are comparable and the optimiser converges;
# - plain numeric and flags: median imputation + indicator, then standardisation;
# - categories: one-hot encoding (one 0/1 column per level). Levels seen fewer than `min_frequency` times in train
#   are grouped into an "infrequent" column; levels never seen in train (new browser in May) go there too at
#   scoring time, instead of crashing.
# The model: scikit-learn LogisticRegression with its default L2 penalty (C=1.0), which shrinks coefficients a little
# and keeps them stable when columns are correlated. No class weighting: we want a ranking and honest probabilities
# (class weights would inflate all probabilities; calibration is studied in step 5).


def make_logistic(
    min_frequency: int = 1000,
    max_iter: int = 2000,
    C: float = 1.0,
    extra_heavy: tuple[str, ...] | list[str] = (),
    extra_plain: tuple[str, ...] | list[str] = (),
) -> Pipeline:
    """Logistic regression pipeline. `extra_heavy` columns get the counts/deltas treatment (signed log, median +
    indicator, scaling); `extra_plain` columns the plain one (median + indicator, scaling). Used in step 3 to add
    behavioural features without changing the step-2 reference (called with no extra column, it is identical)."""
    heavy = Pipeline(
        [
            ("signed_log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    plain = Pipeline(
        [("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]
    )
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)
    prep = ColumnTransformer(
        [
            ("counts_deltas", heavy, COUNTS_AND_DELTAS + list(extra_heavy)),
            ("plain", plain, PLAIN_NUMERIC + list(extra_plain)),
            ("categories", onehot, CATEGORICAL),
        ]
    )
    return Pipeline([("prep", prep), ("model", LogisticRegression(C=C, max_iter=max_iter))])


def logistic_coefficients(pipe: Pipeline) -> pd.Series:
    """Coefficients by input column name, sorted by absolute size (inputs are standardised, so sizes compare)."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(pipe.named_steps["model"].coef_.ravel(), index=names)
    return coef.reindex(coef.abs().sort_values(ascending=False).index)
