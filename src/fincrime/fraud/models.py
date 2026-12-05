"""Project 2A, step 4: gradient-boosted trees with LightGBM.

Why gradient boosting, and why LightGBM
---------------------------------------
- Boosting builds trees ONE AFTER THE OTHER, each new tree correcting the errors of the current ensemble (it fits
  the gradient of the loss). A random forest builds deep trees INDEPENDENTLY and averages them. On tabular data with
  many weak, interacting signals (here ~450 columns), boosting is usually the more accurate of the two; the forest is
  more robust to settings and is a useful sanity comparison.
- Compared with a linear model (step 2), trees handle what the logistic regression could not: thresholds ("risky if
  less than one hour since the previous payment"), interactions ("many recent payments AND a new device"), missing
  values (each split learns which side NaN goes to), and any monotone transformation of a column gives the same
  trees, so no log, no scaling, no imputation is needed.
- LightGBM vs XGBoost vs CatBoost: the three are mature boosting libraries with close accuracy on most tabular
  problems. LightGBM is chosen for speed and memory on a laptop: it bins every column into at most 255 values
  (histogram algorithm) and grows trees leaf by leaf, where the loss drops most, so it trains fast on 414 000 rows x
  ~450 columns. It also handles pandas "category" columns natively. CatBoost would be the natural alternative if the
  categorical columns dominated (its ordered target statistics are strong there); XGBoost with its histogram method
  is comparable but usually slower on CPU. (Community: the 2019 winning team blended several boosting libraries.)

Settings (fixed before looking at results, not tuned on test)
-------------------------------------------------------------
- learning_rate 0.05 with early stopping: small steps, and training stops when the validation PR-AUC has not improved
  for 200 rounds; the number of trees is therefore chosen on validation, never on test.
- num_leaves 63: trees with up to 63 leaves capture interactions of a few columns; much larger trees overfit.
- min_child_samples 100: a leaf must contain at least 100 training rows. With 3.5 % fraud, smaller leaves would
  often contain 0 to 3 frauds and learn noise.
- feature_fraction 0.5: each tree sees a random half of the columns. The 339 V columns are strongly correlated; this
  decorrelates the trees (like a random forest) and halves training time.
- bagging_fraction 0.8 every round: each tree sees a random 80 % of the rows (less overfitting).
- lambda_l2 1.0: small L2 penalty on leaf values (same role as in the logistic regression).
- objective binary, metric average_precision (= PR-AUC), no class weights: we want a ranking and honest
  probabilities (calibration is step 5).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from fincrime.fraud.data import AMOUNT_COL, MISSING_TOKEN
from fincrime.fraud.features import behaviour_feature_names

LGB_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 0,
    "verbose": -1,
}
MAX_ROUNDS = 5000
EARLY_STOPPING = 200

# ---------------------------------------------------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------------------------------------------------
# A = everything a payment carries by itself: amount, hour, Vesta's C / D / M / V columns, distances, the numeric
#     identity columns id_01-id_11, card attributes card2/3/5 and addr2 (codes of bank / country type: attributes of
#     the card, not of the customer), and the step-1 categories. Trees can use numeric codes directly: a split
#     "card3 = 150 or not" is a valid rule even if 150 is a code.
# B = A + the step-3 behavioural features (+ uid_partial, so trees can trust partial-uid features less).
# C = B + the columns that IDENTIFY a customer: card1, addr1, D1n. Not a candidate for production: it is built only
#     to MEASURE memorisation (if C beats B mainly on "known with fraud" customers, the gain is memory, not detection).
CATEGORICAL = [
    "ProductCD", "card4", "card6", "M4", "p_email_provider", "r_email_provider",
    "DeviceType", "os_family", "browser_family", "device_brand",
]
NUMERIC_BASE = (
    [AMOUNT_COL, "hour", "has_identity", "amt_has_sub_cent", "dist1", "dist2", "card2", "card3", "card5", "addr2"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + ["M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9"]
    + [f"id_{i:02d}" for i in range(1, 12)]
)
V_COLUMNS = [f"V{i}" for i in range(1, 340)]
IDENTIFIERS = ["card1", "addr1", "D1n"]


def feature_sets() -> dict[str, list[str]]:
    a = NUMERIC_BASE + V_COLUMNS + CATEGORICAL
    b = a + behaviour_feature_names() + ["uid_partial"]
    return {"A": a, "B": b, "C": b + IDENTIFIERS}


# ---------------------------------------------------------------------------------------------------------------------
# Categories learned on train
# ---------------------------------------------------------------------------------------------------------------------
# LightGBM reads pandas "category" columns natively. The list of categories is LEARNED on the training block (step 1,
# C2d): a value never seen in training (a new browser family in May) becomes missing at scoring time, exactly what
# would happen in production. Train, validation and test must share the SAME category list, otherwise LightGBM
# would map codes differently (it refuses mismatched categories).


def learn_categories(train: pd.DataFrame, columns: list[str]) -> dict[str, pd.CategoricalDtype]:
    dtypes = {}
    for col in columns:
        values = train[col].astype("object").where(train[col].notna(), MISSING_TOKEN)
        dtypes[col] = pd.CategoricalDtype(sorted(values.astype(str).unique()))
    return dtypes


def model_frame(df: pd.DataFrame, columns: list[str], cat_dtypes: dict[str, pd.CategoricalDtype]) -> pd.DataFrame:
    """The model's input table: numeric columns as float32, categorical columns with the TRAIN category list."""
    data = {}
    for col in columns:
        if col in cat_dtypes:
            values = df[col].astype("object").where(df[col].notna(), MISSING_TOKEN).astype(str)
            known = values.isin(cat_dtypes[col].categories)
            # unseen value -> NaN, explicitly: pandas 3 warns (and a later version will fail) if astype meets a value
            # outside the category list (this was the 1 warning of the step-4 test run)
            data[col] = values.where(known).astype(cat_dtypes[col])
        else:
            data[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return pd.DataFrame(data, index=df.index)  # built in one go (adding 450 columns one by one is slow)


def train_lgbm(
    x_train: pd.DataFrame, y_train: np.ndarray, x_valid: pd.DataFrame, y_valid: np.ndarray, params: dict | None = None
):
    """Train with early stopping on the validation PR-AUC. Returns (booster, seconds)."""
    import lightgbm as lgb  # imported here so the rest of the package works without LightGBM installed

    t0 = time.time()
    dtrain = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
    dvalid = lgb.Dataset(x_valid, label=y_valid, reference=dtrain, free_raw_data=False)
    booster = lgb.train(
        params or LGB_PARAMS,
        dtrain,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False), lgb.log_evaluation(0)],
    )
    return booster, time.time() - t0


def predict(booster, x: pd.DataFrame) -> np.ndarray:
    """Fraud scores with the number of trees chosen by early stopping."""
    return booster.predict(x, num_iteration=booster.best_iteration)


def gain_importance(booster) -> pd.Series:
    """Total gain of the splits made on each column (share of the total), largest first."""
    gain = pd.Series(booster.feature_importance(importance_type="gain"), index=booster.feature_name())
    return (gain / gain.sum()).sort_values(ascending=False)
