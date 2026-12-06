"""Project 2A, step 8: the whole decision chain of steps 4-7 as ONE object that scores a payment in real time.

What a production scorer must do, for one payment arriving now
--------------------------------------------------------------
1. Build the model's input row exactly as in training: the 407 columns of feature set A, numeric as float32,
   categorical with the TRAINING category list (models.model_frame). Same code as training = no training/serving skew
   (a classic production bug: the model is fed slightly different inputs than it learned on).
2. Raw score: the LightGBM booster of step 4 (sum of 1,021 trees, converted to a probability).
3. Calibrated probability: Platt scaling learned on validation at step 5, p = 1 / (1 + exp(-(a logit(s) + b))).
   Only two numbers (a, b) to store, which is one more reason Platt is convenient in production.
4. Action: accept / review / block by expected cost (step 6), with the blocking floor of step 6e. ONE change: the
   daily review capacity of step 6 sorted a whole day at once, which is impossible live (at 10 am the rest of the day
   is unknown). Live, a payment is reviewed when its saving is above a THRESHOLD learned on validation so that about
   1 % of payments pass it (the "rolling quota" of the step 5-7 document). Step 8 checks on test that this online
   rule stays close to the daily-capacity one.
5. Reasons: the 5 largest SHAP contributions (step 7), so that an analyst sees WHY the payment is flagged.

Everything that is not the booster is stored in one small JSON file (ScorerConfig), so the scorer can be rebuilt
anywhere from two files: the booster text file and the JSON. MLflow packages those two files (mlflow_model.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fincrime.fraud.decision import ACCEPT, ACTION_NAMES, BLOCK, REVIEW, Costs, expected_costs
from fincrime.fraud.models import model_frame

BOOSTER_FILE = "booster.txt"
CONFIG_FILE = "scorer_config.json"


@dataclass
class ScorerConfig:
    columns: list[str]  # model input columns, in the training order
    categories: dict[str, list[str]]  # categorical column -> training category list
    platt_a: float  # Platt scaling learned on validation (step 5)
    platt_b: float
    costs: dict[str, float]  # configs/costs.yaml at packaging time (step 6)
    block_floor: float  # step 6e
    review_saving_threshold: float  # online stand-in for the daily capacity (this step)
    n_reasons: int = 5
    info: dict[str, str] = field(default_factory=dict)  # model version, training dates, ... (for /health)

    def cat_dtypes(self) -> dict[str, pd.CategoricalDtype]:
        return {c: pd.CategoricalDtype(v) for c, v in self.categories.items()}


def platt_transform(score: np.ndarray, a: float, b: float) -> np.ndarray:
    s = np.clip(np.asarray(score, dtype="float64"), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(a * np.log(s / (1 - s)) + b)))


def saving_of_review(p: np.ndarray, amount: np.ndarray, costs: Costs, block_floor: float) -> np.ndarray:
    """Cost of the best action without review minus the review cost (blocking only allowed when p >= floor)."""
    exp = expected_costs(p, amount, costs)
    exp[np.asarray(p) < block_floor, BLOCK] = np.inf
    return np.minimum(exp[:, ACCEPT], exp[:, BLOCK]) - exp[:, REVIEW]


def choose_saving_threshold(p: np.ndarray, amount: np.ndarray, costs: Costs, block_floor: float) -> float:
    """Saving above which a payment is reviewed, so that `daily_review_capacity_share` of payments are (on average).

    Learned on validation (out-of-fold probabilities). Never below 0: a review is only worth it if it saves money.
    """
    saving = saving_of_review(p, amount, costs, block_floor)
    q = float(np.quantile(saving, 1 - costs.daily_review_capacity_share))
    return max(q, 0.0)


def online_actions(
    p: np.ndarray, amount: np.ndarray, costs: Costs, block_floor: float, saving_threshold: float
) -> np.ndarray:
    """Decision for each payment on its own (no look at the rest of the day)."""
    exp = expected_costs(p, amount, costs)
    exp[np.asarray(p) < block_floor, BLOCK] = np.inf
    actions = np.where(exp[:, BLOCK] < exp[:, ACCEPT], BLOCK, ACCEPT)
    saving = np.minimum(exp[:, ACCEPT], exp[:, BLOCK]) - exp[:, REVIEW]
    actions[(saving > 0) & (saving >= saving_threshold)] = REVIEW
    return actions


class FraudScorer:
    """Booster + config -> probability, action and reasons for a batch of payments (one row per payment)."""

    def __init__(self, booster, config: ScorerConfig):
        self.booster = booster
        self.config = config
        self.costs = Costs(**config.costs)
        self._cat_dtypes = config.cat_dtypes()

    # ------------------------------------------------------------------ persistence (two plain files)
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / BOOSTER_FILE))
        (folder / CONFIG_FILE).write_text(json.dumps(asdict(self.config), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> FraudScorer:
        import lightgbm as lgb

        folder = Path(folder)
        config = ScorerConfig(**json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8")))
        return cls(lgb.Booster(model_file=str(folder / BOOSTER_FILE)), config)

    # ------------------------------------------------------------------ scoring
    def inputs(self, payments: pd.DataFrame) -> pd.DataFrame:
        """Model input table; a column absent from the request is treated as missing (as in training).

        Same result as models.model_frame (used in training), with a fast path for the ~400 numeric columns:
        one conversion of the whole block instead of one per column (matters when scoring one payment at a time).
        """
        frame = payments.reindex(columns=self.config.columns)
        numeric = [c for c in self.config.columns if c not in self._cat_dtypes]
        try:
            num = frame[numeric].astype("float32")
        except (TypeError, ValueError):  # a text value in a numeric field: slow but tolerant path
            num = model_frame(frame, numeric, {})
        cats = model_frame(frame, list(self._cat_dtypes), self._cat_dtypes)
        return pd.concat([num, cats], axis=1)[self.config.columns]

    def score(self, payments: pd.DataFrame, with_reasons: bool = True) -> pd.DataFrame:
        x = self.inputs(payments)
        raw = self.booster.predict(x)
        p = platt_transform(raw, self.config.platt_a, self.config.platt_b)
        amount = pd.to_numeric(payments.get("TransactionAmt", pd.Series(np.nan, index=payments.index)),
                               errors="coerce").fillna(0.0).to_numpy()
        actions = online_actions(p, amount, self.costs, self.config.block_floor, self.config.review_saving_threshold)
        out = pd.DataFrame({"score_raw": raw, "p_fraud": p, "action": [ACTION_NAMES[int(a)] for a in actions],
                            "expected_loss_if_accepted": p * amount}, index=payments.index)
        if with_reasons:
            out["reasons"] = self.reasons(x)
        return out

    def reasons(self, x: pd.DataFrame) -> list[list[dict]]:
        """Top SHAP contributions per payment (log-odds), largest absolute first."""
        contrib = self.booster.predict(x, pred_contrib=True)[:, :-1]
        k = self.config.n_reasons
        result = []
        for i in range(len(x)):
            top = np.argsort(-np.abs(contrib[i]), kind="stable")[:k]
            result.append([{"feature": x.columns[j], "value": _plain(x.iat[i, j]),
                            "contribution": round(float(contrib[i, j]), 4)} for j in top])
        return result


def _plain(value):
    """JSON-friendly cell value: NaN -> None, numpy numbers -> Python numbers, categories -> str."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value if isinstance(value, int | float) else str(value)
