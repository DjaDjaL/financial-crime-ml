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
   is unknown). Live, a payment is reviewed when its saving is above a THRESHOLD. First run of step 8: one threshold
   learned on validation sent 1.2 % of test payments to review (up to 1.9 % on some days): the month changed, the
   threshold did not. Hence the ROLLING threshold (rolling_thresholds): each day, the threshold is recomputed from the
   savings of the previous 7 days, so that about 1 % would have passed. It needs no label (savings come from
   probabilities and amounts only), so a daily job can update it in production; the scorer reads the current value.
   A threshold keeps the AVERAGE near 1 % but not each day; a live counter (apply_daily_cap) stops the reviews of a
   day once its quota is used, which is what a team with a fixed number of analysts would do.
5. Reasons: the 5 largest SHAP contributions (step 7), so that an analyst sees WHY the payment is flagged. Only for
   payments sent to review or blocked (by default): TreeSHAP costs about 80 ms per payment with 1,021 trees, and
   nobody reads the reasons of the 98 % of payments that are accepted.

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


def rolling_thresholds(saving: np.ndarray, day: np.ndarray, target_days, share: float, window: int = 7) -> dict:
    """Threshold for each target day = saving exceeded by `share` of the payments of the previous `window` days.

    `saving` and `day` describe the history available (e.g. validation + test, no label used); for target day d,
    only days strictly before d are used (the last `window` distinct days present in the history).
    """
    day = np.asarray(day)
    days = np.unique(day)
    out = {}
    for d in target_days:
        past = days[days < d][-window:]
        mask = np.isin(day, past)
        out[int(d)] = max(float(np.quantile(saving[mask], 1 - share)), 0.0) if mask.any() else np.inf
    return out


def apply_daily_cap(review: np.ndarray, day: np.ndarray, time: np.ndarray, cap_by_day: dict) -> np.ndarray:
    """Live counter: in time order, a day's reviews stop once its cap is reached (later candidates are not reviewed).

    This is what a queue with a fixed number of analyst slots does; cap_by_day must use only past information
    (e.g. 1 % of the average daily volume of the previous days).
    """
    keep = np.zeros(len(review), dtype=bool)
    day = np.asarray(day)
    for d in np.unique(day):
        rows = np.flatnonzero((day == d) & review)
        rows = rows[np.argsort(np.asarray(time)[rows], kind="stable")]
        keep[rows[: int(cap_by_day[int(d)])]] = True
    return keep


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
        from fincrime.serving.integrity import write_manifest

        write_manifest(folder)  # step 20: the producer pins the hashes of what it wrote

    @classmethod
    def load(cls, folder: str | Path) -> FraudScorer:
        import lightgbm as lgb

        from fincrime.serving.integrity import verify

        folder = Path(folder)
        verify(folder)  # step 20: refuse a booster file that is not the one that was saved (fail-closed)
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

    def numeric_inputs(self, x: pd.DataFrame) -> np.ndarray:
        """Same table as a float matrix, categories replaced by their code (missing / unseen -> NaN).

        This is exactly what LightGBM does internally with a pandas "category" column (codes, -1 -> NaN), done once
        here: predicting from a numpy array skips LightGBM's per-call pandas checks, which dominate the time when
        scoring ONE payment. Checked in the step-8 script: same scores to the last digit.
        """
        data = x.copy()
        for c in self._cat_dtypes:
            codes = data[c].cat.codes.astype("float32")
            data[c] = codes.where(codes >= 0)
        return data.to_numpy(dtype="float64")

    def score(self, payments: pd.DataFrame, with_reasons: bool = True, reasons_for_alerts_only: bool = True
              ) -> pd.DataFrame:
        x = self.inputs(payments)
        matrix = self.numeric_inputs(x)
        raw = self.booster.predict(matrix)
        p = platt_transform(raw, self.config.platt_a, self.config.platt_b)
        amount = pd.to_numeric(payments.get("TransactionAmt", pd.Series(np.nan, index=payments.index)),
                               errors="coerce").fillna(0.0).to_numpy()
        actions = online_actions(p, amount, self.costs, self.config.block_floor, self.config.review_saving_threshold)
        out = pd.DataFrame({"score_raw": raw, "p_fraud": p, "action": [ACTION_NAMES[int(a)] for a in actions],
                            "expected_loss_if_accepted": p * amount}, index=payments.index)
        if with_reasons:
            wanted = (actions != ACCEPT) if reasons_for_alerts_only else np.ones(len(x), dtype=bool)
            reasons: list[list[dict]] = [[] for _ in range(len(x))]
            rows = np.flatnonzero(wanted)
            if len(rows):
                for i, r in zip(rows, self.reasons(x.iloc[rows], matrix[rows]), strict=True):
                    reasons[i] = r
            out["reasons"] = reasons
        return out

    def reasons(self, x: pd.DataFrame, matrix: np.ndarray | None = None) -> list[list[dict]]:
        """Top SHAP contributions per payment (log-odds), largest absolute first."""
        matrix = self.numeric_inputs(x) if matrix is None else matrix
        contrib = self.booster.predict(matrix, pred_contrib=True)[:, :-1]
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
