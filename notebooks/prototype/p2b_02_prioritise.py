"""2B prototype, phase 8: rank the rule alerts with a model, at a fixed daily capacity.

Run after p2b_01:  uv run python notebooks/prototype/p2b_02_prioritise.py
Time split on alert days: train days 1-6, validation 7-8, test 9-10.
Compared rankings: number of rules fired (baseline), logistic regression, gradient boosting;
and gradient boosting without the ACH share (to check the simulator artefact).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aml_common import load_df, load_transactions, precision_at_k, write_report

try:
    from lightgbm import LGBMClassifier
    def make_gbm():
        return LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, verbose=-1)
except ImportError:  # fallback if LightGBM is not installed
    from sklearn.ensemble import HistGradientBoostingClassifier
    def make_gbm():
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05)

TOP_K = 50   # alerts reviewed first each day (subset of the daily capacity)
out = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

alerts = load_df("alerts")
tx = load_transactions()
g = tx[~tx["is_self"]]

# extra behavioural features per account-day (only same-day information: no look-ahead)
per = g.groupby(["src", "day"]).agg(n_ccy=("pay_ccy", "nunique"), n_fmt=("fmt", "nunique"),
                                    max_amount=("amount_paid", "max"))
per["cross_ccy"] = g.assign(c=g["pay_ccy"] != g["recv_ccy"]).groupby(["src", "day"])["c"].mean()
per.index.names = ["account", "day"]
X_all = alerts.merge(per.reset_index(), on=["account", "day"], how="left").fillna(0)
X_all["log_amount_out"] = np.log1p(X_all["amount_out"])
X_all["log_amount_in"] = np.log1p(X_all["amount_in"])
X_all["log_max_amount"] = np.log1p(X_all["max_amount"])

features = ["n_out", "distinct_out", "n_in", "distinct_in", "n_round_trip", "n_rules",
            "log_amount_out", "log_amount_in", "log_max_amount", "n_ccy", "n_fmt", "cross_ccy", "share_ach"]
day_num = (X_all["day"] - X_all["day"].min()).dt.days + 1
train, val, test = X_all[day_num <= 6], X_all[day_num.between(7, 8)], X_all[day_num >= 9]
log("alerts train / val / test:", len(train), len(val), len(test))
log("positives train / val / test:", int(train.label.sum()), int(val.label.sum()), int(test.label.sum()))


def evaluate(name, score_fn, data):
    pr_auc = average_precision_score(data["label"], score_fn(data)) if data["label"].sum() else float("nan")
    p_at_k = np.mean([precision_at_k(d["label"].to_numpy(), score_fn(d), TOP_K) for _, d in data.groupby("day")])
    log(f"{name:<32} PR-AUC={pr_auc:.3f}  precision@{TOP_K}/day={p_at_k:.3f}")


rng = np.random.default_rng(0)
log("\n--- test (days 9-10), base rate of alerts:", round(test["label"].mean(), 4))
evaluate("random order", lambda d: rng.random(len(d)), test)
evaluate("number of rules (baseline)", lambda d: d["n_rules"] + 1e-3 * d["distinct_out"], test)

logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
logit.fit(train[features], train["label"])
evaluate("logistic regression", lambda d: logit.predict_proba(d[features])[:, 1], test)

gbm = make_gbm().fit(train[features], train["label"])
evaluate("gradient boosting", lambda d: gbm.predict_proba(d[features])[:, 1], test)

no_ach = [f for f in features if f != "share_ach"]
gbm2 = make_gbm().fit(train[no_ach], train["label"])
evaluate("gradient boosting without ACH", lambda d: gbm2.predict_proba(d[no_ach])[:, 1], test)

# below-the-threshold check: alerts ranked outside the top-k, sampled at random
scores = gbm.predict_proba(test[features])[:, 1]
test = test.assign(score=scores, rank=test.assign(s=scores).groupby("day")["s"].rank(ascending=False))
below = test[test["rank"] > TOP_K]
n = min(300, len(below))
sample = below.sample(n, random_state=0) if n else below
k = int(sample["label"].sum())
upper = 1 - 0.05 ** (1 / n) if (n and k == 0) else float("nan")
log(f"\nbelow-the-threshold sample: n={n}, true cases found={k}",
    f"| 95% upper bound on miss rate (rule of three) = {upper:.4f}" if k == 0 and n else "")
write_report("p2b_02_prioritise", out)
