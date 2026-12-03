"""2A prototype, phases 1-3: IEEE-CIS card fraud, time split, baselines and a first gradient boosting model.

Run from the repo root:  uv run python notebooks/prototype/p2a_01_baseline.py
Output: reports/p2a_01_baseline.txt

Data choices: training files only (the Kaggle test file has no public labels).
Time split on the 182 days: train days 1-120, validation 124-150, test 154-182 (3-day gaps).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGB = False

RAW = Path("data/raw/ieee")
out = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

# ---------------------------------------------------------------- load and join
tr = pd.read_csv(RAW / "train_transaction.csv")
idt = pd.read_csv(RAW / "train_identity.csv", usecols=["TransactionID", "DeviceType", "id_30", "id_31", "DeviceInfo"])
df = tr.merge(idt, on="TransactionID", how="left")
df["has_identity"] = df["TransactionID"].isin(idt["TransactionID"]).astype(int)
float_cols = df.select_dtypes("float64").columns
df[float_cols] = df[float_cols].astype("float32")          # memory: about half
log("rows:", len(df), "| memory (MB):", round(df.memory_usage(deep=True).sum() / 1e6))

# ---------------------------------------------------------------- light cleaning (what I saw in the data)
df["day"] = (df["TransactionDT"] // 86400).astype(int)
df["hour"] = (df["TransactionDT"] // 3600 % 24).astype(int)
df["log_amt"] = np.log1p(df["TransactionAmt"])
df["amt_cents_odd"] = ((df["TransactionAmt"] * 100).round(6) % 1 != 0).astype(int)  # >2 decimals: currency conversion
df["card6"] = df["card6"].replace({"debit or credit": "other", "charge card": "other"})
df["email_provider"] = df["P_emaildomain"].fillna("missing").str.split(".").str[0].replace({"ymail": "yahoo"})
df["os_family"] = df["id_30"].fillna("missing").str.split(" ").str[0]
df["browser_family"] = df["id_31"].fillna("missing").str.split(" ").str[0]
df["device_brand"] = df["DeviceInfo"].fillna("missing").str.split(" ").str[0].str.split("-").str[0].str.upper()
df["D1n"] = df["day"] - df["D1"]      # day the card relationship started: stable over time, unlike D1
df["uid"] = df["card1"].astype(str) + "_" + df["addr1"].astype(str) + "_" + df["D1n"].astype(str)

cat_cols = ["ProductCD", "card4", "card6", "email_provider", "os_family", "browser_family", "device_brand",
            "DeviceType", "M4", "M5", "M6"]
for c in cat_cols:
    df[c] = df[c].astype("category")

num_cols = (["log_amt", "amt_cents_odd", "hour", "has_identity", "card1", "card2", "card3", "card5", "addr1",
             "dist1", "D1n"] + [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in (2, 3, 4, 10, 11, 15)]
            + [f"V{i}" for i in range(1, 340, 10)])      # 1 in 10 V columns as a first pass
features = num_cols + cat_cols

# ---------------------------------------------------------------- time split
start = df["day"].min()
rel = df["day"] - start + 1
train, val, test = df[rel <= 120], df[rel.between(124, 150)], df[rel >= 154]
features = [f for f in features if train[f].notna().any()]   # drop columns empty in train
log("train / val / test rows:", len(train), len(val), len(test))
log("fraud rate train / val / test:", *(round(x["isFraud"].mean(), 4) for x in (train, val, test)))
log("fraud rate with / without identity:", round(df.loc[df.has_identity == 1, "isFraud"].mean(), 4),
    round(df.loc[df.has_identity == 0, "isFraud"].mean(), 4))


def report(name, y, s):
    k = max(1, int(0.01 * len(y)))                     # 1 % of transactions reviewed
    recall_at_1pct = y[np.argsort(-s)[:k]].sum() / max(1, y.sum())
    log(f"{name:<28} PR-AUC={average_precision_score(y, s):.3f}  ROC-AUC={roc_auc_score(y, s):.3f}  "
        f"recall@1%={recall_at_1pct:.3f}")


y_test = test["isFraud"].to_numpy()
log("\n--- test (last month), base rate =", round(y_test.mean(), 4))
report("random", y_test, np.random.default_rng(0).random(len(y_test)))
rule = (test["log_amt"] > train["log_amt"].quantile(0.95)).astype(int) + test["has_identity"] + test["amt_cents_odd"]
report("rules (amount, identity, cents)", y_test, rule.to_numpy() + 1e-6 * test["log_amt"].to_numpy())

lr_cols = ["log_amt", "amt_cents_odd", "has_identity", "hour"] + [f"C{i}" for i in range(1, 15)]
logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
logit.fit(train[lr_cols].fillna(0), train["isFraud"])
report("logistic regression", y_test, logit.predict_proba(test[lr_cols].fillna(0))[:, 1])

if HAS_LGB:
    model = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=100,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.6, verbose=-1)
    model.fit(train[features], train["isFraud"], eval_set=[(val[features], val["isFraud"])],
              eval_metric="average_precision", callbacks=[lgb.early_stopping(200, verbose=False)])
    log("best number of trees:", model.best_iteration_)
else:
    model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, categorical_features="from_dtype")
    model.fit(train[features], train["isFraud"])
p_test = model.predict_proba(test[features])[:, 1]
report("gradient boosting", y_test, p_test)

# per-week stability on the test month
log("\nPR-AUC by week of the test period:")
wk = ((test["day"] - test["day"].min()) // 7).to_numpy()
for w in np.unique(wk):
    m = wk == w
    if y_test[m].sum():
        log(f"  week {w}: n={m.sum()}, fraud={y_test[m].mean():.4f}, PR-AUC={average_precision_score(y_test[m], p_test[m]):.3f}")

# known vs new customers (uid seen in train or not)
known = test["uid"].isin(set(train["uid"])).to_numpy()
log("\nshare of test transactions from a uid seen in train:", round(known.mean(), 3))
for name, m in (("known uid", known), ("new uid", ~known)):
    if y_test[m].sum():
        log(f"  {name}: PR-AUC={average_precision_score(y_test[m], p_test[m]):.3f}")

if HAS_LGB:
    imp = pd.Series(model.booster_.feature_importance("gain"), index=features).sort_values(ascending=False)
    log("\ntop 15 features by gain:"); log(imp.head(15).round(0).to_string())

Path("reports").mkdir(exist_ok=True)
Path("reports/p2a_01_baseline.txt").write_text("\n".join(out), encoding="utf-8")
print("\n-> report written to reports/p2a_01_baseline.txt")
