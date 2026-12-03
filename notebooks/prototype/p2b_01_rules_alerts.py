"""2B prototype, phase 7: rule-based alerts on IBM HI-Small (days 1-10).

Run from the repo root:  uv run python notebooks/prototype/p2b_01_rules_alerts.py
Output: data/interim/alerts.parquet and reports/p2b_01_rules_alerts.txt

Alert = (account, day) where at least one rule fires.
Label = the account sent or received at least one laundering transaction that day.
Thresholds are calibrated on days 1-6 only, to a fixed daily alert budget (analyst capacity).
"""
import numpy as np
import pandas as pd

from aml_common import load_patterns, load_transactions, save_df, write_report

CAPACITY_PER_DAY = 200          # alerts the team can review per day (assumption)
CALIBRATION_END = pd.Timestamp("2022-09-06")

out = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

tx = load_transactions()
graph_tx = tx[~tx["is_self"]]
log("transactions days 1-10:", len(tx), "| without self-transactions:", len(graph_tx))

# ---- account-day features (what a rule engine typically aggregates)
sent = graph_tx.groupby(["src", "day"]).agg(n_out=("dst", "size"), distinct_out=("dst", "nunique"),
                                            amount_out=("amount_paid", "sum"))
recv = graph_tx.groupby(["dst", "day"]).agg(n_in=("src", "size"), distinct_in=("src", "nunique"),
                                            amount_in=("amount_paid", "sum"))
sent.index.names = recv.index.names = ["account", "day"]
feat = sent.join(recv, how="outer").fillna(0)

# round trip: A -> B and B -> A within the same or next day
pairs = graph_tx[["src", "dst", "day"]].drop_duplicates()
back = pairs.rename(columns={"src": "dst", "dst": "src", "day": "day_back"})
rt = pairs.merge(back, on=["src", "dst"])
rt = rt[(rt["day_back"] >= rt["day"]) & (rt["day_back"] <= rt["day"] + pd.Timedelta(days=1))]
round_trip = rt.groupby(["src", "day"]).size().rename("n_round_trip")
round_trip.index.names = ["account", "day"]
feat = feat.join(round_trip, how="left").fillna({"n_round_trip": 0})

# label
laund = graph_tx[graph_tx["is_laundering"] == 1]
lab = pd.concat([laund[["src", "day"]].rename(columns={"src": "account"}),
                 laund[["dst", "day"]].rename(columns={"dst": "account"})]).drop_duplicates()
lab["label"] = 1
feat = feat.reset_index().merge(lab, on=["account", "day"], how="left").fillna({"label": 0})
log("account-days:", len(feat), "| with laundering:", int(feat["label"].sum()))

# ---- calibrate thresholds on days 1-6 so that the union of rules fits the budget
calib = feat[feat["day"] < CALIBRATION_END]
n_days_calib = calib["day"].nunique()
rules = {"fan_out": "distinct_out", "fan_in": "distinct_in", "round_trip": "n_round_trip"}
budget_share = CAPACITY_PER_DAY * n_days_calib / len(calib) / len(rules)
thresholds = {r: max(2.0, float(calib[c].quantile(1 - budget_share))) for r, c in rules.items()}
log("thresholds (calibrated on days 1-6):", thresholds)

for r, c in rules.items():
    feat[f"rule_{r}"] = (feat[c] >= thresholds[r]).astype(int)
feat["n_rules"] = feat[[f"rule_{r}" for r in rules]].sum(axis=1)
alerts = feat[feat["n_rules"] > 0].copy()
alerts["alert_id"] = np.arange(len(alerts))

# ---- metrics
per_day = alerts.groupby("day").agg(alerts=("label", "size"), true_alerts=("label", "sum"))
per_day["precision"] = per_day["true_alerts"] / per_day["alerts"]
log("\nalerts per day:"); log(per_day.to_string())
log("\noverall precision of alerts:", round(alerts["label"].mean(), 4),
    "| base rate of account-days:", round(feat["label"].mean(), 5))
for r in rules:
    a = alerts[alerts[f"rule_{r}"] == 1]
    log(f"rule {r}: alerts={len(a)}, precision={a['label'].mean():.4f}")

# coverage of laundering transactions: sender or receiver alerted that day
alert_keys = set(zip(alerts["account"], alerts["day"]))
laund_cov = laund.apply(lambda t: (t["src"], t["day"]) in alert_keys or (t["dst"], t["day"]) in alert_keys, axis=1)
log("\nlaundering transactions covered by an alert:", round(laund_cov.mean(), 3))

# coverage by pattern type (via the patterns file)
pat = load_patterns()
pat = pat[pat["day"] <= tx["day"].max()]
pat["covered"] = [(s, d) in alert_keys or (t, d) in alert_keys for s, t, d in zip(pat["src"], pat["dst"], pat["day"])]
by_pattern = pat.groupby("pattern_id").agg(pattern_type=("pattern_type", "first"), any_covered=("covered", "max"))
log("\nshare of patterns touched by at least one alert, by type:")
log(by_pattern.groupby("pattern_type")["any_covered"].agg(["mean", "size"]).sort_values("mean").to_string())

# ACH artefact check: how much of the precision comes from ACH-heavy accounts?
ach = graph_tx.assign(is_ach=graph_tx["fmt"].eq("ACH")).groupby(["src", "day"])["is_ach"].mean()
ach.index.names = ["account", "day"]
alerts = alerts.merge(ach.rename("share_ach").reset_index(), on=["account", "day"], how="left").fillna({"share_ach": 0})
log("\nprecision of alerts with / without ACH activity:",
    round(alerts.loc[alerts["share_ach"] > 0, "label"].mean(), 4), "/",
    round(alerts.loc[alerts["share_ach"] == 0, "label"].mean(), 4))

save_df(alerts, "alerts")
save_df(feat, "account_days")
write_report("p2b_01_rules_alerts", out)
