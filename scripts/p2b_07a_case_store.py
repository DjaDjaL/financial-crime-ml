"""Project 2B, step 7a on HI-Medium: everything the investigation agent needs, built once (no LLM, no API cost).

Run from the repository root (after step 6):
    uv run --extra aml --extra agent python scripts/p2b_07a_case_store.py
Reads:   data/interim/medium/models/p2b_06_final.joblib, lgbm_eval.parquet, aml_all_base.parquet, alerts_test.parquet
Writes:  data/interim/medium/alerts_valid.parquet          validation alerts (days 10-12), same columns as the test ones
         data/interim/medium/agent/case_store.duckdb       label-free transactions (sorted twice) + alerts
         data/interim/medium/agent/cases.parquet           the cases to investigate (dev = validation, test = test)
         data/interim/medium/agent/labels.parquet          the truth for those cases (evaluation only)
         reports/p2b_07a_case_store_medium.txt

Sections:
 1. Validation alerts: the final model (step 6) scores days 10-12; alerts = score above the cut-off chosen on
    validation (0.1 %), with calibrated probability and top-5 SHAP reasons. They are OUT-OF-SAMPLE for LightGBM (it
    never trained on them): later steps train the small agent on them (SFT / DPO / RL) and keep the test alerts for
    evaluation only.
 2. Cases and labels: 60 test cases stratified 30 laundering / 30 not (seeded), 20 dev cases from validation. The
    truth goes to a separate file that only the evaluation reads.
 3. The DuckDB case store (label-free, checked) and a timing check of the tool queries on the busiest accounts.
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from fincrime.agent.case_store import ALERT_COLUMNS, CaseStore, build_case_store
from fincrime.aml import final_model as fm
from fincrime.aml import model_features as mf
from fincrime.aml.data import TARGET
from fincrime.common.config import load_yaml, repo_path
from fincrime.common.report import TextReport

DETAILS = ["tx_id", "timestamp", "from_key", "to_key", "amount_usd", "amount_paid", "payment_currency",
           "amount_received", "receiving_currency", "payment_format", "from_entity_type", "to_entity_type", TARGET,
           "attempt_id", "pattern_type"]  # fmt: skip
EVAL = {TARGET: "eval_is_laundering", "attempt_id": "eval_attempt_id", "pattern_type": "eval_pattern_type"}


def validation_alerts(interim, bundle: dict, batch: int, k: int) -> pd.DataFrame:
    """Same construction as the test alerts of step 6, on the validation block, with the saved cut-off."""
    model, cats, feats, iso = bundle["model"], bundle["categories"], bundle["features"], bundle["calibrator"]
    ev = str(interim / "lgbm_eval.parquet")
    scorer = {"final": (feats, lambda b: model.predict_proba(mf.to_lgbm_frame(b, feats, cats))[:, 1])}
    va = mf.score_parquet(ev, ["tx_id"], scorer, batch, where={"block": "valid"})
    ids = va.loc[va["score_final"] >= bundle["score_cutoff"], "tx_id"].to_numpy()
    x = ds.dataset(ev, format="parquet", partitioning="hive").to_table(
        columns=["tx_id", *feats], filter=ds.field("tx_id").isin(ids.tolist())).to_pandas()  # fmt: skip
    contrib = model.predict(mf.to_lgbm_frame(x, feats, cats), pred_contrib=True)
    det = ds.dataset(str(interim / "aml_all_base.parquet"), format="parquet").to_table(
        columns=DETAILS, filter=ds.field("tx_id").isin(ids.tolist())).to_pandas()  # fmt: skip
    out = x[["tx_id"]].merge(det, on="tx_id", validate="one_to_one")
    out = out.merge(va[["tx_id", "score_final"]], on="tx_id", validate="one_to_one")
    out["probability"] = iso.predict(out["score_final"].to_numpy())
    out["reasons"] = fm.top_reasons(contrib, feats, x, k)
    return out.rename(columns=EVAL)


def main() -> None:
    rep = TextReport("p2b_07a_case_store_medium")
    t0 = time.time()
    interim = repo_path(load_yaml("configs/paths.yaml")["ibm_aml_medium"]["interim"])
    acfg, mcfg = load_yaml("configs/agent.yaml"), load_yaml("configs/model_aml.yaml")
    agent_dir = interim / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------------------------- 1. validation alerts
    rep.section("1. Validation alerts (out-of-sample for LightGBM)")
    bundle = joblib.load(interim / "models" / "p2b_06_final.joblib")
    valid = validation_alerts(interim, bundle, mcfg["score_batch_size"], mcfg["final"]["top_reasons"])
    valid.to_parquet(interim / "alerts_valid.parquet", index=False)
    test = pd.read_parquet(interim / "alerts_test.parquet")
    if "amount_received" not in test.columns:  # step 6 did not keep it: fetch it by tx_id
        extra = ds.dataset(str(interim / "aml_all_base.parquet"), format="parquet").to_table(
            columns=["tx_id", "amount_received"], filter=ds.field("tx_id").isin(test["tx_id"].tolist())).to_pandas()
        test = test.merge(extra, on="tx_id", validate="one_to_one")
    for name, a in (("valid (days 10-12)", valid), ("test (days 13-15)", test)):
        rep.log(f"{name}: {len(a):,} alerts, precision {a['eval_is_laundering'].mean():.1%}, "
                f"with a documented pattern {a['eval_pattern_type'].notna().mean():.1%}, "
                f"mean probability {a['probability'].mean():.3f}")  # fmt: skip

    # -------------------------------------------------------------------------------------------- 2. cases and labels
    rep.section("2. Cases and labels")
    valid["alert_id"], valid["split"] = "V-" + valid["tx_id"].astype(str), "dev"
    test["alert_id"], test["split"] = "T-" + test["tx_id"].astype(str), "test"
    alerts = pd.concat([valid, test], ignore_index=True)
    labels = alerts[["alert_id", *EVAL.values()]]
    labels.to_parquet(agent_dir / "labels.parquet", index=False)
    c = acfg["cases"]
    rng = np.random.default_rng(c["seed"])
    n_pos = int(round(c["n_test"] * c["positive_share"]))
    pos = test.loc[test["eval_is_laundering"] == 1, "alert_id"].to_numpy()
    neg = test.loc[test["eval_is_laundering"] == 0, "alert_id"].to_numpy()
    test_ids = np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, c["n_test"] - n_pos, replace=False)]
    dev_ids = rng.choice(valid["alert_id"].to_numpy(), c["n_dev"], replace=False)
    cases = pd.DataFrame({"alert_id": np.r_[rng.permutation(test_ids), dev_ids],
                          "split": ["test"] * len(test_ids) + ["dev"] * len(dev_ids)})  # fmt: skip
    cases.to_parquet(agent_dir / "cases.parquet", index=False)
    chk = cases.merge(labels, on="alert_id")
    for split, g in chk.groupby("split"):
        rep.log(f"{split}: {len(g)} cases, {int(g['eval_is_laundering'].sum())} laundering, "
                f"{int(g['eval_pattern_type'].notna().sum())} in a documented pattern")  # fmt: skip
    rep.log("labels.parquet holds the truth; the case store and the agent never read it")

    # -------------------------------------------------------------------------------------------- 3. case store
    rep.section("3. DuckDB case store (label-free)")
    s = acfg["case_store"]
    t1 = time.time()
    info = build_case_store(interim / "aml_all_base.parquet", agent_dir / s["file"],
                            alerts.drop(columns=list(EVAL.values()))[ALERT_COLUMNS], s["memory_limit"], s["threads"],
                            repo_path("data/duckdb_tmp"))  # fmt: skip
    rep.log(f"{info['transactions']:,} transactions (stored twice: by sender, by receiver), {info['alerts']:,} alerts, "
            f"{info['bytes'] / 1e9:.2f} GB, built in {time.time() - t1:,.0f} s; label check passed")  # fmt: skip
    store = CaseStore(agent_dir / s["file"])
    hub = store._rows("SELECT from_key, count(*) AS n FROM tx_out GROUP BY from_key ORDER BY n DESC LIMIT 1", [])[0]
    some = store.alert(str(cases["alert_id"].iloc[0]))
    cut = pd.Timestamp(some["timestamp"]).to_pydatetime()
    for label, fn in (
        ("profile of the busiest sender", lambda: store.account_profile(hub["from_key"], cut)),
        ("7-day listing of the busiest sender", lambda: store.transactions(hub["from_key"], cut, "both", 7, 25)),
        ("pair history of an alert", lambda: store.pair_history(some["from_key"], some["to_key"], cut, 25)),
        ("72 h upstream of an alert sender", lambda: store.upstream(some["from_key"], cut, 72, 10)),
    ):
        t2 = time.time()
        out = fn()
        rep.log(f"{label}: {time.time() - t2:.3f} s, {len(json.dumps(out, default=str)):,} characters")
    rep.log(f"(busiest sender {hub['from_key']} has {hub['n']:,} payments in the data)")
    store.close()
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
