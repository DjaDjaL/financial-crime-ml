"""The DuckDB case store: label-free and past-only (fincrime.agent.case_store). Runs where duckdb is installed."""

import datetime as dt
import json

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from fincrime.agent.case_store import ALERT_COLUMNS, CaseStore, build_case_store, check_no_labels  # noqa: E402
from fincrime.agent.tools import ToolBox  # noqa: E402

T = dt.datetime(2022, 9, 1, 12, 0)  # alert time


def tx(i, t, f, to, usd):
    return {"tx_id": i, "timestamp": t, "from_key": f, "to_key": to, "from_entity_type": "Corporation",
            "to_entity_type": "Individual", "amount_paid": usd, "payment_currency": "US Dollar",
            "amount_received": usd, "receiving_currency": "US Dollar", "amount_usd": usd, "payment_format": "ACH",
            "self_transfer": 0, "is_laundering": 1, "attempt_id": 7, "pattern_type": "FAN-IN", "pattern_detail": "x"}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("cs")
    rows = [tx(1, T - dt.timedelta(hours=2), "9|C", "1|A", 100.0),
            tx(2, T - dt.timedelta(hours=1), "9|D", "1|A", 200.0),
            tx(3, T, "1|A", "2|B", 250.0),  # the alerted payment
            tx(4, T + dt.timedelta(hours=1), "1|A", "2|B", 50.0),  # AFTER the alert: must never be visible
            tx(5, dt.datetime(2022, 8, 25, 9, 0), "1|A", "2|B", 10.0),  # old pair history
            tx(6, T, "2|B", "1|A", 5.0)]  # same minute as the alert: not strictly before, not visible
    base = d / "aml_all_base.parquet"
    base.mkdir()
    pd.DataFrame(rows).to_parquet(base / "part-0.parquet", index=False)
    alert = pd.DataFrame([{**{k: v for k, v in rows[2].items() if k in ALERT_COLUMNS}, "alert_id": "T-3",
                           "split": "test", "score_final": 0.9, "probability": 0.95,
                           "reasons": json.dumps([{"feature": "new_pair", "value": 1.0, "contribution": 3.0}])}])
    db = d / "store.duckdb"
    with pytest.raises(ValueError):  # labels in the alerts table are refused
        build_case_store(base, db, alert.assign(eval_is_laundering=1), "1GB", 2, d / "tmp")
    info = build_case_store(base, db, alert[ALERT_COLUMNS], "1GB", 2, d / "tmp")
    assert info["transactions"] == 6 and info["alerts"] == 1
    s = CaseStore(db)
    yield s, db
    s.close()


def test_store_has_no_label_columns(store):
    s, db = store
    check_no_labels(db)
    cols = {c for (c,) in s.con.execute("SELECT column_name FROM information_schema.columns").fetchall()}
    assert not cols & {"is_laundering", "attempt_id", "pattern_type", "pattern_detail"}


def test_queries_see_only_the_past(store):
    s, _ = store
    lst = s.transactions("1|A", T, "both", 28, 10)
    assert {t["tx_id"] for t in lst["transactions"]} == {1, 2, 5}  # not 3 (the alert), 4 (after), 6 (same minute)
    prof = s.account_profile("1|A", T)
    assert prof["sent"]["count_since_data_start"] == 1 and prof["received"]["count_since_data_start"] == 2
    assert prof["received"]["new_counterparties_last_72h"] == 2 and prof["sent"]["new_counterparties_last_72h"] == 0
    pair = s.pair_history("1|A", "2|B", T, 10)
    assert pair["total_payments"] == 1 and pair["transactions"][0]["tx_id"] == 5
    up = s.upstream("1|A", T, 72, 10)
    assert up["distinct_payers"] == 2 and {p["payer"] for p in up["payers"]} == {"9|C", "9|D"}
    assert all(p["relationship_new_in_window"] for p in up["payers"])


def test_toolbox_on_the_real_store(store):
    s, _ = store
    box = ToolBox(s, "T-3", lookahead_hours=0)
    out = json.loads(box.call("list_transactions", {"account": "1|A", "direction": "sent", "days": 28})[0])
    assert [t["tx_id"] for t in out["transactions"]] == [5]
    later = ToolBox(s, "T-3", lookahead_hours=2)  # the lookahead experiment: tx 4 becomes visible
    out = json.loads(later.call("list_transactions", {"account": "1|A", "direction": "sent", "days": 28})[0])
    assert 4 in [t["tx_id"] for t in out["transactions"]]
