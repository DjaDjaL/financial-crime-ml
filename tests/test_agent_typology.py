"""Step 13: the summarize_structure tool (shape of the flows, past only) and the typology hint in get_alert.
The SQL test runs where duckdb is installed (uv --extra agent); the dispatch tests run everywhere."""

import datetime as dt
import json

import pandas as pd
import pytest

from fincrime.agent import prompts
from fincrime.agent.harness import start_case
from fincrime.agent.tools import ToolBox, assert_no_label_keys, collect_tx_ids

T = dt.datetime(2022, 9, 14, 12, 0)  # alert time
S, R = "1|A", "2|B"  # sender, receiver of the alert


def h(n):
    return T - dt.timedelta(hours=n)


# (tx_id, time, from, to): a small world with one signal of each kind before the alert, and noise after it
EDGES = [
    (1, h(50), "9|C", S), (2, h(49), "9|D", S),                    # fan-in to the sender
    (3, h(40), S, "3|X"), (4, h(39), S, "3|Y"),                    # the sender pays two accounts...
    (5, h(30), "3|X", "4|Z"), (6, h(29), "3|Y", "4|Z"),            # ...which converge on 4|Z (scatter-gather)
    (7, h(20), R, "5|M"), (8, h(19), "5|M", S),                    # receiver -> 5|M -> sender (2 hops)
    (9, h(18), R, "6|N"), (10, h(17), "6|N", "7|O"), (11, h(16), "7|O", S),  # receiver -> 6|N -> 7|O -> sender
    (12, h(15), "8|P", "3|X"), (13, h(14), "8|P", "3|Y"),          # 8|P pays two of the sender's payees
    (14, h(12), "9|E", R), (15, h(11), "9|F", R),                  # the receiver's payers...
    (16, h(30), "9|G", "9|E"), (17, h(29), "9|G", "9|F"),          # ...both fed by 9|G (common source)
    (18, T + dt.timedelta(hours=1), "3|X", "4|Z"),                 # after the alert: never visible
    (19, h(100), "3|Y", "4|Z"),                                    # outside the 72 h window
]


def test_structure_sql_sees_each_shape_and_only_the_past(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from fincrime.agent.case_store import ALERT_COLUMNS, CaseStore, build_case_store

    rows = [{"tx_id": i, "timestamp": t, "from_key": f, "to_key": to, "from_entity_type": "Corporation",
             "to_entity_type": "Corporation", "amount_paid": 100.0, "payment_currency": "US Dollar",
             "amount_received": 100.0, "receiving_currency": "US Dollar", "amount_usd": 100.0,
             "payment_format": "ACH", "self_transfer": 0} for i, t, f, to in EDGES]  # fmt: skip
    rows.append({**rows[0], "tx_id": 99, "timestamp": T, "from_key": S, "to_key": R})  # the alerted payment
    base = tmp_path / "base"
    base.mkdir()
    pd.DataFrame(rows).to_parquet(base / "part-0.parquet", index=False)
    alert = pd.DataFrame([{**{k: v for k, v in rows[-1].items() if k in ALERT_COLUMNS}, "alert_id": "T-99",
                           "split": "test", "score_final": 0.9, "probability": 0.9, "reasons": "[]"}])  # fmt: skip
    build_case_store(base, tmp_path / "s.duckdb", alert[ALERT_COLUMNS], "1GB", 2, tmp_path / "tmp")
    st = CaseStore(tmp_path / "s.duckdb")
    out = st.structure(S, R, T, 72)
    assert out["sender_flows"]["distinct_payers"] == 4  # 9|C, 9|D, 5|M, 7|O
    assert out["sender_flows"]["distinct_payees"] == 2
    assert out["receiver_flows"]["distinct_payers"] == 2 and out["receiver_flows"]["distinct_payees"] == 2
    conv = out["sender_payees_converging_on"]
    assert conv[0]["destination"] == "4|Z" and conv[0]["intermediaries"] == 2  # tx 18 (future) and 19 (old) ignored
    assert out["receiver_payers_fed_by"][0] == {"source": "9|G", "intermediaries": 2, "usd": 200.0}
    paths = out["paths_receiver_to_sender"]
    assert paths["direct"]["count"] == 0
    assert paths["two_hops"] == [{"via": "5|M", "example_tx_ids": [7, 8]}]
    assert paths["three_hops"] == [{"example_tx_ids": [9, 10, 11]}]
    assert out["other_accounts_paying_2plus_of_sender_payees"] == 1  # 8|P
    assert 18 not in collect_tx_ids(out) and 99 not in collect_tx_ids(out)
    st.close()


class FakeStore:
    def alert(self, alert_id):
        return {"alert_id": alert_id, "tx_id": 99, "timestamp": T, "from_key": S, "to_key": R,
                "from_entity_type": "Corporation", "to_entity_type": "Corporation", "amount_usd": 100.0,
                "amount_paid": 100.0, "payment_currency": "US Dollar", "amount_received": 100.0,
                "receiving_currency": "US Dollar", "payment_format": "ACH", "probability": 0.9,
                "reasons": json.dumps([{"feature": "new_pair", "value": 1.0, "contribution": 2.0}])}  # fmt: skip

    def structure(self, sender, receiver, cut, hours):
        return {"window_hours": hours, "sender": sender, "receiver": receiver, "cut": str(cut),
                "paths_receiver_to_sender": {"two_hops": [{"via": "5|M", "example_tx_ids": [7, 8]}]}}


def test_structure_tool_dispatch_and_citable_ids():
    box = ToolBox(FakeStore(), "T-99", structure=True)
    text, err = box.call("summarize_structure", {"hours": 999})
    out = json.loads(text)
    assert not err and out["window_hours"] == 168 and out["sender"] == S and out["cut"].startswith("2022-09-14 12:00")
    assert {7, 8} <= box.seen_ids  # the path's transactions can be cited as evidence
    assert ToolBox(FakeStore(), "T-99").call("summarize_structure", {})[1]  # tool off -> error
    assert "summarize_structure" in [t["name"] for t in start_case(box, "agent").tools]
    assert "summarize_structure" not in [t["name"] for t in start_case(ToolBox(FakeStore(), "T-99"), "agent").tools]


def test_typology_hint_in_get_alert_and_prompt():
    hint = [{"typology": "FAN-IN", "probability": 0.7}, {"typology": "GATHER-SCATTER", "probability": 0.2}]
    out = ToolBox(FakeStore(), "T-99", typology_hint=hint).get_alert()
    assert out["typology_classifier_guess"]["top"] == hint
    assert_no_label_keys(out)
    assert "typology_classifier_guess" not in ToolBox(FakeStore(), "T-99").get_alert()
    sysp = prompts.build_system(structure=True, typology_hint=True)
    assert sysp.count("How to work:") == 1 and "summarize_structure" in sysp and "typology_classifier_guess" in sysp
    assert prompts.build_system(past_cases=True, model_card="CARD") == prompts.build_system(
        past_cases=True, model_card="CARD", structure=False)  # step-12 prompts unchanged
