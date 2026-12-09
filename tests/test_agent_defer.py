"""Step 12 (fincrime.agent.past_cases): the past-case memory only shows outcomes known before the alert, never leaks
label-like keys or citable tx ids, and the model card / prompt builders behave."""

import datetime as dt
import json

import numpy as np
import pandas as pd

from fincrime.agent import prompts
from fincrime.agent.past_cases import PastCaseBank, band_table, build_model_card, reason_table
from fincrime.agent.tools import ToolBox, assert_no_label_keys, collect_tx_ids

T0 = dt.datetime(2022, 9, 12, 12, 0)
R = json.dumps([{"feature": "new_pair", "value": 1.0, "contribution": 2.0}])


def make_bank() -> tuple[pd.DataFrame, pd.DataFrame]:
    bank = pd.DataFrame({
        "alert_id": ["V-1", "V-2", "V-3", "V-4"],
        "timestamp": [T0 - dt.timedelta(hours=h) for h in (72, 48, 30, 2)],  # V-4 is too recent (delay 24 h)
        "from_key": ["1|A", "9|X", "1|A", "1|A"], "to_key": ["2|B", "9|Y", "9|Z", "2|B"],
        "amount_usd": [100.0, 200.0, 300.0, 400.0], "payment_format": ["ACH"] * 4,
        "probability": [0.9, 0.3, 0.8, 0.95], "reasons": [R] * 4,
        "outcome": [1, 0, 0, 1], "typology": ["FAN-OUT", None, None, "CYCLE"]})  # fmt: skip
    vec = pd.DataFrame({"alert_id": ["V-1", "V-2", "V-3", "V-4", "T-9"],
                        "v_a": [1.0, 5.0, 1.1, 1.0, 1.0], "v_b": [0.0, 5.0, 0.1, 0.0, 0.0]})  # fmt: skip
    return bank, vec


def test_only_outcomes_known_before_the_alert_are_used():
    bank, vec = make_bank()
    pcb = PastCaseBank(bank, vec, delay_hours=24, k=5)
    assert pcb.available(T0) == 3  # V-4 (2 h before) is not known yet
    i, d = pcb.similar("T-9", T0, 2)
    assert list(pcb.bank.loc[i, "alert_id"]) == ["V-1", "V-3"] and d[0] <= d[1]
    out = pcb.lookup("T-9", T0, "1|A", "2|B", k=5)
    ids = [a["past_alert_id"] for a in out["similar_past_alerts"]["alerts"]]
    assert "V-4" not in ids and len(ids) == 3
    same = out["past_alerts_on_same_accounts"]
    assert [a["past_alert_id"] for a in same["alerts"]] == ["V-3", "V-1"]  # most recent first, V-4 hidden
    assert same["confirmed_suspicious"] == 1 and same["cleared"] == 1
    assert pcb.available(T0 - dt.timedelta(days=10)) == 0
    assert pcb.lookup("T-9", T0 - dt.timedelta(days=10), "1|A", "2|B")["similar_past_alerts"]["alerts"] == []


def test_tool_output_has_no_label_keys_and_no_citable_ids():
    bank, vec = make_bank()
    out = PastCaseBank(bank, vec).lookup("T-9", T0, "1|A", "2|B")
    assert_no_label_keys(out)
    assert collect_tx_ids(out) == set()
    confirmed = [a for a in out["similar_past_alerts"]["alerts"] if a["outcome"] == "confirmed suspicious"]
    assert confirmed[0]["typology"] == "FAN-OUT"
    assert all("typology" not in a for a in out["similar_past_alerts"]["alerts"] if a["outcome"] == "cleared")


def test_features_for_the_analysis():
    bank, vec = make_bank()
    f = PastCaseBank(bank, vec).features("T-9", T0, ["1|A", "2|B"], k=2)
    assert f["n_available"] == 3 and f["knn_rate"] == 0.5 and f["same_confirmed"] == 1 and f["same_cleared"] == 1


class FakeStore:
    def alert(self, alert_id):
        return {"alert_id": alert_id, "tx_id": 9, "timestamp": T0, "from_key": "1|A", "to_key": "2|B"}


def test_toolbox_dispatch():
    bank, vec = make_bank()
    box = ToolBox(FakeStore(), "T-9", past_cases=PastCaseBank(bank, vec))
    text, err = box.call("find_past_cases", {"k": 50})
    assert not err and len(json.loads(text)["similar_past_alerts"]["alerts"]) == 3
    text, err = ToolBox(FakeStore(), "T-9").call("find_past_cases", {})
    assert err and "unknown tool" in text


def test_model_card_and_prompt():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.95, 0.85, 0.3, 0.1, 0.5, 0.45])
    bands = band_table(y, p, (0, 0.4, 0.8, 1.0000001))
    assert list(bands["alerts"]) == [2, 2, 2] and bands["share_laundering"].iloc[-1] == 1.0
    reasons = reason_table(pd.Series([R] * 6), y)
    typ = pd.DataFrame({"typology": ["FAN-OUT"], "laundering_payments": [40], "share_alerted": [0.2]})
    card = build_model_card(bands, typ, reasons, 0.5, 6, "test period")
    assert "FAN-OUT: 20%" in card and "base rates" in card and "new_pair" in card
    sysp = prompts.build_system(past_cases=True, model_card=card)
    assert sysp.count("How to work:") == 1 and "MODEL CARD" in sysp and "find_past_cases" in sysp
    assert sysp.index("MODEL CARD") < sysp.index("How to work:")
