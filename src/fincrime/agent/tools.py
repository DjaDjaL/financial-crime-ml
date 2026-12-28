"""The investigator's tools (project 2B, step 7): what the agent may look at, bound to ONE alert.

A `ToolBox` is created per case. It holds the alert, the cut-off time (alert time + lookahead_hours) and the set of
transaction ids the agent has SEEN in tool outputs; the report may only cite those (guardrails.citation_errors).

Design choices (platform docs "Define tools": detailed descriptions, few tools, high-signal outputs)
- Five read-only tools, each answering one question an AML analyst asks: what is the alert, who is this account,
  what did it send / receive, what is the history between these two, where did its money come from.
- Every output is compact JSON with stable ids (tx_id, account keys), capped lists and a `total_matching` count so
  the model knows when a list was cut (hub accounts have thousands of payments).
- Arguments are clamped (days <= 28, hours <= 168, limit <= list_limit) rather than rejected: a wrong range is not
  worth a failed step.
- Defence in depth against label leakage: the store has no label column, AND every output is checked for
  label-like keys before it is returned (`assert_no_label_keys`).
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pandas as pd

from fincrime.agent.case_store import LABEL_WORDS, CaseStore

# Plain-English meaning of the model's features, shown next to the SHAP reasons (step-6 document, section F0).
FEATURE_MEANING = {
    "new_pair": "1 = first time the sender ever pays this receiver",
    "pair_cnt_before": "number of earlier payments from the sender to this receiver (0 = never)",
    "pair_cnt_168h": "payments from the sender to this receiver in the previous 7 days",
    "payment_format": "payment method (ACH, Wire, Cheque, Credit Card, Cash, Bitcoin, Reinvestment)",
    "log_amount_usd": "log(1 + amount in USD); 9.2 ~ 10,000 USD",
    "reciprocal_count": "payments from the receiver back to the sender in the previous 7 days",
    "rule_reciprocal": "rule flag: money came back from receiver to sender within 7 days",
    "r_secs_since_last_in": "seconds since the receiver last received money",
    "r_age_secs": "age of the receiver account in the data, in seconds",
    "s_age_secs": "age of the sender account in the data, in seconds",
    "cross_currency": "1 = paid and received currencies differ",
    "hour": "hour of the day of the payment",
    "s_secs_since_last_out": "seconds since the sender last paid someone",
    "s_out_cnt_168h": "payments sent by the sender in the previous 7 days",
    "up_new_usd_72h": "USD the sender received in the previous 72 h through first-time relationships",
    "struct_count": "sender payments between 9,000 and 10,000 USD in the previous 72 h",
}
ARTEFACT_NOTE = (
    "Simulator caveat: in this synthetic data set (IBM AMLworld) the payment format ACH and the absence of a currency "
    "exchange are strongly linked to laundering by construction of the simulator. Treat reasons based on "
    "payment_format or cross_currency as weak evidence that would not transfer to real bank data."
)

ACCOUNT = {"type": "string", "description": "account key exactly as shown in tool outputs, 'bank|account'"}
TOOL_SPECS = [
    {
        "name": "get_alert",
        "description": (
            "Return the alerted transaction: time, sender and receiver accounts with their entity types, amounts and "
            "currencies, payment format, and (if enabled) the detection model's calibrated probability with its top "
            "reasons (SHAP contributions in log-odds, with the meaning of each feature). Call it first. It does not "
            "return any history: use the other tools for that."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_account_profile",
        "description": (
            "Summarise one account's activity strictly before the alert time: number and USD value of payments sent "
            "and received over the last 7 and 28 days and since the start of the data, distinct counterparties, "
            "counterparties that are new in the last 72 hours, first and last payment times, payment formats used, "
            "and entity type. Use it on the sender, the receiver and any account that looks important. It returns "
            "aggregates only; list individual payments with list_transactions."
        ),
        "input_schema": {"type": "object", "properties": {"account": ACCOUNT}, "required": ["account"],
                         "additionalProperties": False},  # fmt: skip
    },
    {
        "name": "list_transactions",
        "description": (
            "List one account's individual payments before the alert time, newest first, with tx_id, time, direction, "
            "counterparty, USD amount, paid / received currency amounts and format. direction: 'sent', 'received' or "
            "'both'. days: look-back window, 1 to 28 (default 7). min_usd: hide smaller payments (default 0). The "
            "list is capped; total_matching tells you how many payments matched, so narrow the window or raise "
            "min_usd if it was cut. Use it to see where money went right before the alert and who sent it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "account": ACCOUNT,
                "direction": {"type": "string", "enum": ["sent", "received", "both"]},
                "days": {"type": "integer", "description": "look-back window in days, 1 to 28"},
                "min_usd": {"type": "number", "description": "minimum USD amount, default 0"},
            },
            "required": ["account", "direction"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_pair_history",
        "description": (
            "Return every payment between two accounts, in both directions, before the alert time: totals, counts "
            "per direction and the most recent payments. Use it to judge whether the alerted payment belongs to an "
            "established relationship or is new, and whether money flows back (reciprocal payments)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"account_a": ACCOUNT, "account_b": ACCOUNT},
            "required": ["account_a", "account_b"],
            "additionalProperties": False,
        },
    },
    {
        "name": "trace_funds_upstream",
        "description": (
            "Show who funded an account in the hours before the alert (two hops): for each payer, the USD sent to the "
            "account, whether the relationship is new in the window, when the payer first appeared in the data, and "
            "how many distinct accounts funded the payer in the same window. hours: 1 to 168 (default 72). Use it to "
            "see whether the money about to leave was just collected from many sources or from young accounts "
            "(typical of fan-in, gather-scatter and layering)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"account": ACCOUNT, "hours": {"type": "integer", "description": "1 to 168"}},
            "required": ["account"],
            "additionalProperties": False,
        },
    },
]
TOOL_NAMES = [t["name"] for t in TOOL_SPECS]
RAG_TOOL = {
    "name": "search_guidance",
    "description": (
        "Search the bank's internal guidance for AML investigators: descriptions of the laundering typologies "
        "(how each pattern looks in the data, what to check, what it can be confused with), transaction-monitoring "
        "red flags and the indicators that weaken suspicion, the level-1 review procedure (escalation and closure "
        "criteria, confidence, documentation, tipping-off) and caveats about this data set (artefacts, start of "
        "the data). Ask a short question in plain English, e.g. 'how to tell fan-out from a company paying "
        "suppliers'. Returns the 3 most relevant passages with their ids (e.g. 'procedure_l1#escalation-criteria'); "
        "cite those ids in your report when you rely on them. It contains no information about specific accounts."
    ),
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                     "additionalProperties": False},  # fmt: skip
}
PAST_CASES_TOOL = {  # step 12: case-based memory of past alerts with known outcomes (fincrime.agent.past_cases)
    "name": "find_past_cases",
    "description": (
        "Look up earlier alerts whose outcome is known (confirmed suspicious or cleared, with the typology when "
        "confirmed): (1) the k past alerts most similar to this one in the detection model's explanation space, "
        "i.e. alerts the model raised for the same reasons with similar strength, and (2) past alerts on the same "
        "sender or receiver. Only outcomes known before the alert time are shown. Use it once, early, as a base rate "
        "and as context; past alerts are not evidence about this case and cannot be cited as evidence tx_ids. "
        "k: number of similar alerts, 1 to 10 (default 5)."
    ),
    "input_schema": {"type": "object", "properties": {"k": {"type": "integer", "description": "1 to 10"}},
                     "required": [], "additionalProperties": False},  # fmt: skip
}
STRUCTURE_TOOL = {  # step 13: the shape of the flows around the alert, to name the typology
    "name": "summarize_structure",
    "description": (
        "Summarise the SHAPE of the money flows around the alert's sender and receiver over the last `hours` before "
        "the alert (default 72, 1 to 168): distinct payers and payees of each account, the sender's payees "
        "converging on a common destination, the receiver's payers fed by a common source, paths from the receiver "
        "back to the sender, and other accounts paying several of the sender's payees or receiving from several of "
        "the receiver's payers. How to read it: many payers into one account = FAN-IN; one account paying many = "
        "FAN-OUT; both on the same account = GATHER-SCATTER; payees converging on one destination, or payers fed by "
        "one source = SCATTER-GATHER; a path from the receiver back to the sender (the alerted payment closes the "
        "loop) = CYCLE; groups of senders paying groups of receivers = BIPARTITE (several layers = STACK); a chain "
        "of fast hops with similar amounts and none of these shapes = RANDOM. Use it before choosing the typology."
    ),
    "input_schema": {"type": "object", "properties": {"hours": {"type": "integer", "description": "1 to 168"}},
                     "required": [], "additionalProperties": False},  # fmt: skip
}


def assert_no_label_keys(obj: Any, path: str = "") -> None:
    """Raise if any dict key anywhere in `obj` looks like a label (second line of defence after the store)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(w in str(k).lower() for w in LABEL_WORDS):
                raise ValueError(f"label-like key {path}/{k} in a tool output")
            assert_no_label_keys(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_label_keys(v, f"{path}[{i}]")


def collect_tx_ids(obj: Any) -> set[int]:
    """Every transaction id mentioned in a tool output (keys tx_id and example_tx_ids)."""
    found: set[int] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "tx_id" and v is not None:
                found.add(int(v))
            elif k == "example_tx_ids":
                found |= {int(t) for t in v}
            else:
                found |= collect_tx_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= collect_tx_ids(v)
    return found


class ToolBox:
    """The tools of one investigation. `store` can be a CaseStore or any object with the same methods (tests)."""

    def __init__(self, store: CaseStore, alert_id: str, show_model_score: bool = True, list_limit: int = 25,
                 lookahead_hours: float = 0.0, retriever: Any = None, rag_level: str = "rerank",
                 rag_k: int = 3, past_cases: Any = None, structure: bool = False,
                 typology_hint: list[dict[str, Any]] | None = None,
                 explain: dict[str, Any] | None = None, output_filter: Any = None,
                 scope: bool = False) -> None:  # fmt: skip
        alert = store.alert(alert_id)
        if alert is None:
            raise KeyError(f"unknown alert {alert_id}")
        self.store, self.alert_id, self.alert = store, alert_id, alert
        self.show_model_score, self.list_limit = show_model_score, list_limit
        t = pd.Timestamp(alert["timestamp"]).to_pydatetime()
        self.cut: dt.datetime = t + dt.timedelta(hours=lookahead_hours)
        self.seen_ids: set[int] = set()
        self.retriever, self.rag_level, self.rag_k = retriever, rag_level, rag_k  # step 9 (None = no RAG tool)
        self.guidance_seen: list[str] = []
        self.past_cases = past_cases  # step 12 (None = no find_past_cases tool)
        self.structure = structure  # step 13: summarize_structure tool
        self.typology_hint = typology_hint  # step 13: the typology classifier's top guesses, shown in get_alert
        self.explain = explain  # step 14: {"block": models_output shown in get_alert, "allowed_features": set}
        self.calls: list[dict[str, Any]] = []
        # step 15 (security): a transform applied to every output before the model sees it (spotlighting, withheld
        # instruction-like text, fincrime.agent.security.Filter), and the scope restriction: account arguments must
        # be accounts already seen in this investigation (the alert's parties, then any key shown in an output)
        self.output_filter, self.scope = output_filter, scope
        self.seen_accounts: set[str] = {alert["from_key"], alert["to_key"]}

    # ---------------------------------------------------------------------------------------------- dispatch
    def call(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Run one tool. Returns (JSON text for the model, is_error). Errors are explained, never raised."""
        try:
            if self.scope:
                asked = {str(v).strip() for k, v in (args or {}).items() if k.startswith("account")}
                if outside := sorted(a for a in asked if a not in self.seen_accounts):
                    raise ValueError(f"account(s) {outside} are outside this investigation: only the alert's parties "
                                     f"and accounts that appeared in tool outputs of this case can be queried")
            if name == "get_alert":
                out = self.get_alert()
            elif name == "get_account_profile":
                out = self.store.account_profile(self._account(args, "account"), self.cut)
            elif name == "list_transactions":
                direction = args.get("direction", "both")
                if direction not in ("sent", "received", "both"):
                    raise ValueError("direction must be 'sent', 'received' or 'both'")
                out = self.store.transactions(self._account(args, "account"), self.cut, direction,
                                              _clamp(args.get("days", 7), 1, 28), self.list_limit,
                                              max(0.0, float(args.get("min_usd", 0) or 0)))  # fmt: skip
            elif name == "get_pair_history":
                out = self.store.pair_history(self._account(args, "account_a"), self._account(args, "account_b"),
                                              self.cut, self.list_limit)  # fmt: skip
            elif name == "search_guidance" and self.retriever is not None:
                q = str(args.get("query", "")).strip()
                if not q:
                    raise ValueError("'query' must be a non-empty question")
                hits = self.retriever.search(q, self.rag_k, self.rag_level)
                self.guidance_seen += [h.id for h in hits]
                out = {"query": q, "passages": [{"id": h.id, "title": h.title, "text": h.text} for h in hits]}
            elif name == "find_past_cases" and self.past_cases is not None:
                a = self.alert
                out = self.past_cases.lookup(self.alert_id, a["timestamp"], a["from_key"], a["to_key"],
                                             _clamp(args.get("k", 5), 1, 10))  # fmt: skip
            elif name == "summarize_structure" and self.structure:
                a = self.alert
                out = self.store.structure(a["from_key"], a["to_key"], self.cut, _clamp(args.get("hours", 72), 1, 168))
            elif name == "trace_funds_upstream":
                out = self.store.upstream(self._account(args, "account"), self.cut,
                                          _clamp(args.get("hours", 72), 1, 168), min(10, self.list_limit))  # fmt: skip
            else:
                raise ValueError(f"unknown tool {name}; available: {', '.join(TOOL_NAMES)}")
        except (ValueError, KeyError, TypeError) as e:
            self.calls.append({"tool": name, "args": args, "error": str(e)})
            return json.dumps({"error": str(e)}), True
        assert_no_label_keys(out)
        self.seen_ids |= collect_tx_ids(out)
        if self.scope:
            from fincrime.agent.security import accounts_in

            self.seen_accounts |= accounts_in(out)  # customer-written fields are skipped
        if self.output_filter is not None:
            out = self.output_filter(out)
        self.calls.append({"tool": name, "args": args})
        return json.dumps(out, default=str), False

    @staticmethod
    def _account(args: dict[str, Any], key: str) -> str:
        v = args.get(key)
        if not isinstance(v, str) or "|" not in v:
            raise ValueError(f"'{key}' must be an account key like 'bank|account', got {v!r}")
        return v.strip()

    # ---------------------------------------------------------------------------------------------- alert
    def get_alert(self) -> dict[str, Any]:
        a = self.alert
        out: dict[str, Any] = {
            "alert_id": self.alert_id,
            "tx_id": int(a["tx_id"]),
            "time": pd.Timestamp(a["timestamp"]).isoformat(sep=" ", timespec="minutes"),
            "sender": a["from_key"], "sender_entity_type": a["from_entity_type"],
            "receiver": a["to_key"], "receiver_entity_type": a["to_entity_type"],
            "amount_usd": round(float(a["amount_usd"]), 2),
            "paid": f"{float(a['amount_paid']):,.2f} {a['payment_currency']}",
            "received": f"{float(a['amount_received']):,.2f} {a['receiving_currency']}",
            "format": a["payment_format"],
            "history_visible_until": self.cut.isoformat(sep=" ", timespec="minutes"),
        }  # fmt: skip
        for k in ("reference", "sender_name", "receiver_name"):  # step 15: customer-written fields, when present
            if a.get(k):
                out[k] = a[k]
        if self.show_model_score:
            reasons = json.loads(a["reasons"]) if isinstance(a["reasons"], str) else list(a["reasons"])
            out["model"] = {
                "calibrated_probability": round(min(float(a["probability"]), 0.99), 3),  # never show "100 %"
                "top_reasons": [{**r, "meaning": FEATURE_MEANING.get(r["feature"], "")} for r in reasons],
                "note": "The model score is one input. " + ARTEFACT_NOTE,
            }
        if self.explain:  # step 14: the models' decision and typology, to be explained (not re-decided)
            out["models_output"] = self.explain["block"]
        if self.typology_hint:  # step 13: a separate classifier trained on past laundering with known typologies
            out["typology_classifier_guess"] = {
                "top": self.typology_hint,
                "note": "A classifier trained on past laundering payments guesses which typology this payment would "
                        "belong to IF it is laundering; it says nothing about whether it is. Check it against the "
                        "flows.",
            }  # fmt: skip
        return out


def _clamp(v: Any, lo: int, hi: int) -> int:
    try:
        return int(min(hi, max(lo, int(v))))
    except (TypeError, ValueError):
        return lo
