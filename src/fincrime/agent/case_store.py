"""The investigation data layer (project 2B, step 7): a DuckDB file the agent's tools query, past-only, label-free.

Why DuckDB (and not pandas, Spark or a vector store)
- The agent asks small questions ("all payments sent by account X before the alert"), dozens of times per case.
  pandas would need the 32 M rows in RAM (too much for 16 GB with everything else); Spark takes seconds just to start
  a job. DuckDB (`duckdb` package) is an in-process SQL database: one file, no server, columnar storage.
- Speed comes from SORTING: the transactions are stored twice, `tx_out` sorted by sender and `tx_in` sorted by
  receiver. DuckDB keeps min / max statistics per block of rows ("zone maps"), so `WHERE from_key = 'X'` only reads
  the few blocks whose range contains X, instead of scanning everything. Disk is cheap; the copy costs ~2 x the
  parquet size.
- Out-of-core: the sort spills to disk when it exceeds `memory_limit` (configs/agent.yaml), so it cannot freeze
  the PC the way the first Spark run did.

Two guarantees, enforced here and tested (tests/test_agent_case_store.py)
1. NO LABELS: the tables are built from an explicit column list that excludes is_laundering, attempt_id,
   pattern_type and pattern_detail; `check_no_labels` re-reads the schema and fails if any appears.
2. PAST ONLY: every query takes a cut-off time (the alert time, + `lookahead_hours` if configured) and only returns
   transactions strictly before it, exactly like the model's features (rangeBetween(-w, -1)).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd

TX_COLUMNS = ["tx_id", "timestamp", "from_key", "to_key", "from_entity_type", "to_entity_type", "amount_paid",
              "payment_currency", "amount_received", "receiving_currency", "amount_usd", "payment_format",
              "self_transfer"]  # fmt: skip
ALERT_COLUMNS = ["alert_id", "split", "tx_id", "timestamp", "from_key", "to_key", "amount_usd", "amount_paid",
                 "payment_currency", "amount_received", "receiving_currency", "payment_format", "from_entity_type",
                 "to_entity_type", "score_final", "probability", "reasons"]  # fmt: skip
LABEL_WORDS = ("laundering", "attempt", "pattern", "eval_")  # no column name may contain these


def _sql_path(p: str | Path) -> str:
    """DuckDB wants forward slashes, also on Windows."""
    return str(p).replace("\\", "/")


def build_case_store(base_parquet_dir: str | Path, db_path: str | Path, alerts: pd.DataFrame, memory_limit: str,
                     threads: int, temp_dir: str | Path) -> dict[str, Any]:  # fmt: skip
    """Create (or replace) the DuckDB file: tx_out, tx_in (the 32 M transactions, label-free) and alerts.

    `alerts` must already be label-free (columns ALERT_COLUMNS); this is checked.
    """
    import duckdb

    bad = [c for c in alerts.columns if any(w in c.lower() for w in LABEL_WORDS)]
    if bad:
        raise ValueError(f"label columns in the alerts given to the case store: {bad}")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        con.execute(f"SET memory_limit = '{memory_limit}'")
        con.execute(f"SET threads = {int(threads)}")
        con.execute(f"SET temp_directory = '{_sql_path(temp_dir)}'")
        src = f"read_parquet('{_sql_path(base_parquet_dir)}/**/*.parquet')"
        # CAST AS TIMESTAMP: Spark wrote TIMESTAMP_NTZ (no time zone); DuckDB reads it as TIMESTAMP already, the cast
        # just makes the type explicit and stable across versions.
        cols = ", ".join("CAST(timestamp AS TIMESTAMP) AS timestamp" if c == "timestamp" else c for c in TX_COLUMNS)
        con.execute(f"CREATE OR REPLACE TABLE tx_out AS SELECT {cols} FROM {src} ORDER BY from_key, timestamp")
        con.execute("CREATE OR REPLACE TABLE tx_in AS SELECT * FROM tx_out ORDER BY to_key, timestamp")
        con.register("alerts_df", alerts[ALERT_COLUMNS])
        con.execute("CREATE OR REPLACE TABLE alerts AS SELECT * FROM alerts_df")
        con.unregister("alerts_df")
        n_tx = con.execute("SELECT count(*) FROM tx_out").fetchone()[0]
        n_alerts = con.execute("SELECT count(*) FROM alerts").fetchone()[0]
        con.execute("CHECKPOINT")
    finally:
        con.close()
    check_no_labels(db_path)
    return {"transactions": int(n_tx), "alerts": int(n_alerts), "bytes": Path(db_path).stat().st_size}


def check_no_labels(db_path: str | Path) -> None:
    """Fail if any column of any table in the store looks like a label (guarantee 1)."""
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        cols = con.execute("SELECT table_name, column_name FROM information_schema.columns").fetchall()
    finally:
        con.close()
    bad = [f"{t}.{c}" for t, c in cols if any(w in c.lower() for w in LABEL_WORDS)]
    if bad:
        raise ValueError(f"label-like columns found in the case store: {bad}")


def _iso(x: Any) -> str | None:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    return pd.Timestamp(x).isoformat(sep=" ", timespec="minutes")


def _money(x: Any) -> float:
    return 0.0 if x is None or pd.isna(x) else round(float(x), 2)


# Step 20: every ORDER BY ... LIMIT now has a complete tie-break, so the same call returns the same rows in the same
# order every time. Step 19's parity check (direct tools vs the same tools behind MCP) found 25 of 186 outputs
# different, with the same first 150 characters. Our diagnosis (checked by scripts/p2b_20a_determinism.py): the cause
# is here, not in MCP. With ties (two payment formats with the same count, a self-transfer listed as both sent and
# received at the same second, LIMIT 3 with no ORDER BY at all), SQL leaves the order of tied rows undefined, and
# DuckDB's parallel engine can change it from one run to the next. LEGACY_ORDER lists the
# step-19 clauses: CaseStore(..., legacy_order=True) puts them back, only to reproduce the diagnosis.
LEGACY_ORDER = {
    "ORDER BY n DESC, payment_format": "ORDER BY n DESC",
    "ORDER BY timestamp DESC, tx_id, direction LIMIT": "ORDER BY timestamp DESC, tx_id LIMIT",
    "ORDER BY timestamp DESC, tx_id, from_key LIMIT": "ORDER BY timestamp DESC, tx_id LIMIT",
    "list(tx_id ORDER BY timestamp, tx_id)": "list(tx_id ORDER BY timestamp)",
    "ORDER BY usd DESC, from_key LIMIT": "ORDER BY usd DESC LIMIT",
    "ORDER BY intermediaries DESC, usd DESC, destination LIMIT": "ORDER BY intermediaries DESC, usd DESC LIMIT",
    "ORDER BY intermediaries DESC, usd DESC, source LIMIT": "ORDER BY intermediaries DESC, usd DESC LIMIT",
    "ORDER BY tx_id LIMIT 3": "LIMIT 3",
    "ORDER BY t1, t2 LIMIT 3": "LIMIT 3",
    "ORDER BY t1, t2, t3 LIMIT 3": "LIMIT 3",
}


class CaseStore:
    """Read-only access to the store. One instance per thread (DuckDB connections are not shared across threads)."""

    def __init__(self, db_path: str | Path, legacy_order: bool = False) -> None:
        import duckdb

        self.con = duckdb.connect(str(db_path), read_only=True)
        self.legacy_order = legacy_order

    def close(self) -> None:
        self.con.close()

    def _rows(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        if self.legacy_order:
            for new, old in LEGACY_ORDER.items():
                sql = sql.replace(new, old)
        cur = self.con.execute(sql, params)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    # ------------------------------------------------------------------------------------------------ alerts
    def alert(self, alert_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM alerts WHERE alert_id = ?", [alert_id])
        return rows[0] if rows else None

    # ------------------------------------------------------------------------------------------------ accounts
    def account_profile(self, account: str, cut: dt.datetime) -> dict[str, Any]:
        """Activity of one account strictly before `cut`: volumes over 7 / 28 days, counterparties, formats."""
        d7, d28, h72 = cut - dt.timedelta(days=7), cut - dt.timedelta(days=28), cut - dt.timedelta(hours=72)
        out: dict[str, Any] = {"account": account}
        for side, table, key, other in (("sent", "tx_out", "from_key", "to_key"),
                                        ("received", "tx_in", "to_key", "from_key")):  # fmt: skip
            r = self._rows(
                f"""SELECT count(*) AS n_all, sum(amount_usd) AS usd_all,
                    min(timestamp) AS first, max(timestamp) AS last,
                    count(*) FILTER (WHERE timestamp >= ?) AS n_7d,
                    sum(amount_usd) FILTER (WHERE timestamp >= ?) AS usd_7d,
                    count(*) FILTER (WHERE timestamp >= ?) AS n_28d,
                    sum(amount_usd) FILTER (WHERE timestamp >= ?) AS usd_28d,
                    count(DISTINCT {other}) AS counterparties_all,
                    count(DISTINCT {other}) FILTER (WHERE timestamp >= ?) AS counterparties_7d
                    FROM {table} WHERE {key} = ? AND timestamp < ? AND self_transfer = 0""",
                [d7, d7, d28, d28, d7, account, cut],
            )[0]  # fmt: skip
            new72 = self._rows(
                f"""SELECT count(*) AS n FROM (SELECT {other}, min(timestamp) AS f FROM {table}
                    WHERE {key} = ? AND timestamp < ? AND self_transfer = 0 GROUP BY {other}) WHERE f >= ?""",
                [account, cut, h72],
            )[0]["n"]  # fmt: skip
            fmts = self._rows(
                f"""SELECT payment_format, count(*) AS n FROM {table} WHERE {key} = ? AND timestamp < ?
                    GROUP BY payment_format ORDER BY n DESC, payment_format""",
                [account, cut],
            )  # fmt: skip
            out[side] = {
                "count_7d": int(r["n_7d"]), "usd_7d": _money(r["usd_7d"]),
                "count_28d": int(r["n_28d"]), "usd_28d": _money(r["usd_28d"]),
                "count_since_data_start": int(r["n_all"]), "usd_since_data_start": _money(r["usd_all"]),
                "distinct_counterparties_7d": int(r["counterparties_7d"]),
                "distinct_counterparties_since_data_start": int(r["counterparties_all"]),
                "new_counterparties_last_72h": int(new72),
                "first_payment": _iso(r["first"]), "last_payment": _iso(r["last"]),
                "payment_formats": {f["payment_format"]: int(f["n"]) for f in fmts},
            }  # fmt: skip
        firsts = [out[s]["first_payment"] for s in ("sent", "received") if out[s]["first_payment"]]
        out["first_seen"] = min(firsts) if firsts else None
        et = self._rows(
            """SELECT from_entity_type AS t FROM tx_out WHERE from_key = ? AND timestamp < ? LIMIT 1""", [account, cut]
        ) or self._rows("""SELECT to_entity_type AS t FROM tx_in WHERE to_key = ? AND timestamp < ? LIMIT 1""",
                        [account, cut])  # fmt: skip
        out["entity_type"] = et[0]["t"] if et else None
        return out

    def transactions(self, account: str, cut: dt.datetime, direction: str, days: int, limit: int,
                     min_usd: float = 0.0) -> dict[str, Any]:  # fmt: skip
        """Payments of one account in [cut - days, cut), newest first; `total` tells the model if the list is cut."""
        since = cut - dt.timedelta(days=days)
        parts, params = [], []
        if direction in ("sent", "both"):
            parts.append("""SELECT tx_id, timestamp, 'sent' AS direction, to_key AS counterparty, amount_usd,
                            amount_paid,
                            payment_currency, amount_received, receiving_currency, payment_format FROM tx_out
                            WHERE from_key = ? AND timestamp < ? AND timestamp >= ? AND amount_usd >= ?""")  # fmt: skip
            params += [account, cut, since, min_usd]
        if direction in ("received", "both"):
            parts.append("""SELECT tx_id, timestamp, 'received' AS direction, from_key AS counterparty, amount_usd,
                            amount_paid, payment_currency, amount_received, receiving_currency, payment_format
                            FROM tx_in
                            WHERE to_key = ? AND timestamp < ? AND timestamp >= ? AND amount_usd >= ?""")  # fmt: skip
            params += [account, cut, since, min_usd]
        union = " UNION ALL ".join(parts)
        total = self._rows(f"SELECT count(*) AS n FROM ({union})", params)[0]["n"]
        rows = self._rows(f"SELECT * FROM ({union}) ORDER BY timestamp DESC, tx_id, direction LIMIT {int(limit)}",
                          params)
        return {"account": account, "direction": direction, "days": days, "total_matching": int(total),
                "returned": len(rows), "transactions": [_tx(r) for r in rows]}  # fmt: skip

    def pair_history(self, a: str, b: str, cut: dt.datetime, limit: int) -> dict[str, Any]:
        """Every payment between a and b (both directions) before `cut`."""
        one = """SELECT tx_id, timestamp, from_key, to_key, amount_usd, amount_paid, payment_currency, amount_received,
                 receiving_currency, payment_format FROM tx_out WHERE from_key = ? AND to_key = ? AND timestamp < ?"""
        # two equality branches joined by UNION ALL (not an OR): each branch can skip blocks with the sort on from_key
        sql = f"{one} UNION ALL {one}"
        params = [a, b, cut, b, a, cut]
        total = self._rows(f"SELECT count(*) AS n, sum(amount_usd) AS usd FROM ({sql})", params)[0]
        rows = self._rows(f"SELECT * FROM ({sql}) ORDER BY timestamp DESC, tx_id, from_key LIMIT {int(limit)}", params)
        return {"account_a": a, "account_b": b, "total_payments": int(total["n"]), "total_usd": _money(total["usd"]),
                "a_to_b": sum(r["from_key"] == a for r in rows), "b_to_a": sum(r["from_key"] == b for r in rows),
                "returned": len(rows), "transactions": [_tx(r) for r in rows]}  # fmt: skip

    def upstream(self, account: str, cut: dt.datetime, hours: int, limit: int) -> dict[str, Any]:
        """Who funded `account` in [cut - hours, cut), and what those payers looked like at that time (2 hops).

        For each payer: total sent to the account, whether the relationship was new in the window, the payer's age,
        and how many distinct accounts paid the PAYER in the same window (a collector feeding a collector).
        """
        since = cut - dt.timedelta(hours=hours)
        payers = self._rows(
            """SELECT from_key AS payer, count(*) AS n, sum(amount_usd) AS usd, min(timestamp) AS first_in_window,
               list(tx_id ORDER BY timestamp, tx_id)[1:3] AS example_tx_ids
               FROM tx_in WHERE to_key = ? AND timestamp < ? AND timestamp >= ? AND self_transfer = 0
               GROUP BY from_key ORDER BY usd DESC, from_key LIMIT ?""",
            [account, cut, since, int(limit)],
        )  # fmt: skip
        total = self._rows(
            """SELECT count(*) AS n, sum(amount_usd) AS usd, count(DISTINCT from_key) AS payers FROM tx_in
               WHERE to_key = ? AND timestamp < ? AND timestamp >= ? AND self_transfer = 0""",
            [account, cut, since],
        )[0]  # fmt: skip
        out = []
        for p in payers:
            first_pair = self._rows(
                "SELECT min(timestamp) AS f FROM tx_out WHERE from_key = ? AND to_key = ? AND timestamp < ?",
                [p["payer"], account, cut],
            )[0]["f"]  # fmt: skip
            seen = self._rows(
                """SELECT min(f) AS f FROM (SELECT min(timestamp) AS f FROM tx_out WHERE from_key = ? AND timestamp < ?
                   UNION ALL SELECT min(timestamp) AS f FROM tx_in WHERE to_key = ? AND timestamp < ?)""",
                [p["payer"], cut, p["payer"], cut],
            )[0]["f"]  # fmt: skip
            feeders = self._rows(
                """SELECT count(DISTINCT from_key) AS n, sum(amount_usd) AS usd FROM tx_in
                   WHERE to_key = ? AND timestamp < ? AND timestamp >= ? AND self_transfer = 0""",
                [p["payer"], cut, since],
            )[0]  # fmt: skip
            out.append({
                "payer": p["payer"], "payments_to_account": int(p["n"]), "usd_to_account": _money(p["usd"]),
                "relationship_new_in_window": first_pair is not None and first_pair >= since,
                "payer_first_seen": _iso(seen), "payer_distinct_funders_in_window": int(feeders["n"]),
                "payer_received_usd_in_window": _money(feeders["usd"]),
                "example_tx_ids": [int(t) for t in (p["example_tx_ids"] or [])],
            })  # fmt: skip
        return {"account": account, "window_hours": hours, "incoming_payments": int(total["n"]),
                "incoming_usd": _money(total["usd"]), "distinct_payers": int(total["payers"]),
                "returned_payers": len(out), "payers": out}  # fmt: skip

    # ------------------------------------------------------------------------------------------------ structure
    def structure(self, sender: str, receiver: str, cut: dt.datetime, hours: int) -> dict[str, Any]:
        """The SHAPE of the money flows around the alert's two accounts in [cut - hours, cut) (step 13): the signals
        that tell the AMLworld typologies apart, which listings capped at 25 rows cannot show.

        fan-in / fan-out: distinct payers / payees of each account; scatter-gather: the sender's payees converging on
        a common destination, or the receiver's payers fed by a common source; cycle: paths from the receiver back
        to the sender (the alerted payment would close the loop); bipartite: other accounts paying several of the
        sender's payees, or receiving from several of the receiver's payers.
        """
        since = cut - dt.timedelta(hours=hours)
        win = "timestamp >= ? AND timestamp < ? AND self_transfer = 0"

        def side(acct: str) -> dict[str, Any]:
            i = self._rows(f"SELECT count(*) AS n, count(DISTINCT from_key) AS k, sum(amount_usd) AS usd FROM tx_in "
                           f"WHERE to_key = ? AND {win}", [acct, since, cut])[0]  # fmt: skip
            o = self._rows(f"SELECT count(*) AS n, count(DISTINCT to_key) AS k, sum(amount_usd) AS usd FROM tx_out "
                           f"WHERE from_key = ? AND {win}", [acct, since, cut])[0]  # fmt: skip
            return {"payments_in": int(i["n"]), "distinct_payers": int(i["k"]), "usd_in": _money(i["usd"]),
                    "payments_out": int(o["n"]), "distinct_payees": int(o["k"]), "usd_out": _money(o["usd"])}  # fmt: skip  # noqa: E501

        # scatter-gather seen from the scatter side: the sender's payees all pay one destination
        converge = self._rows(
            f"""WITH q AS (SELECT DISTINCT to_key AS k FROM tx_out WHERE from_key = ? AND {win})
                SELECT o.to_key AS destination, count(DISTINCT o.from_key) AS intermediaries, sum(o.amount_usd) AS usd
                FROM tx_out o JOIN q ON o.from_key = q.k
                WHERE o.timestamp >= ? AND o.timestamp < ? AND o.self_transfer = 0 AND o.to_key <> ?
                GROUP BY o.to_key HAVING count(DISTINCT o.from_key) >= 2
                ORDER BY intermediaries DESC, usd DESC, destination LIMIT 3""",
            [sender, since, cut, since, cut, sender])  # fmt: skip
        # scatter-gather seen from the gather side: the receiver's payers were all fed by one source
        common = self._rows(
            f"""WITH p AS (SELECT DISTINCT from_key AS k FROM tx_in WHERE to_key = ? AND {win})
                SELECT i.from_key AS source, count(DISTINCT i.to_key) AS intermediaries, sum(i.amount_usd) AS usd
                FROM tx_in i JOIN p ON i.to_key = p.k
                WHERE i.timestamp >= ? AND i.timestamp < ? AND i.self_transfer = 0 AND i.from_key <> ?
                GROUP BY i.from_key HAVING count(DISTINCT i.to_key) >= 2
                ORDER BY intermediaries DESC, usd DESC, source LIMIT 3""",
            [receiver, since, cut, since, cut, receiver])  # fmt: skip
        # cycle: money already went from the receiver back to the sender (directly, or in 2 or 3 hops, in time order)
        direct = self._rows(f"SELECT tx_id FROM tx_out WHERE from_key = ? AND to_key = ? AND {win} "
                            f"ORDER BY tx_id LIMIT 3", [receiver, sender, since, cut])  # fmt: skip
        two = self._rows(
            """SELECT a.tx_id AS t1, b.tx_id AS t2, a.to_key AS via FROM tx_out a
               JOIN tx_out b ON b.from_key = a.to_key AND b.timestamp > a.timestamp
               WHERE a.from_key = ? AND a.timestamp >= ? AND a.timestamp < ? AND a.self_transfer = 0
                 AND a.to_key NOT IN (?, ?) AND b.to_key = ? AND b.timestamp < ?
               ORDER BY t1, t2 LIMIT 3""",
            [receiver, since, cut, sender, receiver, sender, cut])  # fmt: skip
        three = self._rows(
            """SELECT a.tx_id AS t1, b.tx_id AS t2, c.tx_id AS t3 FROM tx_out a
               JOIN tx_out b ON b.from_key = a.to_key AND b.timestamp > a.timestamp
               JOIN tx_in c ON c.from_key = b.to_key AND c.timestamp > b.timestamp
               WHERE a.from_key = ? AND a.timestamp >= ? AND a.timestamp < ? AND a.self_transfer = 0
                 AND a.to_key NOT IN (?, ?) AND b.to_key NOT IN (?, ?) AND b.timestamp < ?
                 AND c.to_key = ? AND c.timestamp < ?
               ORDER BY t1, t2, t3 LIMIT 3""",
            [receiver, since, cut, sender, receiver, sender, receiver, cut, sender, cut])  # fmt: skip
        # bipartite: a group of senders paying a group of receivers
        co_senders = self._rows(
            f"""WITH q AS (SELECT DISTINCT to_key AS k FROM tx_out WHERE from_key = ? AND {win})
                SELECT count(*) AS n FROM (SELECT i.from_key FROM tx_in i JOIN q ON i.to_key = q.k
                  WHERE i.timestamp >= ? AND i.timestamp < ? AND i.self_transfer = 0 AND i.from_key NOT IN (?, ?)
                  GROUP BY i.from_key HAVING count(DISTINCT i.to_key) >= 2)""",
            [sender, since, cut, since, cut, sender, receiver])[0]["n"]  # fmt: skip
        co_receivers = self._rows(
            f"""WITH p AS (SELECT DISTINCT from_key AS k FROM tx_in WHERE to_key = ? AND {win})
                SELECT count(*) AS n FROM (SELECT o.to_key FROM tx_out o JOIN p ON o.from_key = p.k
                  WHERE o.timestamp >= ? AND o.timestamp < ? AND o.self_transfer = 0 AND o.to_key NOT IN (?, ?)
                  GROUP BY o.to_key HAVING count(DISTINCT o.from_key) >= 2)""",
            [receiver, since, cut, since, cut, receiver, sender])[0]["n"]  # fmt: skip
        return {
            "window_hours": hours, "sender": sender, "receiver": receiver,
            "sender_flows": side(sender), "receiver_flows": side(receiver),
            "sender_payees_converging_on": [{"destination": r["destination"], "intermediaries": int(r["intermediaries"]),  # noqa: E501
                                             "usd": _money(r["usd"])} for r in converge],
            "receiver_payers_fed_by": [{"source": r["source"], "intermediaries": int(r["intermediaries"]),
                                        "usd": _money(r["usd"])} for r in common],
            "paths_receiver_to_sender": {
                "direct": {"count": len(direct), "example_tx_ids": [int(r["tx_id"]) for r in direct]},
                "two_hops": [{"via": r["via"], "example_tx_ids": [int(r["t1"]), int(r["t2"])]} for r in two],
                "three_hops": [{"example_tx_ids": [int(r["t1"]), int(r["t2"]), int(r["t3"])]} for r in three]},
            "other_accounts_paying_2plus_of_sender_payees": int(co_senders),
            "other_accounts_receiving_from_2plus_of_receiver_payers": int(co_receivers),
        }  # fmt: skip


def _tx(r: dict[str, Any]) -> dict[str, Any]:
    """One transaction as the model sees it: ids, time, parties, amounts, format (no internal columns)."""
    out = {"tx_id": int(r["tx_id"]), "time": _iso(r["timestamp"])}
    for k in ("direction", "counterparty", "from_key", "to_key"):
        if k in r:
            out[k] = r[k]
    out["amount_usd"] = _money(r["amount_usd"])
    out["paid"] = f"{_money(r['amount_paid']):,.2f} {r['payment_currency']}"
    if r["receiving_currency"] != r["payment_currency"]:
        out["received"] = f"{_money(r['amount_received']):,.2f} {r['receiving_currency']}"
    out["format"] = r["payment_format"]
    return out
