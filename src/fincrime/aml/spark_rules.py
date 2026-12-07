"""Project 2B, step 2 on HI-Medium: the frozen split and the typology rules (v2), written with PySpark.

Same five rules as on HI-Small (`fincrime.aml.rules`, which explains each rule), with two changes decided after the
HI-Small run (step-2 document, part E):

1. Fan-out / fan-in windows of 72 hours instead of 24 (attempts last days, not hours; configs/rules_medium.yaml).
2. Count thresholds that hub accounts cannot break. On Small, the fan-out threshold was the 99.9th percentile of the
   feature over TRANSACTIONS: hub accounts (thousands of transactions, many new counterparties every day) made up
   that percentile, and the learned threshold (10,039 new receivers!) never fired for anyone else. Two fixes:
   - 2a "per account": one value per account (its maximum on train), then the `account_quantile` over ACCOUNTS.
     A hub counts once, like any other account.
   - 2b "relative": the current count compared with the account's OWN recent past: it fires when the count in the
     window is at least `relative_factor` x (what the account usually does in a window of that length + 1).
     A hub that always pays 500 new receivers per 72 h does not fire at 500; a quiet account does fire at 5.
   - combined = 2a AND 2b (the variant used in the score, chosen a priori in the config: both conditions must hold:
     unusual for the population AND unusual for this account). All four variants are reported on train.

How the past-only windows work in Spark
---------------------------------------
`Window.partitionBy(key).orderBy("t").rangeBetween(-w, -1)` with t in SECONDS: for each row, the rows of the same key
whose time is in [t - w, t - 1], i.e. [t - w, t) since timestamps are whole minutes. Rows at the same minute are
excluded (we cannot know which came first), exactly like `fincrime.common.windows.window_events_at` on Small.

The questions mix roles of an account ("how much did the SENDER of this transaction RECEIVE in the last 48 h?").
So each transaction appears twice in one "account stream": once as an OUT event of its sender, once as an IN event
of its receiver, each row carrying the values that belong to that role (0 elsewhere). Windows partitioned by
account then sum IN and OUT events together in time order; the features of a transaction are read on its OUT row
(sender side) and its IN row (receiver side), and joined back by `tx_id`. Reciprocal payments use a "pair stream"
keyed by the ordered pair, where the transaction A -> B looks for earlier events of the pair B -> A.

tests/test_aml_spark_rules.py checks that these Spark features equal the pandas features of `fincrime.aml.rules`
on the same transactions (same windows).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from fincrime.aml.rules import RULES, RuleConfig

HOUR = 3_600
FAN_MODES = ("v1", "2a", "2b", "combined")


def _imports() -> tuple[Any, Any]:
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    return F, Window


# ------------------------------------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class RuleConfigV2:
    """configs/rules_medium.yaml: the Small rule settings (`base`) + the v2 threshold settings + success criteria."""

    base: RuleConfig
    account_quantile: float
    relative_factor: float
    baseline_hours: int
    fan_mode: str
    min_lift_train: float
    min_added_recall_train: float

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> RuleConfigV2:
        out = cls(
            base=RuleConfig.from_dict(cfg),
            account_quantile=float(cfg["account_quantile"]),
            relative_factor=float(cfg["relative_factor"]),
            baseline_hours=int(cfg["baseline_hours"]),
            fan_mode=str(cfg["fan_mode"]),
            min_lift_train=float(cfg["success"]["min_lift_train"]),
            min_added_recall_train=float(cfg["success"]["min_added_recall_train"]),
        )
        if out.fan_mode not in FAN_MODES:
            raise ValueError(f"fan_mode must be one of {FAN_MODES}, got {out.fan_mode!r}")
        for name, hours in (("fan_out", out.base.fan_out_hours), ("fan_in", out.base.fan_in_hours)):
            if out.baseline_hours <= hours:
                raise ValueError(f"baseline_hours ({out.baseline_hours}) must exceed the {name} window ({hours})")
        return out


# ------------------------------------------------------------------------------------------------ split
def check_split(cfg: dict[str, Any]) -> list[tuple[str, int, int]]:
    """The blocks of configs/split_aml_medium.yaml as (name, first day, last day), checked: ordered, no overlap.

    burn_in: history only (windows need a past; never a training row, never used to learn thresholds).
    Days after the last test day (the tail) belong to no block.
    """
    blocks = [(name, int(cfg[name][0]), int(cfg[name][1])) for name in ("burn_in", "train", "valid", "test")]
    for name, a, b in blocks:
        if a > b:
            raise ValueError(f"{name}: first day {a} after last day {b}")
    for (n1, _, b1), (n2, a2, _) in zip(blocks, blocks[1:], strict=False):
        if a2 <= b1:
            raise ValueError(f"{n2} starts on day {a2}, before the end of {n1} (day {b1})")
    return blocks


def block_column(day_col: Any, blocks: list[tuple[str, int, int]]) -> Any:
    """Spark expression: name of the block of each row ("burn_in", "train", "valid", "test", else "unused")."""
    F, _ = _imports()
    expr = F.lit("unused")
    for name, a, b in reversed(blocks):
        expr = F.when((day_col >= a) & (day_col <= b), F.lit(name)).otherwise(expr)
    return expr


# ------------------------------------------------------------------------------------------------ features
def seconds_column() -> Any:
    """Timestamp (TIMESTAMP_NTZ, minute precision) -> integer seconds since 1970 (session time zone is UTC)."""
    F, _ = _imports()
    return F.expr("unix_seconds(CAST(`timestamp` AS TIMESTAMP))")


def rule_features(df: Any, cfg: RuleConfigV2) -> Any:
    """Past-only rule features for every transaction of `df`, keyed by `tx_id`.

    `df` needs: tx_id, timestamp, from_key, to_key, amount_usd, self_transfer. Returns one row per tx_id with
    counterparty, new_pair, out_new_receivers, in_new_senders, received_usd, sent_usd, struct_band, struct_count,
    reciprocal_count, and the 2b baselines out_new_base / in_new_base (new counterparties in [t - baseline, t - w)).
    No label is used. Uses every row of `df` as history (as in production: transactions are known, labels are not).
    """
    F, Window = _imports()
    c = cfg.base
    base = df.select(
        "tx_id", "from_key", "to_key", "amount_usd", "self_transfer", seconds_column().alias("t")
    ).withColumn("real", (F.lit(1) - F.col("self_transfer")).cast("double"))
    # new_pair: first time A pays B (all ties at the first minute count, as in the pandas version)
    first = base.filter(F.col("real") == 1).groupBy("from_key", "to_key").agg(F.min("t").alias("first_t"))
    base = base.join(first, ["from_key", "to_key"], "left").withColumn(
        "new_pair", F.when((F.col("real") == 1) & (F.col("t") == F.col("first_t")), 1.0).otherwise(0.0)
    )
    low = c.struct_threshold_usd * (1 - c.struct_margin)
    amt = F.col("amount_usd") * F.col("real")
    band = ((F.col("amount_usd") >= low) & (F.col("amount_usd") < c.struct_threshold_usd)).cast("double") * F.col(
        "real"
    )
    base = base.withColumn("amt", amt).withColumn("band", band)

    # ---- account stream: OUT rows (sender role) and IN rows (receiver role)
    zero = F.lit(0.0)
    out_rows = base.select(
        F.col("from_key").alias("acc"), "t", "tx_id", F.lit("out").alias("role"),
        F.col("new_pair").alias("new_out"), zero.alias("new_in"), zero.alias("recv"), F.col("amt").alias("sent"),
        F.col("band").alias("band"),
    )  # fmt: skip
    in_rows = base.select(
        F.col("to_key").alias("acc"), "t", "tx_id", F.lit("in").alias("role"),
        zero.alias("new_out"), F.col("new_pair").alias("new_in"), F.col("amt").alias("recv"), zero.alias("sent"),
        zero.alias("band"),
    )  # fmt: skip
    stream = out_rows.unionByName(in_rows)

    def past(hours: int, until_hours: int = 0) -> Any:
        """Rows of the same account in [t - hours, t - until_hours) (seconds; -1 excludes the current minute)."""
        return Window.partitionBy("acc").orderBy("t").rangeBetween(-hours * HOUR, -until_hours * HOUR - 1)

    bh = cfg.baseline_hours
    stream = (
        stream.withColumn("out_new_receivers", F.sum("new_out").over(past(c.fan_out_hours)))
        .withColumn("out_new_base", F.sum("new_out").over(past(bh, c.fan_out_hours)))
        .withColumn("in_new_senders", F.sum("new_in").over(past(c.fan_in_hours)))
        .withColumn("in_new_base", F.sum("new_in").over(past(bh, c.fan_in_hours)))
        .withColumn("received_usd", F.sum("recv").over(past(c.pass_hours)))
        .withColumn("sent_usd", F.sum("sent").over(past(c.pass_hours)))
        .withColumn("struct_count", F.sum("band").over(past(c.struct_hours)))
    )  # an empty window gives null: filled with 0 below
    out_side = stream.filter(F.col("role") == "out").select(
        "tx_id", "out_new_receivers", "out_new_base", "received_usd", "sent_usd", "struct_count"
    )
    in_side = stream.filter(F.col("role") == "in").select("tx_id", "in_new_senders", "in_new_base")

    # ---- pair stream for reciprocal payments: events keyed A>B, queries keyed by the reverse pair B>A
    ev = base.select(F.concat_ws(">", "from_key", "to_key").alias("pair"), "t", "tx_id",
                     F.col("real").alias("ev"), F.lit(0).alias("q"))  # fmt: skip
    qu = base.select(F.concat_ws(">", "to_key", "from_key").alias("pair"), "t", "tx_id",
                     F.lit(0.0).alias("ev"), F.lit(1).alias("q"))  # fmt: skip
    w_pair = Window.partitionBy("pair").orderBy("t").rangeBetween(-c.reciprocal_hours * HOUR, -1)
    recip = (
        ev.unionByName(qu)
        .withColumn("reciprocal_count", F.sum("ev").over(w_pair))
        .filter(F.col("q") == 1)
        .select("tx_id", "reciprocal_count")
    )

    feats = (
        base.select("tx_id", F.col("real").alias("counterparty"), "new_pair", "amt", "band")
        .join(out_side, "tx_id", "left")
        .join(in_side, "tx_id", "left")
        .join(recip, "tx_id", "left")
        .fillna(0.0)
    )
    # The current transaction is part of its own quantities (as in the pandas version): added explicitly.
    return feats.select(
        "tx_id", "counterparty", "new_pair",
        (F.col("out_new_receivers") + F.col("new_pair")).alias("out_new_receivers"),
        (F.col("in_new_senders") + F.col("new_pair")).alias("in_new_senders"),
        "out_new_base", "in_new_base", "received_usd",
        (F.col("sent_usd") + F.col("amt")).alias("sent_usd"),
        F.col("band").alias("struct_band"),
        (F.col("struct_count") + F.col("band")).alias("struct_count"),
        (F.col("reciprocal_count") * F.col("counterparty")).alias("reciprocal_count"),
    )  # fmt: skip


# ------------------------------------------------------------------------------------------------ thresholds
def learn_thresholds(train: Any, cfg: RuleConfigV2) -> dict[str, float]:
    """Fan-out / fan-in count thresholds learned on TRAIN rows only, without labels.

    `train` = the training rows of the features joined with from_key / to_key. Returns:
    - v1_fan_out, v1_fan_in: quantile `quantile` over transactions (the HI-Small rule, for comparison);
    - a_fan_out, a_fan_in: quantile `account_quantile` over accounts of each account's maximum (2a).
    Both are at least the configured minimum and rounded up (counts are integers).
    Approximate quantiles (`percentile_approx`, accuracy 10,000): exact enough for integer counts.
    """
    F, _ = _imports()
    c = cfg.base
    v1 = train.agg(
        F.percentile_approx("out_new_receivers", c.quantile, 10_000).alias("o"),
        F.percentile_approx("in_new_senders", c.quantile, 10_000).alias("i"),
    ).first()
    per_sender = train.groupBy("from_key").agg(F.max("out_new_receivers").alias("m"))
    per_receiver = train.groupBy("to_key").agg(F.max("in_new_senders").alias("m"))
    a_out = per_sender.agg(F.percentile_approx("m", cfg.account_quantile, 10_000)).first()[0]
    a_in = per_receiver.agg(F.percentile_approx("m", cfg.account_quantile, 10_000)).first()[0]
    return {
        "v1_fan_out": max(float(c.fan_out_min), float(math.ceil(v1["o"] or 0))),
        "v1_fan_in": max(float(c.fan_in_min), float(math.ceil(v1["i"] or 0))),
        "a_fan_out": max(float(c.fan_out_min), float(math.ceil(a_out or 0))),
        "a_fan_in": max(float(c.fan_in_min), float(math.ceil(a_in or 0))),
    }


def fan_flags(cfg: RuleConfigV2, thresholds: dict[str, float]) -> dict[str, Any]:
    """Spark expressions of the four fan-out / fan-in variants: {"fan_out_v1": ..., "fan_in_combined": ...}.

    2b: expected = baseline count x (w / (baseline_hours - w)), the account's usual count for a window of length w;
    fires when count >= relative_factor x (expected + 1). The "+ 1" keeps a quiet account (expected 0) from firing
    on its first new counterparty: it needs `relative_factor` of them.
    """
    F, _ = _imports()
    c = cfg.base
    out: dict[str, Any] = {}
    for side, cnt, base_col, hours in (("fan_out", "out_new_receivers", "out_new_base", c.fan_out_hours),
                                       ("fan_in", "in_new_senders", "in_new_base", c.fan_in_hours)):  # fmt: skip
        n = F.col(cnt)
        expected = F.col(base_col) * (hours / (cfg.baseline_hours - hours))
        out[f"{side}_v1"] = n >= thresholds[f"v1_{side}"]
        out[f"{side}_2a"] = n >= thresholds[f"a_{side}"]
        out[f"{side}_2b"] = (n >= cfg.relative_factor * (expected + 1)) & (n >= getattr(c, f"{side}_min"))
        out[f"{side}_combined"] = out[f"{side}_2a"] & out[f"{side}_2b"]
    return out


def add_flags(feats: Any, cfg: RuleConfigV2, thresholds: dict[str, float]) -> Any:
    """Adds rule_<name> (0/1) for the five rules (fan rules in the configured `fan_mode`), plus every fan variant
    as fan_out_<mode> / fan_in_<mode> for the train diagnostics. No rule fires on a self-transfer."""
    F, _ = _imports()
    c = cfg.base
    cp = F.col("counterparty") == 1
    fan = fan_flags(cfg, thresholds)
    out = feats
    for name, expr in fan.items():
        out = out.withColumn(name, (expr & cp).cast("byte"))
    # try_divide: Spark 4 (ANSI mode) STOPS the job on a division by zero; try_divide returns null instead (no
    # receipt -> no ratio -> the rule does not fire), like the NaN of the pandas version.
    ratio = F.expr("try_divide(sent_usd, received_usd)")
    ratio_ok = (F.col("received_usd") > 0) & (F.abs(ratio - 1) <= c.pass_tolerance)
    rules = {
        "fan_out": F.col(f"fan_out_{cfg.fan_mode}") == 1,
        "fan_in": F.col(f"fan_in_{cfg.fan_mode}") == 1,
        "pass_through": ratio_ok,
        "structuring": (F.col("struct_band") > 0) & (F.col("struct_count") >= c.struct_min_count),
        "reciprocal": F.col("reciprocal_count") >= 1,
    }
    for name in RULES:
        out = out.withColumn(f"rule_{name}", (rules[name] & cp).cast("byte"))
    return out


def rule_score(df: Any, kept: list[str], max_amount_usd: float) -> Any:
    """score = number of KEPT rules fired + tie-break in [0, 1) growing with the amount.

    On Small the tie-break was rank(amount) / (n + 1). A rank needs a global sort of 32 million rows through ONE
    partition (part I6 of the step-1 document); any strictly increasing function of the amount gives the same
    ORDER within a number of rules, so we use log(1 + amount) / (log(1 + max amount) + 1), which stays below 1.
    """
    F, _ = _imports()
    n = sum((F.col(f"rule_{r}") for r in kept), F.lit(0)) if kept else F.lit(0)
    tie = F.log1p(F.col("amount_usd")) / (math.log1p(max_amount_usd) + 1.0)
    return df.withColumn("rule_score", n.cast("double") + tie)
