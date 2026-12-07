"""Typology rules v2 in PySpark (fincrime.aml.spark_rules) against the validated pandas rules (fincrime.aml.rules).

Same idea as tests/test_aml_spark.py: the pandas features were validated on HI-Small (with a brute-force test of the
windows); the Spark features run on HI-Medium. On the same random transactions, with the same windows, both must
give the same numbers. The new 2b baselines have no pandas version: they are checked against a brute-force loop.
Skipped automatically where PySpark or Java is not installed (the split checks live in tests/test_spark_config.py).
"""

from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
import pytest

from fincrime.aml.rules import RuleConfig
from fincrime.aml.rules import rule_features as pandas_rule_features
from fincrime.common.config import load_yaml
from fincrime.common.spark import prepare_environment, spark_settings

pytest.importorskip("pyspark")
if not (shutil.which("java") or os.environ.get("JAVA_HOME")):
    pytest.skip("Java is not installed: Spark tests skipped", allow_module_level=True)

from fincrime.aml import spark_rules as sr  # noqa: E402

RAW_CFG = load_yaml("configs/rules_medium.yaml")
CFG = sr.RuleConfigV2.from_dict(RAW_CFG)
T0 = pd.Timestamp("2022-09-01")
FEATURES = ["counterparty", "new_pair", "out_new_receivers", "in_new_senders", "received_usd", "sent_usd",
            "struct_band", "struct_count", "reciprocal_count"]  # fmt: skip


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    prepare_environment()
    builder = SparkSession.builder.master("local[2]").appName("tests-rules")
    for k, v in spark_settings({"driver_memory": "1g", "shuffle_partitions": 2, "local_dir": "data/spark_tmp",
                                "timezone": "UTC"}).items():  # fmt: skip
        builder = builder.config(k, v)
    session = builder.getOrCreate()
    yield session
    session.stop()


def random_transactions(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Random transfers between 8 accounts over 10 days, at whole minutes, with same-minute ties, self-transfers,
    structuring-band amounts and back-and-forth pairs: every branch of the rules is exercised."""
    rng = np.random.default_rng(seed)
    acc = np.array([f"10|A{i}" for i in range(8)])
    minute = rng.integers(0, 10 * 24 * 60, n)
    minute[: n // 10] = minute[n // 10 : 2 * (n // 10)]  # same-minute ties
    a, b = acc[rng.integers(0, 8, n)], acc[rng.integers(0, 8, n)]
    amount = np.where(rng.random(n) < 0.3, rng.uniform(9_000, 10_000, n), rng.lognormal(7, 1.5, n)).round(2)
    df = pd.DataFrame({"from_key": a, "to_key": b, "amount_usd": amount,
                       "timestamp": T0 + pd.to_timedelta(minute, unit="min")})  # fmt: skip
    df["self_transfer"] = (df["from_key"] == df["to_key"]).astype("int8")
    df["tx_id"] = np.arange(n, dtype=np.int64)
    return df


def to_spark(spark, df: pd.DataFrame):
    from pyspark.sql import types as T

    schema = T.StructType([
        T.StructField("tx_id", T.LongType()), T.StructField("timestamp", T.TimestampNTZType()),
        T.StructField("from_key", T.StringType()), T.StructField("to_key", T.StringType()),
        T.StructField("amount_usd", T.DoubleType()), T.StructField("self_transfer", T.IntegerType()),
    ])  # fmt: skip
    rows = [(int(r.tx_id), r.timestamp.to_pydatetime(), r.from_key, r.to_key, float(r.amount_usd), int(r.self_transfer))
            for r in df.itertuples(index=False)]  # fmt: skip
    return spark.createDataFrame(rows, schema=schema)


def spark_features(spark, df: pd.DataFrame) -> pd.DataFrame:
    rows = sr.rule_features(to_spark(spark, df), CFG).collect()
    return pd.DataFrame([r.asDict() for r in rows]).set_index("tx_id").sort_index()


def test_features_match_pandas_rules(spark):
    df = random_transactions()
    got = spark_features(spark, df)
    exp = pandas_rule_features(df, RuleConfig.from_dict(RAW_CFG)).set_axis(df["tx_id"]).sort_index()
    for c in FEATURES:
        np.testing.assert_allclose(got[c].to_numpy(float), exp[c].to_numpy(float), rtol=1e-9, atol=1e-6, err_msg=c)


def test_relative_baselines_match_brute_force(spark):
    df = random_transactions(seed=1)
    got = spark_features(spark, df)
    t = ((df["timestamp"] - T0) // pd.Timedelta(seconds=1)).to_numpy()
    new = pandas_rule_features(df, RuleConfig.from_dict(RAW_CFG))["new_pair"].to_numpy()
    lo, hi = CFG.baseline_hours * 3600, CFG.base.fan_out_hours * 3600
    for i in df.index:
        past = (t >= t[i] - lo) & (t < t[i] - hi)  # [t - baseline, t - window)
        exp_out = new[past & (df["from_key"] == df.at[i, "from_key"]).to_numpy()].sum()
        exp_in = new[past & (df["to_key"] == df.at[i, "to_key"]).to_numpy()].sum()
        tx = df.at[i, "tx_id"]
        assert got.at[tx, "out_new_base"] == pytest.approx(exp_out)
        assert got.at[tx, "in_new_base"] == pytest.approx(exp_in)


def test_account_quantile_is_not_set_by_a_hub(spark):
    # one hub with 1,000 training rows at 40 new receivers, 99 ordinary accounts with one row at 2
    rows = [("hub", "x", 40.0, 0.0)] * 1000 + [(f"a{i}", "x", 2.0, 0.0) for i in range(99)]
    schema = "from_key string, to_key string, out_new_receivers double, in_new_senders double"
    train = spark.createDataFrame(rows, schema)
    thr = sr.learn_thresholds(train, CFG)
    assert thr["v1_fan_out"] == 40  # quantile over transactions: the hub IS the 99.9th percentile
    assert thr["a_fan_out"] == CFG.base.fan_out_min  # over accounts the hub counts once: floor of 3


def test_flags_combined_relative_and_self_transfer(spark):
    thr = {"v1_fan_out": 50.0, "v1_fan_in": 50.0, "a_fan_out": 5.0, "a_fan_in": 5.0}
    cols = ("counterparty", "out_new_receivers", "out_new_base", "in_new_senders", "in_new_base", "received_usd",
            "sent_usd", "struct_band", "struct_count", "reciprocal_count")  # fmt: skip
    rows = [
        (1.0, 10.0, 0.0, 0.0, 0.0, 100.0, 105.0, 0.0, 0.0, 0.0),  # quiet account, 10 new receivers: fan-out fires
        (1.0, 10.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),  # hub-like history (30 expected per 72 h): 2b blocks
        (0.0, 10.0, 0.0, 0.0, 0.0, 100.0, 100.0, 1.0, 5.0, 3.0),  # self-transfer: nothing may fire
    ]
    out = sr.add_flags(spark.createDataFrame(rows, ", ".join(f"{c} double" for c in cols)), CFG, thr).collect()
    assert out[0]["rule_fan_out"] == 1 and out[0]["fan_out_2a"] == 1 and out[0]["rule_pass_through"] == 1
    assert out[1]["fan_out_2a"] == 1 and out[1]["fan_out_2b"] == 0 and out[1]["rule_fan_out"] == 0
    assert out[1]["rule_reciprocal"] == 1 and out[1]["rule_pass_through"] == 0  # nothing received: no ratio
    assert all(out[2][f"rule_{r}"] == 0 for r in ("fan_out", "pass_through", "structuring", "reciprocal"))


def test_score_orders_by_rules_then_amount(spark):
    rows = [(1, 1, 50.0), (1, 0, 1e6), (0, 0, 10.0), (0, 0, 9e6)]
    df = spark.createDataFrame(rows, "rule_fan_out int, rule_reciprocal int, amount_usd double")
    s = [r["rule_score"] for r in sr.rule_score(df, ["fan_out", "reciprocal"], 9e6).collect()]
    assert s[0] > s[1] > s[3] > s[2]  # 2 rules > 1 rule > 0 rules; within 0 rules, the larger amount first
    assert all(int(v) == n for v, n in zip(s, (2, 1, 0, 0), strict=True))  # tie-break stays below 1


def test_block_column(spark):
    from pyspark.sql import functions as F

    blocks = sr.check_split(load_yaml("configs/split_aml_medium.yaml"))
    df = spark.createDataFrame([(d,) for d in (0, 1, 2, 9, 10, 13, 15, 16)], "day int")
    got = [r["b"] for r in df.select(sr.block_column(F.col("day"), blocks).alias("b")).collect()]
    assert got == ["burn_in", "burn_in", "train", "train", "valid", "test", "test", "unused"]
