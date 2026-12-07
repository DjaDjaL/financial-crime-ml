"""Behaviour features in PySpark (fincrime.aml.spark_features) against a brute-force loop.

Each feature has a one-line definition ("number of payments the sender received in [t - 72 h, t)"...). The loop below
applies that definition literally, transaction by transaction; the Spark windows must give the same numbers on random
transactions with same-minute ties and self-transfers. Skipped where PySpark or Java is not installed.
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

from fincrime.aml import spark_features as sf  # noqa: E402

T0 = pd.Timestamp("2022-09-01")
H = 3600


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    prepare_environment()
    builder = SparkSession.builder.master("local[2]").appName("tests-features")
    for k, v in spark_settings({"driver_memory": "1g", "shuffle_partitions": 2, "local_dir": "data/spark_tmp",
                                "timezone": "UTC"}).items():  # fmt: skip
        builder = builder.config(k, v)
    session = builder.getOrCreate()
    yield session
    session.stop()


def random_transactions(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    acc = np.array([f"7|A{i}" for i in range(6)])
    minute = rng.integers(0, 9 * 24 * 60, n)
    minute[: n // 10] = minute[n // 10 : 2 * (n // 10)]  # same-minute ties
    df = pd.DataFrame({"from_key": acc[rng.integers(0, 6, n)], "to_key": acc[rng.integers(0, 6, n)],
                       "amount_usd": rng.lognormal(7, 1.5, n).round(2),
                       "timestamp": T0 + pd.to_timedelta(minute, unit="min")})  # fmt: skip
    df["self_transfer"] = (df["from_key"] == df["to_key"]).astype("int8")
    df["tx_id"] = np.arange(n, dtype=np.int64)
    df["new_pair"] = pandas_rule_features(df, RuleConfig.from_dict(load_yaml("configs/rules_medium.yaml")))["new_pair"]
    return df


def to_spark(spark, df: pd.DataFrame):
    from pyspark.sql import types as T

    schema = T.StructType([
        T.StructField("tx_id", T.LongType()), T.StructField("timestamp", T.TimestampNTZType()),
        T.StructField("from_key", T.StringType()), T.StructField("to_key", T.StringType()),
        T.StructField("amount_usd", T.DoubleType()), T.StructField("self_transfer", T.IntegerType()),
        T.StructField("new_pair", T.DoubleType()),
    ])  # fmt: skip
    rows = [(int(r.tx_id), r.timestamp.to_pydatetime(), r.from_key, r.to_key, float(r.amount_usd),
             int(r.self_transfer), float(r.new_pair)) for r in df.itertuples(index=False)]  # fmt: skip
    return spark.createDataFrame(rows, schema=schema)


def brute_force(df: pd.DataFrame) -> pd.DataFrame:
    t = ((df["timestamp"] - T0) // pd.Timedelta(seconds=1)).to_numpy()
    a, b = df["from_key"].to_numpy(), df["to_key"].to_numpy()
    real = 1 - df["self_transfer"].to_numpy()
    amt = df["amount_usd"].to_numpy() * real
    new = df["new_pair"].to_numpy() * real
    out = []
    for i in range(len(df)):
        def win(h, i=i):  # [t - h, t); h=None: everything strictly before t
            lo = t >= t[i] - h * H if h else np.ones(len(t), bool)
            return lo & (t < t[i])

        def since(mask, i=i):
            m = mask & (t < t[i])
            return float(t[i] - t[m].max()) if m.any() else np.nan

        def age(k, i=i):
            m = ((a == k) | (b == k)) & (t <= t[i])
            return float(t[i] - t[m].min())

        A, B = a[i], b[i]
        sent_by_a, recv_by_a = (a == A) & (real == 1), (b == A) & (real == 1)
        sent_by_b, recv_by_b = (a == B) & (real == 1), (b == B) & (real == 1)
        pair = (a == A) & (b == B) & (real == 1)
        out.append({
            "s_out_cnt_24h": (sent_by_a & win(24)).sum(), "s_out_cnt_168h": (sent_by_a & win(168)).sum(),
            "s_sent_usd_168h": amt[(a == A) & win(168)].sum(), "s_in_cnt_24h": (recv_by_a & win(24)).sum(),
            "s_in_cnt_72h": (recv_by_a & win(72)).sum(), "s_recv_usd_24h": amt[(b == A) & win(24)].sum(),
            "s_recv_usd_168h": amt[(b == A) & win(168)].sum(), "s_in_new_72h": new[(b == A) & win(72)].sum(),
            "s_secs_since_last_in": since(recv_by_a), "s_secs_since_last_out": since(sent_by_a), "s_age_secs": age(A),
            "r_in_cnt_24h": (recv_by_b & win(24)).sum(), "r_in_cnt_72h": (recv_by_b & win(72)).sum(),
            "r_recv_usd_168h": amt[(b == B) & win(168)].sum(), "r_out_cnt_168h": (sent_by_b & win(168)).sum(),
            "r_secs_since_last_in": since(recv_by_b), "r_secs_since_last_out": since(sent_by_b), "r_age_secs": age(B),
            "pair_cnt_168h": (pair & win(168)).sum() * real[i], "pair_cnt_before": (pair & win(None)).sum() * real[i],
        })  # fmt: skip
    return pd.DataFrame(out, index=df["tx_id"]).astype(float)


def test_behaviour_features_match_brute_force(spark):
    df = random_transactions()
    rows = sf.behaviour_features(to_spark(spark, df)).collect()
    got = pd.DataFrame([r.asDict() for r in rows]).set_index("tx_id").sort_index()
    exp = brute_force(df).sort_index()
    assert set(sf.BEHAVIOUR_FEATURES) <= set(got.columns)
    for c in sf.BEHAVIOUR_FEATURES:
        np.testing.assert_allclose(got[c].to_numpy(float), exp[c].to_numpy(float), rtol=1e-9, atol=1e-6,
                                   equal_nan=True, err_msg=c)  # fmt: skip
