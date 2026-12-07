"""PySpark implementation (fincrime.aml.spark_data) == validated pandas implementation (fincrime.aml.data).

Why these tests matter here: the pandas version was validated on HI-Small; the Spark version is the one that runs on
HI-Medium. Running both on the same tiny files and requiring identical results is how we know the rewrite kept the
logic (same keys, same days, same entity join, same pattern matching, same USD rates).

The Spark tests are skipped automatically when PySpark or Java is not available (for example in a minimal CI);
the Spark configuration itself is tested in tests/test_spark_config.py, which always runs.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil

import pandas as pd
import pytest

from fincrime.aml import data as pdd
from fincrime.common.spark import prepare_environment, spark_settings

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering")
ROWS = [
    "2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0",
    "2022/09/01 00:20,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0",
    "2022/09/01 23:59,001,8000F5340,03208,8000F4580,90.00,Euro,100.00,US Dollar,Wire,1",
    "2022/09/02 01:05,010,8000EBD30,001,8000F5340,45.00,Euro,50.00,US Dollar,ACH,1",
]
ACCOUNTS = ["Bank Name,Bank ID,Account Number,Entity ID,Entity Name",
            "Bank A,10,8000EBD30,E1,Corporation #1",
            "Bank B,3208,8000F4580,E2,Sole Proprietorship #22"]  # 1|8000F5340 deliberately absent


def write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ------------------------------------------------------------------------------------------------ Spark session
pyspark = pytest.importorskip("pyspark")
if not (shutil.which("java") or os.environ.get("JAVA_HOME")):
    pytest.skip("Java is not installed: Spark tests skipped", allow_module_level=True)

from fincrime.aml import spark_data as sd  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    prepare_environment()  # Python workers must use this virtual environment (see common/spark.py)
    builder = SparkSession.builder.master("local[2]").appName("tests")
    for k, v in spark_settings({"driver_memory": "1g", "shuffle_partitions": 2, "local_dir": "data/spark_tmp",
                                "timezone": "UTC"}).items():  # fmt: skip
        builder = builder.config(k, v)
    session = builder.getOrCreate()
    yield session
    session.stop()


def rows_to_frame(sdf, cols):
    return pd.DataFrame([r.asDict() for r in sdf.select(*cols).collect()]).sort_values(cols[:3]).reset_index(drop=True)


def test_normalise_bank_matches_pandas(spark):
    values = ["010", "10", "000", "0", "A01", " 7 "]
    from pyspark.sql import functions as F

    sdf = spark.createDataFrame([(v,) for v in values], "b string").select(sd.normalise_bank(F.col("b")).alias("n"))
    assert [r.n for r in sdf.collect()] == pdd.normalise_bank(pd.Series(values)).tolist()


def test_read_contract_and_derived_columns_match_pandas(spark, tmp_path):
    path = write(tmp_path, "t.csv", [HEADER, *ROWS])
    s = sd.read_transactions(spark, path)
    counts = sd.contract_counts(s)
    sd.validate_counts(counts)
    assert counts["rows"] == 4
    s = sd.add_derived_columns(s)
    p = pdd.add_derived_columns(pdd.read_transactions(path))
    cols = ["timestamp", "from_key", "to_key", "day", "hour", "self_transfer", "same_bank", "cross_currency",
            "amount_paid", "is_laundering"]  # fmt: skip
    got = rows_to_frame(s, cols)
    exp = p[cols].sort_values(cols[:3]).reset_index(drop=True)
    assert got["timestamp"].tolist() == [t.to_pydatetime() for t in exp["timestamp"]]  # naive, no time-zone shift
    for c in cols[1:]:
        assert got[c].astype(str).tolist() == exp[c].astype(str).tolist(), c


def test_contract_stops_on_missing_values(spark, tmp_path):
    bad = ROWS[1].replace("0.01,US Dollar,0.01", "0.01,US Dollar,abc")  # amount_paid not a number -> null
    s = sd.read_transactions(spark, write(tmp_path, "t.csv", [HEADER, ROWS[0], bad]))
    with pytest.raises(ValueError, match="missing values"):
        sd.validate_counts(sd.contract_counts(s))


def test_entities_and_patterns_match_pandas(spark, tmp_path):
    t_path = write(tmp_path, "t.csv", [HEADER, *ROWS])
    a_path = write(tmp_path, "a.csv", ACCOUNTS)
    ghost = ROWS[3].replace("50.00,US Dollar", "51.00,US Dollar")
    padded = ROWS[3].replace(",010,", ",10,", 1)  # same transaction, bank written without the leading zero
    p_path = write(tmp_path, "p.txt", ["BEGIN LAUNDERING ATTEMPT - STACK", ROWS[2], padded, ghost,
                                       "END LAUNDERING ATTEMPT - STACK"])  # fmt: skip
    s = sd.add_derived_columns(sd.read_transactions(spark, t_path))
    acc, _ = sd.read_accounts(spark, a_path)
    s = sd.attach_entities(s, acc)
    _, pat_sdf, _ = sd.read_patterns(spark, p_path)
    s, counts = sd.match_patterns(s, pat_sdf)

    p = pdd.add_derived_columns(pdd.read_transactions(t_path))
    p = pdd.attach_entities(p, pdd.read_accounts(a_path)[0])
    p, _ = pdd.match_patterns(p, pdd.parse_patterns(p_path)[0])

    cols = ["timestamp", "from_key", "to_key", "from_entity_id", "from_entity_type", "to_entity_id", "same_entity",
            "attempt_id"]  # fmt: skip
    got = rows_to_frame(s, cols)
    exp = p[cols].sort_values(cols[:3]).reset_index(drop=True)
    for c in cols[1:]:
        assert got[c].fillna("NA").astype(str).tolist() == exp[c].fillna("NA").astype(str).tolist(), c
    assert counts["pattern_rows_not_found"] == 1 and s.count() == 4  # joins never duplicate or drop rows
    with pytest.raises(ValueError, match="duplicated"):
        sd.attach_entities(s, acc.union(acc))


def test_usd_rates_and_conversion_match_pandas(spark):
    n = 30
    rows = [(1, "Euro", "US Dollar", 100.0, 117.0)] * n + [(1, "US Dollar", "Yen", 100.0, 10_540.0)] * n
    schema = ("cross_currency int, payment_currency string, receiving_currency string, "
              "amount_paid double, amount_received double")
    s = spark.createDataFrame(rows, schema)
    p = pd.DataFrame(rows, columns=["cross_currency", "payment_currency", "receiving_currency", "amount_paid",
                                    "amount_received"])  # fmt: skip
    rs, rp = sd.usd_rates(s), pdd.usd_rates(p)
    for cur in ("Euro", "Yen", "US Dollar"):
        assert rs.loc[cur, "usd_per_unit"] == pytest.approx(rp.loc[cur, "usd_per_unit"])
        assert rs.loc[cur, "source"] == rp.loc[cur, "source"]
    first = sd.add_amount_usd(s, rs).select("amount_usd").first()[0]
    assert first == pytest.approx(117.0)


def test_day_index_uses_calendar_days(spark):
    s = spark.createDataFrame(
        [(dt.datetime(2022, 9, 1, 23, 59), "1", "a", "1", "b", "US Dollar", "US Dollar")],
        "timestamp timestamp_ntz, from_bank string, from_account string, to_bank string, to_account string, "
        "payment_currency string, receiving_currency string",
    )
    out = sd.add_derived_columns(s, first_day=dt.date(2022, 8, 31)).first()
    assert out["day"] == 1 and out["hour"] == 23
