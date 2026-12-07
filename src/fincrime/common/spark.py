"""One place to create the local Spark session used by project 2B (HI-Medium, 32 million transactions).

What Spark is, in one paragraph
-------------------------------
Apache Spark is a distributed computing engine written in Scala; it runs on the Java virtual machine (JVM).
PySpark is its Python interface: our Python code describes the computation, and Spark executes it in the JVM,
splitting each table into PARTITIONS processed in parallel by several cores (here: the cores of this laptop,
`local[*]`; in a bank: the machines of a cluster). Two ideas matter for reading our code:
- Lazy evaluation: transformations (`filter`, `withColumn`, `join`, `groupBy`) only build a PLAN; nothing runs until
  an ACTION (`count`, `collect`, `write`). Spark then optimises the whole plan before running it.
- Shuffle: an operation that needs rows of the same key together (`groupBy`, `join`, window by account) moves rows
  between partitions. It is the expensive part; `spark.sql.shuffle.partitions` sets how many pieces it produces.

Why every setting below (values in configs/spark.yaml)
-----------------------------------------------------
- master "local[*]": one machine, all cores.
- spark.driver.memory: in local mode the "driver" JVM does all the work, so this is Spark's memory budget.
- spark.sql.shuffle.partitions: 64 instead of the default 200 (sized for clusters; too many tiny tasks locally).
- spark.local.dir: where Spark spills to disk when memory is short; inside data/ (git-ignored).
- spark.sql.session.timeZone = UTC and spark.sql.timestampType = TIMESTAMP_NTZ: timestamps are read as plain
  "wall-clock" values without time zone ("NTZ" = no time zone), exactly like pandas' naive timestamps. Otherwise Spark
  would interpret "2022/09/01 00:20" in the computer's time zone and could shift it when writing parquet.
- spark.sql.parquet.outputTimestampType = TIMESTAMP_MICROS: a standard parquet timestamp that pandas / pyarrow read
  directly (Spark's historical default, INT96, is deprecated).

Windows specifics (step-1 document, part I2)
--------------------------------------------
Spark needs Java (JDK 17 or 21) and, on Windows, Hadoop's helper `winutils.exe` (+ `hadoop.dll`) to write files.
If HADOOP_HOME is not set but C:\\hadoop\\bin\\winutils.exe exists, we set it; and we put HADOOP_HOME\\bin on PATH
(for hadoop.dll). Both only for this process, before the JVM starts (the JVM inherits the environment of Python).
PYSPARK_PYTHON is set to the current interpreter so that any Python worker uses the project's virtual environment.

We never call `toPandas()` / `createDataFrame(pandas_df)`: PySpark 4's pandas bridge requires pandas < 3, and this
project uses pandas 3. Spark writes parquet; pandas reads parquet. Small results come back with `collect()`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fincrime.common.config import load_yaml, repo_path

if TYPE_CHECKING:  # imported only for type hints: the module stays importable without pyspark installed
    from pyspark.sql import SparkSession

WINDOWS_HADOOP = Path("C:/hadoop")


def prepare_environment() -> None:
    """Environment variables the JVM must see before it starts (call it before building any Spark session).

    PYSPARK_PYTHON matters on Windows: when Spark needs a Python worker (e.g. `createDataFrame` from a Python list),
    it starts the program named "python". On Windows that name often points to the Microsoft Store shortcut instead
    of the project's virtual environment ("Python est introuvable"), and the worker never connects back.
    """
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if os.name != "nt":
        return
    if "HADOOP_HOME" not in os.environ and (WINDOWS_HADOOP / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(WINDOWS_HADOOP)
    hadoop_bin = Path(os.environ.get("HADOOP_HOME", str(WINDOWS_HADOOP))) / "bin"
    if hadoop_bin.exists() and str(hadoop_bin) not in os.environ.get("PATH", ""):
        # hadoop.dll must be findable on PATH, otherwise writing files fails with "UnsatisfiedLinkError ... NativeIO"
        os.environ["PATH"] = str(hadoop_bin) + os.pathsep + os.environ.get("PATH", "")


def spark_settings(cfg: dict[str, Any] | None = None) -> dict[str, str]:
    """The Spark configuration as a plain dictionary (tested without starting Spark)."""
    cfg = cfg or load_yaml("configs/spark.yaml")
    local_dir = repo_path(cfg["local_dir"])
    return {
        "spark.driver.memory": str(cfg["driver_memory"]),
        "spark.sql.shuffle.partitions": str(cfg["shuffle_partitions"]),
        "spark.local.dir": str(local_dir),
        "spark.sql.session.timeZone": str(cfg["timezone"]),
        "spark.sql.timestampType": "TIMESTAMP_NTZ",
        "spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS",
        "spark.ui.showConsoleProgress": "true",
    }


def get_spark(app_name: str = "financial-crime-ml") -> SparkSession:
    """Create (or reuse) the local Spark session. The Spark UI is at http://localhost:4040 while it runs."""
    from pyspark.sql import SparkSession

    prepare_environment()
    cfg = load_yaml("configs/spark.yaml")
    repo_path(cfg["local_dir"]).mkdir(parents=True, exist_ok=True)
    builder = SparkSession.builder.appName(app_name).master(str(cfg["master"]))
    for key, value in spark_settings(cfg).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")  # keep the terminal readable (Spark logs a lot at INFO level)
    return spark
