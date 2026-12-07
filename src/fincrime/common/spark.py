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
- master "local[8]": one machine, 8 task slots (local[*] = all cores froze a 16 GB laptop; `size_for_machine`
  caps memory and cores for the computer it runs on).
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

import math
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


def machine_resources() -> tuple[float | None, int]:
    """(total RAM in GB, number of logical CPUs) of this computer; RAM is None if it cannot be read.

    No extra dependency: Windows asks the kernel through ctypes (GlobalMemoryStatusEx), Linux / macOS use sysconf.
    """
    cpus = os.cpu_count() or 2
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]  # fmt: skip

            stat = MemoryStatus()
            stat.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return stat.ullTotalPhys / 2**30, cpus
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, cpus
    except (AttributeError, OSError, ValueError):
        return None, cpus


def size_for_machine(cfg: dict[str, Any], total_gb: float | None, cpus: int) -> dict[str, Any]:
    """Cap the configured memory and cores so that Spark cannot freeze this computer (step-1 document, part I7).

    1. heap <= 40 % of the RAM: the JVM uses ~20 % more than its heap, and Windows + VS Code + a browser ~5 GB.
    2. unified memory = (heap - 300 MB) x 0.6 (Spark's spark.memory.fraction); cores <= unified / 0.4 GB so that each
       running task keeps about 400 MB; and at least 2 threads stay free for the system.
    `local[*]` is resolved to a number first. The configured values are kept when they are already below the caps.
    """
    out = dict(cfg)
    raw = str(cfg["driver_memory"]).strip().lower()
    mem_gb = float(raw[:-1]) / 1024 if raw.endswith("m") else float(raw.rstrip("g"))
    if total_gb:
        mem_gb = min(mem_gb, max(1.0, math.floor(0.4 * total_gb)))
    out["driver_memory"] = f"{max(1, int(mem_gb))}g"
    master = str(cfg["master"])
    m = master.strip()
    wanted = cpus if m == "local[*]" else 1 if m == "local" else int(m[6:-1])
    unified_gb = (mem_gb * 1024 - 300) * 0.6 / 1024
    cores = max(1, min(wanted, cpus - 2, math.floor(unified_gb / 0.4)))
    out["master"] = f"local[{cores}]"
    return out


def get_spark(app_name: str = "financial-crime-ml") -> SparkSession:
    """Create (or reuse) the local Spark session. The Spark UI is at http://localhost:4040 while it runs.

    Memory and cores come from configs/spark.yaml, capped for this computer by `size_for_machine`.
    """
    from pyspark.sql import SparkSession

    prepare_environment()
    total_gb, cpus = machine_resources()
    cfg = size_for_machine(load_yaml("configs/spark.yaml"), total_gb, cpus)
    repo_path(cfg["local_dir"]).mkdir(parents=True, exist_ok=True)
    builder = SparkSession.builder.appName(app_name).master(str(cfg["master"]))
    for key, value in spark_settings(cfg).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")  # keep the terminal readable (Spark logs a lot at INFO level)
    return spark
