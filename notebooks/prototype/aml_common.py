"""Shared helpers for the AML (2B) prototype on IBM AML HI-Small.

Data choices for the prototype (see data/README.md):
- HI-Small only (5.08 M transactions, 0.10 % laundering), not Medium / Large.
- Days 1-10 only: days 11-18 are a simulation tail (about 1,100 transactions, ~59 % laundering).
- Self-transactions (same bank and account, incl. all Reinvestment) are removed from the graph.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/ibm_aml")
INTERIM = Path("data/interim")
REPORTS = Path("reports")
LAST_DAY = pd.Timestamp("2022-09-10 23:59")


def load_transactions(path: Path = RAW / "HI-Small_Trans.csv", keep_tail: bool = False) -> pd.DataFrame:
    """Load HI-Small, fix the duplicated 'Account' header, parse dates, add keys."""
    df = pd.read_csv(path, dtype={"Account": "string", "Account.1": "string"})
    df = df.rename(columns={"Account": "from_acc", "Account.1": "to_acc", "From Bank": "from_bank",
                            "To Bank": "to_bank", "Amount Paid": "amount_paid",
                            "Amount Received": "amount_received", "Payment Currency": "pay_ccy",
                            "Receiving Currency": "recv_ccy", "Payment Format": "fmt",
                            "Is Laundering": "is_laundering"})
    df["ts"] = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")
    df = df.drop(columns="Timestamp").drop_duplicates().sort_values("ts").reset_index(drop=True)
    # account key = bank + account number (8 account numbers exist in two banks)
    df["src"] = df["from_bank"].astype(str) + "_" + df["from_acc"]
    df["dst"] = df["to_bank"].astype(str) + "_" + df["to_acc"]
    df["day"] = df["ts"].dt.normalize()
    df["is_self"] = df["src"] == df["dst"]
    if not keep_tail:
        df = df[df["ts"] <= LAST_DAY]
    return df


def load_patterns(path: Path = RAW / "HI-Small_Patterns.txt") -> pd.DataFrame:
    """Parse the patterns file: a BEGIN line with the type, then CSV lines without header."""
    rows, current = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("BEGIN"):
            # e.g. "BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out"
            current = line.split(" - ", 1)[1].split(":")[0].strip()
            pattern_id = len({r[0] for r in rows})
            continue
        if line.startswith("END") or not line.strip() or current is None:
            continue
        parts = line.split(",")
        # bank ids are zero-padded here ("021174") but integers in the CSV (21174)
        rows.append((f"{current}#{pattern_id}", current, parts[0], int(parts[1]), parts[2],
                     int(parts[3]), parts[4], float(parts[7])))
    pat = pd.DataFrame(rows, columns=["pattern_id", "pattern_type", "Timestamp", "from_bank", "from_acc",
                                      "to_bank", "to_acc", "amount_paid"])
    pat["ts"] = pd.to_datetime(pat["Timestamp"], format="%Y/%m/%d %H:%M")
    pat["src"] = pat["from_bank"].astype(str) + "_" + pat["from_acc"]
    pat["dst"] = pat["to_bank"].astype(str) + "_" + pat["to_acc"]
    pat["day"] = pat["ts"].dt.normalize()
    return pat


def precision_at_k(y_true: np.ndarray, score: np.ndarray, k: int) -> float:
    order = np.argsort(-score)[:k]
    return float(np.mean(y_true[order])) if len(order) else float("nan")


def write_report(name: str, lines: list[str]) -> None:
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n-> report written to reports/{name}.txt")


def save_df(df: pd.DataFrame, name: str) -> None:
    """Parquet if pyarrow is installed (it is in the project environment), pickle otherwise."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(INTERIM / f"{name}.parquet", index=False)
    except ImportError:
        df.to_pickle(INTERIM / f"{name}.pkl")


def load_df(name: str) -> pd.DataFrame:
    p = INTERIM / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_pickle(INTERIM / f"{name}.pkl")
