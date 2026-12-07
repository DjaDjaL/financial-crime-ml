"""Project 2B, step 1: read, check and join the IBM HI-Small files, then measure what later steps will rely on.

Run from the repository root:
    uv run python scripts/p2b_01_prepare_data.py
Reads:   data/raw/ibm_aml/HI-Small_Trans.csv, HI-Small_Patterns.txt, HI-Small_accounts.csv  (configs/paths.yaml)
Writes:  data/interim/aml_clean.parquet          one row per transaction, clean types, derived columns, entities,
                                                 laundering attempt of each transaction (never versioned)
         data/interim/aml_patterns.parquet       the parsed patterns file (one row per pattern transaction)
         reports/p2b_01_prepare_data.txt         everything printed below
         reports/figures/p2b_01_*.png            three exploration figures (not versioned)

The logic lives in src/fincrime/aml/data.py (tested in tests/test_aml_data.py). This script orchestrates it and
MEASURES: each section answers one question listed in data/README.md ("First checks") or one hypothesis we will build
on (time span, account key, entity file, currencies, self-transfers, patterns, laundering accounts).
Nothing is modelled here and no split is fixed yet: the split depends on what section 3 and section 8 show.

Expected run time on a laptop: about 1 to 3 minutes (5 million rows), memory about 3 GB at peak.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without opening windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fincrime.aml.data import (  # noqa: E402
    TARGET,
    add_derived_columns,
    attach_entities,
    head_lines,
    implied_rates,
    match_patterns,
    parse_patterns,
    raw_header,
    read_accounts,
    read_transactions,
    validate_transactions,
)
from fincrime.common.config import load_yaml, repo_path  # noqa: E402
from fincrime.common.report import TextReport  # noqa: E402

OUT_TABLE = "data/interim/aml_clean.parquet"
OUT_PATTERNS = "data/interim/aml_patterns.parquet"
FIG_DIR = "reports/figures"


def sha256(path: Path) -> str:
    """Fingerprint of a raw file (read 1 MB at a time): ties every later result to an exact file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(x: float) -> str:
    return f"{100 * x:.3f} %"


def rate_table(df: pd.DataFrame, by: str | list[str], top: int | None = None) -> pd.DataFrame:
    """Rows, share of rows, laundering count and rate per group: the basic table of this exploration."""
    g = df.groupby(by, observed=True)[TARGET]
    t = pd.DataFrame({"rows": g.size(), "laundering": g.sum().astype("int64")})  # int64: avoids int8 overflow
    t["share_rows_%"] = 100 * t["rows"] / len(df)
    t["laundering_rate_%"] = 100 * t["laundering"] / t["rows"]
    t["share_of_laundering_%"] = 100 * t["laundering"] / max(1, int(df[TARGET].sum()))
    t = t.sort_values("rows", ascending=False)
    return t.head(top) if top else t


def fmt(t: pd.DataFrame) -> str:
    return t.to_string(float_format=lambda v: f"{v:,.3f}")


def main() -> None:
    rep = TextReport("p2b_01_prepare_data")
    t0 = time.time()
    paths = load_yaml("configs/paths.yaml")["ibm_aml"]
    tx_path, pat_path = repo_path(paths["transactions"]), repo_path(paths["patterns"])
    acc_path = repo_path(paths["accounts"])
    repo_path(FIG_DIR).mkdir(parents=True, exist_ok=True)
    repo_path(OUT_TABLE).parent.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------------------------- 1. raw files
    # What we check: the files exist, their fingerprints (for docs/data_card.md), and their first lines AS TEXT,
    # before any parsing: if a format assumption is wrong (header, pattern blocks, accounts columns), we see it here.
    rep.section("1. Raw files (fingerprints and first lines, before any parsing)")
    for p in (tx_path, pat_path, acc_path):
        if not p.exists():
            rep.log(f"MISSING: {p}")
            continue
        rep.log(f"{p.name}: {p.stat().st_size / 1e6:,.1f} MB, sha256 = {sha256(p)}")
        for line in head_lines(p, n=4):
            rep.log(f"    | {line}")

    # -------------------------------------------------------------------------------------------- 2. contract
    # Hypotheses: exact 11-column header; no missing value; binary label; no negative amount. Stops otherwise.
    rep.section("2. Transactions: read and data contract")
    tx = read_transactions(tx_path)
    validate_transactions(tx)
    rep.log(f"rows: {len(tx):,} | columns: {tx.shape[1]} | memory: {tx.memory_usage(deep=True).sum() / 1e6:,.0f} MB")
    n_l = int(tx[TARGET].sum())
    rep.log(f"laundering: {n_l:,} ({pct(tx[TARGET].mean())}), i.e. 1 in {len(tx) / n_l:,.0f}")
    rep.log("(IBM paper, Table 4, HI-Small: ~5M transactions, ~3.6K laundering, 1 in 981)")
    dup_all = int(tx.duplicated().sum())
    rep.log(f"fully identical rows: {dup_all:,} (kept: two identical payments can both be real)")
    zero_p, zero_r = int((tx["amount_paid"] == 0).sum()), int((tx["amount_received"] == 0).sum())
    rep.log(f"zero amounts: paid {zero_p:,}, received {zero_r:,}")
    rep.log(f"file sorted by timestamp: {tx['timestamp'].is_monotonic_increasing} (no code relies on it)")
    df = add_derived_columns(tx)
    del tx

    # -------------------------------------------------------------------------------------------- 3. time
    # Question (data/README.md): sources disagree on the span (10 vs 18 days). A thin tail of late days would matter
    # for the split: a "test" block made of a nearly empty tail would be meaningless.
    rep.section("3. Time span and laundering by day")
    rep.log(f"first: {df['timestamp'].min()} | last: {df['timestamp'].max()}")
    by_day = rate_table(df, "day").sort_index()
    first_midnight = df["timestamp"].min().normalize()
    by_day.insert(0, "date", [str((first_midnight + pd.Timedelta(days=int(d))).date()) for d in by_day.index])
    rep.log(fmt(by_day))
    hours = rate_table(df, "hour").sort_index()
    rep.log("laundering rate by hour (min / max over hours): "
            f"{hours['laundering_rate_%'].min():.3f} % / {hours['laundering_rate_%'].max():.3f} %")
    n_ts = df["timestamp"].nunique()
    rep.log(f"distinct timestamps: {n_ts:,} for {len(df):,} rows (minute precision: ties are common)")

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].bar(by_day["date"], by_day["rows"] / 1e3, color="#4C72B0")
    ax[0].set_title("Transactions per day (thousands)")
    ax[1].bar(by_day["date"], by_day["laundering_rate_%"], color="#DD8452")
    ax[1].set_title("Laundering rate per day (%)")
    for a in ax:
        a.tick_params(axis="x", rotation=60, labelsize=8)
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_01_by_day.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 4. accounts
    # Questions: is the account number unique on its own, or only with the bank? Does the accounts file cover every
    # account seen in transactions? Is "entity" a real customer key (several accounts per entity)?
    rep.section("4. Accounts, banks and entities")
    senders, receivers = df["from_key"].unique(), df["to_key"].unique()
    all_keys = pd.Index(senders).union(pd.Index(receivers))
    all_numbers = pd.Index(df["from_account"].unique()).union(pd.Index(df["to_account"].unique()))
    rep.log(f"distinct accounts, key = bank + number: {len(all_keys):,} | number alone: {len(all_numbers):,}")
    rep.log(f"  -> number alone is {'NOT ' if len(all_numbers) < len(all_keys) else ''}a sufficient key")
    rep.log(f"senders: {len(senders):,} | receivers: {len(receivers):,} | "
            f"only receive: {len(pd.Index(receivers).difference(pd.Index(senders))):,} | "
            f"only send: {len(pd.Index(senders).difference(pd.Index(receivers))):,}")
    banks = pd.Index(df["from_bank"].unique()).union(pd.Index(df["to_bank"].unique()))
    rep.log(f"distinct banks: {len(banks):,}")

    acc = None
    if acc_path.exists():
        rep.log(f"accounts file header: {raw_header(acc_path)}")
        acc, mapping = read_accounts(acc_path)
        rep.log(f"column mapping used: {mapping}")
        rep.log(f"accounts file: {len(acc):,} rows | distinct keys: {acc['key'].nunique():,} | "
                f"duplicated keys: {int(acc['key'].duplicated().sum()):,}")
        in_file = all_keys.isin(acc["key"])
        rep.log(f"transaction accounts found in the accounts file: {in_file.sum():,} / {len(all_keys):,} "
                f"({pct(in_file.mean())})")
        rep.log(f"accounts of the file never seen in transactions: {(~acc['key'].isin(all_keys)).sum():,}")
        if "entity_id" in acc:
            per_entity = acc.groupby("entity_id").size()
            rep.log(f"entities: {per_entity.size:,} | accounts per entity: mean {per_entity.mean():.2f}, "
                    f"max {per_entity.max():,}, share of entities with >1 account {pct((per_entity > 1).mean())}")
            if not acc["key"].duplicated().any():
                df = attach_entities(df, acc)
                rep.log(f"transactions with sender entity known: {pct(df['from_entity_id'].notna().mean())} | "
                        f"receiver: {pct(df['to_entity_id'].notna().mean())}")
                rep.log(f"same-entity transfers (between two accounts of one owner): {int(df['same_entity'].sum()):,} "
                        f"({pct(df['same_entity'].mean())}), "
                        f"laundering rate {pct(df.loc[df['same_entity'] == 1, TARGET].mean())}")
                if "from_entity_type" in df:
                    rep.log("laundering by SENDER entity type (our parsing of entity names, see data.entity_type):")
                    rep.log(fmt(rate_table(df, "from_entity_type", top=10)))
    else:
        rep.log("accounts file not found: entity columns skipped")

    # -------------------------------------------------------------------------------------------- 5. transaction types
    rep.section("5. Payment formats, currencies, self-transfers")
    rep.log("by payment format:")
    fmt_table = rate_table(df, "payment_format")
    rep.log(fmt(fmt_table))
    rep.log("by payment currency:")
    rep.log(fmt(rate_table(df, "payment_currency")))
    flags = (("cross_currency", "cross-currency"), ("self_transfer", "self-transfer"), ("same_bank", "same bank"))
    for col, label in flags:
        m = df[col] == 1
        rep.log(f"{label}: {int(m.sum()):,} rows ({pct(m.mean())}), laundering rate {pct(df.loc[m, TARGET].mean())} "
                f"vs {pct(df.loc[~m, TARGET].mean())} otherwise")
    rep.log("payment formats of self-transfers:")
    rep.log(df.loc[df["self_transfer"] == 1, "payment_format"].value_counts().head(8).to_string())

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ft = fmt_table.sort_values("laundering_rate_%")
    ax.barh(ft.index.astype(str), ft["laundering_rate_%"], color="#DD8452")
    for y, (r, n) in enumerate(zip(ft["laundering_rate_%"], ft["rows"], strict=True)):
        ax.text(r, y, f"  {r:.3f} %  ({n / 1e3:,.0f}k rows)", va="center", fontsize=8)
    ax.set_xlabel("Laundering rate (%)")
    ax.set_title("Laundering rate by payment format")
    ax.set_xlim(0, ft["laundering_rate_%"].max() * 1.6)
    fig.tight_layout()
    fig.savefig(repo_path(FIG_DIR) / "p2b_01_payment_format.png", dpi=130)
    plt.close(fig)

    # -------------------------------------------------------------------------------------------- 6. amounts
    # Amounts are in different currencies: comparing raw amounts across currencies is meaningless. We compare within
    # the most frequent payment currency only, and look at round amounts (a classic structuring signal).
    rep.section("6. Amounts (within the most frequent payment currency)")
    top_cur = df["payment_currency"].value_counts().index[0]
    sub = df[df["payment_currency"] == top_cur]
    q = [0.01, 0.25, 0.5, 0.75, 0.99]
    rep.log(f"currency: {top_cur} ({pct(len(sub) / len(df))} of rows)")
    rep.log(f"amount paid quantiles {q}:")
    rep.log(f"  legitimate: {np.round(sub.loc[sub[TARGET] == 0, 'amount_paid'].quantile(q).to_numpy(), 2)}")
    rep.log(f"  laundering: {np.round(sub.loc[sub[TARGET] == 1, 'amount_paid'].quantile(q).to_numpy(), 2)}")
    for step in (1, 100, 1000):
        r = (sub["amount_paid"] % step == 0)
        rep.log(f"amount multiple of {step:>4}: {pct(r.mean())} of rows, "
                f"laundering rate {pct(sub.loc[r, TARGET].mean())} "
                f"vs {pct(sub.loc[~r, TARGET].mean())}")
    diff = (df["cross_currency"] == 0) & (df["amount_paid"] != df["amount_received"])
    rep.log(f"same currency but amount paid != amount received: {int(diff.sum()):,} rows (fees? to understand)")

    # -------------------------------------------------------------------------------------------- 7. exchange rates
    # Hypothesis: the simulator uses fixed exchange rates. If the coefficient of variation is ~0 within each pair,
    # every amount can later be converted to one currency exactly (decided in step 2, not here).
    rep.section("7. Exchange rates implied by cross-currency transactions")
    rates = implied_rates(df)
    rep.log(fmt(rates.head(20)))
    rep.log(f"pairs with >= 50 transactions: {len(rates)} | max coefficient of variation: {rates['cv'].max():.2e}")

    # -------------------------------------------------------------------------------------------- 8. patterns
    # Questions: does the parser understand the file? What share of laundering transactions belongs to a documented
    # pattern (coverage)? How long does an attempt last (this sets the buffer between split blocks)?
    rep.section("8. Laundering patterns file")
    pat, counts = parse_patterns(pat_path)
    rep.log(f"parser counts: {counts}")
    if not pat.empty:
        attempts = pat.groupby("attempt_id").agg(
            pattern_type=("pattern_type", "first"), n_tx=("timestamp", "size"),
            start=("timestamp", "min"), end=("timestamp", "max"),
        )
        attempts["duration_h"] = (attempts["end"] - attempts["start"]) / pd.Timedelta(hours=1)
        per_type = attempts.groupby("pattern_type").agg(
            attempts=("n_tx", "size"), tx=("n_tx", "sum"), tx_median=("n_tx", "median"),
            duration_h_median=("duration_h", "median"), duration_h_p90=("duration_h", lambda s: s.quantile(0.9)),
            duration_h_max=("duration_h", "max"),
        ).sort_values("tx", ascending=False)
        rep.log(fmt(per_type))
        rep.log(f"pattern details (text after ':'), most frequent: "
                f"{pat.drop_duplicates('attempt_id')['pattern_detail'].value_counts().head(6).to_dict()}")
        rep.log(f"labels inside the patterns file: {pat[TARGET].value_counts().to_dict()}")
        rep.log(f"attempt duration over all attempts: median {attempts['duration_h'].median():.1f} h, "
                f"p90 {attempts['duration_h'].quantile(0.9):.1f} h, max {attempts['duration_h'].max():.1f} h")

        df, mcounts = match_patterns(df, pat)
        rep.log(f"matching with transactions: {mcounts}")
        laund = df[TARGET] == 1
        in_pat = df["attempt_id"] >= 0
        n_in = int((laund & in_pat).sum())
        rep.log(f"laundering transactions inside a documented attempt: {n_in:,} / {int(laund.sum()):,} "
                f"({pct((laund & in_pat).sum() / laund.sum())})")
        rep.log(f"matched pattern transactions labelled legitimate: {int((~laund & in_pat).sum()):,}")
        rep.log("laundering transactions by pattern type (after matching):")
        rep.log(df.loc[laund, "pattern_type"].fillna("<no documented pattern>").value_counts().to_string())

        fig, ax = plt.subplots(figsize=(7, 3.6))
        pt = per_type.sort_values("tx")
        ax.barh(pt.index.astype(str), pt["tx"], color="#4C72B0")
        for y, (n, a) in enumerate(zip(pt["tx"], pt["attempts"], strict=True)):
            ax.text(n, y, f"  {n:,} tx / {a:,} attempts", va="center", fontsize=8)
        ax.set_xlim(0, pt["tx"].max() * 1.5)
        ax.set_title("Documented laundering attempts by pattern type")
        ax.set_xlabel("Transactions")
        fig.tight_layout()
        fig.savefig(repo_path(FIG_DIR) / "p2b_01_patterns.png", dpi=130)
        plt.close(fig)
        pat.to_parquet(repo_path(OUT_PATTERNS), index=False)

    # ---------------------------------------------------------------------------------- 9. accounts in laundering
    # Questions for the modelling design (an analogue of project 2A's label contamination): do launderers only launder,
    # or do their accounts also make normal transactions? Do they have many more counterparties?
    rep.section("9. Accounts involved in laundering")
    l_from = set(df.loc[df[TARGET] == 1, "from_key"])
    l_to = set(df.loc[df[TARGET] == 1, "to_key"])
    involved = l_from | l_to
    rep.log(f"accounts sending laundering: {len(l_from):,} | receiving: {len(l_to):,} | either: {len(involved):,} "
            f"({pct(len(involved) / len(all_keys))} of accounts)")
    sent = df.groupby("from_key")[TARGET].agg(["size", "sum"]).astype("int64")
    s_inv = sent.loc[sent.index.isin(list(l_from))]
    rep.log(f"for accounts that send laundering: share of their outgoing transactions that are laundering: "
            f"median {pct((s_inv['sum'] / s_inv['size']).median())}, mean {pct((s_inv['sum'] / s_inv['size']).mean())}")
    later = df.loc[df["from_key"].isin(list(l_from))].sort_values("timestamp")
    first_l = later.loc[later[TARGET] == 1].groupby("from_key")["timestamp"].min()
    later = later.join(first_l.rename("first_laundering"), on="from_key")
    after = later["timestamp"] > later["first_laundering"]
    rep.log(f"outgoing transactions of these accounts AFTER their first laundering: {int(after.sum()):,}, "
            f"of which laundering {pct(later.loc[after, TARGET].mean())} (vs base rate {pct(df[TARGET].mean())})")
    out_deg = df.groupby("from_key")["to_key"].nunique()
    in_deg = df.groupby("to_key")["from_key"].nunique()
    degrees = (("out-degree (distinct receivers)", out_deg, l_from), ("in-degree (distinct senders)", in_deg, l_to))
    for name, deg, keys in degrees:
        inv = deg.index.isin(list(keys))
        rep.log(f"{name}: median {deg[inv].median():.0f} / p90 {deg[inv].quantile(0.9):.0f} for laundering accounts vs "
                f"median {deg[~inv].median():.0f} / p90 {deg[~inv].quantile(0.9):.0f} for others")

    # -------------------------------------------------------------------------------------------- 10. output
    rep.section("10. Output")
    out = repo_path(OUT_TABLE)
    df.to_parquet(out, index=False)
    rep.log(f"{OUT_TABLE}: {len(df):,} rows x {df.shape[1]} columns, {out.stat().st_size / 1e6:,.0f} MB")
    rep.log(f"columns: {list(df.columns)}")
    rep.log("label-derived columns (never model inputs): is_laundering, attempt_id, pattern_type, pattern_detail")
    rep.log(f"run time: {time.time() - t0:,.0f} s")
    rep.save()


if __name__ == "__main__":
    main()
