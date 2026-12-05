"""Project 2A, step 4b: autoencoder anomaly score (PyTorch) vs the supervised models.

Install PyTorch once (optional "deep" group of pyproject.toml):
    uv sync --extra dev --extra deep
Run from the repository root:
    uv run python scripts/p2a_04b_autoencoder.py
Reads:   data/interim/ieee_clean.parquet, data/interim/p2a_02_scores.parquet, data/interim/p2a_04_scores.parquet
Writes:  reports/p2a_04b_autoencoder.txt, data/interim/p2a_04b_scores.parquet

Sections
--------
1. Inputs: step-2 preparation + behavioural features, fitted on LEGITIMATE training payments.
2. Autoencoder trained on legitimate training payments (held-out 10 % for early stopping).
3. Anomaly score = reconstruction error: validation and test, overall and by customer segment,
   next to the logistic regression and the chosen LightGBM (same rows).
4. Fully unsupervised variant (all training payments, no label at all), validation only.
5. Complementarity with LightGBM: does the autoencoder catch frauds that LightGBM misses?
6. What looks abnormal: input columns whose reconstruction error is most raised for frauds.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fincrime.common.config import repo_path
from fincrime.common.report import TextReport
from fincrime.common.split import TemporalSplit
from fincrime.fraud.autoencoder import make_preprocessor, reconstruction_error, to_matrix, train_autoencoder
from fincrime.fraud.baselines import add_model_inputs
from fincrime.fraud.data import ID_COL, TARGET
from fincrime.fraud.evaluation import customer_segment, metric_interval, metrics_by_segment, metrics_table
from fincrime.fraud.features import behaviour_feature_names, build_behaviour_features

INPUT = "data/interim/ieee_clean.parquet"
STEP2_SCORES = "data/interim/p2a_02_scores.parquet"
STEP4_SCORES = "data/interim/p2a_04_scores.parquet"
SCORES_OUT = "data/interim/p2a_04b_scores.parquet"


def pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def show(rep: TextReport, table: pd.DataFrame, digits: int = 3) -> None:
    for line in table.to_string(float_format=lambda v: f"{v:.{digits}f}").splitlines():
        rep.log("  " + line)


def aligned(path: str, block: str, ids: np.ndarray) -> pd.DataFrame:
    s = pd.read_parquet(repo_path(path))
    return s[s["block"] == block].set_index(ID_COL).loc[ids]


def main() -> None:
    import torch

    rep = TextReport("p2a_04b_autoencoder")
    t0 = time.time()
    df = pd.read_parquet(repo_path(INPUT))
    df = pd.concat([df, build_behaviour_features(df)], axis=1)
    train, valid, test = (add_model_inputs(p) for p in TemporalSplit.from_yaml().split(df))
    rep.log(f"torch {torch.__version__}; train {len(train):,} | valid {len(valid):,} | test {len(test):,} rows")

    # ------------------------------------------------------------------------------------------------ 1
    rep.section("1. Inputs")
    novelty = ["uid_new_email", "uid_new_device"]
    heavy = [c for c in behaviour_feature_names() if c not in novelty]
    legit = train[train[TARGET] == 0]
    prep = make_preprocessor(heavy, novelty + ["uid_partial"]).fit(legit)
    names = prep.get_feature_names_out()
    x_legit = to_matrix(prep, legit)
    x_va, x_te = to_matrix(prep, valid), to_matrix(prep, test)
    rep.log(f"{x_legit.shape[1]} inputs per payment after preparation (fitted on {len(legit):,} legitimate train rows)")
    rep.log(f"share of input values clipped at +/-5 standard deviations (valid): {pct(np.mean(np.abs(x_va) >= 5))}")

    # ------------------------------------------------------------------------------------------------ 2
    rep.section("2. Training on legitimate training payments")
    t_fit = time.time()
    model, history = train_autoencoder(x_legit)
    rep.log(f"trained in {time.time() - t_fit:.0f} s; epochs run: {len(history)}; best held-out loss "
            f"{history['holdout_loss'].min():.4f}")
    show(rep, history.set_index("epoch"), digits=4)
    n_params = sum(p.numel() for p in model.parameters())
    rep.log(f"architecture {x_legit.shape[1]} -> 64 -> 16 -> 64 -> {x_legit.shape[1]}; {n_params:,} weights")

    # ------------------------------------------------------------------------------------------------ 3
    rep.section("3. Anomaly score = reconstruction error, vs supervised models")
    results = {}
    for block, part, x in (("valid", valid, x_va), ("test", test, x_te)):
        ids = part[ID_COL].to_numpy()
        y = part[TARGET].to_numpy()
        ae = reconstruction_error(model, x)
        s2, s4 = aligned(STEP2_SCORES, block, ids), aligned(STEP4_SCORES, block, ids)
        scores = {"autoencoder": ae, "logistic": s2["logistic"].to_numpy(), "LightGBM": s4["lgbm"].to_numpy()}
        results[block] = (y, scores, part)
        rep.log(f"{block} (base rate {pct(y.mean())}):")
        show(rep, metrics_table(y, scores))
        lo, hi = metric_interval(y, ae, part["uid"].to_numpy())
        rep.log(f"  autoencoder PR-AUC 95 % interval (customer bootstrap): [{lo:.3f}, {hi:.3f}]")
        legit_err, fraud_err = np.median(ae[y == 0]), np.median(ae[y == 1])
        rep.log(f"  median reconstruction error: legitimate {legit_err:.3f}, fraud {fraud_err:.3f} "
                f"(x{fraud_err / legit_err:.2f})")
    y, scores, part = results["test"]
    rep.log("test by customer segment (autoencoder):")
    show(rep, metrics_by_segment(y, scores["autoencoder"], customer_segment(part, train)))

    # ------------------------------------------------------------------------------------------------ 4
    rep.section("4. Fully unsupervised variant: trained on ALL training payments, no label at all (validation)")
    prep_all = make_preprocessor(heavy, novelty + ["uid_partial"]).fit(train)
    model_all, hist_all = train_autoencoder(to_matrix(prep_all, train))
    ae_all = reconstruction_error(model_all, to_matrix(prep_all, valid))
    y_va = valid[TARGET].to_numpy()
    rep.log(f"epochs run: {len(hist_all)}")
    show(rep, metrics_table(y_va, {"AE legit-only": results["valid"][1]["autoencoder"], "AE all rows": ae_all}))

    # ------------------------------------------------------------------------------------------------ 5
    rep.section("5. Complementarity with LightGBM (test, top 1 % alerts of each)")
    y, scores, _ = results["test"]
    k = int(np.floor(0.01 * len(y)))
    top = {name: set(np.argsort(-s, kind="stable")[:k]) for name, s in scores.items()}
    frauds = set(np.flatnonzero(y == 1))
    lgb_hit, ae_hit = top["LightGBM"] & frauds, top["autoencoder"] & frauds
    rep.log(f"{len(frauds):,} frauds; LightGBM top 1 % catches {len(lgb_hit):,}, autoencoder top 1 % catches "
            f"{len(ae_hit):,}; both {len(lgb_hit & ae_hit):,}; autoencoder only {len(ae_hit - lgb_hit):,}")
    rho = spearmanr(scores["LightGBM"], scores["autoencoder"]).statistic
    rep.log(f"rank correlation between the two scores (Spearman): {rho:.3f}")

    # ------------------------------------------------------------------------------------------------ 6
    # Per input column: mean reconstruction error on validation frauds / on validation legitimate payments.
    # Columns with a high ratio are where frauds look most "abnormal" to the autoencoder.
    rep.section("6. What looks abnormal: inputs whose error is most raised for frauds (validation)")
    per_col = reconstruction_error(model, x_va, per_feature=True)
    ratio = pd.Series(per_col[y_va == 1].mean(axis=0) / (per_col[y_va == 0].mean(axis=0) + 1e-9), index=names)
    for col, r in ratio.sort_values(ascending=False).head(12).items():
        rep.log(f"  x{r:5.2f}  {col}")

    rep.section("7. Output")
    out = pd.concat(
        [
            pd.DataFrame({ID_COL: p[ID_COL].to_numpy(), "block": b, "autoencoder": results[b][1]["autoencoder"]})
            for b, p in (("valid", valid), ("test", test))
        ]
    )
    out.to_parquet(repo_path(SCORES_OUT), index=False)
    rep.log(f"written {SCORES_OUT}; run time {(time.time() - t0) / 60:.1f} min")
    rep.save()


if __name__ == "__main__":
    main()
