# financial-crime-ml

> **Status (December 2026): 2A (card fraud) done, from data checks to a served and monitored model; 2B (AML) in
> progress.** Every 2A number below comes from the reports in `reports/` (one text report per script).

Card fraud detection (**2a**) and anti-money-laundering alert prioritisation with an
evaluated investigation agent (**2b**), built the way a bank would have to validate it.

## Results

All 2A results are on the **held-out test month** (days 154-182, 82,325 payments, 3.48 % fraud), measured once;
every choice (features, trees, calibrator, thresholds) was made on the validation month. 95 % intervals are paired
customer-cluster bootstraps.

| Claim | Metric | Pre-registered success threshold | Result |
|---|---|---|---|
| ML beats rules on card fraud | Expected cost and PR-AUC on the held-out month, cluster-bootstrap CI by customer | Cost difference CI excludes 0 | **Met on PR-AUC**: rules 0.112, logistic 0.428 [0.395, 0.463], LightGBM 0.527 [0.492, 0.564]; in the top 1 % (823 alerts): about 193 / 655 / 706 frauds. Cost: the cost-based policy saves 140 k$ a month [103, 177] vs reviewing the top 1 % of LightGBM scores; a direct rules-vs-ML cost was not computed |
| LightGBM is worth its complexity vs logistic regression | Same | Material gain defined in the validation report | **Met**: PR-AUC +0.099 [+0.067, +0.127]; 706 vs 655 frauds for the same 823 reviews (+8 %); stable over 3 periods (+0.12 to +0.18). Our behaviour features added nothing demonstrable (+0.007 [-0.001, +0.014]), so the simpler set was kept |
| Probabilities are reliable | Brier score, reliability curve on test | Close to diagonal; better than uncalibrated | **Met, with a caveat**: Platt scaling (chosen on validation) cuts ECE from 0.0076 to 0.0031 (Brier 0.0227 -> 0.0225; constant-score reference 0.0336), ranking unchanged; still over-confident at the very top (predicted 0.905 -> 76 % observed) |
| Anomaly scores add frauds | Incremental recall at fixed alert volume | CI of the gain > 0 | **Not met**: autoencoder PR-AUC 0.076; at 1 % of alerts it finds 5 frauds LightGBM misses; the "k most anomalous" rule chosen on validation (k = 200) gave 4 extra frauds for 200 reviews on test (2 %, below the base rate) |
| AML prioritisation reduces workload | Alerts avoided at fixed recall (e.g. 95 %) | Stable across 2 windows and 2 dataset sizes | _2B, in progress_ |
| Below-threshold alerts are safe | Random sample, Clopper-Pearson upper bound | Upper bound below tolerance (e.g. 1 %) | _2B, in progress_ |
| GNN adds value | Same metrics as LightGBM + graph features | Beats it out of time | _2B, in progress_ |
| Agent is reliable | Claims backed by tool evidence; numbers traceable; judge kappa | 100 % traceable numbers; kappa > 0.6 | _2B, in progress_ |

**User stories (2A)**

| User story | Result |
|---|---|
| Each transaction scored in < 100 ms with its main reasons | **Met for alerts**: one payment at a time, p50 46 ms / p95 85 ms with 5 SHAP reasons for reviewed or blocked payments; through the API p50 64 ms / p95 74 ms (laptop, no network) |
| Accept / review / block thresholds minimising expected cost under the daily review capacity | **Met**: expected-cost policy with a blocking floor (p >= 0.8) chosen on validation for <= 0.1 % good payments blocked; -140 k$ a month vs top-1 % review, 934 vs 668 frauds stopped, 48 % vs 16 % of fraud dollars. Caveat: 0.136 % good payments blocked on test, above the 0.1 % tolerance. Live version (7-day rolling saving threshold + daily counter) respects capacity for +9.5 k$ [-1.7, +19.0] vs the impossible whole-day sort |

**Other 2A findings worth knowing**
- **Memorisation**: adding customer identifiers (card1, addr1, D1n) raises validation PR-AUC by +0.054, all of it on already-known customers (Vesta propagates fraud labels to the whole customer): the model kept does not use them.
- **Cost assumptions drive blocking**: with a 20 $ false-block cost the cheapest policy blocks 5 % of payments (64 % of them good), hence an explicit tolerance instead of a guessed cost.
- **Drift**: 18 columns shift strongly (PSI 0.28-0.32) on the test month because they are far less often missing (a data-feed change); the model barely uses them: weekly PSI of probabilities < 0.01, weekly PR-AUC 0.47-0.57.
- **Serving**: the decision chain (LightGBM + Platt + cost rule + floor + SHAP reasons) is one object, versioned in MLflow (`fraud-scorer@champion`), served by FastAPI and packaged with Docker; scores are checked identical from evaluation to registry to API.

Success criteria were written **before** modelling (see `docs/decisions.md`).
A disappointing result is reported as a finding, not hidden.

## User stories

- As a fraud analyst, I want each transaction scored in < 100 ms with its three main reasons.
- As a fraud manager, I want accept / review / block thresholds that minimise expected cost under my team's daily review capacity.
- As an AML investigator, I want alerts ranked so that I review fewer false positives without missing more true cases, with evidence that the low-priority bucket is safe.
- As an AML investigator, I want a draft investigation report where every statement cites the tool output it comes from, and that never asserts guilt.

## Data

| Dataset | Use | Licence / terms | Key caveat |
|---|---|---|---|
| IEEE-CIS Fraud Detection (Vesta, Kaggle) | 2a | Kaggle competition rules (read before redistributing anything) | Anonymised features, no customer id (reconstructed `uid`), duration to measure |
| IBM Transactions for AML (Altman et al., NeurIPS 2023) | 2b | Data: CDLA-Sharing-1.0 | Synthetic; HI-Small may cover ~10 days (to confirm) |
| Elliptic (Weber et al., 2019) | 2b GNN benchmark | Check Kaggle page | No edges across time steps; dark-market shutdown at step 43 |
| FATF typology reports | 2b agent RAG | Check reuse conditions | Some typologies are dated |

See `data/README.md` for download steps and `docs/data_card.md` for checks.

## Repository layout

```
configs/            paths, costs, split, rules (YAML; nothing important hard-coded)
src/fincrime/
  common/           temporal split, metrics, statistics, drift
  fraud/            2a: features, models, decision policy, anomaly models
  aml/              2b: typology rules, graph, prioritisation, GNN
  agent/            2b: tools, schemas, guardrails, harness, LangGraph app, RAG
  serving/          FastAPI scoring service, stream replay, monitoring
tests/              unit tests (incl. leakage tests)
docs/               decisions log, assumptions checklist, data card, validation report
notebooks/          numbered exploration notebooks only
```

## How to run

```bash
uv sync --extra dev          # add --extra serving / deep / aml / agent as needed
uv run pre-commit install
uv run pytest -q
```

## Serving the card-fraud model (project 2A, step 8)

```bash
uv sync --extra dev --extra serving
uv run python scripts/p2a_08_serve_and_monitor.py      # packages the scorer, MLflow run + registry, drift report
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs and the registered model (http://localhost:5000)
uv run uvicorn fincrime.serving.api:app --port 8000    # API; open http://localhost:8000/docs
docker build -t fraud-scorer . && docker run --rm -p 8000:8000 fraud-scorer   # same API in a container
```

## Principles

1. Nothing without a baseline: every step is compared to a simpler reference.
2. Time is sacred: no information from the future in training, features or thresholds.
3. Write as you go: each phase feeds a section of the validation report.

## Limitations (known in advance)

Public anonymised or synthetic data; assumed unit costs; reconstructed customer id;
self-validation (mitigated by pre-registered criteria); the agent's ground truth is written by the author.
