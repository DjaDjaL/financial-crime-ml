# financial-crime-ml

> **Status: scoping (November 2026).** Plan, success criteria and data checks are fixed; no results yet.
> Every number below is a placeholder until produced by the code in this repo.

Card fraud detection (**2a**) and anti-money-laundering alert prioritisation with an
evaluated investigation agent (**2b**), built the way a bank would have to validate it.

## Results (to be filled in)

| Claim | Metric | Pre-registered success threshold | Result |
|---|---|---|---|
| ML beats rules on card fraud | Expected cost and PR-AUC on the held-out month, cluster-bootstrap CI by customer | Cost difference CI excludes 0 | _tbd_ |
| LightGBM is worth its complexity vs logistic regression | Same | Material gain defined in the validation report | _tbd_ |
| Probabilities are reliable | Brier score, reliability curve on test | Close to diagonal; better than uncalibrated | _tbd_ |
| Anomaly scores add frauds | Incremental recall at fixed alert volume | CI of the gain > 0 | _tbd_ |
| AML prioritisation reduces workload | Alerts avoided at fixed recall (e.g. 95 %) | Stable across 2 windows and 2 dataset sizes | _tbd_ |
| Below-threshold alerts are safe | Random sample, Clopper-Pearson upper bound | Upper bound below tolerance (e.g. 1 %) | _tbd_ |
| GNN adds value | Same metrics as LightGBM + graph features | Beats it out of time | _tbd_ |
| Agent is reliable | Claims backed by tool evidence; numbers traceable; judge kappa | 100 % traceable numbers; kappa > 0.6 | _tbd_ |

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
