# Model Validation Report: Card-Fraud Scorer (Project 2A)

**Author:** Djalil Lekouara  ·  **Date:** 6 December 2026  ·  **Report version:** 1.0
Repository: [`financial-crime-ml`](https://github.com/DjaDjaL/financial-crime-ml), project 2A

> **Nature of this document.** This report follows the structure of an independent model validation in a bank (scope, conceptual soundness, data, implementation, outcomes analysis, ongoing monitoring, findings), in line with the Federal Reserve's SR 11-7 and the PRA's SS1/23 principles. It was written by the model's developer, on public data (IEEE-CIS, Vesta Corporation), and is not an independent validation. Lack of independence is itself recorded as a finding (F7). No bank data, and no secret, were used.

---

## Document control

| Item | Value |
|---|---|
| Model name | Card-fraud scorer (`fraud-scorer`) |
| Model ID (illustrative) | FC-2A-001 |
| Model type | Supervised classifier (LightGBM) + probability calibration (Platt) + cost-based decision rule |
| Version validated | MLflow registered model `fraud-scorer`, version 2, alias `champion` |
| Developer / owner | Djalil Lekouara |
| Intended users | Card-fraud operations (alert queue), fraud strategy, payment authorisation service |
| Proposed risk tier | High: automated, real-time decisions with direct customer impact (declined payments) |
| Data | IEEE-CIS Fraud Detection (Kaggle, 2019): 590,540 online card payments over 182 days, 3.50 % fraud |
| Validation scope | Full model: data, features, estimator, calibration, decision layer, serving chain, monitoring |
| Evidence | Step reports (`reports/`), decisions log (`docs/decisions.md`, 25 entries), test suite (64 tests), MLflow run |

---

## 1. Executive summary

### 1.1 Purpose of the model

The model scores each online card payment and recommends one of three actions: **accept**, **send to an analyst for review**, or **block**. It must (i) rank frauds above legitimate payments, (ii) output calibrated probabilities, because actions are chosen by expected cost, (iii) respect a daily review capacity of 1 % of payments and a tolerance of at most 0.1 % of legitimate payments blocked, and (iv) answer within 100 ms per payment, with the main reasons for every alert.

### 1.2 Validation opinion

**Fit for use with conditions.** The model is conceptually sound, its out-of-time performance is demonstrated against two benchmarks with customer-level confidence intervals, its probabilities are well calibrated after correction, and the deployed artefact reproduces the evaluated model exactly. Use is conditional on the three conditions below, driven by one high-severity finding (block tolerance exceeded out of time) and by the dependence of the decision policy on cost assumptions that the business must own.

**Conditions of use**

| # | Condition |
|---|---|
| C1 | Raise the block floor from 0.8 to a level with a margin against the 0.1 % tolerance (0.9 gave 0.053 % on validation), or run blocking in shadow mode until one month of labelled production data confirms the tolerance (F1). |
| C2 | Business sign-off of the unit costs (`configs/costs.yaml`) and of the good-payment block tolerance, with the sensitivity analysis of §7.3 attached (F2). |
| C3 | Monitoring of §9 in place before go-live, including the daily share of blocks and a monthly labelled report by customer segment (F1, F3, F6). |

### 1.3 Key results (test month, days 154 to 182, measured once)

| Measure | Result | Benchmark |
|---|---|---|
| PR-AUC (customer-cluster bootstrap, 95 % CI) | **0.527** [0.492, 0.564] | logistic regression 0.428 [0.395, 0.463]; rules 0.112; base rate 0.035 |
| Paired PR-AUC gain over logistic regression | **+0.099** [+0.067, +0.127] | demonstrated (interval excludes 0) |
| Frauds among the 823 top alerts (1 % of payments) | **706** (precision 85.8 %) | logistic 655 |
| PR-AUC on new customers (84 % of frauds) | **0.549** | logistic 0.473 |
| Expected calibration error after Platt scaling | **0.0031** | 0.0076 raw |
| Monthly cost of the retained decision policy | **236.6 k\$** | 376.5 k\$ for "review the top 1 %"; paired saving −140 k\$ [−177, −103] |
| Legitimate payments blocked | **108 (0.136 %)** | tolerance 0.1 %: **breached** (F1) |
| Latency per payment, reasons for alerts | p50 45.8 ms, p95 **84.6 ms** | target p95 < 100 ms: met |

### 1.4 Findings by severity

| Severity | Count | IDs |
|---|---|---|
| High (to be resolved or mitigated before use) | 1 | F1 |
| Medium (to be resolved within an agreed period; compensating control in place) | 6 | F2 to F7 |
| Low (improvement) | 6 | F8 to F13 |

The full list with evidence and remediation is in §10.

---

## 2. Scope and intended use

### 2.1 Use

Real-time scoring of online card-not-present payments at authorisation. The scorer returns, per payment: the calibrated fraud probability, the action, the expected loss if accepted, and the five largest SHAP contributions for reviewed or blocked payments. Analysts work the review queue; blocked payments are declined without review.

### 2.2 Out of scope

- Card-present payments, other products or geographies not represented in the data.
- Use of the probability for anything other than fraud decisions (credit, pricing, customer profiling).
- Customer-facing explanations: the reasons refer to masked columns (e.g. `C14`, `V258`) and are for analysts only.
- Decisions without the decision layer: the raw model score is not a probability (§6).

### 2.3 Materiality

A missed fraud loses its amount; a review costs analyst time; a wrongful block costs a sale and customer trust and may raise conduct-risk questions. The model therefore drives both financial loss and customer outcomes, hence the proposed high tier.

---

## 3. Model description

### 3.1 Decision chain

![Architecture](paper/figures/architecture.png)

*Figure 1. From training to service. One object, `FraudScorer`, chains the model input, the LightGBM score, Platt scaling, the cost rule and the SHAP reasons.*

| Stage | Method | Fitted on | Key parameters |
|---|---|---|---|
| Input | `model_frame`: 407 columns (set A), categories learned on train, unseen categories → missing | train (days 1–120) | `scorer_config.json` |
| Score | LightGBM, binary log-loss | train | 1,021 trees (early stopping on validation PR-AUC, patience 200), learning rate 0.05, 63 leaves, ≥ 100 rows per leaf, 50 % columns and 80 % rows per tree, λ = 1, no class weights, seed 0 |
| Calibration | Platt scaling on the logit of the score: `p = σ(0.9088 · logit(s) + 0.2778)` | validation (days 124–150) | chosen against isotonic and none by time inside validation |
| Decision | expected cost per action: accept `p × amount`, review 5 USD, block `(1 − p) × 20` USD | assumptions, not data | block only if `p ≥ 0.8` (floor chosen on validation for ≤ 0.1 % good blocked) |
| Review queue | review if the saving of a review exceeds a threshold recomputed daily on the previous 7 days, and a live counter stops reviews at 1 % of the recent mean daily volume | validation and live data, no label | initial threshold 63.52 USD; rolling 62.6 to 81.3 USD on test |
| Reasons | TreeSHAP (`predict(pred_contrib=True)`), top 5, alerts only | n/a | additivity checked to 4 × 10⁻¹² |

### 3.2 Inputs excluded by design

- **Customer identifiers** (`card1`, `addr1`, `D1n`): they let the model recognise customers whose later payments carry a propagated fraud label (§4.2, §5.3).
- **Any label-derived feature** ("customer already had a fraud"): labels arrive weeks after the payment in production.
- **Engineered behaviour features** (17 velocity and novelty features): no demonstrated gain over Vesta's columns (+0.007 [−0.001, +0.014] on validation); kept in the code base for internal data, where Vesta's V columns do not exist.
- **Raw time** (`TransactionDT`): would encode the period, not the payment.

---

## 4. Data

### 4.1 Source and quality

| Check | Result |
|---|---|
| Files | `train_transaction.csv` (590,540 × 394), `train_identity.csv` (144,233 × 41); SHA-256 fingerprints logged |
| Data contract | required columns, unique `TransactionID`, binary target without missing values, positive amounts, `card1` never missing: all passed (script stops otherwise) |
| Join | left join, `validate="one_to_one"`; no row lost or duplicated |
| Missing values | 374 of 394 transaction columns have missing values; kept as missing (informative, handled natively by trees) |
| Documentation | column names masked; Vesta publishes one sentence per family. Every statement about a column is tagged official, community, observed or hypothesis (`docs/data_card.md`) |

### 4.2 Labelling rule and its consequence

Vesta labels a reported chargeback as fraud **and the later payments of the same account, e-mail or address**. In training data, after a customer's first fraud, 44.7 % of their later payments are labelled fraud against 1.4 % otherwise, and 60.7 % of all frauds follow an earlier fraud of the same reconstructed customer (median delay 4 days). Labels are therefore partly a property of the customer, not of the payment.

**Validation view.** This is the main data risk: a model able to identify customers can score well by memory. It was handled by excluding identifiers, by a 3-day buffer between blocks, and by reporting results by customer segment (new / known without fraud / known with fraud). It is measured, not corrected (F3).

### 4.3 Temporal split

| Block | Days | Rows | Fraud rate | Use |
|---|---|---|---|---|
| Train | 1–120 | 414,542 | 3.52 % | fitting |
| Validation | 124–150 | 74,657 | 3.40 % | number of trees, feature set, calibrator, block floor, review threshold |
| Test | 154–182 | 82,325 | 3.48 % | one measurement per model |

Buffers of 3 days (121–123, 151–153) remove 19,016 rows. The split is frozen in `configs/split.yaml` (dated 3 December 2026, before any final model) and enforced by a dataclass that rejects overlapping or gap-less blocks.

### 4.4 Representativeness and limitations

- Six months of one provider's anonymised data; December appears once, in training only.
- Amounts in USD; costs and capacity are assumptions, not the bank's.
- Customer identity is reconstructed (`uid = card1 + addr1 + D1n`, following the competition's winning team); approximate (69 % of multi-payment uids keep a single e-mail provider).
- Identity data exist for 24.4 % of payments and never for product W (72 % of payments): "identity present" partly means "product other than W".
- A prototype bug (pandas 3 treating missing key parts as equal) had inflated the share of known customers from 32 % to 43 %; the key was rebuilt with an explicit `"NA"` marker and a unit test now guards it.

---

## 5. Conceptual soundness

### 5.1 Choice of estimator

| Candidate | Outcome | Reason |
|---|---|---|
| Transparent rules (5 signals) | benchmark, PR-AUC 0.112 | interpretable but weak; one rule ("new card") fires on half the payments |
| Logistic regression (≈ 60 prepared columns) | benchmark, PR-AUC 0.428 | strong once prepared (signed log, missing indicators, one-hot with rare grouping, circular hour); misses interactions |
| **LightGBM** | **retained** | state of the art on medium tabular data with missing values and thresholds; native categorical and missing handling; fast on 414,542 × 407 |
| XGBoost | not trained | same family; little difference expected; preferable if a team is standardised on it |
| CatBoost | not trained | advantage on many high-cardinality categories; here only 10 grouped categorical columns |
| Random forest | not trained | usually below boosting on tabular data; useful as a robust reference |
| Autoencoder (anomaly score) | rejected | PR-AUC 0.076; its 823 most anomalous payments contain 18 frauds (below the base rate); a top-k rule adopted on validation failed on test |

### 5.2 Hyperparameters

Only the number of trees was chosen by the data. The other settings were fixed a priori with a stated rationale (e.g. ≥ 100 rows per leaf ≈ 3.5 expected frauds per leaf). No class weights, because decisions need calibrated probabilities. Not tuning the rest limits the optimism of the single validation month; a small grid is a recommendation (F11).

### 5.3 Memorisation test

| Feature set | Validation PR-AUC | Gain on new customers | Gain on known-with-fraud customers |
|---|---|---|---|
| A (retained, 407 columns) | 0.572 | reference | reference |
| B = A + behaviour | 0.579 (+0.007, not demonstrated) | – | – |
| C = B + identifiers | 0.633 (+0.054 [+0.039, +0.070] over B) | **none** (0.593 → 0.592) | 0.903 → 0.941 |

![Memorisation](paper/figures/memorisation.png)

*Figure 2. Validation PR-AUC by customer segment for sets A, B and C.*

**Validation view.** The gain from identifiers is entirely memorisation of contaminated customers. Their exclusion is justified, and the retained model reaches the prototype's score (0.53) without them.

### 5.4 Key assumptions

| Assumption | Status |
|---|---|
| The future is like the recent past | partly tested: expanding-window CV, weekly results, drift monitoring |
| Labels are correct | false (contamination, undetected fraud); measured by segment, not corrected |
| Scores are probabilities | false for raw scores; corrected by Platt; residual over-confidence at the top (F5) |
| Unit costs | not knowable from data; replaced for blocking by a business tolerance (F2) |
| Reviews are perfect and immediate | assumed; not tested |
| Fraudsters do not adapt to the policy | assumed; monitoring is the control |

---

## 6. Calibration

Raw LightGBM scores are under-confident in the middle and over-confident at the top (validation mean score 2.52 % for a 3.40 % fraud rate). Platt scaling and isotonic regression were compared inside validation by time (fit on days 124–137, evaluate on 138–150); Platt had the lowest Brier score (0.02200 vs 0.02208 isotonic vs 0.02225 raw), was refitted on all of validation and applied once to test.

| Test | Mean score | Brier | Log-loss | ECE | PR-AUC |
|---|---|---|---|---|---|
| Raw | 2.72 % | 0.0227 | 0.0963 | 0.0076 | 0.527 |
| **Platt** | **3.67 %** | **0.0225** | **0.0935** | **0.0031** | **0.527** |

Fraud rate 3.48 %. Ten equal-frequency bins, over all payments and over the top 5 % of scores, where decisions are made.

![Reliability](paper/figures/reliability.png)

*Figure 3. Reliability diagrams: validation, raw (left); test, top 5 %, raw and Platt (right).*

**Validation view.** Calibration is adequate for cost-based decisions (ECE divided by 2.5, ranking unchanged). At the very top, scores remain over-confident (0.905 predicted for 76 % observed): a two-parameter sigmoid cannot correct a bend. This is the likely cause of F1 and is raised as F5.

---

## 7. Outcomes analysis

### 7.1 Discrimination out of time

![Test PR-AUC](paper/figures/test_prauc.png)

*Figure 4. Test PR-AUC with 95 % customer-cluster bootstrap intervals (300 draws, customers resampled).*

| Test segment (payments; fraud rate) | Logistic | LightGBM |
|---|---|---|
| New customers (54,881; 4.4 %) | 0.473 | **0.549** |
| Known without fraud (26,519; 0.15 %) | 0.053 | 0.038 |
| Known with fraud (925; 45 %) | 0.671 | 0.821 |

The gain is concentrated on new customers, who carry 84 % of frauds. The "known without fraud" segment has about 40 frauds: unstable, not interpretable.

### 7.2 Stability

| Check | Result |
|---|---|
| Expanding-window CV (train to day 60 / 90 / 120) | LightGBM − logistic: +0.159, +0.123, +0.175 (stable sign and size) |
| Week by week on test | LightGBM 0.524 / 0.475 / 0.539 / 0.569, always above logistic (0.391 to 0.470) |
| Buffer length 0 to 30 days (logistic + behaviour) | PR-AUC 0.414 → 0.406: conclusions unchanged |

![Weekly PR-AUC](paper/figures/weekly_prauc.png)

*Figure 5. Test PR-AUC by week.*

### 7.3 Decision policy and sensitivity

The policy minimises expected cost per payment under the daily capacity. Its first version, without a floor, halved cost on validation by blocking 3,345 payments, 1,938 of them legitimate. Sensitivity analysis showed why: the review cost changes nothing, the false-block cost changes everything (10 USD: 4,388 good payments blocked; 40 USD: 722). The policy was therefore constrained by a tolerance the business can state: **at most 0.1 % of legitimate payments blocked**, implemented as a floor on the probability, chosen on validation (0.8, 0.087 %).

![Cost sensitivity](paper/figures/cost_sensitivity.png)

*Figure 6. Saving against "review the top 1 %" when each cost assumption is halved or doubled (validation). The cost policy wins in every scenario (119 to 222 k\$).*

| Test policy | Cost | Blocks | Good blocked | Frauds stopped | Fraud dollars stopped |
|---|---|---|---|---|---|
| Review the top 1 % of scores | 376.5 k\$ | 0 | 0 | 668 | 15.6 % |
| Expected cost, no floor | 171.3 k\$ | 4,158 | 2,662 | 1,527 | 74.2 % |
| **Expected cost, floor 0.8 (retained)** | **236.6 k\$** | **831** | **108 (0.136 %)** | **934** | **47.8 %** |

**Validation view.** The saving is demonstrated (−140 k\$ a month [−177, −103]), but the tolerance is breached out of time (0.136 % vs 0.1 %): a floor chosen on one month does not transfer exactly to the next (F1). The comparison is against the model's own "top 1 %" practice; a direct cost comparison with the rules was not computed (F13).

### 7.4 Live operation

| Review rule on test | Cost | Mean daily reviews | Busiest day | Status |
|---|---|---|---|---|
| Whole-day sort (reference, impossible live) | 236.6 k\$ | 0.98 % | 1.00 % | benchmark |
| Fixed threshold from validation (63.52 USD) | 221.0 k\$ | 1.20 % | 1.90 % | rejected: capacity exceeded |
| Threshold recomputed on previous 7 days | 228.6 k\$ | 1.05 % | 1.80 % | rejected: peaks exceed capacity |
| **Rolling threshold + live daily counter** | **246.0 k\$** | **0.90 %** | **1.13 %** | **retained**; +9.5 k\$ [−1.7, +19.0] vs reference, not demonstrated |

The 1.13 % busiest day is because the counter uses the recent mean volume, not the day's (unknown) volume. Blocks are identical across rules.

### 7.5 Explainability

SHAP values are exact for trees and additive (base value + contributions = raw score, to 4 × 10⁻¹² on 5,000 payments). Directions match business intuition: more history (C13, C14, D1) lowers risk; more elements linked to the card and larger amounts raise it. Correlated columns are grouped before taking absolute values: the 339 V columns weigh 17 % of the model's effect, not the 34 % a naive sum suggests. The largest fraud outside the top 1 % (3,133 USD, p = 0.03) is sent to review by the cost rule (`p × M` ≈ 97 USD): the decision layer covers a blind spot of probability ranking.

---

## 8. Implementation verification

| Check | Result |
|---|---|
| Scorer vs evaluation code, test month | identical probabilities (gap 0); identical actions on 2,000 payments (100 %) |
| Reload from MLflow registry (`models:/fraud-scorer@champion`) | identical probabilities on 200 payments (gap 0) |
| Numeric fast path vs LightGBM's pandas path | identical scores (unit test) |
| Unseen category at scoring | treated as missing, no failure (unit test) |
| Invalid API request | rejected with HTTP 422 before reaching the model |
| Latency, one payment at a time (300 test payments) | p50 45.8 ms, p95 84.6 ms with reasons for alerts; 63.8 / 73.9 ms through the HTTP API; batch 13,620 payments/s (laptop, no network: order of magnitude, F12) |
| Reproducibility | dependencies locked (`uv.lock`), split and costs in YAML, MLflow run records parameters, metrics, source script and Git commit; Docker image (Python 3.12-slim) |

---

## 9. Ongoing monitoring

Labels arrive weeks after the payment, so monitoring runs on three layers, fastest first.

| Layer | Metric | Frequency | Threshold | Action |
|---|---|---|---|---|
| Input data | PSI per column (10 quantile bins + missing bin; one bin per category) | daily | > 0.25 on a top-50 column | investigate feed; data provider |
| Input data | share of missing values per column | daily | change > 10 points | data-quality incident |
| Output | PSI of calibrated probabilities | daily / weekly | > 0.1 | recalibrate on recent labelled data |
| Operations | review share, block share, good-block share (lagged) | daily | review > 1 %; good blocked > 0.1 % | adjust threshold / floor; escalate |
| Performance | PR-AUC, precision at 1 %, ECE, by segment | monthly (lagged labels) | PR-AUC < 0.45 or ECE > 0.01 | recalibrate; retrain through the same validation |

PSI thresholds (0.1 / 0.25) are an industry rule of thumb from credit scoring, not statistical laws. The other thresholds are proposals: the PR-AUC and ECE triggers are derived from the test month's weekly range (0.47 to 0.57) and calibration (0.0031), to be agreed.

**Back-test on the test month (as if in production).** 385 columns stable, 4 moderate, 18 major PSI. All 18 have one cause: they became far less often missing (M7–M9: 66.8 % → 38.9 % missing; D11 and V1–V11: 54.3 % → 28.7 %), a feed change rather than a behaviour change. The model barely uses them (gain rank 35 to 393): the weekly PSI of probabilities stays below 0.01 and weekly PR-AUC between 0.47 and 0.57. The mean predicted probability follows the rising fraud rate (3.3 % → 4.0 % vs 2.85 % → 4.18 %) without labels.

![Drift](paper/figures/drift.png)

*Figure 7. Input drift (left); output drift and performance by week (right).*

---

## 10. Findings and remediation

| ID | Severity | Finding | Evidence | Remediation |
|---|---|---|---|---|
| F1 | **High** | The block floor chosen on validation breaches the good-payment tolerance out of time (0.136 % vs 0.1 %). | §7.3 | Floor with margin (0.9: 0.053 % on validation) or blocking in shadow mode for one month; daily good-block share in monitoring; choose the floor on several rolling months. |
| F2 | Medium | The decision policy is driven by an assumed false-block cost that nobody knows well. | §7.3 sensitivity | Tolerance replaces the cost for blocking; business sign-off of costs and tolerance; re-run sensitivity at each recalibration. |
| F3 | Medium | Labels are contaminated by the labelling rule; aggregate metrics mix detection with memorisation of contaminated customers. | §4.2, §5.3 | Report KPIs by segment (new-customer PR-AUC as the headline); no identifiers or label-derived features; buffer kept. |
| F4 | Medium | One validation month supports many choices (trees, calibrator, floor, review threshold). | §4.3 | Rolling multi-month calibration and threshold selection; retrain on train + validation with the last weeks kept for recalibration. |
| F5 | Medium | Residual over-confidence at the top of the score range after Platt (0.905 predicted vs 76 % observed). | §6 | Test isotonic or beta calibration on more data; monitor top-bin calibration monthly. |
| F6 | Medium | Upstream feed changed (missingness of 18 columns) between training and test. | §9 | Data-quality alert on missingness; confirm with the provider; retrain if it persists. |
| F7 | Medium | Developer-led validation: no independence. | Document control | Independent review by a separate validation function; criteria fixed in advance and one-shot test reduce, but do not remove, the risk. |
| F8 | Low | Customer-outcome (fairness) analysis not performed: false-positive and block rates by available segments (product, device type, e-mail provider, amount band) not compared. | – | Compute good-block and review rates by segment; investigate gaps that are not explained by fraud rates. No protected attributes in the data. |
| F9 | Low | Docker image of 1.48 GB carries all project dependencies. | §8 | Serving-only image (multi-stage build, `serving` extra only). |
| F10 | Low | The live daily counter can exhaust reviews before the end of a busy day. | §7.4 | Counter per time slot, or a threshold that rises as the quota fills. |
| F11 | Low | Hyperparameters other than the number of trees were not tuned. | §5.2 | Small grid (31/63/127 leaves × 20/100/300 rows per leaf) on rolling validation. |
| F12 | Low | Latency measured on a laptop without network. | §8 | Load test on target infrastructure with concurrent requests. |
| F13 | Low | The "new card" rule was not re-tuned after it was seen to fire on half the payments; no direct cost comparison with the rules. | §5.1, §7.3 | Re-tune on train + validation, measure once; compute rule-based policy cost. |

---

## 11. Conclusion

The card-fraud scorer meets its four stated objectives with demonstrated evidence: it beats a carefully prepared logistic regression out of time (+0.099 PR-AUC, +51 frauds at the same review volume) without relying on customer memorisation, its probabilities are calibrated well enough for cost-based decisions, its decision layer reduces the monthly cost by about 140 k\$ against probability ranking while respecting review capacity in live operation, and it serves exact explanations within the latency target. The main residual risk is not the model's ranking but the transfer of the block floor from one month to the next, and the policy's dependence on cost assumptions. With conditions C1 to C3, the model is fit for use.

---

## Appendix A. Architecture and configuration

### A.1 Repository layout (serving-relevant parts)

```
financial-crime-ml/
├── configs/split.yaml          frozen temporal split (dated, with rationale)
├── configs/costs.yaml          assumed unit costs, review capacity, block tolerance
├── src/fincrime/fraud/         data contract, features, models, calibration, decision, explain
├── src/fincrime/serving/
│   ├── scorer.py               ScorerConfig + FraudScorer: the whole decision chain as one object
│   ├── mlflow_model.py         pyfunc wrapper, logging and registration (alias "champion")
│   ├── api.py                  FastAPI app: GET /health, POST /score (Pydantic schemas)
│   ├── monitoring.py           PSI (missing and category bins), drift table, daily operations
│   └── simulator.py            replay latency, batch throughput
├── scripts/p2a_01 … p2a_08     one script per step, each writing a plain-text report
├── tests/                      64 test functions
├── Dockerfile, .dockerignore
└── .github/workflows/ci.yml    ruff, mypy, pytest on every push
```

### A.2 Configuration as code

Nothing that drives a decision is hard-coded.

```yaml
# configs/costs.yaml (assumptions, in USD, never learned from data)
missed_fraud: amount
review: 5.0
false_block_fixed: 20.0
daily_review_capacity_share: 0.01
max_good_block_share: 0.001
```

The scorer is rebuilt anywhere from two files: `booster.txt` (1,021 trees) and `scorer_config.json`:

```python
@dataclass
class ScorerConfig:
    columns: list[str]                   # model input columns, training order
    categories: dict[str, list[str]]     # training category lists (unseen -> missing)
    platt_a: float                       # 0.9088, learned on validation
    platt_b: float                       # 0.2778
    costs: dict[str, float]              # configs/costs.yaml at packaging time
    block_floor: float                   # 0.8
    review_saving_threshold: float       # 63.52 USD, then recomputed daily
    n_reasons: int = 5
    info: dict[str, str]                 # version, training dates (exposed by /health)
```

### A.3 Model lifecycle

| Component | Role |
|---|---|
| MLflow tracking | each packaging run logs 22 parameters, 4 test metrics, the step reports, the source script and the Git commit |
| MLflow registry | `fraud-scorer` versions with alias `champion`; the API loads `models:/fraud-scorer@champion`, so promotion or rollback is an alias move, without code change |
| FastAPI + Pydantic | typed request/response contract, 422 on invalid input, OpenAPI documentation at `/docs` |
| Docker | Python 3.12-slim + OpenMP runtime + locked dependencies + model folder; dependencies layered before code for caching; data, MLflow database and secrets excluded |
| CI (GitHub Actions) | `uv sync`, `ruff check`, `mypy src`, `pytest` on every push; pre-commit hooks block private keys and large files |

![Class diagram](paper/figures/class_diagram.png)

*Figure 8. Main classes and their relations.*

## Appendix B. Test suite

64 test functions (72 cases with parametrisation). They test properties that a validator would otherwise check by hand.

| Area | Tests | What they guarantee |
|---|---|---|
| Split | 6 | blocks ordered, disjoint, buffer respected; absolute day index; incoherent split rejected |
| Data | 10 | contract rejects bad labels; join keeps every row, rejects duplicates; uid with missing parts flagged (prototype bug cannot return) |
| Features | 8 | no look-ahead (prefix invariance), labels unused, order invariance, vectorised = brute force |
| Baselines and metrics | 8 | thresholds and preprocessing fitted on train only; metrics recomputed by hand; bootstrap interval contains the estimate |
| Models | 3 | feature sets never contain label keys or raw time; unseen categories become missing |
| Calibration | 3 | calibrators keep the order; choice by time fixes an over-confident model |
| Decision | 6 | cheapest action without capacity; daily capacity never exceeded; block threshold falls with amount; floor respects the tolerance |
| Explainability | 4 | TreeSHAP additive on a real LightGBM; groups summed before absolute values |
| Serving and monitoring | 6 | save/reload gives identical results; fast path = LightGBM path; reasons for alerts only; rolling threshold uses past days only; PSI reacts to shift, missingness, categories; API `/health` and `/score` |
| Other | 10 | statistics (rule of three, Clopper–Pearson, cluster bootstrap), autoencoder sanity, shared drift and cost helpers, guardrails of the project 2B agent |

Example: the decision layer never exceeds the analysts' daily capacity.

```python
def test_daily_capacity_is_respected_and_goes_to_largest_savings():
    p, amount, day = _data()
    actions = decide(p, amount, day, Costs(daily_review_capacity_share=0.01))
    for d in np.unique(day):
        assert (actions[day == d] == REVIEW).sum() <= int(0.01 * (day == d).sum())
```

## Appendix C. References

1. Board of Governors of the Federal Reserve System. *SR 11-7: Supervisory Guidance on Model Risk Management*, 2011.
2. Prudential Regulation Authority. *SS1/23: Model risk management principles for banks*, 2023.
3. Vesta Corporation and IEEE-CIS. *IEEE-CIS Fraud Detection*, Kaggle, 2019.
4. G. Ke et al. LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
5. J. Platt. Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*, 1999.
6. C. Elkan. The foundations of cost-sensitive learning. *IJCAI*, 2001.
7. S. M. Lundberg et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2, 2020.
8. B. Yurdakul, J. Naranjo. Statistical properties of the population stability index. *Journal of Risk Model Validation*, 2020.

The full study, with methods and figures, is in `docs/paper/card_fraud_2a_paper.md`.
