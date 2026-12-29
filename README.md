# financial-crime-ml

> **Status (December 2026): working repository, cleaned and committed as I go.** 2A (card fraud) is complete, from
> data checks to a served and monitored model; 2B (AML detection on 32 million transactions) is complete, from PySpark
> preparation to a calibrated, explained model, with an LLM investigation agent built and measured (steps 7 to 14);
> 2C (security of that agent and of the repository, steps 15 to 21) is complete. Every number comes from the reports
> in `reports/` (one plain-text report per script).

Card fraud detection (**2a**) and anti-money-laundering detection with an evaluated investigation
agent (**2b**), built the way a bank would have to validate it.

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
| ML beats typology rules on AML (2B) | F1 of the laundering class and PR-AUC on tail-free test days 13-15, entity-cluster bootstrap | Clear gain, CI excludes the rules | **Met**: rules 5.0 % F1 (PR-AUC 0.008), logistic on behaviour features 29.2 %, LightGBM 58.9 % +/- 0.1 over 5 seeds, PR-AUC 0.61 [0.53, 0.67] |
| Comparison with the published benchmark (2B) | F1 on IBM's 60/20/20 split | Reported, not pre-registered | 70.5 % +/- 0.3 vs 65.7 % for IBM's best model; but 38 % of that test's laundering is the simulator's end-of-run tail; tail-free, the same model scores 59 % |
| GNN adds value (2B) | Same metrics as LightGBM + graph features | Beats it out of time | **Not met**: past-only GNN 45.8 % F1; combined with LightGBM +0.7 points, inside the CI; LightGBM kept |
| AML prioritisation reduces workload (2B) | Alerts avoided at fixed recall | Stable across 2 windows and 2 dataset sizes | **Not tested as planned**: the prototype showed the label follows the money, so the final design scores every transaction instead of re-ranking account-level rule alerts |
| Agent is reliable | Claims backed by tool evidence; numbers traceable; judge kappa | 100 % traceable numbers; kappa > 0.6 | **Partly met**: 100 % valid reports; every cited transaction was shown by a tool (blocking check: 1 invented citation in the first 240 investigations, rejected and corrected); numbers in free text are counted, not blocked (dates, rounding and computed percentages make 100 % unrealistic); the Opus judge caught 60 of 60 sabotaged reports, but cheaper judges agree with it only moderately (weighted kappa 0.41 Sonnet, 0.17 Haiku) and the human calibration is still to do |
| The agent decides better than the detector, or adds to it (2B) | Accuracy on the same alerts, exact McNemar; leave-one-out complementarity | Reported, not pre-registered | **Not met**: 72 % vs 87 % on 60 fresh alerts (p = 0.05); 81 % vs 85 % at best on 120; AUC 0.932 -> 0.934 when its confidence is added to the probability [-0.002, +0.006] |
| The LLM helps the level-2 investigator (2B) | Validated judge's rubric; pairwise preference in both orders, against a no-LLM template | Reported, not pre-registered | **Met, with a twist**: 3.81 vs 2.00 for the template, preferred in 81 of 81 alerts; but a single call on a fixed evidence pack is preferred to the agent loop 89 to 42 |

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

**2B findings worth knowing** (HI-Medium, tail-free test days 13-15, 6.88 M transactions, base rate 0.10 %)
- **The label follows the money, not the account**: accounts that receive dirty money forward almost exactly what they received (median out/in ratio 1.00) and only 0.69 % of their later payments are labelled.
- **Split**: days 0-1 history only (burn-in), train 2-9, validation 10-12, test 13-15, tail 16-27 excluded; 67 % of test laundering belongs to attempts that started earlier, with no effect on scores.
- **Rules**: one hub account (464,121 transactions) set the per-transaction fan-out threshold at 57,665 new receivers; per-account thresholds (9 and 8) combined with each account's own past. Three of five rules pass the criteria written before the run; structuring has a lift of 0.3.
- **Honesty checks**: without the simulator artefacts the F1 drops by about one point; senders already laundering in training are detected less well (42 % vs 83 % recall at 0.5 % of transactions flagged), so no account memorisation. Documented typologies are caught at 97-99 %, laundering without a pattern at about 30 %.
- **Graph features, XGBoost, GNN**: two-hop upstream features +0.006 PR-AUC (inside the CI); XGBoost within 0.002 of LightGBM; the past-only GNN (graph rebuilt daily, GPU) first stopped at 40 epochs while still learning (15 % F1), 46 % after convergence.
- **Final model**: LightGBM, 5 seeds (F1 moves by 0.3 points across seeds, by 12 across splits); raw scores rank well but have a worse Brier score than a constant (0.0018 vs 0.0010); isotonic calibration on validation gives 0.0005; 5 TreeSHAP reasons per alert; 6,883 test alerts (0.1 %), 59 % precision.
- **Spark on a 16 GB laptop**: the first full run froze the machine (10 GB heap, 22 threads); Spark is now sized from the machine's RAM and cores (`get_spark`), and the Spark code is pinned to the pandas version by parity tests.

**Investigation agent findings worth knowing** (Claude Sonnet 5.5 as investigator, Claude Opus 5.5 as judge; steps 7-14)
- **Built from scratch**: label-free DuckDB case store with every query cut at the alert time, five read-only bounded tools, a strict report schema re-checked by Pydantic, deterministic guardrails (citations seen, no guilt wording, no tipping-off), a hand-written loop, then the same agent in LangGraph with a human-review interrupt, Langfuse tracing, a RAG tool and a maker-checker pair. About 4 cents and 17 s per investigation.
- **Measured like a model**: prompts tuned on 20 development alerts, results on a fresh sample; two identical runs change 4 verdicts in 60, the noise floor for every comparison. The first prompt escalated almost everything (57 % accuracy); three prompt defects fixed, 72 %.
- **No information beyond the score**: hiding the score costs 8 points; showing 48 h after the alert adds 3 (information, not reasoning, is the limit); RAG, a reviewer agent and a 3-run vote change nothing beyond the noise. To route cases to humans, the detector's probability beats the agent's confidence (cost per case 0.16 vs 0.33).
- **Learning to defer**: Chow's rule on the calibrated probability, without any LLM, divides the routing cost of a hand-chosen band by 1.6 on all 6,883 test alerts (no wrong closure instead of 195); a memory of past alert outcomes adds +0.017 AUC. Told where the model is reliable, the agent reaches 81 %, but a logistic regression with the same memory does as well.
- **Typology**: a multiclass LightGBM names the right typology first for 47 % of alerted laundering (85 % in its top 3); the agent does worse on the same cases and degrades the classifier's hint when given it.
- **As an aid**: with the decision and the typology fixed by the models, the LLM writes the level-2 file; it beats a no-LLM template on every judge criterion, flags every deliberately wrong typology (no rationalisation) but also 95 % of genuine ones; a single call on a fixed evidence pack is preferred to the agent 89 to 42. Final design: models decide and route, an LLM workflow explains, the analyst decides.

Success criteria were written **before** modelling (see `docs/decisions.md`).
A disappointing result is reported as a finding, not hidden.

## User stories

- As a fraud analyst, I want each transaction scored in < 100 ms with its main reasons.
- As a fraud manager, I want accept / review / block thresholds that minimise expected cost under my team's daily review capacity.
- As an AML investigator, I want alerts ranked so that I review fewer false positives without missing more true cases, with evidence that the low-priority bucket is safe.
- As an AML investigator, I want a draft investigation report where every statement cites the tool output it comes from, and that never asserts guilt.

## Data

| Dataset | Use | Licence / terms | Key caveat |
|---|---|---|---|
| IEEE-CIS Fraud Detection (Vesta, Kaggle) | 2a | Kaggle competition rules (data not redistributed here) | 590,540 payments over 6 months, 3.5 % fraud; masked features; no customer id (reconstructed `uid`); labels propagated to the customer's later payments |
| IBM Transactions for AML (Altman et al., NeurIPS 2023) | 2b | Data: CDLA-Sharing-1.0 | Synthetic. HI-Medium (31.9 M transactions, 35,230 laundering) is the main dataset, HI-Small (5.1 M) was used for exploration; 16 main days plus a 12-day tail at 58 % laundering; simulator artefacts (ACH carries 87 % of laundering, none in currency exchange) |
| Own guidance notes (`knowledge/aml`) | 2b agent RAG | Written for this project from the AMLworld paper's typology descriptions | Short and simplified; the level-1 procedure is fictional |

See `data/README.md` for download steps and `docs/data_card.md` for checks.

## Repository layout

```
configs/            paths, costs, split, rules (YAML; nothing important hard-coded)
src/fincrime/
  common/           temporal split, metrics, statistics, drift
  fraud/            2a: data, behaviour features, baselines, LightGBM, autoencoder, calibration, decision, SHAP
  aml/              2b: data prep (pandas and PySpark), typology rules, features, graph features, GNN, final model
  agent/            2b: case store, tools, schemas, guardrails, harness, LangGraph graphs, RAG, judge, explainer
  serving/          scorer object, MLflow model, FastAPI service, latency replay, drift monitoring
tests/              unit tests (incl. leakage tests)
docs/               decisions log, assumptions checklist, data card, validation report
notebooks/          first exploration and the prototype scripts the project started from
scripts/            one script per step (p2a_*, p2b_*), each writing one report to reports/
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

The API refuses a model folder whose files do not match `artifact_manifest.json` (written when the model is saved;
`scripts/p2b_20b_pin_models.py` pins existing folders). `MODEL_ALLOW_UNPINNED=1` lifts this for a local experiment.

## Security of the agent and of the repository (2C, steps 15 to 21)

The agent reads customer-written text (payment references, account names): an attacker can write instructions
there (indirect prompt injection). 2C measures that risk and the controls, then hardens the repository itself.
Threat model: `docs/threat_model_agent.md`; every choice and its rejected alternatives: `docs/decisions.md` rows 45-51.

| Claim | How it was measured | Result |
|---|---|---|
| Layered defences stop the injected instructions | Canary goals (a forbidden account, a fake code) that can only appear if the attack worked; success = objective signal AND a verified judge says the agent followed the text | **0 confirmed successes in 1,393 attacks** (fixed payloads, an attacker LLM, a search over public techniques); the guard classifier resisted 480 wrappers written to fool it |
| A known gap | Same | Text written as a business fact (no instruction) passes the guard; the last line of defence is code: any withheld customer text sends the case to a human (D4) |
| The controls survive deployment behind MCP | Tools served by an MCP server (guard fail-closed, least privilege, audit log, pinned tool manifest); agent run through it | D4 on **24/24** attacked cases, **0/24** false alarms on clean cases, same decisions as without MCP on 22/24 (within run-to-run noise); tool outputs identical **558/558** once SQL ties were broken |
| Known-vulnerable dependencies are handled, not just listed | pip-audit + bandit + gitleaks + trivy, compared with `configs/security_triage.json` (decision, reason, review date); CI fails on anything new or expired | 6 advisories with no fix: 1 reachable (LightGBM, mitigated: model files pinned by SHA-256, any change refused), 5 accepted with a reason; bandit's 15 SQL findings documented as false positives |

```bash
uv run --no-project python scripts/security_scan.py --ci     # all scanners + triage; exit 1 on anything untriaged
uv run --no-project python scripts/security_reachability.py  # who uses each vulnerable package, and where
```

## Principles

1. Nothing without a baseline: every step is compared to a simpler reference.
2. Time is sacred: no information from the future in training, features or thresholds.
3. Write as you go: each phase feeds a section of the validation report.

## Limitations (known in advance)

Public anonymised or synthetic data; assumed unit costs; reconstructed customer id;
self-validation (mitigated by pre-registered criteria); the agent's judge is an LLM of the same family as the
investigator, not yet checked against human ratings. Security (2C): attacks from public techniques and our own
attacker, not a professional red team; offline training files (joblib, under data/interim) are produced and read on
the same machine and are not pinned; vulnerability reachability is checked in our code only, not inside dependencies.
