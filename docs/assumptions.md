# Assumptions checklist (tick when tested and written in the report)

| Phase | Assumption | Test | If it fails |
|---|---|---|---|
| 1, 7 | Data stable over time | PSI per feature; adversarial validation (AUC ≈ 0.5) | Recent windows, recalibration |
| 1, 2 | No feature uses the future | Hand recomputation unit test; single-feature AUC > 0.95 alarm | Fix or drop |
| 1 | `uid` represents a customer | Device / e-mail consistency; intra-uid fraud rate | Card-only velocity, documented |
| 2 | Linear log-odds (logistic) | Fraud rate by decile | Log, bins, splines |
| 2 | No strong collinearity | VIF < 5–10 | Drop, group, L2 |
| 2 | Target encoding without leakage | Past blocks only | Frequency encoding |
| 3 | Independent observations (bootstrap) | No: grouped by customer | Cluster bootstrap by uid |
| 3 | Calibrated probabilities | Reliability curve, Brier | Isotonic / Platt on validation |
| 3 | Tuning does not overfit | Validation vs test gap | Less aggressive tuning |
| 4 | SHAP interpretable | Correlated groups; compare with ablation | Interpret by group |
| 4 | Fraud is "rare and different" | Anomaly score AUC on frauds | Document that it doesn't help |
| 4 | Unit costs realistic | Sensitivity x0.5, x2 | Report a range |
| 5 | Serving features = training features | Equality test API vs pipeline | One shared function |
| 5 | PSI thresholds signal real degradation | Link PSI and PR-AUC drop on replay | Adjust thresholds |
| 7 | Rules cover laundering | Rule recall on labels | Add rules; prioritisation can't recover misses |
| 7 | Alert label robust | 2–3 window sizes | Pick most stable |
| 8 | Below-threshold miss rate low | Clopper-Pearson; rule of three for n | Lower threshold or random review |
| 8 | Robust to label noise | Flip 10–20 % of positives in train | Document |
| 8 | Graph homophily | Illicit–illicit edge share vs random | Graph features + LightGBM |
| 8 | No temporal leakage in graph | Past edges only (unit test) | Rebuild snapshots |
| 9 | LLM doesn't invent facts | Every number traced to a tool output | Guardrail, removal, escalation |
| 9 | RAG finds the right passage | Recall@k on ~20 annotated questions | Chunking, hybrid, reranking |
| 10 | LLM judge reliable | Kappa with author labels > 0.6; bias tests | Stricter rubric, other judge |
