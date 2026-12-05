# Decisions log

| # | Date | Decision | Why | Alternatives rejected |
|---|---|---|---|---|
| 1 | 2026-11 | IEEE-CIS only for 2a (dropped ULB and PaySim) | ULB has PCA features with no customer history; PaySim labels follow simulator rules | ULB, PaySim |
| 2 | 2026-11 | Frozen temporal split with gaps | Fraud drifts and cards repeat; random CV leaks the future | Random K-fold |
| 3 | 2026-11 | PR-AUC primary metric, cost as decision metric | 3.5 % fraud rate; ROC-AUC flatters | Accuracy, ROC-AUC alone |
| 4 | 2026-11 | Calibrate after any rebalancing | Undersampling keeps ranking but biases probabilities (Dal Pozzolo et al., 2015) | Raw scores |
| 5 | 2026-11 | GNN adopted only if it beats LightGBM + graph features out of time | Weber et al. (2019): RF beat GCN on Elliptic | GNN by default |
| 6 | 2026-11 | Compare custom harness vs LangGraph on the same alerts | Choice should rest on control and debuggability, measured | Framework by default |
| 7 | 2026-12-03 | 2A split on absolute days: train 1-120, valid 124-150, test 154-182, 3 buffer days | Vesta labels spill forward to linked later transactions; buffer mimics chargeback delay; same as prototype for comparability | Random split; relative day index (changes with the batch) |
| 8 | 2026-12-03 | uid = card1 + addr1 + D1n as grouping key only, never a feature; partial uids kept and flagged | No customer id in the data; as a feature it memorises customers (prototype: PR-AUC 0.68 known vs 0.34 new) | card1 alone (too coarse); dropping rows with missing addr1 |
| 9 | 2026-12-04 | 2A baselines: 5 transparent rules (thresholds learned on train) and a logistic regression on ~60 curated columns (no V, no card/addr codes, no uid) | References that LightGBM must beat; fit on train only, applied unchanged | Prototype's 3 rules; logistic on all columns |
| 10 | 2026-12-04 | Every 2A model evaluated on 3 customer segments (new / known without fraud / known with fraud, from train labels) with customer-level bootstrap intervals | Step 1 showed label contamination (44.7 % fraud after a first fraud vs 1.4 %) | Single global metric; known vs new only |
| 11 | 2026-12-05 | 2A behavioural features: 16 counts / amounts / delays / novelty flags per uid and card1, strictly earlier rows only, no labels | Fraud is often visible only relative to the customer's own habits; label-free features need no chargeback delay | Features from past labels (need a delay); pandas rolling (too slow) |
| 12 | 2026-12-05 | From step 3 on, choices made on validation only; test reserved for the final comparison of step 4 | Avoid tuning on the test block | Re-reading test at every step |
| 13 | 2026-12-05 | 2A LightGBM: sets A (payment) / B (+ behaviour) / C (+ customer identifiers, memorisation check only); B kept only if paired validation gain > 0; one final test measurement | Choice rule fixed before results; C would recognise customers | Choosing on test; using card1/addr1/D1n in production |
| 14 | 2026-12-05 | Novelty flags empty without customer history; geometric-mean amount ratio added | Step 3: 'new' mostly meant 'first payment'; arithmetic mean inflated by one large past payment | Keep step-3 definition; true running median (slower) |
| 15 | 2026-12-05 | 2A autoencoder (PyTorch, 64-16-64) trained on legitimate train payments as an anomaly detector; compared, not chosen; robustness via 3-fold expanding CV and buffer sensitivity | Unsupervised comparison point and PyTorch practice; check that conclusions hold across periods and buffers | Isolation forest; skipping robustness checks |
