# Decisions log

| # | Date | Decision | Why | Alternatives rejected |
|---|---|---|---|---|
| 1 | 2026-11 | IEEE-CIS only for 2a (dropped ULB and PaySim) | ULB has PCA features with no customer history; PaySim labels follow simulator rules | ULB, PaySim |
| 2 | 2026-11 | Frozen temporal split with gaps | Fraud drifts and cards repeat; random CV leaks the future | Random K-fold |
| 3 | 2026-11 | PR-AUC primary metric, cost as decision metric | 3.5 % fraud rate; ROC-AUC flatters | Accuracy, ROC-AUC alone |
| 4 | 2026-11 | Calibrate after any rebalancing | Undersampling keeps ranking but biases probabilities (Dal Pozzolo et al., 2015) | Raw scores |
| 5 | 2026-11 | GNN adopted only if it beats LightGBM + graph features out of time | Weber et al. (2019): RF beat GCN on Elliptic | GNN by default |
| 6 | 2026-11 | Compare custom harness vs LangGraph on the same alerts | Choice should rest on control and debuggability, measured | Framework by default |
