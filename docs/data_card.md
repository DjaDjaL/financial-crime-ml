# Data card

| Dataset | Downloaded on | Files and SHA-256 | Rows | Positives | Period covered | Notes |
|---|---|---|---|---|---|---|
| IEEE-CIS train | <date of your download> | train_transaction.csv 3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642; train_identity.csv b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c | 590,540 (identity 144,233) | 20,663 (3.50 %) | days 1-182 (TransactionDT // 86400); calendar dates not official (community: ~1 Dec 2017 - 31 May 2018) | identity for 24.4 % of rows: never for ProductCD W (72 % of rows), 89-100 % for C/R/H/S; addr1 missing 11.1 % |
| IBM AML HI-Small | | | | | expected ~10 days (confirm in paper Table 4) | CDLA-Sharing-1.0 |
| Elliptic | | | 203,769 nodes / 234,355 edges | ~2 % illicit, ~21 % licit, rest unknown | 49 time steps | |

Ideal data (not available): stable customer ids, fraud confirmation dates, recovered amounts,
analyst decisions, SAR outcomes.
