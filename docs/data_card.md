# Data card

| Dataset | Downloaded on | Files and SHA-256 | Rows | Positives | Period covered | Notes |
|---|---|---|---|---|---|---|
| IEEE-CIS train | <date of your download> | train_transaction.csv 3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642; train_identity.csv b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c | 590,540 (identity 144,233) | 20,663 (3.50 %) | days 1-182 (TransactionDT // 86400); calendar dates not official (community: ~1 Dec 2017 - 31 May 2018) | identity for 24.4 % of rows: never for ProductCD W (72 % of rows), 89-100 % for C/R/H/S; addr1 missing 11.1 % |
| IBM AML HI-Small (exploration) | <date of your download> | HI-Small_Trans.csv b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040; HI-Small_Patterns.txt 2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b; HI-Small_accounts.csv 786808526e33cfc441212dd6fccda7edfc24172149bed59c6ef59b186836b014 | 5,078,345 | 5,177 (0.10 %) | 2022-09-01 to 2022-09-18: 10 main days + an 8-day tail | CDLA-Sharing-1.0 |
| IBM AML HI-Medium (main) | <date of your download> | HI-Medium_Trans.csv 3126afb8155e7c8815d62bc5370549a7b5ae6bf7dfe872b3cd7813e66a3d7ff5; HI-Medium_Patterns.txt d612cd7ed6f7761c0e36f3b788dfbae68aa0842c77145b192c777c22daba5c9f; HI-Medium_accounts.csv 0fb441d31df9ca0868803eebce718b7e85a4e385334222427c400a5ba64475f9 | 31,898,238 (accounts 2,087,786) | 35,230 (1 in 905, as in the paper's Table 4) | 2022-09-01 to 2022-09-28: 16 main days + a 12-day tail at 58 % laundering | no missing values; 20 identical rows kept; 2,756 documented attempts (22,743 transactions), all matched; CDLA-Sharing-1.0 |

Ideal data (not available): stable customer ids, fraud confirmation dates, recovered amounts,
analyst decisions, SAR outcomes.
