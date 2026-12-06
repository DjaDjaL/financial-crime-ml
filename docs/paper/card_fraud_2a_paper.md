# Card-fraud detection under label contamination and operational constraints: a validation-first, end-to-end study on IEEE-CIS

**Djalil Lekouara**, December 2026
Project 2A of the repository [`financial-crime-ml`](https://github.com/DjaDjaL/financial-crime-ml)

---

## Abstract

I built a card-fraud detection system on the public IEEE-CIS dataset (590,540 online card payments, 3.50 % fraud) and carried it from data checks to a served, versioned and monitored model. The work was organised around one constraint: every result had to survive the questions a bank's model-validation team would ask. I fixed a temporal split with a buffer before modelling, wrote the success criteria and decision rules in advance, used the validation month for every choice and touched the test month once per model, and attached customer-cluster bootstrap intervals to every comparison.

Two properties of the data shaped the approach. First, **labels are contaminated by design**: Vesta, the data provider, labels a disputed payment as fraud *and* the later payments of the same account, e-mail or address, so that after a customer's first fraud 44.7 % of their payments are fraudulent against 1.4 % otherwise. A model that recognises customers can therefore look good by memory alone; I measured this (+0.054 validation PR-AUC from customer identifiers, all of it on already-seen customers) and excluded those identifiers. Second, a **prototype bug** (missing key parts treated as equal under pandas 3) had inflated the share of "known" customers from 32 % to 43 %; finding it changed the evaluation design.

On the held-out month, a LightGBM model without customer identifiers reaches a PR-AUC of 0.527 [0.492, 0.564], against 0.428 for a carefully prepared logistic regression and 0.112 for transparent rules; at the same review budget (1 % of payments) it finds 706 frauds instead of 655 (paired gain +0.099 [+0.067, +0.127]). Behaviour features I engineered brought no demonstrable gain, and an autoencoder did not add frauds out of time. Platt scaling chosen on validation divides the calibration error by 2.5. A decision layer turns probabilities into *accept / review / block* by expected cost under a daily review capacity and a tolerance on good customers blocked; it saves 140 k\$ a month [103, 177] against reviewing the top 1 % of scores, while showing that the policy is driven by an assumption nobody knows well (the cost of a false block). TreeSHAP explanations are exact and, once correlated columns are grouped, readable. The whole chain is one object, versioned in MLflow, served by FastAPI in a Docker image, with scoring latency of 46 ms (median) and 85 ms (95th percentile) including reasons for alerted payments, and drift monitoring that detected a real change in the data feed.

---

## Contents

1. Introduction and research questions
2. Data
3. Methodological framework
4. Exploratory findings that shaped the approach
5. Baselines: rules and logistic regression
6. Behaviour features
7. Gradient boosting (LightGBM)
8. An unsupervised alternative: autoencoder
9. Calibration
10. From probabilities to decisions
11. Explainability
12. Serving: scorer, API, MLflow, Docker
13. Monitoring: drift and performance
14. Model assumptions: verified, measured, or deliberately not tested
15. Software engineering
16. Limitations
17. Conclusion and further work
18. References
- Appendix A: how to reproduce
- Appendix B: glossary

---

## 1. Introduction and research questions

### 1.1 Context

A card issuer or payment processor must decide, for every payment and within tens of milliseconds, whether to let it through, hold it for an analyst, or decline it. Fraud is rare (a few payments per hundred), labels arrive late (a cardholder disputes a payment weeks after it happened), fraudsters adapt, and every error has a cost: a missed fraud loses its amount, a review costs analyst time, and a wrongly declined payment costs a sale and a customer's trust. In a regulated bank, a model that makes these decisions must also be explainable, reproducible, monitored, and validated by an independent team before use (Fed SR 11-7 [27]; PRA SS1/23 [28]).

### 1.2 Problem statement

The question I set myself was not "which algorithm has the best score on a public dataset", but: **can I build a fraud-detection decision system whose performance claims are honest out of time, whose decisions are justified by costs and capacity, and which could be handed to a model-validation team and to an engineering team as it is?**

### 1.3 Research questions and pre-registered criteria

The success criteria were written in the repository's README before any model was trained:

| # | Question | Metric | Success threshold fixed in advance |
|---|---|---|---|
| RQ1 | Does machine learning beat transparent rules? | PR-AUC and expected cost on the held-out month, customer-cluster bootstrap | interval of the difference excludes 0 |
| RQ2 | Is gradient boosting worth its complexity over a logistic regression? | same | material, demonstrated gain |
| RQ3 | Are the probabilities reliable? | Brier score, reliability curve on test | close to the diagonal, better than uncalibrated |
| RQ4 | Do anomaly scores add frauds? | incremental recall at fixed alert volume | interval of the gain > 0 |
| US1 | Can each payment be scored in < 100 ms with its main reasons? | latency, one payment at a time | p95 < 100 ms |
| US2 | Can accept / review / block minimise expected cost under the team's daily capacity? | cost on test, paired | demonstrated saving within capacity |

A disappointing result is reported as a finding (RQ4 failed; it is reported in §8).

### 1.4 How the project was run

The project ran in short, dated steps, each with one script, one text report, and an entry in a decisions log (`docs/decisions.md`, 25 dated decisions with the alternatives rejected). An exploration (2 December 2026) and a deliberately quick prototype (3 December) came first; the prototype's role was to find the traps, and it found three (§4). The production version was then rebuilt step by step (4 to 6 December): data, baselines, behaviour features, gradient boosting with robustness checks, calibration, decisions, explanations, serving and monitoring.

![Pipeline: one script per step, each writing a report](figures/pipeline.png)

*Figure 1. The pipeline. Each script reads the previous step's output and writes a plain-text report; decisions are logged with their date and the alternatives considered.*

---

## 2. Data

### 2.1 Source

The IEEE-CIS Fraud Detection dataset was released by Vesta Corporation for a 2019 Kaggle competition [1]. I use only the labelled training files:

| File | Rows | Columns | Content |
|---|---|---|---|
| `train_transaction.csv` | 590,540 | 394 | one online card payment per row: amount, product code, card attributes, addresses, e-mail domains, and four families of engineered columns (C, D, M, V); target `isFraud` |
| `train_identity.csv` | 144,233 | 41 | device and network information (`id_01`–`id_38`, `DeviceType`, `DeviceInfo`) for 24.4 % of payments, joined on `TransactionID` |

20,663 payments are labelled fraud (3.50 %). Amounts are in US dollars. These are **real payments, anonymised**: most column names are masked (C1, V258, id_17…), and Vesta published only a one-sentence description per family, not a column dictionary [1].

![Data overview](figures/data_overview.png)

*Figure 2. The two files, their join, and the temporal split used throughout. The calendar dates are inferred by the community, not official.*

### 2.2 What is known, inferred, or assumed about the columns

I tagged every statement about a column by its source: **official** (Vesta's description), **community** (named Kaggle participants), **observed** (measured in my data), or **my hypothesis**.

| Family | Columns | What we know | Source |
|---|---|---|---|
| Time | `TransactionDT` | seconds from a hidden reference; spans days 1–182 | observed |
| Calendar | – | day 1 ≈ 1 December 2017, day 182 ≈ 31 May 2018 | community (1st-place team [2]); consistent with a December volume peak (134,339 payments in the first 30 days vs ~90,000 later), observed |
| Card | `card1`–`card6` | issuer, type, category, country… without saying which column holds what | official per family; `card1` is the most detailed (13,553 distinct values), observed |
| Counts | `C1`–`C14` | "how many addresses are associated with the card", etc. | official per family, masked |
| Time deltas | `D1`–`D15` | days between events; `D1` = days since card start (community); `D9` = hour of day / 24 | community; D9 confirmed on my data, D1 not uniquely confirmed (§6.3) |
| Match flags | `M1`–`M9` | T/F matches (e.g. name on card vs address) | official per family |
| Vesta features | `V1`–`V339` | "ranking, counting and other entity relations", e.g. how many times a card with this IP and e-mail appeared in 24 h | official |
| Identity | `id_*`, `DeviceType`, `DeviceInfo` | device and network data from a fingerprinting tool | official; coverage pattern observed (§4.4) |

**The labelling rule** matters more than any column: Vesta labels a reported chargeback as fraud, *and* the later transactions linked to the same account, e-mail or billing address [1]. Section 4.1 measures its consequence.

### 2.3 Data contract and cleaning

Step 1 (`p2a_01_prepare_data.py`, functions in `src/fincrime/fraud/data.py`) turns the two CSV files into one clean table (`ieee_clean.parquet`, 446 columns):

- **Integrity**: SHA-256 fingerprints of the raw files are logged, so that any later result can be tied to an exact file. The 370 numeric C, D, V and `dist` columns are read directly as `float32` (memory halved: ~0.87 GB instead of ~1.75 GB), selected by a regular expression rather than by hand.
- **Data contract** (`validate_transactions`): required columns present, `TransactionID` unique, binary target with no missing value, non-negative time, strictly positive amounts, `card1` never missing (the customer key relies on it). The script stops if any check fails.
- **Join**: left join of identity onto transactions with `validate="one_to_one"`; no row lost or duplicated (checked). A flag `has_identity` keeps the information that identity data exist.
- **Twelve derived columns**: `day`, `hour`, `amt_has_sub_cent` (amount with more than two decimals), e-mail providers, operating-system and browser families, device brand, `has_identity`, and the reconstructed customer key (§2.4). M-flags T/F are mapped to 1/0; rare card types are grouped. All original columns are kept.
- **Missing values are left missing**. 374 of the 394 transaction columns have missing values, and missingness is informative (an empty D column often means "not applicable"). Trees handle them natively; the logistic regression gets median imputation plus a "was missing" indicator, both learned on train only (§5.2).
- **Text checks** (`text_anomalies`): no stray spaces; only `DeviceInfo` has case variants, neutralised by `device_brand`.

### 2.4 Reconstructing a customer: the `uid`

There is no customer identifier. Following the competition's winning team [2], I build `uid = card1 + addr1 + D1n`, where `D1n = floor(day − D1)` is the (constant) day the card relationship started. Missing parts are written explicitly as `"NA"` and flagged (`uid_partial`) instead of being left empty; this is the fix for the prototype bug (§4.2).

The uid is **used only to group** (customer-cluster bootstrap, customer segments, behaviour features), **never as a model input**. Checks on my data: 217,850 uids, half seen only once; 69 % of uids with several payments keep a single e-mail provider; one complete uid has 1,414 payments (a very large customer or a merge). It is a reasonable approximation, not ground truth: every per-customer analysis inherits its errors.

---

## 3. Methodological framework

### 3.1 Leakage: the risks and how each is handled

Leakage (information available at training or evaluation time that would not be available at decision time) is the main way fraud studies overstate their results [22]. I listed the risks before modelling:

| Risk | Example | Treatment |
|---|---|---|
| Future in training | random split: learn on May, test on December | frozen temporal split (§3.2) |
| Labels spilling over time | contaminated labels of a customer straddle train and test | 3-day buffer between blocks, results by customer segment, sensitivity to the buffer length (§7.5) |
| Labels not yet known | a "past frauds of this customer" feature uses labels that arrive weeks later | no label-based feature at all (§6) |
| Statistics learned on all data | median, scaling, category list, rule thresholds computed on the full table | every fitted object is fitted on train only (`fit` / `transform` discipline, tested) |
| Features using the future | rolling counts that include later payments | strict-past computation; tests that adding future rows never changes past values (§15.3) |
| Choices made on test | tuning a threshold after seeing test | every choice on validation; test touched once per model |
| Customer memorisation | the model recognises customers whose later payments carry the propagated label | customer identifiers excluded from the kept model, effect measured (§7.4) |

### 3.2 Temporal split with buffers

The split (`configs/split.yaml`, frozen on 3 December, before any final model) uses absolute day indices:

| Block | Days | Rows | Fraud rate | Use |
|---|---|---|---|---|
| Train | 1–120 (~4 months) | 414,542 | 3.52 % | fitting |
| Buffer | 121–123 | excluded | | |
| Validation | 124–150 (~1 month) | 74,657 | 3.40 % | early stopping, model and feature-set choice, calibration, thresholds |
| Buffer | 151–153 | excluded | | |
| Test | 154–182 (~1 month) | 82,325 | 3.48 % | one final measurement per model |

A random split would let the model learn from May and be tested on December, knowing the fraud campaigns and the customers of the tested month. The fraud rate itself drifts (2.53 % in the first 30 days, 3.4–4.0 % afterwards), and fraud patterns change ("concept drift" [26]). The buffers remove the closest label spill-overs and mimic the delay with which chargebacks arrive; blocked validation with a gap is the standard answer for dependent data [29]. The buffers remove 19,016 rows (3 %). I kept a single validation month rather than cross-validation for choices, and used an expanding-window cross-validation only to measure variability (§7.5).

The split is implemented as a frozen dataclass (`TemporalSplit`) whose constructor refuses overlapping or gap-less blocks; it uses the *absolute* day so that a payment gets the same day number whether scored in a batch or alone (no training/serving skew).

### 3.3 Metrics

- **PR-AUC** (average precision) is the main ranking metric: with 3.5 % positives, ROC-AUC is dominated by the easy negatives and looks good for weak models, whereas precision–recall reflects the positive class [9, 10]. A random score has PR-AUC equal to the fraud rate, so the base rate is always reported next to it, and PR-AUCs are compared only within the same period (different months have different base rates).
- **Recall and precision at a 1 % alert rate** (823 alerts in the test month): the operational view, matching a team that can review 1 % of payments. At a fixed number of alerts, precision and recall are the same count divided by two constants, so one paired test covers both.
- **Maximum recall at 1 %**: with 2,868 frauds and 823 alerts, recall cannot exceed 28.7 %; LightGBM reaches 86 % of that maximum.

### 3.4 Uncertainty: customer-cluster bootstrap and paired differences

Payments of the same customer are not independent (and labels propagate within a customer), so resampling payments would understate uncertainty. I resample **customers** (uids) with replacement [11], 300 draws, in a vectorised implementation. Comparisons between models use **paired** differences on the same payments, so that the month's randomness cancels out; a difference is "demonstrated" when its 95 % interval excludes 0.

### 3.5 Customer segments

Results are also reported for three segments defined from train only: **new** customers (never seen in train), **known without fraud**, and **known with a past fraud**. In the test month, 84 % of frauds come from new customers; known-with-fraud customers are 1.1 % of payments but carry about 15 % of frauds (45 % fraud rate in that group). A model whose gain is concentrated on known customers is suspected of memorisation.

### 3.6 Decision rules written in advance

Each step stated its decision rule before running: e.g. "behaviour features are kept only if their paired gain on validation excludes 0", "the calibrator with the lowest Brier score on the second half of validation is kept", "the top-k anomaly rule is adopted only if its extra-fraud rate on validation reaches twice the base rate". This removes the temptation to rationalise after seeing the numbers.

---

## 4. Exploratory findings that shaped the approach

### 4.1 Label contamination

On the train block, once a uid has had a first fraud, **44.7 % of its later payments are labelled fraud, against 1.4 %** for payments of uids without a previous fraud (66 % on complete uids, where the key is more reliable), and **60.7 % of all frauds follow an earlier fraud of the same uid**. The delay is short: median 4 days between a customer's first fraud and the next ones, 46 % within 3 days, 79 % within 30 days.

![Fraud rate by segment](figures/fraud_rate_segments.png)

*Figure 3. Fraud rate by segment (train). The "customer already had a fraud" segment dwarfs the others: this is the labelling rule, not customer behaviour.*

![Contamination delay](figures/contamination_delay.png)

*Figure 4. Share of a customer's later frauds occurring within d days of their first fraud (train, complete uids, 5,601 later frauds). Orange: the 3-day buffer.*

**Consequences for the design.** (1) A feature "this customer has already defrauded" would be enormous, but honest only with a lag equal to the chargeback delay, and it would mostly measure the labelling rule: I did not build it. (2) A model that can identify customers can score well by memory: this had to be measured (§7.4). (3) The buffer removes about half of the short-delay spill-overs, not all; hence the segment view and the buffer sensitivity analysis.

### 4.2 A bug that changed the evaluation

The prototype reported that 43 % of test payments came from customers seen in train, and a striking gap between "known" (PR-AUC 0.68) and "new" customers (0.34). Re-running its key construction showed why: under pandas 3, `astype(str)` left the missing parts of the key empty, and `isin` treated all those empty keys as equal, so payments with incomplete keys were counted as "known". The prototype's own formula gives 42.84 %; excluding missing keys gives 32.13 %; the rebuilt key with explicit `"NA"` gives 33.3 %.

![Prototype bug](figures/prototype_bug.png)

*Figure 5. Share of test payments from a customer "seen in train" under three key constructions.*

The prototype's known/new figures were discarded, the key was rebuilt with an explicit missing marker and a flag, and a unit test now guards the behaviour.

### 4.3 Who commits fraud

Known customers commit less fraud: in test, 1.67 % for uids seen in train against 4.39 % for new ones. Fraudsters mostly arrive with new cards or new identities. Combined with §4.1, this means that the *new-customer* performance is the honest measure of detection.

### 4.4 Identity data depend on the product

Identity data cover 24.4 % of payments, with a fraud rate of 7.85 % against 2.09 % without. But product `W` (72 % of payments) **never** has identity data, while the other products have them for 89–100 % of payments; product `C` has the highest fraud rate (11.2 %). "Having identity data is risky" therefore mostly means "products other than W are risky". My hypothesis: the device-fingerprinting script is not deployed for all merchants or products.

![Identity coverage by product](figures/product_identity.png)

*Figure 6. Share of payments with identity data (left) and fraud rate (right) by product code, train block.*

### 4.5 Other signals

- **Amounts with more than two decimals** are fraudulent 11.7 % of the time against 2.5 % (×4.6), consistent with currency conversion; I added `amt_has_sub_cent`, which a model would struggle to rediscover from the raw amount.
- **Fraud-rate drift**: 2.53 % in the first month (December, more volume), 3.4–4.0 % afterwards.

![Fraud rate over time](figures/fraud_rate_over_time.png)

*Figure 7. Fraud rate and volume by 30-day period.*

---

## 5. Baselines: rules and logistic regression

Every model must beat a simpler reference. Two baselines were built and frozen before gradient boosting (`src/fincrime/fraud/baselines.py`).

### 5.1 Transparent rules

Five signals, thresholds learned on train: high amount (above the train 95th percentile), identity data present, sub-cent amount, new card (`D1 ≤ 1`), and a risky e-mail provider (providers with at least 1,000 train payments and a high fraud rate; rare providers are never flagged). Score = number of signals, ties broken by amount (at equal suspicion, larger amounts first).

The rules are coherent (fraud rises from 1.9 % with no signal to 17.6 % with four) but weak: **test PR-AUC 0.112**. The "new card" signal fires on half the payments: an a-priori hypothesis contradicted by the data. I left it unchanged, because correcting it after seeing the test month would have amounted to tuning on test; the right procedure would be to re-tune it on train and validation and measure once.

### 5.2 Logistic regression

A scikit-learn pipeline on about 60 curated columns (no V columns, no card or address codes, no uid):

- heavy-tailed numeric columns: signed log `sign(x)·log(1+|x|)`;
- missing values: median imputation plus a "was missing" indicator;
- standardisation (`StandardScaler`);
- categorical columns: one-hot encoding, categories with fewer than 1,000 train rows grouped (`min_frequency=1000`), unseen categories mapped to the group (`handle_unknown="infrequent_if_exist"`);
- hour of day on a circle (`sin`, `cos` of 2πh/24), so that 23 h and 0 h are neighbours;
- L2 penalty, C = 1.

Everything is fitted on train inside one `ColumnTransformer`. **Test PR-AUC 0.428 [0.395, 0.463]**, and 80 % precision on the 823 top alerts. On new customers alone, it reaches 0.473, 10.8 times the random baseline of that segment (against 12.2 times overall): solid detection without any memory. Tuning C (0.1 / 1 / 10) and `min_frequency` (100 / 500 / 1,000) on validation changed PR-AUC by at most 0.002; the defaults were kept.

![Baselines on test](figures/test_prauc.png)

*Figure 8. Test PR-AUC with 95 % customer-bootstrap intervals for all models of the study (the rules, logistic and autoencoder bars are discussed in §5 and §8).*

**Why the logistic regression is so strong**: Vesta's C, D and M columns already encode a lot of signal, and careful preparation is enough for a linear model to exploit it. The gain left for gradient boosting was therefore smaller than the prototype suggested.

---

## 6. Behaviour features

### 6.1 What and why

Fraud-detection practice relies on behaviour: velocity (how many payments recently), deviation from a customer's usual amount, new device or e-mail. I built 17 features (`src/fincrime/fraud/features.py`), for two keys, the uid and `card1`:

- counts of previous payments over all history, 1 h, 24 h and 7 days;
- mean previous amount and the ratio of the current amount to it (also as a geometric mean for the uid);
- hours since the previous payment;
- for the uid: new e-mail domain, new device (left empty when the customer has no history).

All are computed on the **strict past** and use **no label**. The implementation is vectorised: within each key, payments are sorted by time and `np.searchsorted` finds the start of each window, giving counts and sums in O(n log n); payments at the same second do not count each other.

### 6.2 Results

Velocity and recency carry real signal: fraud rate rises from 2.4 % to 7.8 % with the number of the uid's payments in the previous 24 h; it is 6.8 % when the previous payment is less than an hour old and 0.9 % beyond 30 days. The deviation from the usual amount brings almost nothing.

![Velocity and recency](figures/velocity_recency.png)

*Figure 9. Fraud rate by the uid's number of payments in the previous 24 h (left) and by time since its previous payment (right), train.*

The first definition of novelty was misleading: a "new" e-mail looked *less* risky than a known one, because every customer's first payment counted as "new". Restricted to customers with history, novelty is still not a risk signal (new e-mail 3.4 % vs seen before 4.4 %; new device 7.0 % vs 9.6 %): repetition, not novelty, is what is risky (my hypothesis: bursts of fraud on the same device).

![Novelty](figures/novelty.png)

*Figure 10. Fraud rate for the uid's e-mail and device: no value, seen before, new (first definition, before correction).*

Added to the logistic regression, the features give a paired validation gain of **+0.010 [+0.004, +0.017]** in PR-AUC, and none at the 1 % alert rate. Added to LightGBM (§7), the gain is **+0.007 [−0.001, +0.014]**, not demonstrated: Vesta's V columns already contain velocity (officially, counts such as "how many times the card associated with an IP and e-mail appeared in 24 hours"). Following the rule fixed in advance, **the kept model does not use them**. The code is kept, for a reason that matters for a bank: in internal data there are no Vesta V columns, and these features would have to be built exactly this way.

### 6.3 Re-deriving masked columns

Rather than trusting community interpretations, I tested them. For a provisional customer key, a column measuring "days since a fixed date" must make `day − D` constant within a customer. `D9` is confirmed as the hour of day (its values run from 0/24 to 23/24 and match the payment hour, with a constant one-hour offset for 65–70 % of payments over the whole period, which rules out daylight saving time; two clock sources is my hypothesis). For `D1`, the test does not isolate it: a family of D columns behaves as "days since a fixed date", `D2` most clearly (51 % of groups constant vs 27 % for D1). The uid keeps D1 on the strength of the community's result and of my checks in §2.4; a variant with D2 is left as further work.

![D-column re-derivation](figures/d_rederivation.png)

*Figure 11. Share of customer groups where `day − D` (orange) or raw D (grey) stays constant, train.*

---

## 7. Gradient boosting (LightGBM)

### 7.1 Why gradient-boosted trees, and why LightGBM

On medium-sized tabular data with heterogeneous columns, missing values and threshold effects, gradient-boosted trees remain the state of the art; a benchmark on 45 datasets found tree ensembles ahead of deep networks [8]. Among implementations:

| Model | What differs | When it would be preferable here |
|---|---|---|
| **LightGBM** [3] (kept) | histogram-based splits (≤ 255 bins), leaf-wise growth, native categorical and missing-value handling | fast on 414,542 × 407, handles our missing values and 10 categorical columns natively |
| XGBoost [4] | depth-wise growth by default (`max_depth` 6), `hist` method close to LightGBM's | smaller datasets (depth-wise growth overfits less), a team already standardised on it; little difference expected here |
| CatBoost [5] | ordered target statistics for categories (each row encoded with the target mean of the rows before it in a random order), symmetric trees | many high-cardinality categorical columns (merchant id, device model); here only 10 grouped categorical columns, little advantage |
| Random forest [6] | independent deep trees averaged (variance reduction) | quick robust reference, small noisy data; usually less accurate than boosting on tabular data [8] |
| Neural networks | learned representations | raw transaction sequences, very large volumes with embeddings, mixed data (text, graphs); not with engineered columns like these |

Boosting adds trees sequentially, each fitted to the current errors of the ensemble (the gradient `g = p − y` of the log-loss, with leaf values `w = −G/(H + λ)` where `G` and `H` are the sums of gradients and curvatures `p(1 − p)` in the leaf), each multiplied by a small learning rate (shrinkage [7]).

![Tree growth strategies](figures/tree_growth.png)

*Figure 12. Depth-wise (XGBoost default), leaf-wise (LightGBM) and symmetric (CatBoost default) tree growth.*

### 7.2 Settings, and what was not tuned

Fixed by hand, not tuned: learning rate 0.05; 63 leaves (≈ a depth-6 tree, below 2⁶ as the documentation advises); at least 100 payments per leaf (≈ 3.5 expected frauds per leaf; with the default 20, about 0.7); 50 % of columns per tree; 80 % of rows per tree (without replacement); L2 penalty λ = 1 on leaf values; seed 0; objective binary log-loss; **no class weights**, because I needed calibrated probabilities for decisions and 14,000 training frauds are plenty for trees (weighting each fraud ×27 would push a leaf with 4 % fraud towards p = 0.53).

The only parameter chosen by the data is **the number of trees**, by early stopping on validation PR-AUC (patience 200 trees, maximum 5,000). Why I did not tune the others: the expected gain is marginal (step 3 showed the logistic settings were flat), each extra choice on the single validation month makes its PR-AUC more optimistic, and the time was better spent on the robustness and decision layers. A small grid (31 / 63 / 127 leaves × 20 / 100 / 300 rows) is listed as further work.

![Early stopping](figures/early_stopping.png)

*Figure 13. Why boosting needs early stopping and a forest does not (schematic curves).*

### 7.3 Three feature sets

| Set | Content | Columns | Purpose |
|---|---|---|---|
| A | what the payment itself carries: amount, hour, C, D, M, V, identity, card and address codes (`card2`–`card6`, `addr2`), categories | 407 | candidate |
| B | A + the 17 behaviour features + `uid_partial` | 425 | do behaviour features help? |
| C | B + customer identifiers `card1`, `addr1`, `D1n` | 428 | measurement of memorisation only, never a candidate |

Categories are learned on train and shared by all blocks; a category never seen in train becomes missing at scoring time, as it would in production.

### 7.4 Memorisation, measured

Validation PR-AUC: A **0.572** (1,021 trees), B 0.579 (1,201 trees), C **0.633** (3,941 trees). B − A = +0.0067 [−0.0008, +0.0142]: not demonstrated, so **A is kept**, as fixed in advance. C − B = +0.054 [+0.039, +0.070], but by segment the gain of C is **nil on new customers** and comes entirely from known customers: with identifiers, the model recognises customers whose later payments carry the propagated label.

![Memorisation](figures/memorisation.png)

*Figure 14. Validation PR-AUC by customer segment for sets A, B and C: C's gain is only on known customers.*

The prototype used exactly these identifiers (its top features were V201, D1n, C1, C14, card1, addr1) and scored 0.53; the kept model reaches the same score **without** them.

### 7.5 Test result and robustness

**Test, measured once (LightGBM A)**: PR-AUC **0.527 [0.492, 0.564]**, ROC-AUC 0.896, recall at 1 % 0.246, precision at 1 % **0.858**: **706 frauds among 823 alerts**. Paired gain over the logistic regression: **+0.099 [+0.067, +0.127]**. In business terms: with the same team (823 reviews a month), 706 frauds found instead of 655 (+51, +8 %), alert precision from 80 % to 86 %.

![Frauds among the top 1 % alerts](figures/alerts_top1.png)

*Figure 15. Test month: frauds among the 823 alerts (1 %) of each model, out of 2,868 frauds.*

Robustness checks:
- **Expanding-window cross-validation** (three folds, train days 1–60 / 1–90 / 1–120): the LightGBM − logistic gap is +0.159, +0.123, +0.175: stable sign and size.
- **Buffer sensitivity** (logistic + behaviour, validation fixed, train ending 0 to 30 days before): PR-AUC from 0.414 (no buffer) to 0.406 (30 days); the "known with fraud" segment falls from 2.0 % to 1.2 % of validation payments. The 3-day buffer changes the conclusions very little.
- **Week by week on test**: LightGBM 0.524 / 0.475 / 0.539 / 0.569, always above the logistic (0.391 to 0.470), while the weekly fraud rate rises from 2.8 % to 4.2 %.

![Expanding-window CV](figures/expanding_cv.png)

*Figure 16. Expanding-window cross-validation: validation PR-AUC per fold.*

![Buffer sensitivity](figures/buffer_sensitivity.png)

*Figure 17. Sensitivity to the buffer length.*

![Weekly test PR-AUC](figures/weekly_prauc.png)

*Figure 18. Test PR-AUC by week.*

**What the model relies on** (split gain): V258 (5.0 %), C14 (4.0 %), card2 (3.9 %), V201 (3.6 %), C1 (3.2 %), the amount (2.8 %)… Gain importance shares credit between correlated columns; §11 corrects for this.

![Gain importance](figures/gain_importance.png)

*Figure 19. Top 15 columns by share of split gain (orange: Vesta V columns).*

---

## 8. An unsupervised alternative: autoencoder

### 8.1 Rationale and design

Supervised models need labels, which in fraud are late, partial and contaminated. An anomaly detector learns "normal" without labels and could, in principle, catch new patterns. I trained a PyTorch autoencoder (`src/fincrime/fraud/autoencoder.py`): 149 inputs (the logistic preparation plus behaviour features, learned on train; standardised values clipped at ±5 standard deviations, 0.13 % of values) → 64 → 16 → 64 → 149, ReLU activations, 21,413 parameters, mean squared reconstruction error, Adam [21] (learning rate 10⁻³), mini-batches of 1,024, early stopping on 10 % of training payments set aside (patience 3, maximum 20 epochs). Trained on the 399,942 **legitimate** training payments (novelty detection); a fully unsupervised variant on all payments was also measured. The anomaly score is the reconstruction error. A linear autoencoder with squared loss spans the principal subspace [19]; with ReLU it is a non-linear generalisation.

### 8.2 Results

- **Test PR-AUC 0.076** [0.057, 0.116], against a 0.035 base rate; the unsupervised variant gives 0.072 on validation.
- Its 823 most anomalous payments contain **18 frauds (2.2 %), below the base rate**; only 5 are frauds LightGBM misses; rank correlation with LightGBM's score 0.17.
- Training: 34 s, 20 epochs, no overfitting (held-out and training losses equal), loss still decreasing; training longer would reconstruct everything better without addressing the issue.

![Autoencoder](figures/autoencoder.png)

*Figure 20. Training loss (left); test frauds caught in each model's top 1 % (right).*

**The "k most anomalous" test.** A higher threshold might isolate frauds that LightGBM misses. The rule was decided on validation: adopt the largest k whose extra-fraud rate (frauds not in LightGBM's top 1 %, divided by k) reaches twice the base rate. On validation the idea looked right: 40–54 % of the 5 to 50 most anomalous payments were frauds, and k = 200 qualified (7.0 % extra-fraud rate, threshold 6.8 %). **On test it failed**: no fraud among the 50 most anomalous, and 4 extra frauds for 200 reviews (2.0 %). My hypothesis is that the validation month contained a cluster of atypical frauds that did not recur. Without a single, untouched test measurement this would have been adopted.

**Why it fails here, and where it would work.** Unusual is not fraudulent: most anomalies are legitimate oddities, and many frauds are designed to look normal. An autoencoder is more useful when labels are rare, late or unreliable (a new product), when the target is genuinely atypical (some intrusions, some money-laundering patterns), or for monitoring (a rise in reconstruction error signals a population change). **RQ4 is not met.**

---

## 9. Calibration

### 9.1 Why

The ranking metrics above ignore what the scores mean. Decisions (§10) compare `p × amount` to a review cost, so `p` must be a probability: among payments scored around 0.6, about 60 % should be frauds.

### 9.2 Measurement

Reliability tables use ten bins of equal size (with 3.5 % fraud, fixed-width bins would put nearly everything in the first bin) over all payments and over the top 5 % of scores, where decisions happen; plus the Brier score, the log-loss and the expected calibration error (ECE) [15].

Raw LightGBM scores on validation are **under-confident in the middle and slightly over-confident at the top**: mean score 2.52 % for a 3.40 % fraud rate; scores around 0.08 correspond to 15 % fraud; scores of 0.99 to 96 %. My hypotheses: the validation month has more "middle" frauds than training at the same score level, and contaminated training frauds are easy and scored very high, pushing ambiguous profiles down.

### 9.3 Correction and choice

Two standard calibrators were compared: **Platt scaling** [12] (a logistic regression on the logit of the score, two parameters) and **isotonic regression** [13] (the best non-decreasing step function). Both preserve the order of scores. The choice was made inside validation, by time: fit on days 124–137, Brier score on days 138–150. Platt won on all three measures (Brier 0.02200 vs 0.02208 isotonic vs 0.02225 none). It was refitted on the whole validation block, then applied once to test.

| Test | Mean score | Brier | Log-loss | ECE | PR-AUC |
|---|---|---|---|---|---|
| raw | 2.72 % | 0.0227 | 0.0963 | 0.0076 | 0.527 |
| **Platt** | **3.67 %** | **0.0225** | **0.0935** | **0.0031** | **0.527** |

Fraud rate 3.48 %; a constant score at that rate has Brier 0.0336.

![Reliability](figures/reliability.png)

*Figure 21. Reliability diagrams: validation, all payments, raw scores (left, log scales); test, top 5 % of scores, raw and after Platt (right).*

Platt divides ECE by 2.5 without changing the ranking. **Remaining limit**: at the very top, scores stay over-confident (0.905 predicted for 76 % observed); a two-parameter sigmoid cannot correct a bend. **RQ3 is met, with this caveat.** Boosted trees are known to distort probabilities [14], which is why the measurement was done rather than assumed.

---

## 10. From probabilities to decisions

### 10.1 Expected cost

Each payment ends in one action, with assumed unit costs (`configs/costs.yaml`, USD, never learned from data): a missed fraud loses its amount `M` (no recovery assumed); a review costs 5 \$ and finds the truth; a block costs nothing if fraudulent and 20 \$ if legitimate. For a calibrated `p`:

- accept: `p × M`; review: `5`; block: `(1 − p) × 20`.

Blocking beats accepting when `p > 20 / (M + 20)`: **the larger the amount, the lower the probability needed to act** (0.50 for 20 \$, 0.04 for 500 \$, 0.01 for 2,000 \$). This is the classic cost-sensitive threshold [16]; ranking by probability alone ignores it.

**Capacity**: analysts can review at most 1 % of each day's payments. Within each day, payments are sorted by the saving a review brings (cost of the best action without review minus 5 \$), the top 1 % are reviewed, the rest accepted or blocked, whichever is cheaper.

![Decision map](figures/decision_map.png)

*Figure 22. Cheapest action by amount and probability, without (left) and with (right) the blocking floor; capacity then restricts reviews.*

### 10.2 Results and the problem they revealed

On validation, with out-of-fold calibrated probabilities (each half calibrated by the other, to avoid optimism):

| Validation policy | Cost | Reviews | Blocks | Frauds stopped | Good payments blocked |
|---|---|---|---|---|---|
| accept everything | 406.9 k\$ | 0 | 0 | 0 | 0 |
| review the top 1 % of scores (practice of the earlier steps) | 335.3 k\$ | 735 | 0 | 635 | 0 |
| expected cost, review only | 247.3 k\$ | 735 | 0 | 357 | 0 |
| expected cost, three actions | 150.0 k\$ | 735 | 3,345 | 1,430 | 1,938 |

Two findings. (1) **Ranking by expected loss instead of probability** already saves 88 k\$ with the same 735 reviews: fewer frauds (357 vs 635) but larger ones (40 % of fraud dollars vs 18.5 %). (2) The unconstrained cost policy halves the cost **by blocking 3,345 payments, 1,938 of them legitimate**: with a 20 \$ false-block cost, blocking pays as soon as `p × M` exceeds about 20 \$. Cheapest on paper, unacceptable in practice.

The sensitivity analysis (each cost halved and doubled) explains it: the review cost changes nothing, while the false-block cost changes everything (10 \$: 4,388 good payments blocked; 40 \$: 722). **The assumption that drives the policy is the one nobody knows well.** The cost policy beats "top 1 %" in every scenario (saving 119 to 222 k\$).

![Cost sensitivity](figures/cost_sensitivity.png)

*Figure 23. Saving against "review top 1 %" when each assumption changes (validation).*

### 10.3 A tolerance instead of a guessed cost

Instead of guessing a higher false-block cost, I added a constraint the business can state and monitor: **at most 0.1 % of legitimate payments blocked** (`max_good_block_share`). It is implemented as a floor on the probability (block only if `p ≥ floor`); the floor chosen on validation is the lowest that respects the tolerance: **0.8** (0.087 % on validation, cost 209 k\$).

![Trade-off](figures/block_floor_tradeoff.png)

*Figure 24. Validation: cost against share of good payments blocked, one point per floor.*

**Test, measured once**:

| Test policy | Cost | Blocks | Good blocked | Frauds stopped | Fraud dollars stopped |
|---|---|---|---|---|---|
| review the top 1 % | 376.5 k\$ | 0 | 0 | 668 | 15.6 % |
| expected cost, no floor | 171.3 k\$ | 4,158 | 2,662 | 1,527 | 74.2 % |
| **expected cost, floor 0.8 (kept)** | **236.6 k\$** | **831** | **108** | **934** | **47.8 %** |

Paired saving of the kept policy against "top 1 %": **−140 k\$ a month [−177, −103]**. But 0.136 % of good payments were blocked on test, **above the 0.1 % tolerance**: a threshold chosen on one month does not transfer exactly to the next (likely cause: the residual over-confidence at the top, §9.3). In production this becomes a monitored control with a margin (a floor of 0.9 gave 0.053 % on validation). **US2 is met, with this caveat.** RQ1's cost criterion was assessed against the LightGBM top-1 % practice; a direct rules-versus-model cost comparison was not computed.

![Policies on test](figures/policies_test.png)

*Figure 25. Test month: total cost of each policy and number of good payments blocked.*

---

## 11. Explainability

### 11.1 Method

For one payment, the model's raw score (log-odds) splits exactly into a base value plus one contribution per column: SHAP values [17], i.e. Shapley values [18] of a cooperative game between columns. TreeSHAP computes them exactly for trees in polynomial time [17]; LightGBM implements it natively (`predict(..., pred_contrib=True)`), so no extra dependency was needed. Additivity was checked: base + sum of contributions = raw score to 4 × 10⁻¹² on 5,000 validation payments. The base value (−5.37 in log-odds, p = 0.005) is the mean of the log-odds, not the log-odds of the mean fraud rate; because most payments have near-zero scores, it sits far below 3.5 % (Jensen's inequality).

### 11.2 Global view, and correlated columns

Mean |SHAP| ranks columns similarly to gain importance (Spearman ρ = 0.91 over 407 columns), with three advantages: it is measured on data the model did not train on, it is in an interpretable unit, and the **direction** can be read (rank correlation between a column's value and its SHAP value).

![SHAP by column](figures/shap_columns.png)

*Figure 26. Top 15 columns by mean |SHAP|, coloured by direction.*

**More history, less risk**: C13 (ρ = −0.97), C14 (−0.88), D1 (−0.85, the age of the card relationship). **More elements linked to the card, and larger amounts, more risk**: C1 (+0.67), C2 (+0.87), amount (+0.91). Card codes such as card2 matter without a monotone direction (they are labels, not quantities).

SHAP does not solve correlated columns: near-duplicates share credit arbitrarily. I therefore summed SHAP values **within groups before taking absolute values**, so that two near-duplicates pushing in opposite directions on the same payment cancel out instead of counting twice. Two groupings: by family (meaning) and by correlation cluster (hierarchical clustering on 1 − |rank correlation|, threshold 0.9, missing values encoded as their own value because trees treat them so). By family, the 339 V columns weigh **17 % of the model's effect, not the 34 %** a naive sum suggests; D (16 %), C (15 %) and card (13 %) follow. The 397 numeric columns reduce to 109 clusters; the largest (123 columns) mostly gathers columns that are **empty on the same rows** (the identity block, present for 24 % of payments), i.e. "does the payment have identity data".

![SHAP by family](figures/shap_families.png)

*Figure 27. Share of the model's effect by family, grouped vs naive.*

### 11.3 Local explanations

Three test payments: the highest-scored fraud (no history, many linked elements), the highest-scored legitimate payment (indistinguishable from a fraud on these columns: an honest false alarm), and the largest fraud outside LightGBM's top 1 % (3,133 \$, p = 0.03), which **the cost policy sends to review** because `p × M` ≈ 97 \$: exactly the case a probability-only ranking lets through.

![Local explanations](figures/shap_local.png)

*Figure 28. SHAP contributions for three test payments.*

**What this means for the business.** The model follows an understandable logic; every alert comes with reasons that add up exactly to its score, and can be logged with the decision. The limits: masked columns cannot be turned into sentences for a customer (with a bank's own features, "card added two hours ago" could); SHAP explains the model, not causality; credit within a correlated group is arbitrary.

---

## 12. Serving: scorer, API, MLflow, Docker

### 12.1 One object for the whole decision chain

`FraudScorer` (`src/fincrime/serving/scorer.py`) chains exactly what was evaluated: the model input built with the same function as in training (`model_frame`, training category lists), the LightGBM score, Platt scaling, the cost rule with the 0.8 floor, and the five largest SHAP contributions. It is rebuilt from two files: `booster.txt` and `scorer_config.json` (columns, categories, Platt parameters, costs, floor, review threshold). This guards against training/serving skew, a classic failure where production re-implements the preparation slightly differently [24]. Checks: same probabilities as the evaluation (gap 0), same actions on 2,000 test payments (100 %), same probabilities after reloading from the MLflow registry (gap 0 on 200 payments).

![Architecture](figures/architecture.png)

*Figure 29. From a trained model to a service: what each tool does.*

![Class diagram](figures/class_diagram.png)

*Figure 30. Main classes and their relations.*

### 12.2 Reviews in real time

The daily capacity rule sorts a whole day, which is impossible live (at 10 am the rest of the day is unknown). A live system reviews a payment when its saving exceeds a threshold. Four rules were compared on test:

| Rule | Cost | Reviews/day (mean) | Busiest day | Frauds stopped |
|---|---|---|---|---|
| whole-day sort (reference, not feasible live) | 236.6 k\$ | 0.98 % | 1.00 % | 934 |
| fixed threshold learned on validation | 221.0 k\$ | 1.20 % | 1.90 % | 977 |
| threshold recomputed daily on the previous 7 days | 228.6 k\$ | 1.05 % | 1.80 % | 953 |
| **rolling threshold + live daily counter (kept)** | **246.0 k\$** | **0.90 %** | **1.13 %** | **925** |

The fixed threshold over-fills the queue because the test month has more fraud than validation; its lower cost comes from reviews the team could not have done. The rolling threshold needs no labels (savings come from probabilities and amounts) and fixes the mean but not the peaks; the live counter (reviews stop once 1 % of the recent mean daily volume is reached) fixes the peaks. The only feasible rule costs +9.5 k\$ [−1.7, +19.0] against the impossible whole-day sort: deciding payment by payment costs almost nothing.

![Live review rules](figures/review_rules.png)

*Figure 31. Live review rules on the test month.*

### 12.3 API (FastAPI and Pydantic)

`src/fincrime/serving/api.py` exposes `GET /health` (status and loaded model, for load balancers and orchestrators) and `POST /score` (1 to 1,000 payments; per payment: calibrated probability, action, expected loss if accepted, five reasons for reviewed or blocked payments; plus a count per action and the server-side latency). Request and response formats are Pydantic models; an invalid request is rejected with a 422 error and a precise message before reaching the model. The model is loaded once at start-up from `MODEL_URI` (a registry alias, an MLflow folder, or a plain scorer folder). FastAPI generates the OpenAPI contract and the interactive documentation at `/docs`.

![API documentation](figures/api_docs.png)

*Figure 32. The generated API documentation (Swagger UI).*

![API response](figures/api_response.png)

*Figure 33. A `/score` response: probability, action, expected loss and SHAP reasons.*

### 12.4 MLflow: tracking and registry

Each packaging run logs 22 parameters (LightGBM settings, feature set, calibrator, floor, review threshold, costs), 4 test metrics and the step reports, records the source script and Git commit, and registers the whole scorer as a pyfunc model `fraud-scorer` with numbered versions and the alias `champion` [30]. The API loads `models:/fraud-scorer@champion`: promoting a new model means moving the alias, without code change, and any decision can be traced back to the run, parameters and code that produced the model. Storage is a local SQLite database (MLflow 3.18), git-ignored; a team would use a shared tracking server.

![MLflow run](figures/mlflow_run.png)

*Figure 34. The MLflow run: metrics, parameters, source script and commit.*

![MLflow registry](figures/mlflow_registry.png)

*Figure 35. The registered model with its alias.*

### 12.5 Docker

A Dockerfile builds an image with Python 3.12 (slim Debian), the OpenMP runtime LightGBM needs, the exact dependency versions from `uv.lock`, the code and the MLflow model folder; the container starts uvicorn on port 8000. Dependencies are copied before the code so that the slow installation layer is cached. A `.dockerignore` keeps data, environments, the MLflow database and secrets out of the image. The image weighs 1.48 GB because it carries every project dependency; a serving-only image is further work.

![Docker layers](figures/docker_layers.png)

*Figure 36. The image layers in Docker Desktop.*

### 12.6 Latency

| One payment at a time (300 test payments) | p50 | p95 |
|---|---|---|
| reasons for every payment | 94.5 ms | 146.4 ms |
| **reasons for reviewed / blocked payments only (default)** | **45.8 ms** | **84.6 ms** |
| no reasons | 48.1 ms | 62.5 ms |
| through the HTTP API (100 calls) | 63.8 ms | 73.9 ms |

Batch scoring: 13,620 payments per second. A first version computed reasons for every payment and fed LightGBM a pandas table (131 / 167 ms); computing TreeSHAP only for alerts (≈ 2 % of payments) and passing a numeric matrix (identical scores, checked) brought the alerted-payment p95 under the 100 ms target. Measured on a laptop without network: an order of magnitude. **US1 is met for alerted payments.**

![Latency](figures/latency.png)

*Figure 37. Scoring latency per payment.*

---

## 13. Monitoring: drift and performance

Labels arrive weeks after a payment, so monitoring watches three layers, from fastest to slowest: input drift and output drift (no label), then performance with lagged labels (`src/fincrime/serving/monitoring.py`).

Drift is measured with the **population stability index** (PSI): the reference sample (training) is cut into ten equal-size bins and `PSI = Σ (a − e) ln(a/e)` over the bins, with `e` and `a` the reference and current shares. I added a bin for missing values (in this data, a column becoming less often empty is itself a drift) and one bin per category for categorical columns. The thresholds 0.1 and 0.25 are an industry rule of thumb from credit scoring [25, 31], not statistical laws; the PSI also depends on binning and sample size.

**Findings (test month, as if in production)**:
- 385 columns stable, 4 moderate, **18 major**. All 18 have the same cause: they are **far less often missing** (M7–M9: 66.8 % missing in train, 38.9 % in test; D11 and V1–V11: 54.3 % → 28.7 %). This is a change in how the data are filled (a feed change), not in customer behaviour: exactly the kind of incident monitoring must catch, and a question for the data provider.
- The model barely uses these columns (gain rank 35 for D11, 118 to 393 for the others): the weekly PSI of probabilities stays below 0.01, review and block shares stay stable, and the weekly PR-AUC stays between 0.47 and 0.57.
- The fraud rate rises over the month (2.85 % → 4.18 %) and the mean predicted probability follows (3.3 % → 4.0 %) without any label: a sign of calibration.

![Drift](figures/drift.png)

*Figure 38. Input drift (left) and output drift and performance by week (right).*

In production, these become a daily unlabelled report with alert thresholds, a monthly labelled report, and decision rules written in advance (e.g. PSI of probabilities above 0.1 or monthly PR-AUC below a bound → recalibrate; major drift of an important column → investigate, then retrain and register a new version through the same validation).

---

## 14. Model assumptions: verified, measured, or deliberately not tested

| Assumption | Status | Evidence or reason |
|---|---|---|
| Logistic: log-odds linear in the inputs | made plausible by transformations (signed log, circular hour); violated for interactions, hence the boosting gain | §5, §7.5 |
| Logistic: independent observations | **false** (several payments per customer); only standard errors would suffer, and none are used: all intervals come from the customer bootstrap | §3.4 |
| Normality of residuals | **not an assumption** of logistic regression (it concerns inference in least squares) | – |
| Stationarity between periods | partly tested: expanding-window CV, weekly results, drift monitoring | §7.5, §13 |
| Labels are correct | **false**: contamination, undetected frauds; measured (segments, set C, buffer sensitivity), not corrected | §4.1, §7.4 |
| Trees: no distributional assumption | – | – |
| Scores are probabilities | tested; false for raw scores, corrected by Platt, residual over-confidence at the top | §9 |
| Fraud is poorly reconstructed by an autoencoder | **tested and false** on this data | §8 |
| uid identifies customers | approximate; checked by e-mail consistency (69 %) and stronger contamination on complete uids | §2.4 |
| D9 = hour, D1 = days since card start | D9 confirmed; D1 not uniquely confirmed | §6.3 |
| Behaviour features use only the past | tested (prefix invariance, label shuffling, order invariance) | §15.3 |
| Unit costs | not knowable from the data; sensitivity analysis and a business tolerance instead | §10 |

**Deliberately not done, and why**: hyperparameter tuning beyond the number of trees (marginal expected gain, more optimism on the single validation month; §7.2); re-tuning the "new card" rule (it was seen failing on test; §5.1); several uid definitions (time; listed as further work); retraining on train + validation before deployment (validation was still needed for calibration and thresholds); isotonic calibration on more data (it did not win on validation).

---

## 15. Software engineering

### 15.1 Repository layout

```
financial-crime-ml/
├── configs/                 split.yaml (frozen split), costs.yaml (assumed costs and tolerance), paths.yaml, rules.yaml
├── src/fincrime/
│   ├── common/              config, report (TextReport), split (TemporalSplit), metrics, stats (cluster bootstrap), drift
│   ├── fraud/               data, baselines, features, models, autoencoder, evaluation, calibration, decision, explain
│   ├── serving/             scorer, mlflow_model, api, monitoring, simulator
│   ├── aml/, agent/         project 2B (anti-money laundering, investigation agent), in progress
├── scripts/                 p2a_01 … p2a_08: one script per step, each writing reports/<script>.txt
├── tests/                   64 test functions (72 cases with parametrisation)
├── docs/                    decisions.md (25 dated decisions), data_card.md, assumptions.md, validation_report.md, paper/
├── reports/                 one plain-text report per script (versioned)
├── Dockerfile, .dockerignore
├── pyproject.toml, uv.lock  dependencies and tool settings (ruff, mypy, pytest)
└── .github/workflows/ci.yml, .pre-commit-config.yaml
```

Principles: reusable logic in `src/` with tests, thin numbered scripts that orchestrate and write a report; nothing important hard-coded (split, costs, tolerance and paths in YAML); data never versioned.

### 15.2 Libraries and their role

| Library | Role in the project | Version |
|---|---|---|
| Python | language | 3.12 in the Docker image; ≥ 3.11 required |
| pandas, NumPy | tables, vectorised computations (`searchsorted`, `bincount`, cumulative sums) | pandas 3.x (its string semantics revealed the prototype bug) |
| pyarrow | Parquet files | pinned in `uv.lock` |
| scikit-learn | logistic pipeline (`ColumnTransformer`, `OneHotEncoder`, `StandardScaler`), metrics, isotonic and Platt calibration | ≥ 1.5 |
| LightGBM | gradient boosting, native TreeSHAP | 4.7.0 |
| PyTorch | autoencoder | optional extra `deep` |
| SciPy | rank correlations, hierarchical clustering | ≥ 1.13 |
| matplotlib | all figures | – |
| MLflow | tracking and model registry | 3.18.0 |
| FastAPI, Pydantic, uvicorn, httpx | API, validation, web server, test client | optional extra `serving` |
| PyYAML | configuration files | ≥ 6 |
| uv | environments and lock file | – |
| ruff, mypy, pytest, pre-commit | style, types, tests, hooks | optional extra `dev` |

Exact versions of every package are in `uv.lock`.

### 15.3 Tests

The tests check properties, not only that code runs:

- **No look-ahead**: computing behaviour features on the first *k* payments gives the same values as on the full table (adding future payments never changes the past); shuffling the labels or the row order changes nothing; a vectorised implementation equals a brute-force loop.
- **Fit on train only**: rule thresholds and logistic medians do not move when test rows change; customer segments depend only on train keys and labels.
- **Split integrity**: blocks do not overlap and respect the buffer; inclusive bounds.
- **Data**: the contract rejects bad labels; the join keeps every transaction and rejects duplicates and orphans; numeric families are `float32` but the amount stays `float64`; the uid is stable over time for the same card, and missing key parts become `"NA"` and are flagged (the prototype bug cannot come back).
- **Metrics by hand**: recall and precision at an alert rate recomputed on toy examples; bootstrap intervals contain the point estimate.
- **Calibration and decisions**: calibrators keep the order; without a capacity limit each payment gets the cheapest action; daily capacity is never exceeded; the block threshold falls with the amount; the floor respects the tolerance.
- **Explanations**: TreeSHAP values add up to the raw score (real LightGBM); groups sum before taking absolute values.
- **Serving**: the scorer gives identical results after save and reload; the numeric fast path equals LightGBM's pandas path; reasons only for alerts; the rolling threshold uses only past days; PSI reacts to shifts, missingness and category changes; the API answers `/health` and `/score` and rejects an empty request with 422.

Example (no look-ahead):

```python
@pytest.mark.parametrize("k", [1, 120, 399])
def test_prefix_invariance_no_look_ahead(k):
    df = make_history()                              # synthetic payments, sorted by time
    full = build_behaviour_features(df)              # computed with all payments
    head = build_behaviour_features(df.iloc[:k])     # computed with the first k payments only
    pd.testing.assert_frame_equal(head, full.iloc[:k])  # adding future payments never changes the past
```

### 15.4 Continuous integration and Git

Every push runs GitHub Actions: `uv sync`, `ruff check`, `mypy src`, `pytest`. Pre-commit hooks run ruff and block private keys and large files. The CI once failed on a linting error in an exploration notebook, which led to excluding `notebooks/` from linting and fixing a stale type-checking directive. One commit per step; MLflow records the commit hash of each run, linking a registered model to the exact code. Data, the MLflow database and secrets are git-ignored; a `.env.example` documents the expected variables without values.

### 15.5 Reports and the decisions log

Each script writes a deterministic plain-text report (`reports/`), so every number in this paper can be traced to a line of a report. `docs/decisions.md` records each decision with its date, the reason, and the alternatives rejected (25 entries for project 2A).

---

## 16. Limitations

- **Data**: public, anonymised and masked; most column meanings are inferred; amounts and costs are not the bank's; six months only, with December seen once and only in training.
- **Labels**: contaminated by the labelling rule and incomplete (undetected fraud); measured, not corrected; the results by segment are the honest reading.
- **Customer identity**: reconstructed (uid), approximate; every per-customer analysis inherits its errors.
- **Costs**: assumed; the policy depends strongly on the false-block cost, hence the tolerance; review assumed perfect and immediate; no customer friction for reviews; no fraud adaptation to the policy.
- **Single validation month**: many choices rest on it (trees, calibrator, floor, review threshold); the floor overshot its tolerance on test (0.136 % vs 0.1 %).
- **Self-validation**: one person built and validated; mitigated by criteria fixed in advance, a single test measurement and logged decisions, but not a substitute for independent validation.
- **Serving**: measured on a laptop; the counter-based review rule stops reviews when the daily quota fills early; the image is heavy.

## 17. Conclusion and further work

The project answers its question positively, with explicit caveats. Gradient boosting beats both a strong logistic regression and transparent rules out of time, with a demonstrated, stable gain, and without relying on customer memorisation, which I measured and excluded. Probabilities are calibrated well enough to support cost-based decisions, which change the order of magnitude of the business result (−140 k\$ a month against reviewing the most likely frauds), while exposing that the policy hinges on an uncertain assumption, now replaced by a stated tolerance. Explanations are exact and readable once correlated columns are grouped. The decision chain is served as a single, versioned, containerised object, fast enough for real time, and monitored in a way that already caught a real change in the data. Two negative results (behaviour features over Vesta's columns, anomaly scores) are reported as findings.

The main lessons are methodological: understand how labels are produced before trusting a score; decide in advance how a choice will be made; keep one untouched measurement; and simulate operation (one payment at a time, a daily capacity) to find the problems that offline metrics hide.

**Further work**: retrain on train + validation before deployment, keeping the last weeks to recalibrate; calibrate and choose thresholds on several rolling months; a small hyperparameter grid; alternative customer keys (D2 instead of D1, e-mail fallback); a serving-only Docker image; a review counter per time slot; a monitoring dashboard in the bank's tools; and a model of transaction sequences per card.

---

## 18. References

[1] Vesta Corporation and IEEE Computational Intelligence Society. *IEEE-CIS Fraud Detection*, Kaggle competition, 2019; official data description: https://www.kaggle.com/c/ieee-fraud-detection/discussion/101203
[2] C. Deotte et al. *1st place solution*, IEEE-CIS Fraud Detection, Kaggle, 2019 (customer key from card1, addr1 and D1; D9 as hour of day).
[3] G. Ke et al. LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
[4] T. Chen, C. Guestrin. XGBoost: A scalable tree boosting system. *KDD*, 2016.
[5] L. Prokhorenkova et al. CatBoost: unbiased boosting with categorical features. *NeurIPS*, 2018.
[6] L. Breiman. Random forests. *Machine Learning* 45, 2001.
[7] J. H. Friedman. Greedy function approximation: a gradient boosting machine. *Annals of Statistics* 29(5), 2001.
[8] L. Grinsztajn, E. Oyallon, G. Varoquaux. Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS Datasets and Benchmarks*, 2022.
[9] T. Saito, M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 2015.
[10] J. Davis, M. Goadrich. The relationship between precision-recall and ROC curves. *ICML*, 2006.
[11] A. C. Cameron, J. B. Gelbach, D. L. Miller. Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics* 90(3), 2008.
[12] J. Platt. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 1999.
[13] B. Zadrozny, C. Elkan. Transforming classifier scores into accurate multiclass probability estimates. *KDD*, 2002.
[14] A. Niculescu-Mizil, R. Caruana. Predicting good probabilities with supervised learning. *ICML*, 2005.
[15] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On calibration of modern neural networks. *ICML*, 2017.
[16] C. Elkan. The foundations of cost-sensitive learning. *IJCAI*, 2001.
[17] S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *NeurIPS*, 2017; S. M. Lundberg et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2, 2020.
[18] L. S. Shapley. A value for n-person games. *Contributions to the Theory of Games II*, 1953.
[19] P. Baldi, K. Hornik. Neural networks and principal component analysis: learning from examples without local minima. *Neural Networks* 2, 1989.
[20] F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation forest. *ICDM*, 2008.
[21] D. P. Kingma, J. Ba. Adam: a method for stochastic optimization. *ICLR*, 2015.
[22] S. Kaufman, S. Rosset, C. Perlich, O. Stitelman. Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD* 6(4), 2012.
[23] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi. Credit card fraud detection: a realistic modeling and a novel learning strategy. *IEEE TNNLS* 29(8), 2018.
[24] D. Sculley et al. Hidden technical debt in machine learning systems. *NeurIPS*, 2015.
[25] B. Yurdakul, J. Naranjo. Statistical properties of the population stability index. *Journal of Risk Model Validation*, 2020.
[26] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. A survey on concept drift adaptation. *ACM Computing Surveys* 46(4), 2014.
[27] Board of Governors of the Federal Reserve System. *SR 11-7: Supervisory Guidance on Model Risk Management*, 2011.
[28] Prudential Regulation Authority. *SS1/23: Model risk management principles for banks*, 2023.
[29] D. R. Roberts et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 40, 2017.
[30] M. Zaharia et al. Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin* 41(4), 2018.
[31] N. Siddiqi. *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley, 2006.

Software documentation: FastAPI (https://fastapi.tiangolo.com), Pydantic (https://docs.pydantic.dev), MLflow 3 (https://mlflow.org/docs/latest), Docker (https://docs.docker.com), LightGBM (https://lightgbm.readthedocs.io).

---

## Appendix A: how to reproduce

The raw data are not redistributed (Kaggle competition rules); download `train_transaction.csv` and `train_identity.csv` into `data/raw/ieee/`.

```bash
uv sync --extra dev --extra serving        # add --extra deep for the autoencoder
uv run pytest -q
uv run python scripts/p2a_01_prepare_data.py
uv run python scripts/p2a_02_baselines.py
uv run python scripts/p2a_03_behaviour.py
uv run python scripts/p2a_04_lightgbm.py
uv run python scripts/p2a_04b_autoencoder.py
uv run python scripts/p2a_04c_robustness.py
uv run python scripts/p2a_04d_autoencoder_topk.py
uv run python scripts/p2a_05_calibration_decision_shap.py
uv run python scripts/p2a_08_serve_and_monitor.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db      # http://localhost:5000
uv run uvicorn fincrime.serving.api:app --port 8000           # http://localhost:8000/docs
docker build -t fraud-scorer . && docker run --rm -p 8000:8000 fraud-scorer
```

Each script writes `reports/<script>.txt`; the numbers in this paper come from those reports.

## Appendix B: glossary

- **Chargeback**: a payment disputed by the cardholder and reversed; the source of fraud labels, known weeks after the payment.
- **PR-AUC (average precision)**: area under the precision–recall curve; equals the fraud rate for a random score.
- **Customer-cluster bootstrap**: resampling customers, not payments, to obtain intervals that respect within-customer dependence.
- **Calibration**: agreement between predicted probabilities and observed frequencies; **ECE**: average gap between them over score bins.
- **Platt scaling / isotonic regression**: two ways to map raw scores to calibrated probabilities.
- **SHAP / TreeSHAP**: additive per-column contributions to one prediction, exact for trees.
- **PSI**: population stability index, a measure of distribution shift between two samples.
- **Training/serving skew**: differences between the data preparation at training and in production.
- **MLflow registry alias**: a movable label (`champion`) pointing to the model version in service.
