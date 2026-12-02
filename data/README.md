# Data (never versioned)

Set up the Kaggle CLI once: `uv tool install kaggle` (or `pip install kaggle`), API token in `~/.kaggle/kaggle.json`.
Download only the files the project uses (the full IBM dataset includes files of up to 180 million rows).

```bash
# 2b — IBM AML, HI-Small only
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Trans.csv    -p data/raw/ibm_aml
kaggle datasets download -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml -f HI-Small_Patterns.txt -p data/raw/ibm_aml
# also the HI-Small accounts file if listed on the dataset page (check its exact name in the "Data" tab)

# 2a — IEEE-CIS: join the competition and accept its rules on Kaggle first; training files only
kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/raw/ieee
kaggle competitions download -c ieee-fraud-detection -f train_identity.csv    -p data/raw/ieee

# optional — Elliptic (GNN benchmark), or let PyTorch Geometric download it
kaggle datasets download -d ellipticco/elliptic-data-set -p data/raw/elliptic

# 2b agent RAG — 3 to 5 FATF typology reports (PDF), downloaded by hand from fatf-gafi.org into data/raw/fatf/
```

Record in `docs/data_card.md`: download date, file names, row counts and SHA-256 of each file.

## First checks (before any modelling)

- IBM HI-Small: actual date range (sources disagree: 10 vs 18 days), share of self-transactions (Reinvestment),
  number of accounts depending on the key (account alone vs bank + account), currencies (Amount Paid vs Amount Received),
  laundering rate (~0.10 %), patterns file format.
- IEEE-CIS: 590,540 rows in train_transaction, ~1 in 4 with identity data; TransactionDT in seconds (day = DT // 86400),
  real time span, D columns drifting with time, memory after dtype reduction.
