# Data

This folder holds the dataset for the fraud-detection project. The data files
are never committed: `.gitignore` ignores
everything in `data/` except this README and a `.gitkeep`, as rule
`03-data-and-models` requires. This file records
where the data comes from and how to get it, so the repo can reproduce the work
without holding the file.

## Source

| Item | Detail |
| --- | --- |
| Dataset | Credit Card Fraud Detection, from the ULB Machine Learning Group |
| Distributed on | Kaggle: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> |
| File | `creditcard.csv` |
| Target column | `Class` (1 is fraud, 0 is legitimate) |
| Feature columns | `Time`, `Amount`, `V1` to `V28` |
| Status | Downloaded on 14 November 2026 and checked below |

## Figures checked on the file

The dataset's description quotes these figures. I checked each on the downloaded
file on 14 November 2026 with
`load_raw` in `src/data_pipeline.py`.

| Property | Quoted value | Measured on the file |
| --- | --- | --- |
| Transactions | 284,807 | 284,807 |
| Fraud cases | 492 | 492 |
| Legitimate cases | 284,315 | 284,315 |
| Fraud proportion | about 0.173% | 0.1727% |
| Time span | two days | 48.00 hours (`Time` runs 0 to 172,792 seconds) |

Also measured: no missing values; 1,081 exact duplicate rows (kept, because they
carry the same `Time` and so always
fall in one partition of the chronological split); `Amount` from 0 to 25,691.16
with a median of 22.0.

Chronological split with `chronological_split` (60% / 20% / 20% of rows in time
order, cutoffs on a timestamp):

| Partition | Rows | Fraud cases | Fraud rate | Last `Time` (s) |
| --- | ---: | ---: | ---: | ---: |
| Train | 170,888 | 360 | 0.2107% | 120,396 |
| Validation | 56,957 | 57 | 0.1001% | 145,247 |
| Test | 56,962 | 75 | 0.1317% | up to 172,792 |

The fraud rate differs across the partitions, which is expected on two days of
data and means the metrics will be noisy
(57 and 75 fraud cases). The dataset covers only two days, so a chronological
split cannot show long-term generalisation.

## Licence and terms

The dataset page shows the licence as "Database: Open Database, Contents:
Database Contents". I read the page on
14 November 2026. I did not open the full licence texts, so I do not claim more
than that label. The data stay in this
gitignored folder and are not redistributed; the report will cite the dataset
and the authors the page asks users to
cite (Dal Pozzolo, Caelen, Johnson and Bontempi, 2015, "Calibrating Probability
with Undersampling for Unbalanced
Classification", CIDM, IEEE).

## How to fetch

`fetch_dataset` in `src/data_pipeline.py` downloads the Kaggle dataset
`mlg-ulb/creditcardfraud` with `kagglehub`. It does nothing if
`creditcard.csv` is already here, so the raw file is never overwritten.

- The file is never edited, overwritten or re-saved (raw data is immutable).
- The Kaggle token stays in my own Kaggle settings, outside the repo, and is
  never printed or logged.
- The checksum below names the exact data version every result uses.

| Download date | File size (bytes) | SHA-256 | Source page read on |
| --- | ---: | --- | --- |
| 14 November 2026 | 150,828,752 | See the checksum below | 14 November 2026 |

SHA-256:

```text
76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89
```

## Layout inside this folder

The raw file stays as downloaded. Derived data, such as the chronological train,
validation and test splits, is written to a separate location and stays
reproducible from code.
