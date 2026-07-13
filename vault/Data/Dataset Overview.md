---
tags: [data]
aliases: [dataset, CERT, r6.2, cert-dataset, insider-threat-dataset]
---

# 📦 Dataset Overview

## CERT Insider Threat Dataset r6.2

The system is built on the **Carnegie Mellon CERT Insider Threat Dataset**, release 6.2. This synthetic but realistic dataset simulates enterprise user activity across ~4,000 employees over 18 months, with embedded insider threat campaigns.

## Raw Data Sources

The dataset comprises 5 CSV log files located in `DatasetsRaw/r6.2/`:

| File | Contents | Key Fields |
|---|---|---|
| `logon.csv` | Workstation logon/logoff events | `user`, `pc`, `date`, `activity` |
| `device.csv` | USB device connect/disconnect | `user`, `pc`, `date`, `activity` |
| `file.csv` | File access operations | `user`, `filename`, `date`, `activity` |
| `email.csv` | Email send events | `user`, `to`, `date`, `size`, `attachments` |
| `http.csv` | Web browsing activity | `user`, `url`, `date`, `content` |

### Ground Truth

Attack campaign windows are defined in `DatasetsRaw/r6.2/answers/insiders.csv`:

| Field | Description |
|---|---|
| `user` | Malicious user ID |
| `dataset` | Dataset version (filtered to `6.2`) |
| `start` | Campaign start date |
| `end` | Campaign end date |

> [!WARNING]
> **CDE1846 Date Corruption:** The original `insiders.csv` has corrupted dates for user `CDE1846`. The system applies a hard override: `[2011-02-21, 2011-04-25]`. See [[Labeling Strategy]] for details.

## Scale

| Metric | Approximate Value |
|---|---|
| Total users | ~4,000 |
| Observation period | ~18 months (2010–2011) |
| Malicious campaigns | 5 users |
| Total user-day sessions | ~300,000+ |
| Malicious sessions | ~80 (extreme class imbalance) |
| Class ratio | ~1:4000 (insider:benign) |

## Chronological Split

Data is split **strictly by calendar date** to prevent temporal leakage:

| Partition | Date Range | Purpose |
|---|---|---|
| **Train** | ≤ 2010-12-31 | Model fitting, baseline computation |
| **Validation** | 2011-01-01 to 2011-03-31 | Hyperparameter tuning (Q1 2011) |
| **Test** | > 2011-03-31 | Final evaluation (Q2+ 2011) |

> [!IMPORTANT]
> Most insider threat campaigns occur in 2011, making the test set the primary evaluation target. The chronological split ensures no future information leaks into training.

## Data Flow

```
DatasetsRaw/r6.2/*.csv
        │
        ▼ (01_preprocess.py)
Feature Engineering → Labeling → Chronological Split → StandardScaler
        │
        ▼
data/processed/data_exfiltration_content_dataset_updated.csv  (interim)
data/processed/datasets.pkl                                    (final)
data/processed/user_mapping.pkl                                (user ID map)
models/scaler.pkl                                              (fitted scaler)
```

---

**See also:** [[Feature Engineering]], [[Data Preprocessing]], [[Labeling Strategy]]
