---
tags: [data, preprocessing]
aliases: [data-preprocessing, preprocessing, log1p, scaling, split]
---

# 🧹 Data Preprocessing & Splitting

## Overview

After raw event logs are aggregated into 31-dimensional user-day vectors, they undergo rigorous statistical stabilization, scaling, and chronological partitioning (`src/data/dataset.py`).

## 1. Strictly Chronological Partitioning

To simulate real-world operational deployment and prevent temporal data leakage, data is partitioned **strictly by calendar date** rather than random shuffling:

```
2010-01-01                   2010-12-31 | 2011-01-01      2011-03-31 | 2011-04-01             End
├───────────────────────────────────────┼────────────────────────────┼──────────────────────────┤
│             TRAIN SET                 │        VALIDATION SET      │         TEST SET         │
│     Baseline Manifold & Models        │       Hyperparameters      │   Operational Evaluation │
└───────────────────────────────────────┴────────────────────────────┴──────────────────────────┘
```

| Partition | Date Window | Purpose |
|---|---|---|
| **Train** | `≤ 2010-12-31` | Fitting unsupervised models ([[Agent 1 — CAE]], [[Agent 3 — Temporal]], [[Agent 4 — Orchestrator]]) |
| **Validation** | `2011-01-01` to `2011-03-31` (Q1 2011) | Tuning detection thresholds and hyperparameters |
| **Test** | `> 2011-03-31` (Q2+ 2011) | Final out-of-sample operational evaluation (`153,307` sessions) |

## 2. Count Stabilization via `log1p`

Raw behavioral event counts (e.g., file opens, HTTP requests) exhibit extreme right-skewed power-law distributions. To stabilize variance and prevent heavy-tailed outliers from distorting neural network gradients and distance metrics, a logarithmic transformation is applied:

$$X_{\text{log}} = \log(1 + \max(0, X))$$

This compresses large activity spikes while preserving zero counts (`log(1 + 0) = 0`).

## 3. Standard Scaling (Train-Only Fit)

To ensure all features contribute equitably to geometric distance calculations (such as in [[Agent 1 — CAE|CAE reconstruction error]] or [[Agent 4 — Orchestrator|Isolation Forest partitioning]]), features are standardized to zero mean and unit variance:

$$X_{\text{scaled}} = \frac{X_{\text{log}} - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

> [!CAUTION]
> **Strict Leakage Prevention**
> The `StandardScaler` is fitted **strictly on the Train partition** (`X_train_log`). The Validation and Test partitions are transformed using the saved training parameters (`μ_train` and `σ_train`). The fitted scaler is serialized to `models/scaler.pkl`.

## 4. Dataset Packaging

The finalized tensors, metadata arrays, and user ID mappings are bundled into optimized binary archives for rapid loading during model training and evaluation:

| Artifact | Path | Contents |
|---|---|---|
| **Packaged Datasets** | `data/processed/datasets.pkl` | Dictionary containing scaled features, labels, user IDs, and dates for Train, Val, and Test splits |
| **User Mapping** | `data/processed/user_mapping.pkl` | Dictionary mapping alphanumeric user strings (`CDE1846`) to integer indices |
| **Fitted Scaler** | `models/scaler.pkl` | Serialized `sklearn.preprocessing.StandardScaler` instance |
| **Interim CSV** | `data/processed/data_exfiltration_content_dataset_updated.csv` | Full unscaled dataframe with ground truth labels |

---

**See also:** [[Dataset Overview]], [[Feature Engineering]], [[Training Pipeline]]
