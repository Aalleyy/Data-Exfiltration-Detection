---
tags: [data]
aliases: [labels, ground-truth, is_insider, threat-campaigns, CDE1846]
---

# 🏷️ Labeling Strategy

## Overview

Ground truth labels are assigned by matching each user-day session against known insider threat campaign windows from the CERT r6.2 answer key.

**Source:** `src/data/labeler.py` → `assign_ground_truth_labels()`

## Label Assignment

For each session `(user, cal_date)`:

```python
if user in threat_windows:
    start, end = threat_windows[user]
    if start <= cal_date <= end:
        is_insider = 1.0  # Malicious
    else:
        is_insider = 0.0  # Benign (even for known insiders outside their campaign window)
else:
    is_insider = 0.0      # Benign
```

## Binary Label

| `is_insider` | Meaning |
|---|---|
| `0.0` | Benign session (normal activity OR insider outside campaign window) |
| `1.0` | Malicious session (insider within active campaign window) |

## CDE1846 Date Corruption Fix

> [!WARNING]
> **Known Data Issue:** The original `insiders.csv` contains corrupted date values for user `CDE1846`. The system applies a hardcoded override.

```python
if user == 'CDE1846':
    start_dt = pd.to_datetime("2011-02-21")
    end_dt   = pd.to_datetime("2011-04-25")
```

This override is logged to console: `"Applying CDE1846 date corruption override -> [2011-02-21, 2011-04-25]"`

## Class Imbalance

The resulting labels exhibit **extreme class imbalance**:

| Class | Count (approx.) | Ratio |
|---|---|---|
| Benign | ~300,000+ | ~99.97% |
| Malicious | ~80 | ~0.03% |

This ~1:4000 ratio is realistic for insider threat detection and is why the system uses:
- **Unsupervised anomaly detection** rather than supervised classification
- **PR-AUC** as the primary metric (more informative than ROC-AUC under extreme imbalance)
- **P80 triage thresholds** for operational deployment rather than optimizing for accuracy

## Answer Key Filtering

The `insiders.csv` file may contain entries for multiple CERT dataset versions. The system filters strictly for version `6.2`:

```python
r62_insiders = insiders_df[insiders_df['dataset'] == '6.2']
```

---

**See also:** [[Dataset Overview]], [[Data Preprocessing]], [[Evaluation Metrics]]
