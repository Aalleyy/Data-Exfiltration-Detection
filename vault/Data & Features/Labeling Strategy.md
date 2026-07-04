---
tags: [data, labeling]
aliases: [ground-truth, labeling, cde1846, threat-labels]
---

# 🏷️ Ground Truth Labeling Strategy

## Overview

Because the detection models operate entirely unsupervised, ground truth labels are **never shown to the models during training**. They are assigned strictly during preprocessing (`src/data/labeler.py`) to enable downstream performance benchmarking, ROC-AUC calculation, and threshold triage verification.

## CERT r6.2 Attack Campaigns

The SEI CERT r6.2 release notes define specific malicious insider campaigns embedded within the synthetic logs. The labeling engine reads these campaign specifications from `DatasetsRaw/r6.2/answers/insiders.csv`.

Each record specifies:
- **`user`**: The alphanumeric identifier of the malicious actor (e.g., `CDE1846`, `ACM2278`)
- **`start`**: Timestamp when the exfiltration campaign begins
- **`end`**: Timestamp when the exfiltration campaign concludes
- **`dataset`**: Filtered strictly for release `6.2`

## Session-Level Label Assignment

For each user-day session `(u, d)` in our aggregated dataframe:

$$\text{label}(u, d) = \begin{cases} 1.0 & \text{if } u \in \text{Threats} \text{ and } \text{start}_u \le d \le \text{end}_u \\ 0.0 & \text{otherwise} \end{cases}$$

## 🛠️ Dynamic Interception: The CDE1846 Fix

During exploratory data analysis of the raw CERT r6.2 release, an upstream date corruption bug was identified in the SEI answer key regarding user **`CDE1846`**. The raw answer key specifies an inaccurate campaign window that fails to align with the actual exfiltration event spikes present in the underlying log files.

To ensure accurate evaluation against true malicious behavior, `src/data/labeler.py` implements a hardcoded, dynamic override:

```python
# Intercept and fix CDE1846 date corruption per specification
if user == 'CDE1846':
    print("  Applying CDE1846 date corruption override -> [2011-02-21, 2011-04-25]")
    start_dt = pd.to_datetime("2011-02-21")
    end_dt = pd.to_datetime("2011-04-25")
```

### Impact of Override
By correcting the campaign window to **`2011-02-21` through `2011-04-25`**, the ground truth labels correctly encompass:
- Mass after-hours file copying to removable media
- High-volume unauthorized external email transmissions
- Access to cloud storage and leak portals

## Final Label Statistics

In the operational Test Set partition (`> 2011-03-31`):
- **Total Sessions Evaluated:** `153,307`
- **Confirmed Malicious Exfiltration Sessions (`is_insider = 1.0`):** `16`
- **Benign Background Sessions (`is_insider = 0.0`):** `153,291`

---

**See also:** [[Dataset Overview]], [[Data Preprocessing]], [[Evaluation Results]]
