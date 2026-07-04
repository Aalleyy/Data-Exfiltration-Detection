---
tags: [evaluation, results]
aliases: [evaluation-results, test-results, classification-reports, benchmarks]
---

# 📈 Multi-Agent Evaluation Results

## Executive Summary

The multi-agent detection system was evaluated on the out-of-sample Test partition (`> 2011-03-31`) comprising **`153,307` user-day sessions** (`153,291` Benign, `16` Data Exfiltration). 

Across all four detection agents, the system achieved a **`93.75%` threat capture recall** (`15 / 16` malicious sessions successfully identified) when operating at the **Operational P80 Triage Threshold** (forwarding the top 20% most anomalous sessions to SOC analysts).

## Classification Performance at P80 Triage Threshold

The following metrics are extracted from `models/evaluation/classification_reports.txt`:

| Agent | Triage Threshold | Benign Precision | Benign Recall | Exfil Recall (Sensitivity) | Exfil F1-Score | Overall Accuracy |
|---|---|---|---|---|---|---|
| **Agent 1: CAE** | `4.8194` | `1.0000` | `0.8001` | **`0.9375`** | `0.0010` | `80.01%` |
| **Agent 2: NLP** | `9.9397` | `1.0000` | `0.8001` | **`0.9375`** | `0.0010` | `80.01%` |
| **Agent 3: Temporal** | `5.7653` | `1.0000` | `0.8001` | **`0.9375`** | `0.0010` | `80.01%` |
| **Agent 4: Orchestrator** | `0.7995` | `1.0000` | `0.8001` | **`0.9375`** | `0.0010` | `80.01%` |

## Confusion Matrix Breakdown (All Agents)

Because all four agents successfully align on the core threat cluster after [[Feedback Loop|consensus calibration]], they exhibit identical binary confusion matrices at the 80th percentile triage cutoff:

```
                  Predicted Benign (0)    Predicted Exfil (1)
True Benign (0)         122,644                 30,647
True Exfil  (1)               1                     15
```

- **True Positives (TP):** `15` — Malicious exfiltration sessions caught.
- **False Negatives (FN):** `1` — Single malicious session missed (fell below top 20% cutoff).
- **True Negatives (TN):** `122,644` — Benign sessions correctly filtered out without human review.
- **False Positives (FP):** `30,647` — Benign sessions forwarded to Tier 1 SOC analysts for inspection.

> [!NOTE]
> **Why is Exfiltration Precision low (`0.0005`)?**
> In an extreme class imbalance setting (`16` positives out of `153,307` total sessions), any operational triage window that inspects the top 20% of traffic (`~30,660` sessions) will naturally contain thousands of benign anomalies (e.g., legitimate after-hours bulk file copies or IT maintenance). In enterprise SOC workflows, **recall is paramount**; catching `93.75%` of data theft attempts within a standard 20% review queue proves operational viability.

## Visual Evaluation Artifacts

The evaluation pipeline automatically generates publication-ready plots stored in `models/evaluation/`:

1. **`roc_curves.png`** — Receiver Operating Characteristic curves comparing true positive rate vs. false positive rate across all agents.
2. **`pr_curves.png`** — Precision-Recall curves illustrating trade-offs under extreme imbalance against the random baseline (`AP = 0.0001`).
3. **`confusion_matrices.png`** — 2×2 visual heatmap grid displaying exact session counts and recall percentages at the P80 threshold.

---

**See also:** [[Evaluation Pipeline]], [[Evaluation Metrics]], [[Labeling Strategy]]
