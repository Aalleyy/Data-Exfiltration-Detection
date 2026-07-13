---
tags: [evaluation]
aliases: [results, metrics-results, classification-reports, performance]
---

# 📈 Evaluation Results

## Test Set Performance

All metrics are computed on the **test partition** (sessions after 2011-03-31) using **P80 triage thresholds** (80th percentile of score distribution).

### Per-Agent Metrics at P80 Threshold

| Agent | Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Agent 1: CAE | 4.8194 | 0.0005 | **93.75%** | 0.0010 | 80.01% |
| Agent 2: NLP | 9.9397 | 0.0005 | **93.75%** | 0.0010 | 80.01% |
| Agent 3: Temporal | 5.7653 | 0.0005 | **93.75%** | 0.0010 | 80.01% |
| Agent 4: Orchestrator | 0.7995 | 0.0005 | **93.75%** | 0.0010 | 80.01% |

### Confusion Matrix (All Agents)

```
                  Predicted
                  Benign    Exfil
Actual Benign    122,644   30,647
       Exfil          1       15
```

- **True Positives:** 15 out of 16 malicious sessions detected
- **False Negatives:** 1 missed malicious session
- **False Positives:** 30,647 benign sessions flagged (at P80 threshold)
- **True Negatives:** 122,644 benign sessions correctly cleared

### Interpretation

> [!IMPORTANT]
> **The system achieves 93.75% recall** on the positive (exfiltration) class — only 1 out of 16 malicious sessions is missed.

The low precision (0.05%) is expected and acceptable for a **triage system** in an insider threat context:

1. **P80 threshold** flags the top 20% of all sessions — this is intentionally aggressive
2. The extreme class imbalance (~1:4000) means even perfect scoring would yield low precision at operational thresholds
3. In production, flagged sessions would go to a human analyst for review — **recall is paramount** to avoid missing real threats

### What the P80 Threshold Means

The 80th percentile threshold means: *"Flag the top 20% most suspicious sessions for analyst review."*

This is a **triage** threshold, not a hard classification boundary. In deployment:
- A higher percentile (e.g., P95) → fewer alerts, higher precision, some missed threats
- A lower percentile (e.g., P70) → more alerts, lower precision, fewer missed threats

## Evaluation Artifacts

| File | Description |
|---|---|
| `models/evaluation/roc_curves.png` | Comparative ROC curves for all 4 agents |
| `models/evaluation/pr_curves.png` | Comparative Precision-Recall curves |
| `models/evaluation/confusion_matrices.png` | 2×2 confusion matrix heatmaps |
| `models/evaluation/classification_reports.txt` | Full classification reports |
| `models/evaluation/Agent*_metrics.csv` | Per-agent ROC-AUC and PR-AUC values |

---

**See also:** [[Evaluation Pipeline]], [[Evaluation Metrics]], [[Labeling Strategy]]
