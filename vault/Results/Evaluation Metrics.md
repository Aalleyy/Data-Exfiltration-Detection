---
tags: [evaluation]
aliases: [metrics, roc-auc, pr-auc, precision, recall, f1]
---

# 📐 Evaluation Metrics

## Primary Metrics

### ROC-AUC (Receiver Operating Characteristic — Area Under Curve)

Measures discrimination ability across **all possible thresholds**. Plots True Positive Rate vs. False Positive Rate.

- **1.0** = Perfect separation
- **0.5** = Random guessing
- **Strength:** Threshold-independent, good for overall model comparison
- **Weakness:** Can be misleadingly optimistic under extreme class imbalance

### PR-AUC / Average Precision (Precision-Recall — Area Under Curve)

Measures precision-recall tradeoff across all thresholds.

- **1.0** = Perfect precision and recall
- **Baseline** = class prevalence (~0.0001 for this dataset)
- **Strength:** More informative than ROC-AUC under extreme imbalance
- **Preferred metric for this project** due to ~1:4000 class ratio

## Threshold-Specific Metrics

### Precision (Positive Predictive Value)

$$\text{Precision} = \frac{TP}{TP + FP}$$

*"Of all sessions flagged as threats, how many actually are?"*

### Recall (Sensitivity / True Positive Rate)

$$\text{Recall} = \frac{TP}{TP + FN}$$

*"Of all actual threats, how many did we catch?"*

> [!TIP]
> **For insider threat detection, recall is more important than precision.** Missing a real data exfiltration event (FN) is far more costly than generating extra alerts for analyst review (FP).

### F1-Score

$$F_1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Harmonic mean of precision and recall. Can be misleading when classes are highly imbalanced — the system uses it but doesn't optimize for it.

## Operational Threshold: P80

The system uses the **80th percentile** of the score distribution as the operational triage threshold:

```python
threshold = np.percentile(scores, 80.0)
predictions = (scores >= threshold).astype(int)
```

This means exactly 20% of all sessions are flagged, regardless of the score distribution. This is a deliberate choice for a **triage workflow** where flagged sessions are reviewed by human analysts.

## Confusion Matrix Terms

```
                 Predicted Positive    Predicted Negative
Actual Positive       TP                    FN
Actual Negative       FP                    TN
```

| Term | Insider Threat Interpretation |
|---|---|
| **TP** | Correctly identified malicious session |
| **FP** | Benign session incorrectly flagged (false alarm) |
| **FN** | Missed malicious session (most dangerous) |
| **TN** | Correctly cleared benign session |

---

**See also:** [[Evaluation Results]], [[Evaluation Pipeline]]
