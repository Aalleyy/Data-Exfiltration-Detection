---
tags: [evaluation, metrics]
aliases: [evaluation-metrics, roc-auc, pr-auc, triage-threshold]
---

# 📏 Evaluation Metrics & Methodology

## Overview

Evaluating anomaly detection models in cybersecurity requires specialized statistical metrics. Standard classification accuracy is actively misleading when analyzing datasets like CERT r6.2, where benign sessions outnumber malicious exfiltration attempts by **9,500 to 1**.

This document defines the core evaluation metrics implemented in `src/evaluation/evaluator.py`.

## 1. Receiver Operating Characteristic (ROC-AUC)

The **ROC Curve** plots the True Positive Rate (Sensitivity) against the False Positive Rate (1 - Specificity) across all possible numerical decision thresholds:

$$\text{TPR} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$

The Area Under the Curve (**ROC-AUC**) measures the probability that a randomly chosen exfiltration session receives a higher anomaly score than a randomly chosen benign session.
- **`1.0000`** = Perfect discrimination
- **`0.5000`** = Random guessing baseline

## 2. Precision-Recall Area Under Curve (PR-AUC / AP)

In highly imbalanced SOC environments, **PR-AUC (Average Precision)** is the gold standard metric. It focuses exclusively on the minority threat class, measuring the trade-off between Precision and Recall across all thresholds:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

$$\text{AP} = \sum_n (\text{Recall}_n - \text{Recall}_{n-1}) \text{Precision}_n$$

> [!IMPORTANT]
> **Why PR-AUC is Critical**
> A model can achieve an ROC-AUC > `0.95` simply by correctly identifying tens of thousands of easy benign sessions (inflating True Negatives). However, if it generates massive false positive volumes among high-scoring sessions, Precision collapses. PR-AUC punishes false alarms severely, reflecting true operational burden on human analysts. The random baseline for PR-AUC is equal to the base rate of positives ($\approx 0.0001$).

## 3. Operational P80 Triage Threshold

In real-world Security Operations Centers (SOCs), analysts cannot manually investigate every event. Organizations define an **operational triage budget** — typically reviewing the top 5%, 10%, or 20% most anomalous sessions daily.

Our pipeline evaluates all agents at the **P80 Triage Threshold** (80th percentile of anomaly scores):

$$\theta_{\text{triage}} = \text{Percentile}(\text{Scores}, 80)$$

Sessions scoring above $\theta_{\text{triage}}$ (the top 20% most anomalous) are flagged for human review (`Predicted = 1`). Sessions below are dismissed automatically (`Predicted = 0`).

### Evaluating Triage Viability
At this cutoff, we measure:
- **Triage Recall:** What percentage of actual exfiltration attacks fall within the top 20% investigation queue? (Our system achieves **`93.75%`**).
- **Analyst Workload:** How many total sessions must analysts review? (`30,662` sessions out of `153,307`).

---

**See also:** [[Evaluation Results]], [[Evaluation Pipeline]], [[Agent 4 — Orchestrator]]
