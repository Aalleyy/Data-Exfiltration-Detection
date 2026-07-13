---
tags: []
aliases: [terms, definitions, abbreviations]
---

# 📚 Glossary

## Models & Algorithms

| Term | Definition |
|---|---|
| **CAE** | Contractive Autoencoder — a variant of autoencoder that adds a Jacobian penalty to learn smooth, robust latent representations |
| **Isolation Forest** | Unsupervised anomaly detection algorithm that isolates observations by randomly partitioning features; anomalies require fewer partitions |
| **Zero-Shot Classification** | Classification without task-specific training data, using pre-trained model knowledge and semantic similarity |
| **Sentence Transformer** | Neural network that encodes text into fixed-dimensional vectors optimized for semantic similarity tasks |
| **all-mpnet-base-v2** | A SentenceTransformer model from Microsoft/HuggingFace, based on MPNet architecture, trained on 1B+ sentence pairs |

## Architecture Patterns

| Term | Definition |
|---|---|
| **Blackboard Pattern** | Architectural pattern where specialized modules (knowledge sources) cooperate by reading/writing to a shared data store |
| **Consensus Feedback** | Self-calibration mechanism where downstream agent (Agent 4) writes adjustment parameters for upstream agents based on agreement analysis |
| **Two-Pass Evaluation** | Evaluation strategy: Pass 1 generates independent scores and feedback; Pass 2 applies feedback-calibrated thresholds |
| **Rank Fusion** | Combining scores from multiple sources by converting them to percentile ranks and computing a weighted sum |

## Data & Features

| Term | Definition |
|---|---|
| **User-Day Session** | The fundamental unit of analysis — all activity by one user on one calendar day, aggregated into a feature vector |
| **CERT r6.2** | Synthetic insider threat dataset from Carnegie Mellon's CERT Division, release 6.2 |
| **After-Hours** | Activity occurring before 7:00 AM or after 7:00 PM on weekdays |
| **Removable Media** | USB drives or external storage devices (detected by drive letter D:\–Z:\) |
| **log1p** | Logarithmic transformation `log(1 + x)` used to stabilize count-based feature distributions |
| **StandardScaler** | Sklearn transformer that centers data to zero mean and unit variance |
| **Rolling Z-Score** | Per-user, per-feature Z-score computed over a rolling 30-day window to capture temporal deviations |

## Metrics

| Term | Definition |
|---|---|
| **ROC-AUC** | Area Under the Receiver Operating Characteristic curve — measures discrimination across all thresholds |
| **PR-AUC** | Area Under the Precision-Recall curve — more informative than ROC-AUC under extreme class imbalance |
| **P80 Threshold** | 80th percentile of score distribution, used as operational triage boundary |
| **Recall** | Fraction of actual positives that are correctly identified (TP / (TP + FN)) |
| **Precision** | Fraction of predicted positives that are actually positive (TP / (TP + FP)) |

## Agent-Specific Terms

| Term | Definition |
|---|---|
| **Reconstruction Error** | MSE between autoencoder input and output — higher error = more anomalous |
| **Dynamic Threshold** | Threshold computed as μ + Nσ on training set reconstruction errors |
| **Behavioral Normalization** | Signal-noise contrast: amplifies exfiltration indicators, suppresses routine activity volume |
| **Severity Weights** | Feature importance weights in Agent 3 — exfiltration indicators get 10–50× weight |
| **Baseline Shifting** | Using global population baseline instead of user-specific baseline for flagged sessions |
| **Boost Multiplier** | Multiplicative factor applied to Agent 2 scores for sessions also flagged by Agent 1 |
| **Anchor Text** | Predefined semantic description of a behavior category used for zero-shot contrastive similarity |

## Abbreviations

| Abbrev. | Full Form |
|---|---|
| CAE | Contractive Autoencoder |
| NLP | Natural Language Processing |
| IF | Isolation Forest |
| FPR | False Positive Rate |
| TPR | True Positive Rate |
| AP | Average Precision |
| MSE | Mean Squared Error |
| AMP | Automatic Mixed Precision |

---

**See also:** [[Home]]
