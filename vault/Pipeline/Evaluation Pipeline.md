---
tags: [pipeline, evaluation]
aliases: [evaluation-pipeline, two-pass-evaluation, stage-3]
---

# 🎯 Evaluation & Fusion Pipeline

## Overview

Stage 3 (`scripts/03_evaluate.py`) benchmarks the complete multi-agent system on the out-of-sample Test partition (`> 2011-03-31`, containing `153,307` user-day sessions). 

This stage implements our core architectural innovation: **Two-Pass Evaluation with an [[Feedback Loop|Unsupervised Consensus Feedback Loop]]**.

## The Two-Pass Evaluation Protocol

```
                     [Load Test Dataset & Trained Models]
                                      │
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ PASS 1: Independent Anomaly Scoring                                       │
│   - Agent 1 computes reconstruction error → writes scores & flags         │
│   - Agent 2 computes semantic contrast → writes scores & flags            │
│   - Agent 3 computes Z-score drift → writes scores                        │
│   - Agent 4 computes initial ensemble risk score                          │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ CONSENSUS FEEDBACK GENERATION                                             │
│   - Agent 4 inspects blackboard agreement between Agent 1 and Agent 2     │
│   - Writes dynamic calibration adjustments back to blackboard:            │
│       * feedback[agent1/sigma_adj] = -0.15 (relax threshold if consensus) │
│       * feedback[agent2/boost_adj] = +0.25 (boost NLP if consensus)       │
│       * feedback[agent3/scale]     = 0.85  (dampen temporal noise)        │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ PASS 2: Feedback-Calibrated Anomaly Scoring                               │
│   - Agent 1 re-predicts with adjusted sigma threshold                     │
│   - Agent 2 re-predicts with consensus-boosted sensitivity                │
│   - Agent 3 re-predicts with dampened noise scale                         │
│   - Agent 4 computes FINAL FUSED ENSEMBLE RISK SCORE                      │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │
                                      ▼
                [Extract Metrics, Generate Reports & Curves]
```

## Step-by-Step Breakdown

### 1. Model Loading
Loads serialized weights and baselines from disk:
- `models/agent1_cae_v10ds.pth`
- `models/agent2_nlp` (initializes MPNet scanner)
- `models/agent3_baselines_v10ds.pkl`
- `models/agent4_orchestrator_v10ds.pkl`

### 2. Pass 1: Independent Exploration
Agents evaluate the test sessions independently without prior knowledge of peer decisions. Results are posted to a freshly initialized [[Shared Blackboard]].

### 3. Consensus Feedback Generation
`agent4.generate_feedback(blackboard)` inspects the blackboard state:
- If Agent 1 and Agent 2 both flag a session (`high_consensus > 0`), it confirms a high-confidence threat cluster.
- Agent 4 writes feedback adjustments instructing Agent 1 to slightly relax its decision boundary (`-0.15σ`) and Agent 2 to boost its multiplier (`+0.25x`) to capture subtle exfiltration indicators surrounding the confirmed cluster.
- If temporal variance is excessively high relative to consensus flags, it dampens Agent 3's drift scale (`0.85x`) to suppress false alarms.

### 4. Pass 2: Calibrated Exploitation
All four agents re-execute prediction across the test set. Upstream agents read their custom feedback parameters from the blackboard, applying calibrated thresholds and sensitivity boosts. Agent 4 computes the final weighted rank ensemble score:

$$\text{Risk}_{\text{final}} = 0.45 \cdot R_{\text{NLP}} + 0.35 \cdot R_{\text{CAE}} + 0.20 \cdot R_{\text{Temporal}}$$

### 5. Automated Reporting & Visualizations
The evaluator (`src/evaluation/evaluator.py`) extracts predictions and generates publication-ready artifacts:
- **Metrics CSVs:** Saves ROC-AUC and PR-AUC scores to `models/evaluation/*_metrics.csv`.
- **ROC & PR Curves:** Plots high-resolution comparative curves (`roc_curves.png`, `pr_curves.png`) and copies them to the active system brain artifact folder.
- **Confusion Matrices & Reports:** Computes binary confusion matrices at the operational **P80 Triage Threshold** (top 20% highest risk sessions), saving visual heatmaps (`confusion_matrices.png`) and textual classification summaries (`classification_reports.txt`).

---

**See also:** [[Training Pipeline]], [[Feedback Loop]], [[Evaluation Results]], [[Evaluation Metrics]]
