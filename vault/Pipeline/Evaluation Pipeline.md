---
tags: [pipeline, evaluation]
aliases: [evaluation-pipeline, 03_evaluate, two-pass]
---

# 📊 Evaluation Pipeline

## Pipeline Stage

**Stage 3** of the [[Pipeline Overview|master pipeline]].

**Source:** `scripts/03_evaluate.py` → `evaluate_pipeline()`

## Two-Pass Architecture

This is the core innovation — the system evaluates the test set **twice**:

### Pass 1: Independent Scoring

```
Load all 4 agents from checkpoints
        │
        ▼
blackboard = SharedBlackboard()
        │
        ├──▶ Agent 1: predict(test_loader, blackboard)
        │        └── writes scores + high_flag
        │
        ├──▶ Agent 2: predict_with_blackboard(test_df, blackboard)
        │        ├── reads agent1/high_flag → applies boost
        │        └── writes scores + high_flag
        │
        ├──▶ Agent 3: predict_with_blackboard(test_df, blackboard)
        │        ├── reads agent1+2/high_flag → baseline shifting
        │        └── writes scores
        │
        └──▶ Agent 4: predict(blackboard)
                 └── reads all scores → fuses → writes risk scores
```

### Feedback Generation

```
Agent 4: generate_feedback(blackboard)
        │
        ├── Analyzes agreement between agent1 and agent2 flags
        ├── Writes feedback/agent1/sigma_multiplier_adj
        ├── Writes feedback/agent2/boost_adj
        └── Writes feedback/agent3/temporal_scale
```

### Pass 2: Feedback-Calibrated Scoring

Same sequence as Pass 1, but agents now read the feedback parameters:

- **Agent 1** adjusts its effective threshold by `sigma_adj * std(scores)`
- **Agent 2** adjusts its boost multiplier by `boost_adj`
- **Agent 3** scales its drift scores by `temporal_scale`
- **Agent 4** re-fuses all recalibrated scores

## Evaluation Metrics

After Pass 2, three evaluation functions are called:

### 1. `evaluate_predictions()` — Per-Agent Metrics

For each agent: computes ROC-AUC and PR-AUC, saves to `{agent_name}_metrics.csv`.

### 2. `plot_evaluation_curves()` — Comparative Plots

Generates publication-ready ROC and PR curve plots with all 4 agents overlaid:
- `models/evaluation/roc_curves.png`
- `models/evaluation/pr_curves.png`

### 3. `generate_confusion_matrices_and_reports()` — Confusion Matrices

- Generates confusion matrices at **P80 triage threshold** (80th percentile)
- Produces classification reports with precision/recall/F1
- Saves heatmap to `models/evaluation/confusion_matrices.png`
- Saves text report to `models/evaluation/classification_reports.txt`

## Blackboard Audit Trail

At the end, `blackboard.print_messages()` dumps the full diagnostic log showing all agent decisions, flag counts, and feedback parameters applied.

---

**See also:** [[Pipeline Overview]], [[Feedback Loop]], [[Evaluation Results]], [[Evaluation Metrics]]
