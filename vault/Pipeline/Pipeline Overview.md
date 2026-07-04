---
tags: [pipeline, architecture]
aliases: [pipeline-overview, execution-flow, run-pipeline]
---

# 🚀 Master Pipeline Overview

## Introduction

The project implements a streamlined, four-stage modular execution pipeline controlled by a single master script: `run_pipeline.py`. Each stage is decoupled and self-contained within the `scripts/` directory, communicating across stages via serialized disk artifacts and centralized configuration (`config/config.yaml`).

## End-to-End Execution Flow

```
┌───────────────────────────────────────────────────────────────────────┐
│                          run_pipeline.py                              │
└───┬───────────────────────────────┬───────────────────────────────┬───┘
    │                               │                               │
    ▼ Stage 1                       ▼ Stage 2                       ▼ Stage 3 & 4
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│  01_preprocess.py    │───►│  02_train_models.py  │───►│    03_evaluate.py    │
│                      │    │                      │    │    04_export.py      │
│  - Ingest raw logs   │    │  - Train Agent 1     │    │  - Two-Pass Eval     │
│  - Extract 31-D feats│    │  - Init Agent 2      │    │  - Feedback Loop     │
│  - Assign labels     │    │  - Fit Agent 3 base  │    │  - Plot ROC / PR     │
│  - Chrono split & log│    │  - Populate Board    │    │  - Export Deployment │
│  - Save datasets.pkl │    │  - Fit Agent 4 IF    │    │    Artifacts         │
└──────────────────────┘    └──────────────────────┘    └──────────────────────┘
```

## Stage Summary

| Stage | Script | Description | Primary Output Artifacts |
|---|---|---|---|
| **1. Ingestion & Preprocessing** | `scripts/01_preprocess.py` | Streams raw logs, builds 31-D user-day vectors, applies CDE1846 label fix, performs log1p and standard scaling, and splits chronologically. | `data/processed/datasets.pkl`<br>`data/processed/user_mapping.pkl`<br>`models/scaler.pkl` |
| **2. Multi-Agent Training** | `scripts/02_train_models.py` | Trains unsupervised anomaly models on the Train partition (`≤ 2010-12-31`). Populates the blackboard on train data to fit the Orchestrator Isolation Forest. | `models/agent1_cae_v10ds.pth`<br>`models/agent3_baselines_v10ds.pkl`<br>`models/agent4_orchestrator_v10ds.pkl` |
| **3. Evaluation & Fusion** | `scripts/03_evaluate.py` | Executes Two-Pass Evaluation on Test partition (`> 2011-03-31`). Computes ROC/PR curves, confusion matrices, and classification reports. | `models/evaluation/*_metrics.csv`<br>`models/evaluation/roc_curves.png`<br>`models/evaluation/pr_curves.png`<br>`models/evaluation/classification_reports.txt` |
| **4. Deployment Export** | `scripts/04_export_models.py` | Collects all necessary runtime model weights, baselines, scalers, and configs into a clean distribution folder for production serving. | `deployment/*` |

## Quickstart Execution

To run the entire pipeline from scratch from the root directory:

```powershell
python run_pipeline.py
```

Or execute individual stages independently:

```powershell
python -m scripts.01_preprocess
python -m scripts.02_train_models
python -m scripts.03_evaluate
python -m scripts.04_export_models
```

---

**See also:** [[Training Pipeline]], [[Evaluation Pipeline]], [[Export Pipeline]], [[Configuration Reference]]
