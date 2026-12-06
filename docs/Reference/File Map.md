---
tags: []
aliases: [files, project-structure, file-index, directory-structure]
---

# 🗂️ File Map

## Project Structure

```
Data Exfiltration Detection/
├── config/
│   └── config.yaml                  ← Centralized pipeline configuration
│
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py            ← Abstract base class (train/predict/save/load)
│   │   ├── cae_agent.py             ← Agent 1: Contractive Autoencoder
│   │   ├── nlp_agent.py             ← Agent 2: Zero-Shot NLP Scanner
│   │   ├── temporal_agent.py        ← Agent 3: Severity-Weighted Drift
│   │   └── orchestrator_agent.py    ← Agent 4: Fusion & Feedback
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── cae.py                   ← CAE neural network + contractive loss
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── feature_engineer.py      ← 31-feature extraction from raw CSVs
│   │   ├── dataset.py               ← Chronological split, scaling, DataLoaders
│   │   └── labeler.py               ← Ground truth label assignment
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py             ← Metrics, ROC/PR plots, confusion matrices
│   │
│   └── utils/
│       ├── __init__.py
│       ├── blackboard.py            ← SharedBlackboard inter-agent comm bus
│       └── helpers.py               ← load_config(), set_seed()
│
├── scripts/
│   ├── 01_preprocess.py             ← Stage 1: Data ingestion & feature extraction
│   ├── 02_train_models.py           ← Stage 2: Multi-agent training
│   ├── 03_evaluate.py               ← Stage 3: Two-pass evaluation & metrics
│   └── 04_export_models.py          ← Stage 4: Deployment export
│
├── run_pipeline.py                  ← Master pipeline entry point
│
├── models/
│   ├── agent1_cae_v10ds.pth         ← Trained CAE weights + threshold
│   ├── agent3_baselines_v10ds.pkl   ← Temporal user/global baselines
│   ├── agent4_orchestrator_v10ds.pkl← Isolation Forest model
│   ├── scaler.pkl                   ← Fitted StandardScaler
│   └── evaluation/
│       ├── Agent1_CAE_metrics.csv
│       ├── Agent2_NLP_metrics.csv
│       ├── Agent3_Temporal_metrics.csv
│       ├── Agent4_Orchestrator_metrics.csv
│       ├── classification_reports.txt
│       ├── confusion_matrices.png
│       ├── pr_curves.png
│       └── roc_curves.png
│
├── data/
│   ├── processed/
│   │   ├── data_exfiltration_content_dataset_updated.csv
│   │   ├── datasets.pkl
│   │   └── user_mapping.pkl
│   └── splits/
│
├── DatasetsRaw/
│   └── r6.2/
│       ├── logon.csv
│       ├── device.csv
│       ├── file.csv
│       ├── email.csv
│       ├── http.csv
│       └── answers/
│           └── insiders.csv
│
├── SavedModels/
│   └── final_insider_threat_model/  ← HuggingFace model cache for Agent 2
│
├── deployment/                      ← Exported deployment artifacts
│
└── docs/                            ← Project documentation and Obsidian vault
```

## File-to-Note Mapping

| Source File | Vault Note |
|---|---|
| `src/agents/base_agent.py` | [[System Architecture]] |
| `src/agents/cae_agent.py` | [[Agent 1 — CAE]] |
| `src/agents/nlp_agent.py` | [[Agent 2 — NLP]] |
| `src/agents/temporal_agent.py` | [[Agent 3 — Temporal]] |
| `src/agents/orchestrator_agent.py` | [[Agent 4 — Orchestrator]] |
| `src/models/cae.py` | [[Agent 1 — CAE]] |
| `src/data/feature_engineer.py` | [[Feature Engineering]] |
| `src/data/dataset.py` | [[Data Preprocessing]] |
| `src/data/labeler.py` | [[Labeling Strategy]] |
| `src/evaluation/evaluator.py` | [[Evaluation Pipeline]], [[Evaluation Results]] |
| `src/utils/blackboard.py` | [[Shared Blackboard]] |
| `src/utils/helpers.py` | [[Pipeline Overview]] |
| `config/config.yaml` | [[Configuration Reference]] |
| `run_pipeline.py` | [[Pipeline Overview]] |
| `scripts/01_preprocess.py` | [[Data Preprocessing]] |
| `scripts/02_train_models.py` | [[Training Pipeline]] |
| `scripts/03_evaluate.py` | [[Evaluation Pipeline]] |
| `scripts/04_export_models.py` | [[Export Pipeline]] |

---

**See also:** [[Home]]
