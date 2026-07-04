---
tags: [reference, architecture]
aliases: [file-map, project-structure, directory-layout, codebase]
---

# 🗺️ Codebase & File Map

## Overview

This document provides a comprehensive structural index of the entire multi-agent insider threat detection codebase, mapping every directory and module to its architectural responsibility.

## Directory Tree

```
d:\Data Exfiltration Detection\
├── 📁 config/
│   └── config.yaml               ─── Centralized system parameters & schemas
├── 📁 data/
│   ├── 📁 processed/
│   │   ├── datasets.pkl          ─── Packaged scaled Train/Val/Test feature tensors
│   │   ├── user_mapping.pkl      ─── String ID to integer mapping dictionary
│   │   └── data_exfiltration...  ─── Interim unscaled dataframe with labels
│   └── 📁 splits/                ─── Split partitioning metadata
├── 📁 DatasetsRaw/
│   └── 📁 r6.2/
│       ├── logon.csv             ─── Raw authentication event stream
│       ├── device.csv            ─── Raw thumb drive / USB connection logs
│       ├── file.csv              ─── Raw file access and copy logs
│       ├── email.csv             ─── Raw email transmission & attachment logs
│       ├── http.csv              ─── Raw web browsing & cloud upload logs
│       └── 📁 answers/
│           └── insiders.csv      ─── SEI CERT r6.2 ground truth campaign windows
├── 📁 deployment/                ─── Standalone runtime export bundle (Stage 4 output)
│   ├── agent1_cae_v10ds.pth
│   ├── agent3_baselines_v10ds.pkl
│   ├── agent4_orchestrator_v10ds.pkl
│   ├── scaler.pkl
│   ├── user_mapping.pkl
│   └── config.yaml
├── 📁 models/
│   ├── agent1_cae_v10ds.pth      ─── Trained PyTorch CAE checkpoint & threshold
│   ├── agent3_baselines_v10ds.pkl─── Serialized user & global temporal baselines
│   ├── agent4_orchestrator...pkl ─── Fitted Isolation Forest ensemble model
│   ├── scaler.pkl                ─── Fitted Scikit-Learn StandardScaler preprocessor
│   └── 📁 evaluation/            ─── Benchmark results & visual plots (Stage 3 output)
│       ├── classification_reports.txt ─── Textual P80 triage precision/recall tables
│       ├── roc_curves.png             ─── High-res comparative ROC curves
│       ├── pr_curves.png              ─── High-res comparative Precision-Recall curves
│       └── *metrics.csv               ─── CSV summaries of ROC-AUC and PR-AUC
├── 📁 scripts/                   ─── Modular execution pipeline stages
│   ├── 01_preprocess.py          ─── Stage 1: Ingestion, feature extraction & splitting
│   ├── 02_train_models.py        ─── Stage 2: Multi-agent training & blackboard fit
│   ├── 03_evaluate.py            ─── Stage 3: Two-Pass evaluation & feedback loop
│   └── 04_export_models.py       ─── Stage 4: Deployment artifact bundling
├── 📁 src/                       ─── Core source code package
│   ├── 📁 agents/
│   │   ├── base_agent.py         ─── Abstract Base Class (BaseAgent interface)
│   │   ├── cae_agent.py          ─── Agent 1: Contractive Autoencoder implementation
│   │   ├── nlp_agent.py          ─── Agent 2: Zero-Shot MPNet semantic scanner
│   │   ├── temporal_agent.py     ─── Agent 3: Severity-weighted Z-score drift detector
│   │   └── orchestrator_agent.py ─── Agent 4: Isolation Forest fusion & feedback engine
│   ├── 📁 data/
│   │   ├── dataset.py            ─── Chronological splitting, scaling & PyTorch DataLoaders
│   │   ├── feature_engineer.py   ─── 31-D feature extraction & streaming CSV processors
│   │   └── labeler.py            ─── CERT r6.2 labeling engine & CDE1846 date override
│   ├── 📁 evaluation/
│   │   └── evaluator.py          ─── ROC/PR curve plotting & confusion matrix generators
│   ├── 📁 models/
│   │   └── cae.py                ─── PyTorch nn.Module for CAE & contractive loss function
│   └── 📁 utils/
│       ├── blackboard.py         ─── SharedBlackboard inter-agent communication bus
│       └── helpers.py            ─── YAML config loader & global seed setter
├── 📁 vault/                     ─── 🛡️ This Obsidian Knowledge Vault
│   ├── 📁 .obsidian/             ─── Obsidian theme, graph, and app settings
│   ├── 📁 Architecture/          ─── System architecture & blackboard notes
│   ├── 📁 Agents/                ─── Deep-dive documentation for Agents 1–4
│   ├── 📁 Data & Features/       ─── Dataset, features, preprocessing & labeling notes
│   ├── 📁 Pipeline/              ─── Pipeline stage walkthroughs
│   ├── 📁 Results & Evaluation/  ─── Benchmark metrics & evaluation results
│   ├── 📁 Configuration/         ─── YAML config reference
│   ├── 📁 Reference/             ─── Glossary and this file map
│   └── Home.md                   ─── Vault Map of Content (MOC)
└── run_pipeline.py               ─── Master entry point orchestrating Stages 1–4
```

---

**See also:** [[System Architecture]], [[Pipeline Overview]], [[Configuration Reference]]
