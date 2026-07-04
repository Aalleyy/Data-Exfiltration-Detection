---
tags: [pipeline, deployment]
aliases: [export-pipeline, export-models, stage-4, deployment-artifacts]
---

# 📦 Deployment Export Pipeline

## Overview

Stage 4 (`scripts/04_export_models.py`) is the final step in the master execution flow. It collects all trained model checkpoints, statistical baselines, preprocessors, and configuration files required for runtime inference and packages them into a clean, standalone distribution directory: `deployment/`.

## Why Export?

In enterprise production environments (such as SIEM integrations or real-time SOC monitoring pipelines), inference engines should not depend on exploratory training scripts, raw dataset folders, or intermediate scratch files. 

The export stage isolates the exact minimal bundle of runtime dependencies needed to instantiate the 4-agent detection engine and score live user-day sessions.

## Exported Artifacts Catalog

When Stage 4 completes, the `deployment/` directory contains:

| Artifact Name | Source Path | Type | Runtime Purpose |
|---|---|---|---|
| **`agent1_cae_v10ds.pth`** | `models/agent1_cae_v10ds.pth` | PyTorch Checkpoint | Contains trained Contractive Autoencoder weights (`state_dict`) and calibrated reconstruction error threshold ($\theta$). |
| **`agent3_baselines_v10ds.pkl`** | `models/agent3_baselines_v10ds.pkl` | Pickle Archive | Contains per-user mean ($\mu_u$) and std ($\sigma_u$) vectors, global fallback baseline, and feature severity weights ($w$). |
| **`agent4_orchestrator_v10ds.pkl`** | `models/agent4_orchestrator_v10ds.pkl` | Pickle Archive | Contains fitted `sklearn.ensemble.IsolationForest` model trained on the 10-D blackboard interaction space. |
| **`scaler.pkl`** | `models/scaler.pkl` | Scikit-Learn Preprocessor | Fitted `StandardScaler` instance used to normalize raw log1p feature vectors to zero mean and unit variance. |
| **`user_mapping.pkl`** | `data/processed/user_mapping.pkl` | Python Dictionary | Maps string user IDs (`CDE1846`) to integer indices for baseline lookup and tracking. |
| **`config.yaml`** | `config/config.yaml` | YAML Configuration | Centralized system parameters (feature column lists, blackboard multipliers, hardware settings). |

> [!NOTE]
> **Why is Agent 2 (NLP) missing from the export folder?**
> Agent 2 relies on zero-shot semantic scanning using the pre-trained `all-mpnet-base-v2` embedding model from HuggingFace. It does not learn custom weights or domain baselines during training. At runtime, the NLP agent loads its encoder directly from the local HuggingFace cache or model hub specified in `config.yaml`.

## Verification

To verify that the export bundle is complete and ready for production serving, ensure all 6 files exist and have non-zero file sizes:

```powershell
ls -l deployment/
```

---

**See also:** [[Pipeline Overview]], [[Training Pipeline]], [[Configuration Reference]]
