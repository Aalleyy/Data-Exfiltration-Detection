---
tags: [pipeline]
aliases: [export, deployment, 04_export_models]
---

# 📦 Export Pipeline

## Pipeline Stage

**Stage 4** of the [[Pipeline Overview|master pipeline]].

**Source:** `scripts/04_export_models.py` → `export_deployment_artifacts()`

## Purpose

Copies all trained model artifacts and configuration into a single `deployment/` directory for production deployment.

## Exported Artifacts

| Source File | Destination | Description |
|---|---|---|
| `models/agent1_cae_v10ds.pth` | `deployment/agent1_cae_v10ds.pth` | CAE model weights + threshold |
| `models/agent3_baselines_v10ds.pkl` | `deployment/agent3_baselines_v10ds.pkl` | Temporal baselines |
| `models/agent4_orchestrator_v10ds.pkl` | `deployment/agent4_orchestrator_v10ds.pkl` | Isolation Forest |
| `models/scaler.pkl` | `deployment/scaler.pkl` | StandardScaler |
| `data/processed/user_mapping.pkl` | `deployment/user_mapping.pkl` | User ID → index mapping |
| `config/config.yaml` | `deployment/config.yaml` | Pipeline configuration |

> [!NOTE]
> Agent 2 (NLP) is not exported as a model file — it loads the `all-mpnet-base-v2` model dynamically from HuggingFace/local cache at runtime.

## Missing Artifact Handling

If a source file doesn't exist, the export stage prints a warning and continues:

```python
if os.path.exists(art):
    shutil.copy2(art, dest)
else:
    print(f"  Warning: Artifact not found: {art}")
```

---

**See also:** [[Pipeline Overview]], [[Configuration Reference]]
