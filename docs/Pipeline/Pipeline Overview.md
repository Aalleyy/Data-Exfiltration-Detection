---
tags: [pipeline]
aliases: [pipeline, master-pipeline, run-pipeline, execution-flow]
---

# 🔄 Pipeline Overview

## Entry Point

```bash
python run_pipeline.py
```

**Source:** `run_pipeline.py`

## 4-Stage Sequential Execution

```
┌─────────────────────────────────────────────────────────────────┐
│                     run_pipeline.py                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   Stage 1 ─── 01_preprocess.py ──── Data Ingestion & Features  │
│       │                                                         │
│       ▼                                                         │
│   Stage 2 ─── 02_train_models.py ── Multi-Agent Training       │
│       │                                                         │
│       ▼                                                         │
│   Stage 3 ─── 03_evaluate.py ────── Evaluation & Fusion        │
│       │                                                         │
│       ▼                                                         │
│   Stage 4 ─── 04_export_models.py ─ Deployment Export          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Stage Details

| Stage | Script | Input | Output | Duration |
|---|---|---|---|---|
| 1 | [[Data Preprocessing\|01_preprocess]] | Raw CSVs | `datasets.pkl`, `scaler.pkl` | ~10–15 min |
| 2 | [[Training Pipeline\|02_train_models]] | `datasets.pkl` | Model checkpoints | ~20–45 min |
| 3 | [[Evaluation Pipeline\|03_evaluate]] | Models + `datasets.pkl` | Metrics, plots, reports | ~5–10 min |
| 4 | [[Export Pipeline\|04_export_models]] | Model files | `deployment/` | <1 min |

## Configuration

All stages load configuration from `config/config.yaml` via `load_config()`. See [[Configuration Reference]] for full specification.

## Reproducibility

Every stage calls `set_seed(42)` to ensure deterministic results:

```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

## Individual Stage Execution

Each stage can be run independently:

```bash
python -m scripts.01_preprocess
python -m scripts.02_train_models
python -m scripts.03_evaluate
python -m scripts.04_export_models
```

> [!NOTE]
> Stages are dependent — each stage expects outputs from prior stages to exist on disk. The training stage will **skip Agent 1 training** if a pre-trained checkpoint already exists at `models/agent1_cae_v10ds.pth`.

---

**See also:** [[Training Pipeline]], [[Evaluation Pipeline]], [[Export Pipeline]], [[Configuration Reference]]
