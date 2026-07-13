---
tags: [config]
aliases: [config, config.yaml, configuration, hyperparameters, settings]
---

# 🔧 Configuration Reference

All pipeline parameters are centralized in `config/config.yaml`. Every script loads this file via `load_config()`.

## `data` — File Paths

| Key | Default | Description |
|---|---|---|
| `raw_dir` | `DatasetsRaw/r6.2` | Raw CERT CSV files |
| `insiders_path` | `DatasetsRaw/r6.2/answers/insiders.csv` | Ground truth attack windows |
| `processed_file` | `data/processed/data_exfiltration_content_dataset_updated.csv` | Interim processed CSV |
| `processed_datasets_pkl` | `data/processed/datasets.pkl` | Packaged train/val/test datasets |
| `user_mapping_pkl` | `data/processed/user_mapping.pkl` | User ID → index mapping |
| `splits_dir` | `data/splits` | Split partition storage |
| `models_dir` | `models` | Model checkpoint directory |
| `export_dir` | `deployment` | Deployment export target |
| `agent1_path` | `models/agent1_cae_v10ds.pth` | CAE checkpoint |
| `agent2_model_dir` | `SavedModels/final_insider_threat_model` | NLP model directory |
| `agent2_scanner` | `all-mpnet-base-v2` | Sentence transformer model name |
| `agent3_path` | `models/agent3_baselines_v10ds.pkl` | Temporal baselines |
| `agent4_path` | `models/agent4_orchestrator_v10ds.pkl` | Orchestrator model |
| `scaler_path` | `models/scaler.pkl` | StandardScaler |
| `evaluation_dir` | `models/evaluation` | Evaluation output directory |

## `hardware` — Compute Settings

| Key | Default | Description | Used By |
|---|---|---|---|
| `seed` | `42` | Global random seed | All stages |
| `device` | `cuda` | Compute device: `cuda`, `cpu`, `mps` | Agent 1, 2 |
| `gpu_id` | `0` | GPU index for multi-GPU | Agent 1 |
| `num_workers` | `4` | DataLoader CPU workers | DataLoaders, Agent 4 |
| `pin_memory` | `true` | Pin memory for GPU transfers | DataLoaders |
| `use_amp` | `false` | Automatic Mixed Precision (FP16) | Agent 1 |

## `blackboard` — Inter-Agent Parameters

| Key | Default | Description | Used By |
|---|---|---|---|
| `cae_threshold_sigma` | `2.0` | σ multiplier for CAE threshold: μ + Nσ | [[Agent 1 — CAE]] |
| `nlp_boost_multiplier` | `1.5` | Boost factor when CAE flags high | [[Agent 2 — NLP]] |
| `nlp_flag_percentile` | `90` | Percentile threshold for NLP high-flag | [[Agent 2 — NLP]] |

## `downsample` — Class Balancing

| Key | Default | Description |
|---|---|---|
| `train_benign_max` | `100000` | Max benign training samples (`None` = all) |
| `test_benign_max` | `10000` | Max benign test samples (`None` = all) |

## `features` — Feature Specification

### `num_cols` (31 features)

See [[Feature Engineering]] for the full breakdown. Listed in order:

```
logon_after_hours, logon_weekend, session_duration_hours,
logon_non_assigned_pc, usb_connects, usb_after_hours,
file_open, file_copy, file_to_removable, file_after_hours,
email_sent, email_sent_external, email_with_attachments,
email_large_size, email_to_self_external, email_after_hours,
http_count, http_uploads, http_job_sites,
http_cloud_and_leak_sites, http_after_hours,
after_hours_ratio, total_events,
z_logon_after_hours, z_http_cloud_and_leak_sites,
z_email_sent_external, z_usb_connects, z_file_to_removable,
z_file_copy, z_after_hours_ratio, z_total_events
```

## `training` — Model Training

| Key | Default | Description | Used By |
|---|---|---|---|
| `batch_size` | `256` | DataLoader batch size | Agent 1 |
| `epochs` | `150` | Training epochs | Agent 1 |
| `learning_rate` | `0.0001` | Adam optimizer LR | Agent 1 |
| `lambda_penalty` | `0.0001` | Contractive Jacobian penalty weight | Agent 1 |

---

**See also:** [[Pipeline Overview]], [[Feature Engineering]], [[Agent 1 — CAE]]
