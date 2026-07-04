---
tags: [pipeline, training]
aliases: [training-pipeline, train-models, stage-2]
---

# 🏋️ Multi-Agent Training Pipeline

## Overview

Stage 2 (`scripts/02_train_models.py`) fits all unsupervised detection models on the chronological Train partition (`≤ 2010-12-31`).

Because the system is fully unsupervised, **no ground truth labels are used during training**. Agents learn benign behavioral manifolds, semantic contrast boundaries, and statistical baselines entirely from unlabeled historical activity.

## Training Sequence

```
[Load datasets.pkl Train Partition]
               │
               ▼
   ┌───────────────────────┐
   │ 1. Train Agent 1 (CAE)│ ──► Save: models/agent1_cae_v10ds.pth
   └───────────┬───────────┘     (150 epochs, Adam lr=1e-4, λ=1e-4)
               │
               ▼
   ┌───────────────────────┐
   │ 2. Init Agent 2 (NLP) │ ──► Zero-Shot MPNet (No training required)
   └───────────┬───────────┘
               │
               ▼
   ┌───────────────────────┐
   │ 3. Fit Agent 3 (Temp) │ ──► Save: models/agent3_baselines_v10ds.pkl
   └───────────┬───────────┘     (Per-user & global μ/σ baselines)
               │
               ▼
┌─────────────────────────────┐
│ 4. Populate Blackboard      │ ──► Run Agents 1, 2, 3 over Train set
│    on Train Partition       │     to generate 10-D interaction space
└───────────┬─────────────────┘
               │
               ▼
   ┌───────────────────────┐
   │ 5. Train Agent 4 (IF) │ ──► Fit Isolation Forest (150 trees) on 10-D space
   └───────────────────────┘     Save: models/agent4_orchestrator_v10ds.pkl
```

## Detailed Step-by-Step

### Step 1: Agent 1 (Contractive Autoencoder)
- **Input:** 31-D scaled feature tensor (`train_loader`).
- **Optimization:** Adam optimizer (`lr = 0.0001`, `batch_size = 256`, `epochs = 150`).
- **Loss:** $\text{MSE} + 0.0001 \times \text{Jacobian Penalty}$.
- **Threshold Calibration:** After training, passes the entire train set through the encoder/decoder to compute reconstruction error mean ($\mu$) and standard deviation ($\sigma$). Sets dynamic threshold $\theta = \mu + 2.0\sigma$.
- **Persistence:** Serializes model state dict and threshold to `models/agent1_cae_v10ds.pth`.

### Step 2: Agent 2 (Zero-Shot NLP Scanner)
- **Input:** None (relies on pre-trained `all-mpnet-base-v2` embeddings).
- **Action:** Pre-computes embedding vectors for domain anchor texts (`NORM_ANCHOR_TEXT`, `JOB_ANCHOR_TEXT`, `EXFIL_ANCHOR_TEXT`).
- **Persistence:** Writes status confirmation to `models/agent2_nlp.txt`.

### Step 3: Agent 3 (Temporal Drift Baselines)
- **Input:** Unscaled/scaled tabular dataframe (`train_df`).
- **Action:** Groups by `user` and computes 31-D mean ($\mu_u$) and standard deviation ($\sigma_u$) vectors for every individual employee. Also computes a global fallback baseline across the entire training workforce.
- **Persistence:** Serializes dictionary of user and global baselines to `models/agent3_baselines_v10ds.pkl`.

### Step 4: Blackboard Population (The Orchestrator Bridge)
To train the meta-orchestrator, we must know how Agents 1, 2, and 3 behave on normal training data:
1. Instantiates a fresh [[Shared Blackboard]].
2. Runs `agent1.predict(train_loader, blackboard)` → writes CAE reconstruction scores and flags.
3. Runs `agent2.predict_with_blackboard(train_df, blackboard)` → writes NLP threat probabilities and flags.
4. Runs `agent3.predict_with_blackboard(train_df, blackboard)` → writes severity-weighted drift scores.

### Step 5: Agent 4 (Orchestrator Isolation Forest)
- **Input:** Reads the populated blackboard from Step 4 and constructs the **10-dimensional interaction feature matrix** (`X_orch`).
- **Model:** Initializes `sklearn.ensemble.IsolationForest(n_estimators=150, contamination='auto', random_state=42)`.
- **Action:** Fits the Isolation Forest on the 10-D multi-agent agreement space.
- **Persistence:** Serializes the trained tree ensemble to `models/agent4_orchestrator_v10ds.pkl`.

---

**See also:** [[Pipeline Overview]], [[Evaluation Pipeline]], [[Agent 1 — CAE]], [[Agent 4 — Orchestrator]]
