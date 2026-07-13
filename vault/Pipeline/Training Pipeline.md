---
tags: [pipeline]
aliases: [training, train, 02_train_models]
---

# 🏋️ Training Pipeline

## Pipeline Stage

**Stage 2** of the [[Pipeline Overview|master pipeline]].

**Source:** `scripts/02_train_models.py` → `train_models()`

## Execution Flow

```
1. Load datasets.pkl
2. Construct PyTorch DataLoaders
3. Reconstruct DataFrame for tabular agents
       │
       ├──▶ Train Agent 1 (CAE)          ← or load pre-trained checkpoint
       ├──▶ Train Agent 2 (NLP)          ← zero-shot, no actual training
       ├──▶ Train Agent 3 (Temporal)     ← compute per-user baselines
       │
       ▼
4. Populate Blackboard on Train set
       │
       ├──▶ Agent 1 predict(train_loader)
       ├──▶ Agent 2 predict_with_blackboard(train_df)
       ├──▶ Agent 3 predict_with_blackboard(train_df)
       │
       ▼
5. Train Agent 4 (Orchestrator)          ← Isolation Forest on 10-D blackboard features
       │
       ▼
6. Save all model checkpoints
```

## Agent Training Details

### Agent 1 — CAE
- **Conditional training:** Checks if checkpoint exists at `agent1_path`. If so, loads it and skips training.
- **Train:** 150 epochs, Adam optimizer, contractive loss
- **Post-train:** Computes dynamic threshold on training set reconstruction errors

### Agent 2 — NLP
- **No training required.** Zero-shot scanner using pre-trained `all-mpnet-base-v2`.
- `agent2.train()` prints a message and returns immediately.

### Agent 3 — Temporal
- **Trains by computing baselines:** Per-user mean/std and global mean/std from training DataFrame.
- Initializes severity weights based on feature names.

### Agent 4 — Orchestrator
- **Requires populated blackboard.** All 3 upstream agents must first predict on the training set.
- Fits an Isolation Forest on the resulting 10-D interaction feature space.

## Blackboard Population (Train Set)

Before Agent 4 can train, the blackboard must contain Agent 1–3 outputs computed on the training data:

```python
blackboard = SharedBlackboard()
agent1.predict(train_loader, blackboard=blackboard)    # → writes scores + high_flag
agent2.predict_with_blackboard(train_df, blackboard)   # → reads agent1 flags, writes boosted scores
agent3.predict_with_blackboard(train_df, blackboard)   # → reads agent1+2 flags, writes drift scores
```

> [!NOTE]
> This is the same sequential flow used during evaluation, but on the **training** partition. The blackboard ensures Agent 4 learns the full multi-agent interaction space.

## Saved Artifacts

| File | Agent | Format |
|---|---|---|
| `models/agent1_cae_v10ds.pth` | Agent 1 | PyTorch `state_dict` + threshold |
| `models/agent2_nlp.txt` | Agent 2 | Placeholder text (model is loaded from HuggingFace) |
| `models/agent3_baselines_v10ds.pkl` | Agent 3 | Pickle: user baselines + global baseline + weights |
| `models/agent4_orchestrator_v10ds.pkl` | Agent 4 | Pickle: Isolation Forest model |

---

**See also:** [[Pipeline Overview]], [[Evaluation Pipeline]], [[Agent 1 — CAE]], [[Shared Blackboard]]
