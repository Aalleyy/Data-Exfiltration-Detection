---
tags: [agent, model]
aliases: [agent4, orchestrator, orchestrator-agent, fusion, isolation-forest]
---

# 🎯 Agent 4 — Orchestrator (Fusion & Feedback)

## Role

Agent 4 is the **meta-agent** that:
1. **Fuses** outputs from Agents 1–3 into a unified risk score
2. **Generates** [[Feedback Loop|Unsupervised Consensus Feedback]] to recalibrate upstream agents

## Dual Responsibilities

### 1. Fusion via Isolation Forest

Agent 4 constructs a **10-dimensional interaction space** from the blackboard outputs and fits an Isolation Forest:

| Feature | Description |
|---|---|
| `scores_cae` | Agent 1 reconstruction errors |
| `scores_nlp` | Agent 2 threat probabilities |
| `scores_temp` | Agent 3 drift magnitudes |
| `inter_cae_nlp` | `scores_cae × scores_nlp` |
| `inter_cae_temp` | `scores_cae × scores_temp` |
| `inter_nlp_temp` | `scores_nlp × scores_temp` |
| `inter_all` | `scores_cae × scores_nlp × scores_temp` |
| `flag_cae` | Agent 1 binary flag (float) |
| `flag_nlp` | Agent 2 binary flag (float) |
| `agreement_count` | `flag_cae + flag_nlp` (0, 1, or 2) |

> **Source:** `src/data/feature_engineer.py` → `build_orchestrator_features_with_blackboard()`

### 2. Weighted Rank Fusion

The final risk score combines **rank-normalized** agent scores with learned weights:

$$\text{risk} = 0.45 \cdot R_{\text{NLP}} + 0.35 \cdot R_{\text{CAE}} + 0.20 \cdot R_{\text{Temporal}}$$

Where $R_i$ is the percentile rank of each agent's score.

> **Weight rationale:** NLP gets the highest weight (0.45) because the zero-shot semantic signal has the clearest separation between normal and exfiltration behavioral descriptions.

### 3. Feedback Generation

See [[Feedback Loop]] for the full mechanism. Summary:

```python
agreement = flag_cae + flag_nlp
high_consensus = (agreement == 2).sum()

if high_consensus > 0:
    feedback['agent2/boost_adj'] = +0.25      # Boost NLP sensitivity
    feedback['agent1/sigma_adj'] = -0.15      # Relax CAE threshold
    
if temporal_P99 > 15.0 and consensus < 50:
    feedback['agent3/temporal_scale'] = 0.85  # Dampen temporal noise
```

## Isolation Forest Configuration

| Parameter | Value |
|---|---|
| `n_estimators` | 150 |
| `contamination` | `'auto'` |
| `random_state` | 42 (from `hardware.seed`) |
| `n_jobs` | 4 (from `hardware.num_workers`) |

## Blackboard Interactions

| Direction | Key | Description |
|---|---|---|
| **Reads** | `agent1/scores`, `agent1/high_flag` | CAE outputs |
| **Reads** | `agent2/scores`, `agent2/high_flag` | NLP outputs |
| **Reads** | `agent3/scores` | Temporal outputs |
| **Writes** | `agent4/scores` | Final fused risk scores |
| **Writes** | `feedback/agent1/*` | CAE calibration feedback |
| **Writes** | `feedback/agent2/*` | NLP calibration feedback |
| **Writes** | `feedback/agent3/*` | Temporal calibration feedback |

## Source Files

| File | Description |
|---|---|
| `src/agents/orchestrator_agent.py` | Agent logic |
| `src/data/feature_engineer.py` | `build_orchestrator_features_with_blackboard()` |
| `models/agent4_orchestrator_v10ds.pkl` | Serialized Isolation Forest |

---

**See also:** [[Agent 1 — CAE]], [[Agent 2 — NLP]], [[Agent 3 — Temporal]], [[Feedback Loop]]
