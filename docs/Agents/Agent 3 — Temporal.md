---
tags: [agent, model]
aliases: [agent3, temporal, temporal-agent, drift-detection, z-score]
---

# ⏱️ Agent 3 — Temporal (Severity-Weighted Drift Detection)

## Role

Agent 3 detects **behavioral drift** by computing severity-weighted Z-score deviations of each user-day session against that user's historical baseline. High-severity exfiltration indicators carry disproportionately higher weight to separate true threats from normal activity fluctuations.

## Method

### Step 1: Baseline Computation (Training)

For each user `u`, compute per-feature mean and standard deviation from the training partition:

$$\mu_u = \frac{1}{|S_u|} \sum_{s \in S_u} x_s, \quad \sigma_u = \text{std}(x_{S_u})$$

Also compute a **global baseline** across all users as a fallback.

### Step 2: Severity Weights

Features are assigned weights based on their relevance to exfiltration:

| Weight | Features |
|---|---|
| **50.0** | `email_large_size`, `email_with_attachments`, `file_open` |
| **10.0** | `usb_connects`, `file_to_removable`, `email_sent_external`, `http_cloud_and_leak_sites`, `http_job_sites`, `logon_non_assigned_pc`, `http_uploads` |
| **1.0** | All other features |

Weights are L1-normalized: `w = w / sum(w)`

### Step 3: Drift Scoring

For each session `x`:

$$z_i = \text{clip}\left(\frac{x_i - \mu_i}{\sigma_i}, -10, 10\right)$$

$$\text{drift} = \sqrt{\sum_i w_i \cdot z_i^2}$$

The **[-10, 10] clipping** prevents extreme outliers in a single feature from dominating the score.

### Step 4: Behavioral Normalization

```python
signal = email_large_size*2.0 + email_with_attachments*2.0 + file_open*1.5 + ...
noise  = email_sent*1.0 + usb_connects*0.5 + email_sent_external*0.5
scores += (signal - noise) * scale_adj
```

## Blackboard-Aware Baseline Shifting

When operating with the [[Shared Blackboard]], Agent 3 shifts flagged sessions to use the **global baseline** instead of their user-specific baseline:

```python
flag_cae = blackboard.get_flag('agent1', 'high_flag')
flag_nlp = blackboard.get_flag('agent2', 'high_flag')
use_global_mask = flag_cae | flag_nlp

# For flagged sessions, compare against population norm (harsher evaluation)
# For normal sessions, compare against personal history
```

> **Rationale:** If Agents 1 and 2 already suspect a user, comparing their behavior against the *global* norm (rather than their own potentially-already-anomalous history) provides a more objective assessment.

## Blackboard Interactions

| Direction | Key | Description |
|---|---|---|
| **Reads** | `agent1/high_flag` | CAE anomaly flags → baseline shifting |
| **Reads** | `agent2/high_flag` | NLP anomaly flags → baseline shifting |
| **Writes** | `agent3/scores` | Severity-weighted drift scores |
| **Reads** | `feedback/agent3/temporal_scale` | Scale dampening from [[Feedback Loop]] |

## Source Files

| File | Description |
|---|---|
| `src/agents/temporal_agent.py` | Full agent logic |
| `models/agent3_baselines_v10ds.pkl` | Serialized user + global baselines |

---

**See also:** [[Agent 1 — CAE]], [[Agent 2 — NLP]], [[Agent 4 — Orchestrator]]
