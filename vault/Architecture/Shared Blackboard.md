---
tags: [architecture, blackboard]
aliases: [blackboard, SharedBlackboard, communication-bus]
---

# 📋 Shared Blackboard

## Purpose

The **Shared Blackboard** is the centralized inter-agent communication bus. It implements the classic [Blackboard architectural pattern](https://en.wikipedia.org/wiki/Blackboard_(design_pattern)) where specialized knowledge sources (agents) cooperate by reading and writing to a shared data store.

No agent communicates directly with another. All coordination happens through the blackboard.

## Data Stores

The blackboard maintains three internal dictionaries:

### 1. `state` — Agent Outputs
```
state = {
    "agent1": {
        "scores": np.array([...]),    # Reconstruction errors
        "high_flag": np.array([...])  # Boolean flags above threshold
    },
    "agent2": {
        "scores": np.array([...]),    # Boosted threat probabilities
        "base_scores": np.array([...]),
        "pred_labels": np.array([...]),
        "high_flag": np.array([...])
    },
    "agent3": {
        "scores": np.array([...])    # Weighted drift magnitudes
    },
    "agent4": {
        "scores": np.array([...])    # Final fused risk scores
    }
}
```

### 2. `feedback` — Consensus Calibration Parameters
```
feedback = {
    "agent1": {
        "sigma_multiplier_adj": -0.15  # Relax CAE threshold for confirmed clusters
    },
    "agent2": {
        "boost_adj": 0.25              # Increase NLP sensitivity on consensus
    },
    "agent3": {
        "temporal_scale": 0.85         # Dampen temporal noise
    }
}
```

### 3. `messages` — Diagnostic Audit Trail
A chronological log of all agent decisions:
```
[AGENT1] Agent1 computed reconstruction anomaly scores
[AGENT1] Agent1 flagged 1234 sessions above threshold 0.005432
[AGENT2] Agent2 boosted 1234 sessions by 1.50x based on Agent1 high_flag
[FEEDBACK -> AGENT2] Consensus boost +0.25 due to 156 dual-flagged sessions
```

## API Reference

### Writing

| Method | Signature | Description |
|---|---|---|
| `write()` | `write(agent_name, key, value, msg=None)` | Store a result on the blackboard |
| `write_feedback()` | `write_feedback(target_agent, param_key, value, msg=None)` | Write a calibration parameter for another agent |

### Reading

| Method | Signature | Description |
|---|---|---|
| `read()` | `read(agent_name, key) → value` | Read a stored result |
| `get_flag()` | `get_flag(agent_name, flag_key) → np.array` | Read a boolean flag array (returns empty array if missing) |
| `read_feedback()` | `read_feedback(target_agent, param_key, default=None) → value` | Read a calibration parameter |

## Implementation

**Source:** `src/utils/blackboard.py`

The blackboard is stateless across pipeline runs — it's instantiated fresh for each evaluation cycle. This ensures no data leakage between train and test partitions.

---

**See also:** [[System Architecture]], [[Feedback Loop]], [[Agent 4 — Orchestrator]]
