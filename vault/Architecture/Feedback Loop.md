---
tags: [architecture, blackboard]
aliases: [feedback, consensus-feedback, feedback-loop, unsupervised-consensus]
---

# 🔄 Unsupervised Consensus Feedback Loop

## Concept

The **Unsupervised Consensus Feedback Loop** is a self-calibration mechanism driven by [[Agent 4 — Orchestrator|Agent 4]]. After the first scoring pass, Agent 4 analyzes the *agreement patterns* between upstream agents on the [[Shared Blackboard]] and writes dynamic calibration adjustments back to the blackboard.

On the second pass, upstream agents read these feedback parameters and adjust their thresholds, boosting sensitivity where agents agree and dampening noise where they disagree.

## Feedback Flow

```
Pass 1:  Agent1 → Agent2 → Agent3 → Agent4 (score)
                                         │
                                         ▼
                              Agent4.generate_feedback()
                                         │
                    ┌────────────────────┬┴───────────────────┐
                    ▼                    ▼                    ▼
             feedback[agent1]    feedback[agent2]    feedback[agent3]
             sigma_adj = -0.15   boost_adj = +0.25   scale = 0.85
                    │                    │                    │
Pass 2:  Agent1 ←──┘  Agent2 ←──────────┘  Agent3 ←─────────┘
            │              │                   │
            └──────────────┴───────────────────┘
                              │
                              ▼
                     Agent4.predict() → Final Risk Scores
```

## Feedback Parameters

### `sigma_multiplier_adj` → Agent 1
- **Default:** `0.0` (no adjustment)
- **When high consensus:** `-0.15` (relax threshold to include more candidates near the decision boundary)
- **Effect:** `effective_threshold += adj * std(scores)`

### `boost_adj` → Agent 2
- **Default:** `0.0`
- **When high consensus:** `+0.25` (increase the NLP boost multiplier)
- **Effect:** `boost_multiplier += boost_adj` → Applied as `score * boost_multiplier` for CAE-flagged sessions

### `temporal_scale` → Agent 3
- **Default:** `1.0`
- **When temporal P99 > 15.0 and consensus < 50:** `0.85` (dampen noisy temporal drift)
- **Effect:** `weighted_drift *= temporal_scale`

## Consensus Detection Logic

```python
agreement = flag_cae.astype(int) + flag_nlp.astype(int)
high_consensus = (agreement == 2).sum()  # Sessions flagged by BOTH Agent 1 and Agent 2

if high_consensus > 0:
    # Agents agree → boost sensitivity
    boost_adj = +0.25
    sigma_adj = -0.15
else:
    # No agreement → keep defaults
    boost_adj = 0.0
    sigma_adj = 0.0
```

## Why This Matters

Traditional multi-agent systems use fixed fusion weights. This feedback loop allows the system to **self-tune** based on the actual threat landscape:

- **High agreement** between anomaly detection and semantic analysis suggests real threat clusters → relax thresholds to capture edge cases
- **High temporal noise** without consensus suggests seasonal patterns or data drift → dampen temporal contributions to reduce false alarms

---

**See also:** [[Shared Blackboard]], [[Agent 4 — Orchestrator]], [[Evaluation Pipeline]]
