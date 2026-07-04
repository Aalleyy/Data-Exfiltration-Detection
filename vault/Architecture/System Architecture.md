---
tags: [architecture]
aliases: [system-design, architecture-overview]
---

# 🏗️ System Architecture

## Overview

The system implements a **cooperative multi-agent architecture** for detecting insider-driven data exfiltration in enterprise environments. Four specialized agents analyze user-day sessions from independent perspectives, communicate through a [[Shared Blackboard]], and are dynamically recalibrated by an [[Feedback Loop|Unsupervised Consensus Feedback Loop]].

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    CERT r6.2 Raw Logs                           │
│           (logon, device, file, email, http)                    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│               Feature Engineering Pipeline                      │
│   31 features → log1p → StandardScaler → Chronological Split   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
   ┌────────────┐  ┌────────────┐  ┌────────────┐
   │  Agent 1   │  │  Agent 2   │  │  Agent 3   │
   │    CAE     │  │    NLP     │  │  Temporal   │
   │ (Anomaly)  │  │(Semantics) │  │  (Drift)   │
   └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
         │               │               │
         └───────────┬────┴───────────────┘
                     ▼
         ┌───────────────────────┐
         │   Shared Blackboard   │
         │ (scores, flags, msgs) │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │      Agent 4          │
         │   Orchestrator        │
         │ (Fusion + Feedback)   │
         └───────────┬───────────┘
                     │
              ┌──────┴──────┐
              ▼             ▼
      ┌────────────┐  ┌──────────────┐
      │ Final Risk │  │  Consensus   │
      │   Scores   │  │  Feedback    │
      └────────────┘  │  (Pass 2)    │
                      └──────────────┘
```

## Design Principles

### 1. Agent Specialization
Each agent attacks the insider threat detection problem from a distinct angle:
- **Agent 1** — Learns the *shape* of normal behavior (reconstruction error)
- **Agent 2** — Interprets the *semantic meaning* of behavioral patterns (zero-shot NLP)
- **Agent 3** — Tracks *temporal drift* from established baselines (Z-score deviation)
- **Agent 4** — *Fuses* all signals and generates calibration feedback

### 2. Shared Blackboard Communication
Agents don't communicate directly. Instead, they read/write to a centralized [[Shared Blackboard]] that stores:
- **Anomaly scores** — Raw continuous scores per session
- **High-risk flags** — Binary flags for sessions above dynamic thresholds
- **Diagnostic messages** — Audit trail of agent decisions
- **Feedback parameters** — Calibration adjustments for upstream agents

### 3. Two-Pass Evaluation
The system performs two scoring passes during evaluation:
1. **Pass 1** — Independent scoring, blackboard population, feedback generation
2. **Pass 2** — Feedback-calibrated re-scoring with dynamically adjusted thresholds

### 4. Unsupervised End-to-End
No agent requires supervised labels for training or prediction. The system is fully unsupervised, using anomaly detection, zero-shot NLP, and statistical drift as its signal sources.

## Agent Interaction Matrix

| Reads From → | Agent 1 | Agent 2 | Agent 3 | Agent 4 |
|---|---|---|---|---|
| **Agent 1** | — | — | — | ✅ Feedback |
| **Agent 2** | ✅ `high_flag` | — | — | ✅ Feedback |
| **Agent 3** | ✅ `high_flag` | ✅ `high_flag` | — | ✅ Feedback |
| **Agent 4** | ✅ `scores` + `flags` | ✅ `scores` + `flags` | ✅ `scores` | — |

## Key Source Files

| File | Purpose |
|---|---|
| `src/agents/base_agent.py` | Abstract base class enforcing modular interface |
| `src/utils/blackboard.py` | Shared Blackboard implementation |
| `run_pipeline.py` | Master pipeline orchestration |
| `config/config.yaml` | Centralized configuration |

---

**See also:** [[Pipeline Overview]], [[Shared Blackboard]], [[Feedback Loop]]
