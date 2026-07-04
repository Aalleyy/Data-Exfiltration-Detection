# 🛡️ Data Exfiltration Detection — Knowledge Base

> **Multi-Agent Insider Threat Detection System** built on the CERT r6.2 dataset using a 4-agent cooperative architecture with a Shared Blackboard communication bus and Unsupervised Consensus Feedback loop.

---

## 🗺️ Navigation

### 🏗️ Architecture
- [[System Architecture]] — High-level system design and agent interaction model
- [[Shared Blackboard]] — Inter-agent communication bus specification
- [[Feedback Loop]] — Unsupervised Consensus Feedback mechanism

### 🤖 Agents
| Agent | Role | Model | Note |
|---|---|---|---|
| [[Agent 1 — CAE]] | Anomaly Detection | Contractive Autoencoder | Dynamic threshold via μ + Nσ |
| [[Agent 2 — NLP]] | Semantic Scanning | Zero-Shot MPNet Contrastive | No training required |
| [[Agent 3 — Temporal]] | Drift Detection | Severity-Weighted Z-Score | Per-user & global baselines |
| [[Agent 4 — Orchestrator]] | Fusion & Feedback | Isolation Forest + Rank Fusion | Generates consensus feedback |

### 📊 Data & Features
- [[Dataset Overview]] — CERT r6.2 insider threat dataset
- [[Feature Engineering]] — 31-dimensional feature extraction pipeline
- [[Data Preprocessing]] — Chronological splits, log1p, StandardScaler
- [[Labeling Strategy]] — Ground truth assignment from attack campaign windows

### ⚙️ Pipeline
- [[Pipeline Overview]] — End-to-end execution flow
- [[Training Pipeline]] — Multi-agent training sequence
- [[Evaluation Pipeline]] — Two-pass evaluation with feedback calibration
- [[Export Pipeline]] — Deployment artifact packaging

### 📈 Results & Evaluation
- [[Evaluation Results]] — Classification reports, ROC-AUC, PR-AUC
- [[Evaluation Metrics]] — Metric definitions and interpretation

### 🔧 Configuration
- [[Configuration Reference]] — Complete `config.yaml` specification

### 📚 Reference
- [[Glossary]] — Key terms and abbreviations
- [[File Map]] — Complete project file index

---

## 🏷️ Tags Index

| Tag | Description |
|---|---|
| `#agent` | Agent-specific documentation |
| `#architecture` | System design and patterns |
| `#data` | Data processing and features |
| `#pipeline` | Pipeline stages and scripts |
| `#evaluation` | Metrics and results |
| `#config` | Configuration parameters |
| `#model` | ML model details |
| `#blackboard` | Inter-agent communication |

---

*Vault created: 2026-07-05*
