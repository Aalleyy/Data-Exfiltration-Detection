---
tags: [agent, model]
aliases: [agent1, CAE, contractive-autoencoder, cae-agent]
---

# 🔬 Agent 1 — Contractive Autoencoder (CAE)

## Role

Agent 1 is the **anomaly detection backbone** of the system. It learns the manifold of benign user-day behavior via a Contractive Autoencoder, then flags sessions whose reconstruction error exceeds a dynamically computed threshold.

## Architecture

```
Input (31-D) → Linear(31→32) → ELU → Linear(32→16) → ELU
                                                         │
                                            Linear(16→8) → Sigmoid (bottleneck)
                                                         │
                              Linear(8→16) → ELU → Linear(16→32) → ELU → Linear(32→31)
                                                                            │
                                                                      Output (31-D)
```

### Bottleneck Design
The **Sigmoid activation** on the bottleneck is deliberate — it bounds the hidden representation to `[0, 1]`, which ensures the Jacobian penalty has a stable, analytically tractable gradient: `dh/dx = h * (1 - h)`.

## Loss Function

$$\mathcal{L} = \text{MSE}(\hat{x}, x) + \lambda \cdot \text{Jac}$$

Where the **Contractive Jacobian Penalty** is:

$$\text{Jac} = \frac{1}{N} \sum_{i} \left( \sum_{j} h_j^{(i)} (1 - h_j^{(i)})^2 \right) \cdot \| W \|_F^2$$

- **MSE** — Reconstruction fidelity
- **Jac** — Penalizes sensitivity of bottleneck to input perturbations → forces smooth manifold
- **λ** — `0.0001` (from [[Configuration Reference|config]])

## Dynamic Threshold

After training, the threshold is computed on the training set:

$$\theta = \mu_{\text{train}} + N \cdot \sigma_{\text{train}}$$

Where `N = cae_threshold_sigma` (default: `2.0` from [[Configuration Reference|config]]).

Sessions with reconstruction error > θ are flagged as anomalous.

## Behavioral Normalization

During prediction, raw reconstruction errors are augmented with a **signal-noise contrast**:

```python
signal = email_large_size*2.0 + email_with_attachments*2.0 + file_open*1.5 
       + http_job_sites*1.5 + logon_non_assigned_pc*1.0 + http_uploads*1.0
noise  = email_sent*1.0 + usb_connects*0.5 + email_sent_external*0.5
scores = reconstruction_error + (signal - noise)
```

This amplifies exfiltration-specific features and suppresses routine activity volume.

## Blackboard Interactions

| Direction | Key | Description |
|---|---|---|
| **Writes** | `agent1/scores` | Per-session reconstruction anomaly scores |
| **Writes** | `agent1/high_flag` | Boolean array — sessions above threshold |
| **Reads** | `feedback/agent1/sigma_multiplier_adj` | Threshold adjustment from [[Feedback Loop]] |

## Training Config

| Parameter | Value | Source |
|---|---|---|
| Epochs | 150 | `training.epochs` |
| Learning Rate | 0.0001 | `training.learning_rate` |
| λ (Jacobian penalty) | 0.0001 | `training.lambda_penalty` |
| Batch Size | 256 | `training.batch_size` |
| Optimizer | Adam | Hardcoded |

## Source Files

| File | Description |
|---|---|
| `src/agents/cae_agent.py` | Agent logic (train, predict, save/load) |
| `src/models/cae.py` | Neural network architecture + loss function |
| `models/agent1_cae_v10ds.pth` | Saved model checkpoint |

---

**See also:** [[System Architecture]], [[Shared Blackboard]], [[Agent 2 — NLP]]
