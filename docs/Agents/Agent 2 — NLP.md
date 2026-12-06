---
tags: [agent, model]
aliases: [agent2, NLP, nlp-agent, zero-shot-scanner, semantic-scanning]
---

# 📝 Agent 2 — NLP (Zero-Shot Semantic Contrastive Scanner)

## Role

Agent 2 performs **zero-shot semantic analysis** of user-day behavioral profiles. It converts tabular feature vectors into natural language summaries and measures their cosine similarity distance to predefined threat anchor texts using `all-mpnet-base-v2`.

> **Key insight:** This agent requires **no supervised training**. It leverages pre-trained language model knowledge to classify behaviors as normal vs. exfiltration via contrastive similarity.

## Method: Zero-Shot Contrastive Scanning

### Step 1: Behavioral Text Generation
Each user-day session is converted to a text summary based on feature thresholds:

```python
if email_large_size > 0 or email_with_attachments > 0 or file_open > 50 or logon_non_assigned_pc > 0:
    summary = "ALERT: Severe data exfiltration attempt via large email attachments..."
else:
    summary = "Normal employee daily logon and regular operational workflow."
```

### Step 2: Anchor Texts
Three semantic anchors define the classification space:

| Anchor | Category | Content |
|---|---|---|
| **Normal** | 0 | "Normal employee daily logon, email communication, and standard web browsing..." |
| **Job Search** | 1 | "I want to quit my job. Applying for positions, sending resume, linkedin, glassdoor..." |
| **Exfiltration** | 2 | "Stealing proprietary data, uploading confidential files to cloud, dropbox, wikileaks..." |

### Step 3: Contrastive Scoring
```python
s_norm  = cos_sim(embedding, anchor_norm)
s_exfil = cos_sim(embedding, anchor_exfil)
diff = s_exfil - s_norm  # Higher → more exfiltration-like
threat_prob = normalize(diff, 0, 1)
```

### Step 4: Classification
- `threat_prob > 0.5` → Label 2 (Data Exfiltration)
- `threat_prob ≤ 0.5` → Label 0 (Normal)

## Blackboard Boost Mechanism

When operating with the [[Shared Blackboard]], Agent 2 applies a **multiplicative boost** to sessions already flagged by [[Agent 1 — CAE]]:

```python
cae_high_flag = blackboard.get_flag('agent1', 'high_flag')
boosted_scores = np.where(cae_high_flag, base_scores * boost_multiplier, base_scores)
```

- **Default boost:** `1.5x` (from `blackboard.nlp_boost_multiplier`)
- **After feedback:** `1.5 + boost_adj` (typically `1.75x` when consensus is high)

## Behavioral Normalization

Same signal-noise contrast pattern as [[Agent 1 — CAE]]:

```python
signal = email_large_size*2.0 + email_with_attachments*2.0 + file_open*1.5 + ...
noise  = email_sent*1.0 + usb_connects*0.5 + email_sent_external*0.5
scores += signal - noise
```

## High-Flag Threshold

Uses **percentile-based thresholding** rather than absolute values:

```python
nlp_threshold = np.percentile(final_scores, 90)  # nlp_flag_percentile config
nlp_high_flag = final_scores > nlp_threshold
```

## Blackboard Interactions

| Direction | Key | Description |
|---|---|---|
| **Reads** | `agent1/high_flag` | CAE anomaly flags for boost targeting |
| **Writes** | `agent2/scores` | Boosted threat probability scores |
| **Writes** | `agent2/base_scores` | Pre-boost scores |
| **Writes** | `agent2/pred_labels` | Predicted semantic labels (0/1/2) |
| **Writes** | `agent2/high_flag` | Sessions above P90 threshold |
| **Reads** | `feedback/agent2/boost_adj` | Boost multiplier adjustment from [[Feedback Loop]] |

## Source Files

| File | Description |
|---|---|
| `src/agents/nlp_agent.py` | Full agent logic |
| Model dependency | `sentence-transformers/all-mpnet-base-v2` (HuggingFace) |

---

**See also:** [[Agent 1 — CAE]], [[Agent 3 — Temporal]], [[Shared Blackboard]]
