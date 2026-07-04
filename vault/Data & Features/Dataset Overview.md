---
tags: [data, dataset]
aliases: [cert-r6.2, r6.2, dataset]
---

# 📊 CERT r6.2 Dataset Overview

## Introduction

The project is built and evaluated on the **CERT r6.2 Insider Threat Dataset**, a widely benchmarked synthetic dataset developed by the Software Engineering Institute (SEI) at Carnegie Mellon University. It simulates enterprise user activity across multiple organizational domains over a multi-year timeframe.

## Why CERT r6.2?

While synthetic, CERT r6.2 is designed to model complex, realistic insider threat behaviors against a backdrop of noisy, everyday organizational activity. It includes sophisticated data exfiltration campaigns embedded among thousands of benign user sessions.

## Log Streams Analyzed

The ingestion pipeline processes five core behavioral log streams:

| Log Stream | Source File | Description | Key Attributes |
|---|---|---|---|
| **Logon/Logoff** | `logon.csv` | Authentication events across workstations | `user`, `pc`, `activity` (logon/logoff), `date` |
| **Device Connection** | `device.csv` | Removable media (USB / thumb drive) usage | `user`, `pc`, `activity` (connect/disconnect), `date` |
| **File Access** | `file.csv` | Local and network file operations | `user`, `pc`, `activity` (open/copy/write), `filename`, `to_removable_media` |
| **Email Communication** | `email.csv` | Internal and external messaging | `user`, `to`, `cc`, `bcc`, `size`, `attachments`, `content` |
| **HTTP Traffic** | `http.csv` | Web browsing, uploads, and cloud access | `user`, `pc`, `url`, `content` |

## Data Granularity: User-Day Sessions

To capture meaningful behavioral patterns without overwhelming the sequential models, raw event logs are aggregated into **user-day sessions**. 

Each session represents the cumulative activity of a single user `u` on calendar date `d`. This transforms irregular, asynchronous event streams into structured tabular feature vectors suitable for multi-agent evaluation.

## Scale & Distribution

In our standardized evaluation partition (Test Set):
- **Total Sessions:** `153,307` user-days
- **Benign Sessions:** `153,291` (`99.9896%`)
- **Exfiltration Sessions:** `16` (`0.0104%`)

> [!IMPORTANT]
> **Extreme Class Imbalance**
> The dataset features an extreme imbalance (~1:9,500), reflecting real-world operational security environments where malicious exfiltration is exceptionally rare compared to benign daily workflows. Standard accuracy is meaningless here; performance must be evaluated using precision-recall metrics and high-recall triage thresholds.

---

**See also:** [[Feature Engineering]], [[Data Preprocessing]], [[Labeling Strategy]]
