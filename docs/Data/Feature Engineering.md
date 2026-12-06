---
tags: [data]
aliases: [features, feature-extraction, feature-vector, 31-features]
---

# 🔩 Feature Engineering

## Overview

The feature engineering pipeline transforms raw enterprise log CSVs into a **31-dimensional feature vector** per user-day session. Features are grouped into 5 categories matching the raw data sources, plus 2 derived aggregate features and 8 rolling Z-score features.

**Source:** `src/data/feature_engineer.py`

## Feature Categories

### 1. Logon Features (5 features)

Extracted from `logon.csv` via `process_logon()`:

| Feature | Description | Exfiltration Signal |
|---|---|---|
| `logon_after_hours` | Count of logons outside 7AM–7PM | 🟡 Medium |
| `logon_weekend` | Count of weekend logons | 🟡 Medium |
| `session_duration_hours` | `last_logoff - first_logon` per day | 🟢 Low |
| `logon_non_assigned_pc` | Used a PC that isn't their primary assignment | 🔴 High |
| *(unique_pcs_logon)* | *(computed but not in final feature set)* | — |

> **Primary PC detection:** The most frequently used PC per user is established as their baseline. Any logon to a different machine sets `logon_non_assigned_pc = 1`.

### 2. USB/Device Features (2 features)

Extracted from `device.csv` via `process_device()`:

| Feature | Description | Exfiltration Signal |
|---|---|---|
| `usb_connects` | Count of USB device connect events | 🔴 High |
| `usb_after_hours` | USB connects outside business hours | 🔴 High |

### 3. File Access Features (4 features)

Extracted from `file.csv` via `process_file()`:

| Feature | Description | Exfiltration Signal |
|---|---|---|
| `file_open` | Count of file open operations | 🔴 High |
| `file_copy` | Count of file copy operations | 🔴 High |
| `file_to_removable` | Files copied to removable media (D:\–Z:\ heuristic) | 🔴 High |
| `file_after_hours` | File operations after hours | 🟡 Medium |

### 4. Email Features (6 features)

Extracted from `email.csv` via `process_email_stream()` (chunked at 500K rows):

| Feature | Description | Exfiltration Signal |
|---|---|---|
| `email_sent` | Total emails sent | 🟢 Low |
| `email_sent_external` | Emails to non-`@dtaa.com` addresses | 🔴 High |
| `email_with_attachments` | Emails with non-empty attachments + size > 0 | 🔴 High |
| `email_large_size` | Emails with size > 100KB | 🔴 High |
| `email_to_self_external` | Emails sent to external address matching user's name prefix | 🔴 High |
| `email_after_hours` | Emails sent after business hours | 🟡 Medium |

### 5. HTTP Features (5 features)

Extracted from `http.csv` via `process_http_stream()` (chunked at 500K rows):

| Feature | Description | Exfiltration Signal |
|---|---|---|
| `http_count` | Total web requests | 🟢 Low |
| `http_uploads` | URLs/content containing "upload" or "post" | 🔴 High |
| `http_job_sites` | Visits to monster, indeed, glassdoor, linkedin/jobs, careerbuilder | 🟡 Medium |
| `http_cloud_and_leak_sites` | Visits to wikileaks, dropbox, mega.nz, pastebin, mediafire | 🔴 High |
| `http_after_hours` | Web browsing after business hours | 🟡 Medium |

### 6. Derived Aggregate Features (2 features)

Computed post-merge:

| Feature | Formula |
|---|---|
| `total_events` | `logon_after_hours + usb_connects + file_open + email_sent + http_count` |
| `after_hours_ratio` | `(all_after_hours) / max(1, total_events)` |

### 7. Rolling Z-Score Features (8 features)

Computed via `compute_rolling_zscores()` using a 30-day per-user rolling window:

| Feature | Base Metric |
|---|---|
| `z_logon_after_hours` | `logon_after_hours` |
| `z_http_cloud_and_leak_sites` | `http_cloud_and_leak_sites` |
| `z_email_sent_external` | `email_sent_external` |
| `z_usb_connects` | `usb_connects` |
| `z_file_to_removable` | `file_to_removable` |
| `z_file_copy` | `file_copy` |
| `z_after_hours_ratio` | `after_hours_ratio` |
| `z_total_events` | `total_events` |

$$z_t = \frac{x_t - \mu_{30d}}{\sigma_{30d} + 10^{-5}}$$

## After-Hours Definition

A timestamp is considered **after-hours** if:
- Hour < 7:00 AM, OR
- Hour ≥ 7:00 PM

Weekend detection uses `dayofweek ∈ {5, 6}` (Saturday, Sunday).

## Streaming Architecture

Large CSVs (email, http) are processed in **500K-row chunks** to manage memory:

```python
for chunk in pd.read_csv("email.csv", chunksize=500000):
    # process chunk
    chunks.append(grouped)
merged = pd.concat(chunks).groupby(['user', 'cal_date']).sum().reset_index()
```

## Merge Strategy

All 5 feature category DataFrames are merged via **outer join** on `(user, cal_date)`, with missing values filled to `0`:

```python
df = merge(logon, device, on=['user','cal_date'], how='outer')
df = merge(df, file, ...)
df = merge(df, email, ...)
df = merge(df, http, ...).fillna(0)
```

---

**See also:** [[Dataset Overview]], [[Data Preprocessing]], [[Configuration Reference]]
