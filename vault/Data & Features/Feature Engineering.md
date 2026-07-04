---
tags: [data, features]
aliases: [feature-engineering, features, 31-d-space, tabular-features]
---

# 🛠️ Feature Engineering Pipeline

## Overview

The feature engineering pipeline (`src/data/feature_engineer.py`) transforms raw, asynchronous CSV event logs into a clean, **31-dimensional continuous feature space** representing user-day behavioral profiles.

## Feature Breakdown by Category

### 1. Authentication & Session Dynamics (`logon.csv`) — 5 features
| Feature | Description |
|---|---|
| `logon_after_hours` | Count of logon events outside normal hours (before 07:00 or after 19:00) |
| `logon_weekend` | Count of logon events occurring on Saturday or Sunday |
| `session_duration_hours` | Total active workday span (`last_logoff_hour - first_logon_hour`) |
| `logon_non_assigned_pc` | Binary indicator (1/0) if user logged into a workstation other than their primary baseline PC |
| *Note* | `unique_pcs_logon` is computed during aggregation to assist PC baseline resolution |

### 2. Removable Media (`device.csv`) — 2 features
| Feature | Description |
|---|---|
| `usb_connects` | Total count of thumb drive / USB connection events |
| `usb_after_hours` | Count of USB connection events outside normal working hours |

### 3. File Operations (`file.csv`) — 4 features
| Feature | Description |
|---|---|
| `file_open` | Count of file open/read operations |
| `file_copy` | Count of file copy/duplicate operations |
| `file_to_removable` | Count of files copied directly to removable media paths (`D:\`, `E:\`, etc. or explicit flag) |
| `file_after_hours` | Count of file operations outside normal working hours |

### 4. Email Communication (`email.csv`) — 6 features
| Feature | Description |
|---|---|
| `email_sent` | Total emails sent by the user |
| `email_sent_external` | Count of emails sent to external domains (not `@dtaa.com`) |
| `email_with_attachments` | Count of sent emails containing non-empty attachments |
| `email_large_size` | Count of emails exceeding `100,000` bytes in total message size |
| `email_to_self_external` | Count of emails sent to personal external email addresses matching the user's name/ID |
| `email_after_hours` | Count of emails sent outside normal working hours |

### 5. Web & Cloud Activity (`http.csv`) — 5 features
| Feature | Description |
|---|---|
| `http_count` | Total web URLs visited |
| `http_uploads` | Count of HTTP requests involving file uploads or POST form submissions |
| `http_job_sites` | Visits to job search portals (`monster`, `careerbuilder`, `indeed`, `glassdoor`, `linkedin/jobs`) |
| `http_cloud_and_leak_sites` | Visits to cloud storage or whistleblowing sites (`wikileaks`, `dropbox`, `mega.nz`, `pastebin`) |
| `http_after_hours` | Count of HTTP requests outside normal working hours |

### 6. Aggregate Activity Ratios — 2 features
| Feature | Description |
|---|---|
| `total_events` | Sum of all primary activity counts (`logon_after_hours + usb_connects + file_open + email_sent + http_count`) |
| `after_hours_ratio` | Proportion of total activity occurring after hours (`all_after_hours_events / max(1, total_events)`) |

### 7. Historical 30-Day Rolling Z-Scores — 7 features
To capture immediate behavioral shifts relative to a user's recent habits, a 30-day rolling mean ($\mu_{30}$) and standard deviation ($\sigma_{30}$) are computed per user for key risk indicators:

$$z = \frac{x - \mu_{30}}{\sigma_{30} + \epsilon}$$

| Feature | Target Metric |
|---|---|
| `z_logon_after_hours` | Rolling deviation in after-hours logins |
| `z_http_cloud_and_leak_sites` | Rolling deviation in cloud/leak site visits |
| `z_email_sent_external` | Rolling deviation in external email volume |
| `z_usb_connects` | Rolling deviation in USB usage |
| `z_file_to_removable` | Rolling deviation in removable media file transfers |
| `z_file_copy` | Rolling deviation in mass file copying |
| `z_after_hours_ratio` | Rolling deviation in overall after-hours work proportion |
| `z_total_events` | Rolling deviation in total daily event velocity |

## Stream Processing Architecture

To handle massive multi-gigabyte log files efficiently without memory exhaustion, the pipeline streams high-volume event tables (`email.csv` and `http.csv`) in chunks of `500,000` rows using `pandas.read_csv(..., chunksize=500000)`, aggregating user-day counts incrementally.

---

**See also:** [[Dataset Overview]], [[Data Preprocessing]], [[Configuration Reference]]
