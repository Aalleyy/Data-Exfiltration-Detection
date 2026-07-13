---
tags: [data, pipeline]
aliases: [preprocessing, data-prep, scaling, splits]
---

# ⚙️ Data Preprocessing

## Pipeline Stage

This is **Step 1** of the [[Pipeline Overview|master pipeline]], executed by `scripts/01_preprocess.py`.

## Processing Steps

### 1. Feature Extraction

Calls `build_data_exfiltration_features()` to produce the raw 31-feature DataFrame from the 5 CSV log files. See [[Feature Engineering]] for full details.

### 2. Ground Truth Labeling

Calls `assign_ground_truth_labels()` to match user-day sessions against CERT r6.2 attack campaign windows. See [[Labeling Strategy]] for details.

### 3. Interim CSV Save

The full merged + labeled DataFrame is saved as:
```
data/processed/data_exfiltration_content_dataset_updated.csv
```

### 4. Chronological Splitting

Sessions are sorted by `cal_date` and split strictly by date:

| Partition | Condition | Purpose |
|---|---|---|
| Train | `cal_date ≤ 2010-12-31` | Model fitting |
| Validation | `2011-01-01 ≤ cal_date ≤ 2011-03-31` | Hyperparameter tuning |
| Test | `cal_date > 2011-03-31` | Final evaluation |

### 5. Log1p Transformation

All feature values are passed through `log1p` to stabilize count distributions:

$$x' = \log(1 + \max(0, x))$$

This compresses high-count features (e.g., `http_count` in the hundreds) while preserving zero values.

### 6. StandardScaler

A `sklearn.preprocessing.StandardScaler` is **fit strictly on the training partition**:

$$x'' = \frac{x' - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

The fitted scaler is serialized to `models/scaler.pkl` and applied (transform only) to validation and test sets.

> [!IMPORTANT]
> The scaler is fit **only on train data** to prevent data leakage. Validation and test partitions use `scaler.transform()` without re-fitting.

### 7. Output Artifacts

| File | Contents |
|---|---|
| `data/processed/datasets.pkl` | Scaled feature matrices, labels, user IDs, dates, column names |
| `data/processed/user_mapping.pkl` | `{user_id: integer_index}` mapping |
| `models/scaler.pkl` | Fitted StandardScaler object |

### `datasets.pkl` Structure

```python
{
    'train_features': np.array,      # (N_train, 31) float32
    'val_features': np.array,        # (N_val, 31) float32
    'test_features': np.array,       # (N_test, 31) float32
    'train_labels': np.array,        # (N_train,) float32 — binary 0/1
    'val_labels': np.array,
    'test_labels': np.array,
    'train_user_ids': np.array,      # string user IDs
    'val_user_ids': np.array,
    'test_user_ids': np.array,
    'train_dates': np.array,         # string dates 'YYYY-MM-DD'
    'val_dates': np.array,
    'test_dates': np.array,
    'feature_columns': list          # 31 column names
}
```

## DataLoader Construction

For Agent 1 (CAE), the scaled numpy arrays are wrapped into PyTorch DataLoaders:

```python
train_tensor = torch.FloatTensor(X_train)
train_dataset = TensorDataset(train_tensor, train_tensor)  # self-supervised: target = input
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, ...)
```

**Source:** `src/data/dataset.py` → `get_data_loaders()`

---

**See also:** [[Dataset Overview]], [[Feature Engineering]], [[Labeling Strategy]], [[Training Pipeline]]
