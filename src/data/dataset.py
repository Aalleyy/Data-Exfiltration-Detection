import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

def prepare_and_package_datasets(df: pd.DataFrame, num_cols: list, config: dict):
    """
    Sorts strictly chronologically, splits into Train (<=2010-12-31), Val (2011-01-01..2011-03-31), Test (>2011-03-31).
    Applies log1p count stabilization and StandardScaler fit strictly on Train.
    Packages outputs into datasets.pkl and user_mapping.pkl.
    """
    print("Sorting sessions strictly by date...")
    df['cal_date_dt'] = pd.to_datetime(df['cal_date'])
    df.sort_values(['cal_date_dt', 'user'], inplace=True)
    
    train_mask = df['cal_date_dt'] <= pd.to_datetime("2010-12-31")
    val_mask = (df['cal_date_dt'] >= pd.to_datetime("2011-01-01")) & (df['cal_date_dt'] <= pd.to_datetime("2011-03-31"))
    test_mask = df['cal_date_dt'] > pd.to_datetime("2011-03-31")
    
    train_df = df[train_mask].copy().reset_index(drop=True)
    val_df = df[val_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)
    
    print(f"Chronological split:\n  Train (<=2010-12-31): {len(train_df):,} sessions\n  Val (Q1 2011): {len(val_df):,} sessions\n  Test (>Q1 2011): {len(test_df):,} sessions")
    
    # Log1p transformation
    print("Applying log1p count stabilization...")
    X_train_log = np.log1p(np.maximum(0, train_df[num_cols].values.astype(np.float32)))
    X_val_log = np.log1p(np.maximum(0, val_df[num_cols].values.astype(np.float32)))
    X_test_log = np.log1p(np.maximum(0, test_df[num_cols].values.astype(np.float32)))
    
    # StandardScaler fit strictly on Train
    print("Fitting StandardScaler strictly on Train partition...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_log).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_log).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_log).astype(np.float32)
    
    scaler_path = config.get("data", {}).get("scaler_path", "models/scaler.pkl")
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Saved scaler to {scaler_path}")
    
    # User mapping
    unique_users = sorted(df['user'].unique().tolist())
    user_mapping = {u: i for i, u in enumerate(unique_users)}
    
    datasets = {
        'train_features': X_train_scaled, 'val_features': X_val_scaled, 'test_features': X_test_scaled,
        'train_labels': train_df['is_insider'].values.astype(np.float32),
        'val_labels': val_df['is_insider'].values.astype(np.float32),
        'test_labels': test_df['is_insider'].values.astype(np.float32),
        'train_user_ids': train_df['user'].values, 'val_user_ids': val_df['user'].values, 'test_user_ids': test_df['user'].values,
        'train_dates': train_df['cal_date'].values, 'val_dates': val_df['cal_date'].values, 'test_dates': test_df['cal_date'].values,
        'feature_columns': num_cols
    }
    
    datasets_pkl = config.get("data", {}).get("processed_datasets_pkl", "data/processed/datasets.pkl")
    user_map_pkl = config.get("data", {}).get("user_mapping_pkl", "data/processed/user_mapping.pkl")
    os.makedirs(os.path.dirname(datasets_pkl), exist_ok=True)
    
    with open(datasets_pkl, 'wb') as f:
        pickle.dump(datasets, f)
    with open(user_map_pkl, 'wb') as f:
        pickle.dump(user_mapping, f)
        
    print(f"Saved packaged datasets to {datasets_pkl}")
    print(f"Saved user mapping to {user_map_pkl}")
    return datasets, user_mapping

def get_data_loaders(X_train, X_test, batch_size=256, num_workers=4, pin_memory=True):
    train_tensor = torch.FloatTensor(X_train)
    test_tensor = torch.FloatTensor(X_test)
    
    train_dataset = TensorDataset(train_tensor, train_tensor)
    test_dataset = TensorDataset(test_tensor, test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, test_loader
