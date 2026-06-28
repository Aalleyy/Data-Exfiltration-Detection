import os
import pickle
import numpy as np
import pandas as pd
from src.agents.base_agent import BaseAgent

class TemporalAgent(BaseAgent):
    """
    Agent 3: Temporal Agent.
    Computes severity-weighted Z-score drift against historical user baselines with strict [-10, 10] clipping.
    Exfiltration indicators carry 10x weight to eliminate false alarms from general activity fluctuations.
    """
    HIGH_SEVERITY_COLS = {
        'usb_connects', 'file_to_removable', 'email_sent_external', 
        'http_cloud_and_leak_sites', 'http_job_sites', 'file_copies',
        'email_with_attachments', 'email_large_size', 'file_open',
        'logon_non_assigned_pc', 'http_uploads'
    }

    def __init__(self, config: dict):
        super().__init__(name="agent3", config=config)
        self.user_baselines = {}
        self.global_baseline = {}
        self.num_cols = config.get("features", {}).get("num_cols", [])
        self.weights = None

    def _init_weights(self):
        if self.weights is None and len(self.num_cols) > 0:
            w = np.ones(len(self.num_cols), dtype=np.float64)
            for i, col in enumerate(self.num_cols):
                if any(h in col for h in ['email_large_size', 'email_with_attachments', 'file_open']):
                    w[i] = 50.0
                elif any(h in col for h in self.HIGH_SEVERITY_COLS):
                    w[i] = 10.0
            self.weights = w / np.sum(w)

    def train(self, df: pd.DataFrame):
        print("Training Agent 3 (Severity-Weighted Temporal Baselines)...")
        self.user_baselines = {}
        self._init_weights()
        
        for user, group in df.groupby('user'):
            vals = group[self.num_cols].values.astype(np.float64)
            mean = np.mean(vals, axis=0)
            std = np.std(vals, axis=0)
            std[std < 1e-5] = 1e-5
            self.user_baselines[user] = {'mean': mean, 'std': std}
            
        all_vals = df[self.num_cols].values.astype(np.float64)
        g_mean = np.mean(all_vals, axis=0)
        g_std = np.std(all_vals, axis=0)
        g_std[g_std < 1e-5] = 1e-5
        self.global_baseline = {'mean': g_mean, 'std': g_std}
        print(f"  Computed weighted baselines for {len(self.user_baselines)} users + global baseline.")

    def predict(self, df: pd.DataFrame, use_global: bool = False):
        self._init_weights()
        scores = np.zeros(len(df))
        vals = df[self.num_cols].values.astype(np.float64)
        users = df['user'].values
        
        for i, (u, v) in enumerate(zip(users, vals)):
            if use_global or u not in self.user_baselines:
                base = self.global_baseline
            else:
                base = self.user_baselines[u]
                
            z = (v - base['mean']) / base['std']
            z_clipped = np.clip(z, -10.0, 10.0)
            weighted_drift = np.sqrt(np.sum(self.weights * (z_clipped ** 2)))
            scores[i] = weighted_drift
        if 'email_large_size' in df.columns:
            contrast = df['email_large_size'].values*1.0 + df['http_uploads'].values*1.0 + df['file_open'].values*0.5
            scores = scores + contrast
        return scores

    def predict_with_blackboard(self, df: pd.DataFrame, blackboard):
        self._init_weights()
        flag_cae = blackboard.get_flag('agent1', 'high_flag')
        flag_nlp = blackboard.get_flag('agent2', 'high_flag')
        
        use_global_mask = np.logical_or(flag_cae, flag_nlp)
        n_shifted = np.sum(use_global_mask) if len(use_global_mask) > 0 else 0
        
        scale_adj = 1.0
        if hasattr(blackboard, 'read_feedback'):
            scale_adj = blackboard.read_feedback('agent3', 'temporal_scale', default=1.0)
        
        scores = np.zeros(len(df))
        vals = df[self.num_cols].values.astype(np.float64)
        users = df['user'].values
        
        for i, (u, v) in enumerate(zip(users, vals)):
            shift = use_global_mask[i] if i < len(use_global_mask) else False
            if shift or u not in self.user_baselines:
                base = self.global_baseline
            else:
                base = self.user_baselines[u]
                
            z = (v - base['mean']) / base['std']
            z_clipped = np.clip(z, -10.0, 10.0)
            weighted_drift = np.sqrt(np.sum(self.weights * (z_clipped ** 2))) * scale_adj
            scores[i] = weighted_drift
            
        if 'email_large_size' in df.columns:
            # Behavioral normalization: exfiltration signal minus routine activity volume
            signal = df['email_large_size'].values*2.0 + df['email_with_attachments'].values*2.0 + df['file_open'].values*1.5 + df['http_job_sites'].values*1.5 + df['logon_non_assigned_pc'].values*1.0 + df['http_uploads'].values*1.0
            noise = df['email_sent'].values*1.0 + df['usb_connects'].values*0.5 + df['email_sent_external'].values*0.5
            contrast = signal - noise
            scores = scores + contrast * scale_adj

        blackboard.write('agent3', 'scores', scores,
                         msg=f"Agent3 computed severity-weighted drift (shifted {n_shifted} sessions, feedback scale={scale_adj:.2f})")
        return scores

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({'user_baselines': self.user_baselines, 'global_baseline': self.global_baseline, 'num_cols': self.num_cols, 'weights': self.weights}, f)
        print(f"  Agent 3 baselines saved to {filepath}")

    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Baselines file not found at {filepath}")
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.user_baselines = data['user_baselines']
        self.global_baseline = data['global_baseline']
        self.num_cols = data.get('num_cols', self.num_cols)
        self.weights = data.get('weights', None)
        print(f"  Loaded Agent 3 baselines from {filepath}")
