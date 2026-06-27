import os
import pickle
import numpy as np
import pandas as pd
from src.agents.base_agent import BaseAgent

class TemporalAgent(BaseAgent):
    """
    Agent 3: Temporal Agent.
    Computes historical user baseline vs global baseline Z-scores with strict [-10, 10] clipping and RMS aggregation.
    Shifts from user-specific to global baselines when triggered by blackboard flags.
    """
    def __init__(self, config: dict):
        super().__init__(name="agent3", config=config)
        self.user_baselines = {}
        self.global_baseline = {}
        self.num_cols = config.get("features", {}).get("num_cols", [])

    def train(self, df: pd.DataFrame):
        print("Training Agent 3 (Temporal Baselines)...")
        self.user_baselines = {}
        
        # User baselines
        for user, group in df.groupby('user'):
            vals = group[self.num_cols].values
            mean = np.mean(vals, axis=0)
            std = np.std(vals, axis=0)
            std[std < 1e-5] = 1e-5
            self.user_baselines[user] = {'mean': mean, 'std': std}
            
        # Global baselines
        all_vals = df[self.num_cols].values
        g_mean = np.mean(all_vals, axis=0)
        g_std = np.std(all_vals, axis=0)
        g_std[g_std < 1e-5] = 1e-5
        self.global_baseline = {'mean': g_mean, 'std': g_std}
        print(f"  Computed historical baselines for {len(self.user_baselines)} users + global baseline.")

    def predict(self, df: pd.DataFrame, use_global: bool = False):
        scores = np.zeros(len(df))
        vals = df[self.num_cols].values
        users = df['user'].values
        
        for i, (u, v) in enumerate(zip(users, vals)):
            if use_global or u not in self.user_baselines:
                base = self.global_baseline
            else:
                base = self.user_baselines[u]
                
            z = (v - base['mean']) / base['std']
            # Strict [-10.0, 10.0] clipping per architectural constraint
            z_clipped = np.clip(z, -10.0, 10.0)
            # RMS aggregation
            rms = np.sqrt(np.mean(z_clipped ** 2))
            scores[i] = rms
        return scores

    def predict_with_blackboard(self, df: pd.DataFrame, blackboard):
        flag_cae = blackboard.get_flag('agent1', 'high_flag')
        flag_nlp = blackboard.get_flag('agent2', 'high_flag')
        
        # Trigger global baseline shift if either Agent 1 or Agent 2 flagged high
        use_global_mask = np.logical_or(flag_cae, flag_nlp)
        n_shifted = np.sum(use_global_mask) if len(use_global_mask) > 0 else 0
        
        scores = np.zeros(len(df))
        vals = df[self.num_cols].values
        users = df['user'].values
        
        for i, (u, v) in enumerate(zip(users, vals)):
            shift = use_global_mask[i] if i < len(use_global_mask) else False
            if shift or u not in self.user_baselines:
                base = self.global_baseline
            else:
                base = self.user_baselines[u]
                
            z = (v - base['mean']) / base['std']
            z_clipped = np.clip(z, -10.0, 10.0)
            scores[i] = np.sqrt(np.mean(z_clipped ** 2))
            
        blackboard.write('agent3', 'scores', scores,
                         msg=f"Agent3 computed temporal Z-score RMS (shifted {n_shifted} sessions to global baseline)")
        return scores

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({'user_baselines': self.user_baselines, 'global_baseline': self.global_baseline, 'num_cols': self.num_cols}, f)
        print(f"  Agent 3 baselines saved to {filepath}")

    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Baselines file not found at {filepath}")
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.user_baselines = data['user_baselines']
        self.global_baseline = data['global_baseline']
        self.num_cols = data.get('num_cols', self.num_cols)
        print(f"  Loaded Agent 3 baselines from {filepath}")
