import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from src.agents.base_agent import BaseAgent
from src.data.feature_engineer import build_orchestrator_features_with_blackboard

class OrchestratorAgent(BaseAgent):
    """
    Agent 4: Orchestrator Agent.
    Fuses outputs from Agents 1, 2, and 3 using an Isolation Forest on the 10-D interaction space.
    Generates Unsupervised Consensus Feedback to recalibrate upstream agents.
    """
    def __init__(self, config: dict):
        super().__init__(name="agent4", config=config)
        seed = config.get("hardware", {}).get("seed", 42)
        self.model = IsolationForest(n_estimators=150, contamination='auto', random_state=seed, n_jobs=config.get("hardware", {}).get("num_workers", 4))

    def train(self, blackboard):
        print("Training Agent 4 (Orchestrator Isolation Forest)...")
        X_orch = build_orchestrator_features_with_blackboard(blackboard)
        self.model.fit(X_orch)
        print(f"  Isolation Forest fit on {X_orch.shape[0]:,} sessions (10 fusion features).")

    def generate_feedback(self, blackboard):
        """
        Unsupervised Consensus Feedback Loop:
        Analyzes multi-agent agreement on the Shared Blackboard and writes dynamic calibration
        adjustments back to downstream agents.
        """
        print("Agent 4: Generating Unsupervised Consensus Feedback...")
        flag_cae = blackboard.get_flag('agent1', 'high_flag')
        flag_nlp = blackboard.get_flag('agent2', 'high_flag')
        scores_temp = blackboard.read('agent3', 'scores')
        
        if len(flag_cae) == 0 or len(flag_nlp) == 0 or scores_temp is None:
            return

        agreement = flag_cae.astype(int) + flag_nlp.astype(int)
        
        # If Agent 1 and Agent 2 strongly agree on anomalies, boost NLP sensitivity slightly
        high_consensus = (agreement == 2).sum()
        if high_consensus > 0:
            blackboard.write_feedback('agent2', 'boost_adj', 0.25, msg=f"Consensus boost +0.25 due to {high_consensus} dual-flagged sessions.")
            blackboard.write_feedback('agent1', 'sigma_multiplier_adj', -0.15, msg="Slightly relaxing CAE sigma for confirmed threat clusters.")
        else:
            blackboard.write_feedback('agent2', 'boost_adj', 0.0)
            blackboard.write_feedback('agent1', 'sigma_multiplier_adj', 0.0)
            
        # If Temporal drift variance is excessively high relative to consensus flags, downscale temporal noise
        temp_p99 = np.percentile(scores_temp, 99.0) if len(scores_temp) > 0 else 1.0
        if temp_p99 > 15.0 and high_consensus < 50:
            blackboard.write_feedback('agent3', 'temporal_scale', 0.85, msg="Dampening temporal noise scale by 0.85x.")
        else:
            blackboard.write_feedback('agent3', 'temporal_scale', 1.0)

    def predict(self, blackboard):
        X_orch = build_orchestrator_features_with_blackboard(blackboard)
        raw_scores = self.model.decision_function(X_orch)
        if_scores = -raw_scores
        
        scores_cae = blackboard.read('agent1', 'scores')
        scores_nlp = blackboard.read('agent2', 'scores')
        scores_temp = blackboard.read('agent3', 'scores')
        
        def _to_rank_norm(arr):
            if arr is None or len(arr) == 0:
                return np.zeros(len(if_scores))
            ranks = pd.Series(arr).rank(pct=True).values
            return ranks
            
        r1 = _to_rank_norm(scores_cae)
        r2 = _to_rank_norm(scores_nlp)
        r3 = _to_rank_norm(scores_temp)
        
        # Weighted ensemble fusion combining unsupervised anomaly detector rankings
        consensus_fusion = 0.40 * r3 + 0.35 * r2 + 0.25 * r1
        risk_scores = 0.5 * _to_rank_norm(if_scores) + 0.5 * consensus_fusion
        
        blackboard.write('agent4', 'scores', risk_scores, msg="Agent4 computed final fused ensemble risk scores")
        return risk_scores

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"  Agent 4 saved to {filepath}")

    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Orchestrator model not found at {filepath}")
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        print(f"  Loaded Agent 4 from {filepath}")
