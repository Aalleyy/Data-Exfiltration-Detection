import os
import pickle
import numpy as np
from sklearn.ensemble import IsolationForest
from src.agents.base_agent import BaseAgent
from src.data.feature_engineer import build_orchestrator_features_with_blackboard

class OrchestratorAgent(BaseAgent):
    """
    Agent 4: Orchestrator Agent.
    Fuses outputs from Agents 1, 2, and 3 using an Isolation Forest on the 10-D interaction space.
    """
    def __init__(self, config: dict):
        super().__init__(name="agent4", config=config)
        seed = config.get("hardware", {}).get("seed", 42)
        self.model = IsolationForest(n_estimators=100, contamination='auto', random_state=seed, n_jobs=config.get("hardware", {}).get("num_workers", 4))

    def train(self, blackboard):
        print("Training Agent 4 (Orchestrator Isolation Forest)...")
        X_orch = build_orchestrator_features_with_blackboard(blackboard)
        self.model.fit(X_orch)
        print(f"  Isolation Forest fit on {X_orch.shape[0]:,} sessions (10 fusion features).")

    def predict(self, blackboard):
        X_orch = build_orchestrator_features_with_blackboard(blackboard)
        raw_scores = self.model.decision_function(X_orch)
        # Invert decision function so higher score = higher anomaly risk
        risk_scores = -raw_scores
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
