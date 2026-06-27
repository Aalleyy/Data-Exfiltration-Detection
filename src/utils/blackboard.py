import numpy as np

class SharedBlackboard:
    """
    Shared Blackboard Communication Bus for Multi-Agent System.
    Stores intermediate anomaly scores, binary high-risk flags, diagnostic messages,
    and inter-agent unsupervised consensus feedback calibration parameters.
    """
    def __init__(self):
        self.state = {}
        self.messages = []
        self.feedback = {}

    def write(self, agent_name: str, key: str, value, msg: str = None):
        if agent_name not in self.state:
            self.state[agent_name] = {}
        self.state[agent_name][key] = value
        if msg:
            self.messages.append(f"[{agent_name.upper()}] {msg}")

    def read(self, agent_name: str, key: str):
        return self.state.get(agent_name, {}).get(key, None)

    def get_flag(self, agent_name: str, flag_key: str = "high_flag"):
        val = self.read(agent_name, flag_key)
        if val is None:
            return np.array([], dtype=bool)
        return val

    def write_feedback(self, target_agent: str, param_key: str, value, msg: str = None):
        if target_agent not in self.feedback:
            self.feedback[target_agent] = {}
        self.feedback[target_agent][param_key] = value
        if msg:
            self.messages.append(f"[FEEDBACK -> {target_agent.upper()}] {msg}")

    def read_feedback(self, target_agent: str, param_key: str, default=None):
        return self.feedback.get(target_agent, {}).get(param_key, default)

    def get_messages(self):
        return self.messages

    def print_messages(self):
        print("\n--- Blackboard Messages ---")
        for m in self.messages:
            print("  " + m)
