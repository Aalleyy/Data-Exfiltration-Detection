import os
import pickle
import numpy as np
import pandas as pd
from src.utils.helpers import load_config, set_seed
from src.utils.blackboard import SharedBlackboard
from src.data.dataset import get_data_loaders
from src.agents.cae_agent import CAEAgent
from src.agents.nlp_agent import NLPAgent
from src.agents.temporal_agent import TemporalAgent
from src.agents.orchestrator_agent import OrchestratorAgent

def train_models():
    print("=== Step 2: Multi-Agent Training ===")
    config = load_config()
    set_seed(config.get("hardware", {}).get("seed", 42))
    
    datasets_pkl = config.get("data", {}).get("processed_datasets_pkl", "data/processed/datasets.pkl")
    with open(datasets_pkl, 'rb') as f:
        datasets = pickle.load(f)
        
    X_train = datasets['train_features']
    X_test = datasets['test_features']
    train_loader, test_loader = get_data_loaders(
        X_train, X_test,
        batch_size=config.get("training", {}).get("batch_size", 256),
        num_workers=config.get("hardware", {}).get("num_workers", 4),
        pin_memory=config.get("hardware", {}).get("pin_memory", True)
    )
    
    # Reconstruct dataframe representation for agent training
    num_cols = datasets['feature_columns']
    train_df = pd.DataFrame(X_train, columns=num_cols)
    train_df['user'] = datasets['train_user_ids']
    train_df['cal_date'] = datasets['train_dates']
    train_df['is_insider'] = datasets['train_labels']
    
    # Train Agent 1
    agent1 = CAEAgent(config)
    agent1_path = config.get("data", {}).get("agent1_path", "models/agent1_cae_v10ds.pth")
    if os.path.exists(agent1_path):
        print(f"Loading pre-trained Agent 1 from {agent1_path}...")
        agent1.load(agent1_path)
    else:
        agent1.train(train_loader)
        agent1.save(agent1_path)
    
    # Agent 2
    agent2 = NLPAgent(config)
    agent2.train()
    agent2.save(config.get("data", {}).get("agent2_model_dir", "models/agent2_nlp"))
    
    # Train Agent 3
    agent3 = TemporalAgent(config)
    agent3.train(train_df)
    agent3.save(config.get("data", {}).get("agent3_path", "models/agent3_baselines_v10ds.pkl"))
    
    # Populate SharedBlackboard on Train set to fit Agent 4
    print("\nPopulating Shared Blackboard on Train set to train Orchestrator...")
    blackboard = SharedBlackboard()
    agent1.predict(train_loader, blackboard=blackboard)
    agent2.predict_with_blackboard(train_df, blackboard, batch_size=64)
    agent3.predict_with_blackboard(train_df, blackboard)
    
    # Train Agent 4
    agent4 = OrchestratorAgent(config)
    agent4.train(blackboard)
    agent4.save(config.get("data", {}).get("agent4_path", "models/agent4_orchestrator_v10ds.pkl"))
    print("=== Step 2 Completed Successfully ===\n")

if __name__ == "__main__":
    train_models()
