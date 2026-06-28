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
from src.evaluation.evaluator import evaluate_predictions, plot_evaluation_curves, generate_confusion_matrices_and_reports

def evaluate_pipeline():
    print("=== Step 3: Multi-Agent Evaluation & Fusion ===")
    config = load_config()
    set_seed(config.get("hardware", {}).get("seed", 42))
    
    datasets_pkl = config.get("data", {}).get("processed_datasets_pkl", "data/processed/datasets.pkl")
    with open(datasets_pkl, 'rb') as f:
        datasets = pickle.load(f)
        
    X_test = datasets['test_features']
    labels = datasets['test_labels']
    num_cols = datasets['feature_columns']
    
    _, test_loader = get_data_loaders(
        X_test, X_test,
        batch_size=config.get("training", {}).get("batch_size", 256),
        num_workers=config.get("hardware", {}).get("num_workers", 4),
        pin_memory=config.get("hardware", {}).get("pin_memory", True)
    )
    
    test_df = pd.DataFrame(X_test, columns=num_cols)
    test_df['user'] = datasets['test_user_ids']
    test_df['cal_date'] = datasets['test_dates']
    test_df['is_insider'] = labels
    
    agent1 = CAEAgent(config)
    agent1.load(config.get("data", {}).get("agent1_path", "models/agent1_cae_v10ds.pth"))
    
    agent2 = NLPAgent(config)
    agent2.load(config.get("data", {}).get("agent2_model_dir", "models/agent2_nlp"))
    
    agent3 = TemporalAgent(config)
    agent3.load(config.get("data", {}).get("agent3_path", "models/agent3_baselines_v10ds.pkl"))
    
    agent4 = OrchestratorAgent(config)
    agent4.load(config.get("data", {}).get("agent4_path", "models/agent4_orchestrator_v10ds.pkl"))
    
    print("\nRunning Pass 1: Independent Anomaly Scoring across Shared Blackboard...")
    blackboard = SharedBlackboard()
    scores1 = agent1.predict(test_loader, blackboard=blackboard)
    scores2 = agent2.predict_with_blackboard(test_df, blackboard, batch_size=64)
    scores3 = agent3.predict_with_blackboard(test_df, blackboard)
    scores4_pass1 = agent4.predict(blackboard)
    
    print("\nExecuting Agent 4 Unsupervised Consensus Feedback Generation...")
    agent4.generate_feedback(blackboard)
    
    print("\nRunning Pass 2: Feedback-Calibrated Anomaly Scoring across Shared Blackboard...")
    scores1 = agent1.predict(test_loader, blackboard=blackboard)
    scores2 = agent2.predict_with_blackboard(test_df, blackboard, batch_size=64)
    scores3 = agent3.predict_with_blackboard(test_df, blackboard)
    scores4 = agent4.predict(blackboard)
    
    eval_dir = config.get("data", {}).get("evaluation_dir", "models/evaluation")
    print("\nExtracting Final Evaluation Metrics:")
    evaluate_predictions(labels, scores1, "Agent1_CAE", eval_dir)
    evaluate_predictions(labels, scores2, "Agent2_NLP", eval_dir)
    evaluate_predictions(labels, scores3, "Agent3_Temporal", eval_dir)
    evaluate_predictions(labels, scores4, "Agent4_Orchestrator", eval_dir)
    
    scores_dict = {
        'Agent 1: CAE': scores1,
        'Agent 2: NLP': scores2,
        'Agent 3: Temporal': scores3,
        'Agent 4: Orchestrator': scores4
    }
    plot_evaluation_curves(labels, scores_dict, eval_dir)
    generate_confusion_matrices_and_reports(labels, scores_dict, eval_dir)
    
    blackboard.print_messages()
    print("=== Step 3 Completed Successfully ===\n")

if __name__ == "__main__":
    evaluate_pipeline()
