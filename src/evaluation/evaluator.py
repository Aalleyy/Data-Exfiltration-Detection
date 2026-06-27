import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_f1_support

def evaluate_predictions(labels: np.ndarray, scores: np.ndarray, agent_name: str, eval_dir: str = "models/evaluation") -> dict:
    """
    Computes ROC-AUC and PR-AUC metrics for an agent's anomaly scores.
    Persists evaluation results to disk.
    """
    os.makedirs(eval_dir, exist_ok=True)
    
    # Handle edge case where labels have only one class
    if len(np.unique(labels)) < 2:
        print(f"  [{agent_name}] Warning: Only 1 class present in ground truth labels. Cannot compute AUC.")
        metrics = {'roc_auc': 0.0, 'pr_auc': 0.0}
    else:
        roc_auc = float(roc_auc_score(labels, scores))
        pr_auc = float(average_precision_score(labels, scores))
        metrics = {'roc_auc': roc_auc, 'pr_auc': pr_auc}
        print(f"  [{agent_name}] ROC-AUC: {roc_auc:.4f} | PR-AUC (AP): {pr_auc:.4f}")
        
    df_metrics = pd.DataFrame([metrics])
    out_path = os.path.join(eval_dir, f"{agent_name}_metrics.csv")
    df_metrics.to_csv(out_path, index=False)
    return metrics
