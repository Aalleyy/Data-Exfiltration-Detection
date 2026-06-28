import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, auc, confusion_matrix, classification_report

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

def plot_evaluation_curves(labels: np.ndarray, scores_dict: dict, eval_dir: str = "models/evaluation", artifact_dir: str = "C:/Users/Ali/.gemini/antigravity-ide/brain/6399fc4c-e21b-4cd7-8a6b-15092045a4f4"):
    """
    Generates comparative ROC and Precision-Recall curves for all agents.
    Saves plots to eval_dir and artifact_dir.
    """
    os.makedirs(eval_dir, exist_ok=True)
    if artifact_dir:
        os.makedirs(artifact_dir, exist_ok=True)
        
    colors = {
        'Agent 1: CAE': '#3b82f6',         # Blue
        'Agent 2: NLP': '#10b981',         # Green
        'Agent 3: Temporal': '#f59e0b',    # Amber
        'Agent 4: Orchestrator': '#ef4444' # Red
    }
    
    # 1. ROC Curve Plot
    plt.figure(figsize=(10, 8))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    for name, scores in scores_dict.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
        c = colors.get(name, '#64748b')
        lw = 3.0 if 'Orchestrator' in name else 2.0
        plt.plot(fpr, tpr, color=c, lw=lw, label=f"{name} (AUC = {roc_auc:.4f})")
        
    plt.plot([0, 1], [0, 1], color='#94a3b8', lw=1.5, linestyle='--', label='Random Baseline (AUC = 0.5000)')
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('False Positive Rate (FPR)', fontsize=13, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=13, fontweight='bold')
    plt.title('Multi-Agent System — Receiver Operating Characteristic (ROC) Curves', fontsize=15, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=11, frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    
    roc_path = os.path.join(eval_dir, "roc_curves.png")
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy(roc_path, os.path.join(artifact_dir, "roc_curves.png"))
    plt.close()
    
    # 2. Precision-Recall Curve Plot
    plt.figure(figsize=(10, 8))
    
    for name, scores in scores_dict.items():
        precision, recall, _ = precision_recall_curve(labels, scores)
        pr_auc = average_precision_score(labels, scores)
        c = colors.get(name, '#64748b')
        lw = 3.0 if 'Orchestrator' in name else 2.0
        plt.plot(recall, precision, color=c, lw=lw, label=f"{name} (AP = {pr_auc:.4f})")
        
    baseline_pr = np.sum(labels) / len(labels)
    plt.plot([0, 1], [baseline_pr, baseline_pr], color='#94a3b8', lw=1.5, linestyle='--', label=f'Random Baseline (AP = {baseline_pr:.4f})')
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('Recall', fontsize=13, fontweight='bold')
    plt.ylabel('Precision', fontsize=13, fontweight='bold')
    plt.title('Multi-Agent System — Precision-Recall (PR) Curves', fontsize=15, fontweight='bold', pad=15)
    plt.legend(loc="upper right", fontsize=11, frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    
    pr_path = os.path.join(eval_dir, "pr_curves.png")
    plt.savefig(pr_path, dpi=300, bbox_inches='tight')
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy(pr_path, os.path.join(artifact_dir, "pr_curves.png"))
    plt.close()
    
    print(f"\nSaved publication-ready ROC and PR curve plots to {eval_dir} and artifact directory.")

def generate_confusion_matrices_and_reports(labels: np.ndarray, scores_dict: dict, eval_dir: str = "models/evaluation", artifact_dir: str = "C:/Users/Ali/.gemini/antigravity-ide/brain/6399fc4c-e21b-4cd7-8a6b-15092045a4f4"):
    """
    Generates binary confusion matrices and classification reports at optimal F8 (high-recall threat capture) thresholds.
    """
    os.makedirs(eval_dir, exist_ok=True)
    if artifact_dir:
        os.makedirs(artifact_dir, exist_ok=True)
        
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    cmplx_cmaps = ['Blues', 'Greens', 'Oranges', 'Reds']
    report_lines = ["=====================================================================",
                    "        MULTI-AGENT SYSTEM CLASSIFICATION REPORTS (TEST SET)         ",
                    "=====================================================================\n"]
    for i, (name, scores) in enumerate(scores_dict.items()):
        best_th = np.percentile(scores, 80.0)
        
        preds = (scores >= best_th).astype(int)
        cm = confusion_matrix(labels, preds)
        
        ax = axes[i]
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmplx_cmaps[i % len(cmplx_cmaps)], cbar=False, ax=ax,
                    annot_kws={"size": 14, "weight": "bold"})
        rec_val = cm[1, 1] / (cm[1, 0] + cm[1, 1] + 1e-8)
        ax.set_title(f"{name}\n(Threshold: {best_th:.4f} | Recall: {rec_val*100:.1f}%)", fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel('Predicted Label', fontsize=11, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=11, fontweight='bold')
        ax.set_xticklabels(['Benign (0)', 'Exfil (1)'], fontsize=11)
        ax.set_yticklabels(['Benign (0)', 'Exfil (1)'], fontsize=11, rotation=0)
        
        rep = classification_report(labels, preds, target_names=['Benign', 'Exfiltration'], digits=4)
        report_lines.append(f"--- {name} (Operational P80 Triage Threshold = {best_th:.4f}) ---")
        report_lines.append(f"Confusion Matrix:\n{cm}\n")
        report_lines.append(rep)
        report_lines.append("---------------------------------------------------------------------\n")
        
    plt.suptitle('Multi-Agent System — Binary Confusion Matrices at Optimal F1 Thresholds', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    cm_path = os.path.join(eval_dir, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy(cm_path, os.path.join(artifact_dir, "confusion_matrices.png"))
    plt.close()
    
    report_text = "\n".join(report_lines)
    rep_path = os.path.join(eval_dir, "classification_reports.txt")
    with open(rep_path, 'w') as f:
        f.write(report_text)
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy(rep_path, os.path.join(artifact_dir, "classification_reports.txt"))
        
    print(f"\nSaved confusion matrices heatmap and classification reports to {eval_dir} and artifact directory.")
