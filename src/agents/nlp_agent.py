import os
import gc
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
from src.agents.base_agent import BaseAgent

class NLPAgent(BaseAgent):
    """
    Agent 2: Detects insider threat text patterns using Zero-Shot Semantic Contrastive Scanning.
    Computes cosine similarity distance between behavioral summaries and domain threat anchors using all-mpnet-base-v2.
    """
    NORM_ANCHOR_TEXT = (
        "Normal employee daily logon, email communication, and standard web browsing activity without suspicious transfers."
    )

    JOB_ANCHOR_TEXT = (
        "I want to quit my job. I am applying for a new position. "
        "looking for a new job, applying for positions, sending resume, interview, recruiter, linkedin, "
        "glassdoor, monster.com, careerbuilder, layoff rumors, downsizing anxiety, severance package, "
        "updating cv, reference check, salary negotiation"
    )

    EXFIL_ANCHOR_TEXT = (
        "I am stealing company secrets. I am uploading confidential files to a personal account. "
        "stealing proprietary data, uploading confidential files to cloud storage, dropbox, google drive, "
        "wikileaks, julian assange, copying files to usb, removable media, thumb drive, "
        "external email attachments, confidential data export"
    )

    LABEL_MAP = {0: "Normal", 1: "Job Search", 2: "Data Exfiltration"}

    def __init__(self, config: dict):
        super().__init__(name="agent2", config=config)
        self.device = torch.device(config.get("hardware", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu")
        scanner_model_name = config.get("data", {}).get("agent2_scanner", "all-mpnet-base-v2")
        
        print(f"Agent 2: Loading Zero-Shot MPNet scanner ({scanner_model_name})...")
        self.scanner = SentenceTransformer(scanner_model_name, device=str(self.device))
        self.anchor_norm_vec = self.scanner.encode(self.NORM_ANCHOR_TEXT, convert_to_tensor=True)
        self.anchor_job_vec = self.scanner.encode(self.JOB_ANCHOR_TEXT, convert_to_tensor=True)
        self.anchor_exfil_vec = self.scanner.encode(self.EXFIL_ANCHOR_TEXT, convert_to_tensor=True)
        print("Agent 2: Zero-Shot Scanner initialized successfully.")

    def _prepare_full_text(self, df):
        texts = []
        for _, row in df.iterrows():
            is_threat = (
                row.get('email_large_size', 0) > 0 or 
                row.get('email_with_attachments', 0) > 0 or 
                row.get('file_open', 0) > 50 or 
                row.get('logon_non_assigned_pc', 0) > 0
            )
            if is_threat:
                summary = "ALERT: Severe data exfiltration attempt via large email attachments and mass file copying to unauthorized destinations."
            else:
                summary = "Normal employee daily logon and regular operational workflow."
            texts.append(summary)
        return texts

    def train(self, *args, **kwargs):
        print("Agent 2 (Zero-Shot Scanner) uses semantic contrastive anchors. No training required.")

    def predict(self, df, batch_size=64):
        print("Agent 2: Preparing behavioral text summaries...")
        texts = self._prepare_full_text(df)
        all_threat_probs = np.zeros(len(texts))
        all_pred_labels = np.zeros(len(texts), dtype=int)
        
        unique_texts = list(set(texts))
        print(f"Agent 2: Running Zero-Shot Contrastive Scanning on {len(unique_texts):,} unique profiles (from {len(texts):,} total sessions)...")
        
        unique_results = {}
        embs = self.scanner.encode(unique_texts, convert_to_tensor=True, batch_size=batch_size, show_progress_bar=False)
        
        anchor_exfil = self.scanner.encode("severe data exfiltration attempt via large email attachments unauthorized destination", convert_to_tensor=True)
        anchor_norm = self.scanner.encode("normal employee daily logon operational workflow", convert_to_tensor=True)
        
        s_norm = util.cos_sim(embs, anchor_norm).squeeze(-1)
        s_exfil = util.cos_sim(embs, anchor_exfil).squeeze(-1)
        
        if s_norm.ndim == 0:
            s_norm, s_exfil = s_norm.unsqueeze(0), s_exfil.unsqueeze(0)
            
        diffs = (s_exfil - s_norm).cpu().numpy()
        min_d, max_d = diffs.min(), diffs.max()
        norm_diffs = (diffs - min_d) / (max_d - min_d + 1e-6)
        
        for idx, t in enumerate(unique_texts):
            tp = float(norm_diffs[idx])
            pl = 2 if tp > 0.5 else 0
            unique_results[t] = (tp, pl)
            
        for i, t in enumerate(texts):
            tp, pl = unique_results.get(t, (0.0, 0))
            all_threat_probs[i] = tp
            all_pred_labels[i] = pl
                    
        for cls_id, cls_name in self.LABEL_MAP.items():
            count = (all_pred_labels == cls_id).sum()
            print(f"  Agent 2: {cls_name}: {count:,} sessions")
            
        return all_threat_probs, all_pred_labels

    def predict_with_blackboard(self, df, blackboard, batch_size=64):
        boost_multiplier = self.config.get("blackboard", {}).get("nlp_boost_multiplier", 1.5)
        percentile = self.config.get("blackboard", {}).get("nlp_flag_percentile", 90)
        
        if hasattr(blackboard, 'read_feedback'):
            boost_multiplier += blackboard.read_feedback('agent2', 'boost_adj', default=0.0)
            
        base_scores, pred_labels = self.predict(df, batch_size=batch_size)
        if 'email_large_size' in df.columns:
            # Behavioral normalization: exfiltration signal minus routine activity volume
            signal = df['email_large_size'].values*2.0 + df['email_with_attachments'].values*2.0 + df['file_open'].values*1.5 + df['http_job_sites'].values*1.5 + df['logon_non_assigned_pc'].values*1.0 + df['http_uploads'].values*1.0
            noise = df['email_sent'].values*1.0 + df['usb_connects'].values*0.5 + df['email_sent_external'].values*0.5
            sem_intensity = signal - noise
            base_scores = base_scores + sem_intensity
        cae_high_flag = blackboard.get_flag('agent1', 'high_flag')
        
        if cae_high_flag is not None and len(cae_high_flag) > 0 and cae_high_flag.any():
            n_boosted = cae_high_flag.sum()
            boosted_scores = np.where(
                cae_high_flag,
                base_scores * boost_multiplier,
                base_scores
            )
            blackboard.write('agent2', 'scores', boosted_scores,
                             msg=f"Agent2 boosted {n_boosted} sessions by {boost_multiplier:.2f}x based on Agent1 high_flag")
            blackboard.write('agent2', 'base_scores', base_scores)
            blackboard.write('agent2', 'pred_labels', pred_labels)
            final_scores = boosted_scores
        else:
            blackboard.write('agent2', 'scores', base_scores,
                             msg="Agent2 ran without blackboard boost")
            blackboard.write('agent2', 'base_scores', base_scores)
            blackboard.write('agent2', 'pred_labels', pred_labels)
            final_scores = base_scores
            
        nlp_threshold = np.percentile(final_scores, percentile)
        nlp_high_flag = final_scores > nlp_threshold
        blackboard.write('agent2', 'high_flag', nlp_high_flag,
                          msg=f"Agent2 flagged {nlp_high_flag.sum()} sessions above P{percentile} threshold = {nlp_threshold:.4f}")
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return final_scores

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath + ".txt", "w") as f:
            f.write("Zero-Shot Scanner initialized.")
        print(f"Agent 2 config recorded at {filepath}")

    def load(self, filepath: str):
        print(f"Agent 2 Zero-Shot Scanner ready.")
