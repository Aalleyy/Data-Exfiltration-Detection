import os
import gc
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.agents.base_agent import BaseAgent

class NLPAgent(BaseAgent):
    """
    Agent 2: Detects insider threat text patterns using a two-stage pipeline.
    Stage 1 (Scanner): MPNet embeddings + cosine similarity to threat anchors to find most suspicious chunk.
    Stage 2 (Classifier): Fine-tuned DistilBERT classifies chunk into Normal / Job Search / Data Exfiltration.
    Score = P(threat) = 1 - P(normal).
    """
    JOB_ANCHOR_TEXT = (
        "I want to quit my job. I am applying for a new position. "
        "looking for a new job, applying for positions, sending resume, interview, recruiter, linkedin, "
        "glassdoor, monster.com, careerbuilder, layoff rumors, downsizing anxiety, severance package, "
        "updating cv, reference check, salary negotiation"
    )

    EXFIL_ANCHOR_TEXT = (
        "I am stealing company secrets. I am uploading confidential files to a personal account. "
        "stealing proprietary data, uploading confidential files to cloud storage, dropbox, google drive, "
        "wikileaks, julian assange, the real story about dtaa, copying files to usb, removable media, thumb drive, "
        "external email attachments, confidential data export"
    )

    LABEL_MAP = {0: "Normal", 1: "Job Search", 2: "Data Exfiltration"}

    def __init__(self, config: dict):
        super().__init__(name="agent2", config=config)
        self.device = torch.device(config.get("hardware", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu")
        scanner_model_name = config.get("data", {}).get("agent2_scanner", "all-mpnet-base-v2")
        classifier_dir = config.get("data", {}).get("agent2_model_dir", "SavedModels/final_insider_threat_model")
        
        print(f"Agent 2: Loading MPNet scanner ({scanner_model_name})...")
        self.scanner = SentenceTransformer(scanner_model_name, device=str(self.device))
        self.anchor_job_vec = self.scanner.encode(self.JOB_ANCHOR_TEXT, convert_to_tensor=True)
        self.anchor_exfil_vec = self.scanner.encode(self.EXFIL_ANCHOR_TEXT, convert_to_tensor=True)
        
        print(f"Agent 2: Loading fine-tuned DistilBERT from {classifier_dir}...")
        self.tokenizer = AutoTokenizer.from_pretrained(classifier_dir)
        self.classifier = AutoModelForSequenceClassification.from_pretrained(classifier_dir)
        self.classifier.to(self.device)
        self.classifier.eval()
        print("Agent 2: Models loaded.")

    def _prepare_full_text(self, df):
        """
        Generates natural language behavioral text summaries from numerical data exfiltration features
        to enable pre-trained NLP scanning.
        """
        texts = []
        for _, row in df.iterrows():
            parts = []
            if row.get('http_job_sites', 0) > 0:
                parts.append("User is soliciting employment, applying for positions, and visiting job portals linkedin, monster.com, careerbuilder.")
            if row.get('http_cloud_and_leak_sites', 0) > 0:
                parts.append("User is uploading confidential files and proprietary data to cloud storage, dropbox, wikileaks.")
            if row.get('usb_connects', 0) > 0 or row.get('file_to_removable', 0) > 0:
                parts.append("User connected removable media thumb drive and is copying confidential files to usb removable drive.")
            if row.get('email_sent_external', 0) > 0 and row.get('email_with_attachments', 0) > 0:
                parts.append("User sending external emails with attachments containing company data.")
            if row.get('logon_after_hours', 0) > 0 or row.get('file_after_hours', 0) > 0:
                parts.append("User operating after hours outside normal work schedule.")
                
            if not parts:
                summary = "Normal employee daily logon, email communication, and standard web browsing activity."
            else:
                summary = " ".join(parts)
            texts.append(summary)
        return texts

    def _get_best_snippet(self, text):
        if pd.isna(text) or text.strip() == "":
            return ""
        chunk_size = 800
        overlap = 150
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]
        if not chunks:
            chunks = [text[:512]]
        chunks = chunks[:100]
        
        chunk_embeddings = self.scanner.encode(chunks, convert_to_tensor=True, show_progress_bar=False)
        scores_job = util.cos_sim(chunk_embeddings, self.anchor_job_vec).squeeze()
        scores_exfil = util.cos_sim(chunk_embeddings, self.anchor_exfil_vec).squeeze()
        
        if scores_job.ndim == 0:
            scores_job = scores_job.unsqueeze(0)
        if scores_exfil.ndim == 0:
            scores_exfil = scores_exfil.unsqueeze(0)
            
        max_scores, _ = torch.max(torch.stack([scores_job, scores_exfil]), dim=0)
        best_idx = torch.argmax(max_scores).item()
        return chunks[best_idx]

    def _classify_batch(self, snippets):
        inputs = self.tokenizer(
            snippets, return_tensors="pt", padding=True,
            truncation=True, max_length=512
        ).to(self.device)
        with torch.no_grad():
            outputs = self.classifier(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        return probs.cpu().numpy()

    def train(self, *args, **kwargs):
        print("Agent 2 (DistilBERT) uses pre-trained fine-tuned weights. No training required.")

    def predict(self, df, batch_size=16):
        print("Agent 2: Preparing behavioral text summaries...")
        texts = self._prepare_full_text(df)
        all_threat_probs = np.zeros(len(texts))
        all_pred_labels = np.zeros(len(texts), dtype=int)
        
        print(f"Agent 2: Running MPNet Scanner + DistilBERT Classifier on {len(texts):,} sessions...")
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            snippets = [self._get_best_snippet(t) for t in batch_texts]
            
            non_empty_mask = [bool(s.strip()) for s in snippets]
            if any(non_empty_mask):
                non_empty_snippets = [s for s, m in zip(snippets, non_empty_mask) if m]
                non_empty_indices = [j for j, m in enumerate(non_empty_mask) if m]
                
                probs = self._classify_batch(non_empty_snippets)
                threat_probs = 1.0 - probs[:, 0]
                pred_labels = np.argmax(probs, axis=1)
                
                for idx, orig_idx in enumerate(non_empty_indices):
                    all_threat_probs[i + orig_idx] = threat_probs[idx]
                    all_pred_labels[i + orig_idx] = pred_labels[idx]
                    
        for cls_id, cls_name in self.LABEL_MAP.items():
            count = (all_pred_labels == cls_id).sum()
            print(f"  Agent 2: {cls_name}: {count:,} sessions")
            
        return all_threat_probs, all_pred_labels

    def predict_with_blackboard(self, df, blackboard, batch_size=16):
        boost_multiplier = self.config.get("blackboard", {}).get("nlp_boost_multiplier", 1.5)
        percentile = self.config.get("blackboard", {}).get("nlp_flag_percentile", 90)
        
        base_scores, pred_labels = self.predict(df, batch_size=batch_size)
        cae_high_flag = blackboard.get_flag('agent1', 'high_flag')
        
        if cae_high_flag is not None and len(cae_high_flag) > 0 and cae_high_flag.any():
            n_boosted = cae_high_flag.sum()
            boosted_scores = np.where(
                cae_high_flag,
                np.clip(base_scores * boost_multiplier, 0, 1),
                base_scores
            )
            blackboard.write('agent2', 'scores', boosted_scores,
                             msg=f"Agent2 (DistilBERT) boosted {n_boosted} sessions by {boost_multiplier}x based on Agent1 high_flag")
            blackboard.write('agent2', 'base_scores', base_scores)
            blackboard.write('agent2', 'pred_labels', pred_labels)
            final_scores = boosted_scores
        else:
            blackboard.write('agent2', 'scores', base_scores,
                             msg="Agent2 (DistilBERT) ran without blackboard boost (no Agent1 flags)")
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
        print(f"Agent 2 classifier directory is managed externally at {filepath}")

    def load(self, filepath: str):
        print(f"Agent 2 loaded from {filepath}")
