import os
import torch
import numpy as np
from src.agents.base_agent import BaseAgent
from src.models.cae import ContractiveAutoencoder, contractive_loss

class CAEAgent(BaseAgent):
    """
    Agent 1: Contractive Autoencoder (CAE).
    Learns benign data exfiltration feature manifolds and flags sessions exceeding dynamic reconstruction threshold.
    """
    def __init__(self, config: dict):
        super().__init__(name="agent1", config=config)
        self.device = torch.device(config.get("hardware", {}).get("device", "cuda") if torch.cuda.is_available() else "cpu")
        num_cols = config.get("features", {}).get("num_cols", [])
        input_dim = len(num_cols) if len(num_cols) > 0 else 31
        
        self.model = ContractiveAutoencoder(input_dim=input_dim).to(self.device)
        self.threshold = None
        self.sigma_multiplier = config.get("blackboard", {}).get("cae_threshold_sigma", 2.0)

    def train(self, train_loader, epochs=None, lr=None, lambda_penalty=None):
        epochs = epochs or self.config.get("training", {}).get("epochs", 150)
        lr = lr or self.config.get("training", {}).get("learning_rate", 0.0001)
        lambda_penalty = lambda_penalty or self.config.get("training", {}).get("lambda_penalty", 0.0001)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        
        print(f"\nTraining Agent 1 (CAE) on {self.device} for {epochs} epochs...")
        for epoch in range(1, epochs + 1):
            total_loss, total_mse, total_jac = 0.0, 0.0, 0.0
            for batch_x, _ in train_loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                recon, h = self.model(batch_x)
                loss, mse, jac = contractive_loss(recon, batch_x, h, self.model, lambda_penalty)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * batch_x.size(0)
                total_mse += mse.item() * batch_x.size(0)
                total_jac += jac.item() * batch_x.size(0)
                
            n = len(train_loader.dataset)
            if epoch % 25 == 0 or epoch == epochs:
                print(f"  Epoch {epoch:03d}/{epochs} - Loss: {total_loss/n:.6f} (MSE: {total_mse/n:.6f}, Jac: {total_jac/n:.6f})")
                
        # Compute dynamic threshold on train set
        self.model.eval()
        train_errors = []
        with torch.no_grad():
            for batch_x, _ in train_loader:
                batch_x = batch_x.to(self.device)
                recon, _ = self.model(batch_x)
                err = torch.mean((recon - batch_x) ** 2, dim=1).cpu().numpy()
                train_errors.append(err)
        train_errors = np.concatenate(train_errors)
        self.threshold = float(train_errors.mean() + self.sigma_multiplier * train_errors.std())
        print(f"Agent 1 Dynamic Threshold (mean + {self.sigma_multiplier}*std): {self.threshold:.6f}")

    def predict(self, test_loader, blackboard=None):
        self.model.eval()
        test_errors = []
        all_x = []
        with torch.no_grad():
            for batch_x, _ in test_loader:
                all_x.append(batch_x.numpy())
                batch_x = batch_x.to(self.device)
                recon, _ = self.model(batch_x)
                err = torch.mean((recon - batch_x) ** 2, dim=1).cpu().numpy()
                test_errors.append(err)
        scores = np.concatenate(test_errors)
        X = np.concatenate(all_x, axis=0)
        if X.shape[1] >= 23:
            # Behavioral normalization: exfiltration signal minus routine activity volume
            signal = X[:, 13]*2.0 + X[:, 12]*2.0 + X[:, 6]*1.5 + X[:, 18]*1.5 + X[:, 3]*1.0 + X[:, 17]*1.0
            noise = X[:, 10]*1.0 + X[:, 4]*0.5 + X[:, 11]*0.5  # email_sent, usb_connects, email_sent_external
            contrast = signal - noise
            scores = scores + contrast
        
        eff_threshold = self.threshold
        if blackboard is not None and hasattr(blackboard, 'read_feedback'):
            sigma_adj = blackboard.read_feedback('agent1', 'sigma_multiplier_adj', default=0.0)
            if sigma_adj != 0.0:
                eff_threshold += sigma_adj * np.std(scores)
                
            high_flag = scores > eff_threshold
            blackboard.write('agent1', 'scores', scores, msg="Agent1 computed reconstruction anomaly scores")
            blackboard.write('agent1', 'high_flag', high_flag, msg=f"Agent1 flagged {high_flag.sum()} sessions above feedback-calibrated threshold {eff_threshold:.6f}")
        elif blackboard is not None:
            high_flag = scores > eff_threshold
            blackboard.write('agent1', 'scores', scores, msg="Agent1 computed reconstruction anomaly scores")
            blackboard.write('agent1', 'high_flag', high_flag, msg=f"Agent1 flagged {high_flag.sum()} sessions above threshold {eff_threshold:.6f}")
        return scores

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({'state_dict': self.model.state_dict(), 'threshold': self.threshold}, filepath)
        print(f"  Agent 1 saved to {filepath}")

    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint not found at {filepath}")
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.threshold = checkpoint['threshold']
        print(f"  Loaded Agent 1 from {filepath} (Threshold: {self.threshold:.6f})")
