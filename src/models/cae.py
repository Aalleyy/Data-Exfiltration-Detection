import torch
import torch.nn as nn

class ContractiveAutoencoder(nn.Module):
    """
    Contractive Autoencoder (CAE) architecture for Agent 1.
    Encodes feature vectors and computes reconstruction error + Jacobian regularization penalty.
    """
    def __init__(self, input_dim: int = 31):
        super(ContractiveAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.Sigmoid(),
            nn.Linear(16, 8),
            nn.Sigmoid(),
            nn.Linear(8, 4),
            nn.Sigmoid()
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.Sigmoid(),
            nn.Linear(8, 16),
            nn.Sigmoid(),
            nn.Linear(16, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        h = self.encoder(x)
        reconstructed = self.decoder(h)
        return reconstructed, h

def contractive_loss(reconstructed, x, h, model, lambda_penalty=1e-4):
    """
    Computes MSE reconstruction loss plus Contractive Jacobian penalty.
    dh/dx = h * (1 - h) * W_enc^T
    Jac = sum((dh/dx)^2)
    """
    mse_loss = nn.functional.mse_loss(reconstructed, x, reduction='mean')
    
    # Extract weights of the last encoder layer (Linear(8, 4))
    W = model.encoder[4].weight # shape: (4, 8)
    
    # dh_j / dx_i = h_j * (1 - h_j) * W_{ji}
    dh = h * (1.0 - h) # shape: (batch_size, 4)
    
    # Sum over hidden units and input dimensions
    # W.pow(2).sum() sums over (4, 8)
    jacobian_penalty = torch.mean(torch.sum(dh.pow(2), dim=1) * torch.sum(W.pow(2)))
    
    total_loss = mse_loss + lambda_penalty * jacobian_penalty
    return total_loss, mse_loss, jacobian_penalty
