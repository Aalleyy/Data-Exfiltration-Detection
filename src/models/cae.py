import torch
import torch.nn as nn

class ContractiveAutoencoder(nn.Module):
    """
    Contractive Autoencoder (CAE) architecture for Agent 1.
    Encodes feature vectors into a robust bottleneck representation and reconstructs standardized inputs.
    """
    def __init__(self, input_dim: int = 31):
        super(ContractiveAutoencoder, self).__init__()
        self.encoder_pre = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ELU(),
            nn.Linear(32, 16),
            nn.ELU()
        )
        self.bottleneck_linear = nn.Linear(16, 8)
        self.bottleneck_act = nn.Sigmoid() # Sigmoid bottleneck ensures bounded Jacobian calculation
        
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ELU(),
            nn.Linear(16, 32),
            nn.ELU(),
            nn.Linear(32, input_dim) # Linear activation to reconstruct StandardScaler inputs (-3 to +5)
        )

    def forward(self, x):
        pre = self.encoder_pre(x)
        h_lin = self.bottleneck_linear(pre)
        h = self.bottleneck_act(h_lin)
        reconstructed = self.decoder(h)
        return reconstructed, h

def contractive_loss(reconstructed, x, h, model, lambda_penalty=1e-4):
    """
    Computes MSE reconstruction loss plus Contractive Jacobian penalty on the bottleneck layer.
    """
    mse_loss = nn.functional.mse_loss(reconstructed, x, reduction='mean')
    
    W = model.bottleneck_linear.weight # shape: (8, 16)
    dh = h * (1.0 - h) # shape: (batch_size, 8)
    
    jacobian_penalty = torch.mean(torch.sum(dh.pow(2), dim=1) * torch.sum(W.pow(2)))
    
    total_loss = mse_loss + lambda_penalty * jacobian_penalty
    return total_loss, mse_loss, jacobian_penalty
