
#Convert PyTorch VAE Model to TorchScript 
#==============================================
#Following: https://djl.ai/docs/pytorch/how_to_convert_your_model_to_torchscript.html

import os
from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


import torch
import torch.nn as nn
# Definitions of Encoder, Decoder, Sampling, and VAEInference (xApp) excat as in the original model 

class Encoder(nn.Module):
    def __init__(self, input_dim=256, hidden_dims=[200, 150, 100], latent_dim=2):
        super(Encoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.fc_mu = nn.Linear(hidden_dims[2], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[2], latent_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.activation(self.fc3(x))
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar


class Sampling(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, z_mean, z_logvar):
        batch_size, dim = z_mean.shape
        epsilon = torch.randn(batch_size, dim, device=z_mean.device)
        std = torch.exp(0.5 * z_logvar)
        z = z_mean + std * epsilon
        return z


class Decoder(nn.Module):
    def __init__(self, latent_dim=2, hidden_dims=[100, 150, 200], output_dim=256):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.fc_out = nn.Linear(hidden_dims[2], output_dim)
        self.activation = nn.ReLU()
        self.output_activation = nn.Sigmoid()

    def forward(self, z):
        z = self.activation(self.fc1(z))
        z = self.activation(self.fc2(z))
        z = self.activation(self.fc3(z))
        x_hat = self.output_activation(self.fc_out(z))
        return x_hat


class VAEInference(nn.Module):
    
    #VAE model for inference - computes TISSI anomaly score

    def __init__(self, encoder, decoder, sampling, n_samples=25):
        super(VAEInference, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sampling = sampling
        self.n_samples = n_samples
    
    def forward(self, x):

        #Input: x - preprocessed CIR
        #Output: tissi_score

        batch_size = x.size(0)
        mu, logvar = self.encoder(x)
        
        tissi_accumulated = torch.zeros(batch_size, device=x.device)
        
        for _ in range(self.n_samples):
            z = self.sampling(mu, logvar)
            x_hat = self.decoder(z)
            tissi = (x.abs() * x_hat.abs()).sum(dim=1)
            tissi_accumulated += tissi
        
        tissi_score = tissi_accumulated / self.n_samples
        return tissi_score


# ============================================================================
# CONVERSION (CPU only for Linux compatibility)
# ============================================================================

if __name__ == '__main__':
    
    # Force CPU
    device = torch.device('cpu')
    
    # 1. Create model instance
    print("[1/5] Creating model...")
    encoder = Encoder(input_dim=256, hidden_dims=[200, 150, 100], latent_dim=2)
    decoder = Decoder(latent_dim=2, hidden_dims=[100, 150, 200], output_dim=256)
    sampling = Sampling()
    
    model = VAEInference(encoder, decoder, sampling, n_samples=25)
    model = model.to(device)  # Force CPU
    
    # 2. Load trained weights
    print("[2/5] Loading trained weights...")
    checkpoint = torch.load(REPO_ROOT / 'outputs' / 'best_model.pth', map_location='cpu')

    
    # Extract state dict (handle different save formats)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Load encoder weights
    encoder_state = {k.replace('encoder.', ''): v for k, v in state_dict.items() if k.startswith('encoder.')}
    decoder_state = {k.replace('decoder.', ''): v for k, v in state_dict.items() if k.startswith('decoder.')}
    
    model.encoder.load_state_dict(encoder_state)
    model.decoder.load_state_dict(decoder_state)
    print("   ✓ Weights loaded!")
    
    # 3. Switch the model to eval mode
    print("[3/5] Switching to eval mode...")
    model.eval()
    
    # 4. Create example input on CPU
    print("[4/5] Tracing model...")
    example = torch.rand(1, 256, device=device)  # CPU tensor
    
    # Use torch.jit.trace to generate a torch.jit.ScriptModule via tracing
    traced_script_module = torch.jit.trace(model, example)
    
    # 5. Save the TorchScript model
    print("[5/5] Saving TorchScript model...")
    traced_script_module.save(REPO_ROOT / 'outputs' / 'vae_nlos_model.pt')
    
    print("\n" + "="*50)
    print("CONVERSION COMPLETE!")
    print("="*50)