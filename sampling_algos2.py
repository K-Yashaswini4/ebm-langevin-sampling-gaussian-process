import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.manifold import TSNE

# Other settings
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# Set random seed for reproducibility
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# --- Define two classes for Algo-1 and Algo-2 ---
##################################################
# Your code for Task-1 goes here
class Algo1_Sampler:
    def __init__(self, energy_model, step_size=0.01, burn_in=1000):
        """
        Algorithm 1: Metropolis-adjusted Langevin Algorithm (MALA)
        
        Args:
            energy_model: Pre-trained neural network representing E(x)
            step_size (float): Step size τ for Langevin dynamics
            burn_in (int): Number of burn-in samples to discard
        """
        self.energy_model = energy_model.to(DEVICE)
        self.step_size = step_size
        self.burn_in = burn_in
        
    def sample(self, num_samples, initial_x=None):
        """
        Generate samples using MALA
        
        Args:
            num_samples (int): Number of samples to generate after burn-in
            initial_x (torch.Tensor): Initial state (if None, random initialization)
            
        Returns:
            samples (torch.Tensor): Generated samples [num_samples, x_dim]
            acceptance_rate (float): Acceptance rate during sampling
        """
        x_dim = self.energy_model.input_size if hasattr(self.energy_model, 'input_size') else 2
        
        if initial_x is None:
            x = torch.randn(1, x_dim, device=DEVICE)  # Random initialization
        else:
            x = initial_x.clone().to(DEVICE)
            
        samples = []
        accepted = 0
        total_steps = self.burn_in + num_samples
        
        start_time = time.time()
        
        for t in range(total_steps):
            # Compute current energy and gradient
            x.requires_grad_(True)
            energy = self.energy_model(x).sum()
            grad = torch.autograd.grad(energy, x)[0]
            x.requires_grad_(False)
            
            # Propose new sample
            noise = torch.randn_like(x)
            x_prime = x - (self.step_size/2) * grad + np.sqrt(self.step_size) * noise
            
            # Compute energy and gradient at proposal
            x_prime.requires_grad_(True)
            energy_prime = self.energy_model(x_prime).sum()
            grad_prime = torch.autograd.grad(energy_prime, x_prime)[0]
            x_prime.requires_grad_(False)
            
            # Compute transition probabilities
            diff = x_prime - (x - (self.step_size/2)*grad)
            log_q_xprime_given_x = -0.25/self.step_size * torch.norm(diff, p=2)**2
            
            diff = x - (x_prime - (self.step_size/2)*grad_prime)
            log_q_x_given_xprime = -0.25/self.step_size * torch.norm(diff, p=2)**2
            
            # Compute acceptance probability
            log_alpha = (energy - energy_prime + 
                        log_q_x_given_xprime - log_q_xprime_given_x)
            log_alpha = torch.clamp(log_alpha, min=-50, max=50)  # Numerical stability
            alpha = torch.min(torch.tensor(1.0, device=DEVICE), 
                            torch.exp(log_alpha))
            
            # Metropolis-Hastings acceptance
            u = torch.rand(1, device=DEVICE)
            if u < alpha:
                x = x_prime
                if t >= self.burn_in:
                    accepted += 1
            
            # Store sample if past burn-in
            if t >= self.burn_in:
                samples.append(x.detach().cpu())
        
        samples = torch.cat(samples, dim=0)
        acceptance_rate = accepted / num_samples
        
        print(f"MALA sampling completed in {time.time()-start_time:.2f}s")
        print(f"Acceptance rate: {acceptance_rate:.2f}")
        
        return samples, acceptance_rate

class Algo2_Sampler:
    def __init__(self, energy_model, step_size=0.01, burn_in=1000):
        """
        Algorithm 2: Unadjusted Langevin Algorithm (ULA)
        
        Args:
            energy_model: Pre-trained neural network representing E(x)
            step_size (float): Step size τ for Langevin dynamics
            burn_in (int): Number of burn-in samples to discard
        """
        self.energy_model = energy_model.to(DEVICE)
        self.step_size = step_size
        self.burn_in = burn_in
        
    def sample(self, num_samples, initial_x=None):
        """
        Generate samples using ULA
        
        Args:
            num_samples (int): Number of samples to generate after burn-in
            initial_x (torch.Tensor): Initial state (if None, random initialization)
            
        Returns:
            samples (torch.Tensor): Generated samples [num_samples, x_dim]
        """
        x_dim = self.energy_model.input_size if hasattr(self.energy_model, 'input_size') else 2
        
        if initial_x is None:
            x = torch.randn(1, x_dim, device=DEVICE)  # Random initialization
        else:
            x = initial_x.clone().to(DEVICE)
            
        samples = []
        total_steps = self.burn_in + num_samples
        
        start_time = time.time()
        
        for t in range(total_steps):
            # Compute current energy and gradient
            x.requires_grad_(True)
            energy = self.energy_model(x).sum()
            grad = torch.autograd.grad(energy, x)[0]
            x.requires_grad_(False)
            
            # Update sample
            noise = torch.randn_like(x)
            x = x - (self.step_size/2) * grad + np.sqrt(self.step_size) * noise
            
            # Store sample if past burn-in
            if t >= self.burn_in:
                samples.append(x.detach().cpu())
        
        samples = torch.cat(samples, dim=0)
        
        print(f"ULA sampling completed in {time.time()-start_time:.2f}s")
        
        return samples

# --- Main Execution ---
if __name__ == "__main__":
    # Example usage (requires a trained energy model)
    class EnergyRegressor(torch.nn.Module):
        def __init__(self, input_size=2):
            super().__init__()
            self.input_size = input_size
            self.net = torch.nn.Sequential(
                torch.nn.Linear(input_size, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 1)
            )
        
        def forward(self, x):
            return self.net(x)
    
    # Create dummy energy model
    FEAT_DIM = 2
    energy_model = EnergyRegressor(input_size=FEAT_DIM)
    energy_model.eval()
    
    # Parameters
    num_samples = 1000
    step_size = 0.01
    burn_in = 1000
    
    # Run samplers
    print("Running Algorithm 1 (MALA)...")
    mala_sampler = Algo1_Sampler(energy_model, step_size, burn_in)
    mala_samples, mala_accept_rate = mala_sampler.sample(num_samples)
    
    print("\nRunning Algorithm 2 (ULA)...")
    ula_sampler = Algo2_Sampler(energy_model, step_size, burn_in)
    ula_samples = ula_sampler.sample(num_samples)
    
    # Visualization with t-SNE
    print("\nCreating visualizations...")
    
    # Combine samples for consistent t-SNE scaling
    all_samples = torch.cat([mala_samples, ula_samples], dim=0)
    labels = np.array(['MALA']*num_samples + ['ULA']*num_samples)
    
    # Reduce dimensionality with t-SNE
    tsne = TSNE(n_components=2, random_state=SEED)
    embeddings = tsne.fit_transform(all_samples.numpy())
    
    # Plot results
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    mala_emb = embeddings[:num_samples]
    plt.scatter(mala_emb[:, 0], mala_emb[:, 1], alpha=0.5, label='MALA')
    plt.title(f'MALA Samples (Acceptance: {mala_accept_rate:.2f})')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    ula_emb = embeddings[num_samples:]
    plt.scatter(ula_emb[:, 0], ula_emb[:, 1], alpha=0.5, color='orange', label='ULA')
    plt.title('ULA Samples')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('mcmc_samples_visualization.png')
    plt.show()