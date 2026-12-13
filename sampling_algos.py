import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import time


# Import your energy model and constants
from get_results import EnergyRegressor, FEAT_DIM, DEVICE

# Other settings
SEED = 42
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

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
        x_dim = next(self.energy_model.parameters()).shape[1]
        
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
        
        samples = torch.cat(samples, dim=0).view(num_samples, -1)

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
        x_dim = next(self.energy_model.parameters()).shape[1]
        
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
        
        samples = torch.cat(samples, dim=0).view(num_samples, -1)

        
        print(f"ULA sampling completed in {time.time()-start_time:.2f}s")
        
        return samples


# --- Main Execution ---
# --- Main Execution ---
if __name__ == "__main__":
    # Load trained model
    model = EnergyRegressor(FEAT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("trained_model_weights.pth", map_location=DEVICE))
    model.eval()

    # Initialize samplers
    algo1 = Algo1_Sampler(model)
    algo2 = Algo2_Sampler(model)

    # Number of samples to generate
    NUM_SAMPLES = 1000

    # Sample
    samples1, acc_rate1 = algo1.sample(num_samples=NUM_SAMPLES)
    samples2 = algo2.sample(num_samples=NUM_SAMPLES)

    print(f"Algo 1 acceptance rate: {acc_rate1:.2f}")
    print(f"Algo 1 samples shape: {samples1.shape}")
    print(f"Algo 2 samples shape: {samples2.shape}")

    # Convert tensors to NumPy arrays
    samples1_np = samples1.numpy()
    samples2_np = samples2.numpy()

    # Combine for PCA
    all_samples = np.concatenate([samples1_np, samples2_np], axis=0)
    labels = np.array([0] * len(samples1_np) + [1] * len(samples2_np))

    # PCA using NumPy
    all_samples_centered = all_samples - np.mean(all_samples, axis=0)
    cov = np.cov(all_samples_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]  # Descending order
    eigvecs = eigvecs[:, idx[:2]]    # Top 2 eigenvectors
    reduced = np.dot(all_samples_centered, eigvecs)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(reduced[labels == 0, 0], reduced[labels == 0, 1], alpha=0.5, label="Algo 1 (MALA)")
    plt.scatter(reduced[labels == 1, 0], reduced[labels == 1, 1], alpha=0.5, label="Algo 2 (ULA)")
    plt.legend()
    plt.title("PCA Visualization of Samples")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.tight_layout()
    plt.show()
