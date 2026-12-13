# 🔥 Langevin MCMC Sampling from Energy-Based Models & Gaussian-Process Regression

Two probabilistic-ML projects implemented from scratch:

1. **Sampling from a neural Energy-Based Model (EBM)** with Langevin dynamics. This covers the **Metropolis-Adjusted Langevin Algorithm (MALA)** and the **Unadjusted Langevin Algorithm (ULA)**, run on a pre-trained 784-dimensional energy network and visualised with t-SNE.
2. **Gaussian-Process regression of the Branin-Hoo function** using only NumPy. It includes RBF, Matérn (ν = 1.5) and Rational-Quadratic kernels, grid-search hyperparameter tuning by log-marginal likelihood, and **Expected Improvement / Probability of Improvement** acquisition functions.

> Course project · CS 726 (Advanced Machine Learning), IIT Bombay · Spring 2025

---

## 1️⃣ Langevin MCMC on an Energy-Based Model

The target distribution is defined by a trained network E(x):

  p(x) ∝ exp(−E(x)),  x ∈ ℝ⁷⁸⁴

### Algorithms

| | **MALA** (`Algo1_Sampler`) | **ULA** (`Algo2_Sampler`) |
|---|---|---|
| Proposal | x′ = x − (τ/2)∇E(x) + √τ ξ | same |
| Correction | Metropolis–Hastings accept/reject using the asymmetric Langevin proposal densities q(x′\|x), q(x\|x′) | none: every step is accepted |
| Bias | Exact stationary distribution | O(τ) discretisation bias |
| Cost / step | 2 gradient evaluations | 1 gradient evaluation |

The acceptance probability is

  α = min(1, exp(E(x) − E(x′) + log q(x\|x′) − log q(x′\|x)))

The code tracks the acceptance rate and wall-clock time, and both chains are embedded together with **t-SNE** so the sample clouds can be compared side by side.

### Files

| File | Description |
|---|---|
| `get_results.py` | `EnergyRegressor` (a 13-layer MLP, 784 → 1) and the `Tester` that reports test MSE |
| `sampling_algos.py` | MALA and ULA samplers plus t-SNE visualisation, for use with the trained energy model |
| `sampling_algos2.py` | Self-contained version with numerical-stability clamping on log α and a small demo energy network, so it runs without the trained weights |

### Running

```bash
pip install torch numpy matplotlib scikit-learn
python sampling_algos2.py          # demo run, saves mcmc_samples_visualization.png
```

To sample from the trained EBM, put `trained_model_weights.pth` next to the scripts and make `EnergyRegressor` and `FEAT_DIM = 784` from `get_results.py` available to `sampling_algos.py`.

---

## 2️⃣ Gaussian-Process Approximation of Branin-Hoo

The target function is

  f(x₁, x₂) = (x₂ − 5.1x₁²/4π² + 5x₁/π − 6)² + 10(1 − 1/8π)cos x₁ + 10,  x₁ ∈ [−5, 10], x₂ ∈ [0, 15]

### What's implemented (NumPy only)

- **Kernels:**
  - RBF: σ²exp(−r²/2ℓ²)
  - Matérn-3/2: σ²(1 + √3r/ℓ)exp(−√3r/ℓ)
  - Rational Quadratic: σ²(1 + r²/2αℓ²)^(−α)
- **GP posterior:** Cholesky-based mean and standard deviation on a 100 × 100 grid
- **Hyperparameters:** grid search over ℓ and σ_f (noise fixed at 10⁻⁴) that maximises the log-marginal likelihood
- **Active learning:**
  - **Expected Improvement:** (μ − f* − ξ)Φ(z) + σφ(z)
  - **Probability of Improvement:** Φ(z)
  - Both use ξ = 0.01. The selected point is added to the training set and the GP is refit.
- **Experiment grid:** 3 kernels × n ∈ {10, 20, 50, 100} × acquisition strategy. Each combination produces filled contour plots of the true function, the GP mean and the GP standard deviation.

### Files

| File | Description |
|---|---|
| `gaussianEstimate.py` | **Main GP script.** All three kernels, with Matérn using exact pairwise distances, plus EI and PI acquisition |
| `task2.py` | Variant that also tunes the noise level and includes a random-acquisition baseline; saves plots to `plots/` |
| `task2_assn4.py` | Earlier version of the GP script |

### Running

```bash
pip install numpy scipy matplotlib
python gaussianEstimate.py         # writes true_/mean_/std_*.png contour plots
```

---

## 🧰 Tech

`Python` · `PyTorch` · `NumPy` · `SciPy` · `Matplotlib` · `t-SNE`
