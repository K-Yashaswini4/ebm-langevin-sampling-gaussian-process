# 🔥 Langevin MCMC Sampling from Energy-Based Models & Gaussian-Process Regression

Two probabilistic-ML projects implemented from scratch:

1. **Sampling from a neural Energy-Based Model (EBM)** with Langevin dynamics. This covers the **Metropolis-Adjusted Langevin Algorithm (MALA)** and the **Unadjusted Langevin Algorithm (ULA)**, run on a pre-trained 784-dimensional energy network and visualised with PCA.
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

The code tracks the acceptance rate and wall-clock time. Both chains are projected onto their top two principal components (PCA written in NumPy), so the sample clouds can be compared on the same axes.

### Files

| File | Description |
|---|---|
| `get_results.py` | `EnergyRegressor` (a 13-layer MLP, 784 → 1). Loads `trained_model_weights.pth` and reports test MSE |
| `sampling_algos.py` | MALA and ULA samplers, run on the trained energy model, with a PCA plot of both chains |

### Running

Put `trained_model_weights.pth` and `A4_test_data.pt` (course files, not included) next to the scripts, then:

```bash
pip install torch numpy matplotlib
python get_results.py              # Task 0: test MSE of the energy model
python sampling_algos.py           # Task 1: MALA + ULA chains (1,000 burn-in, 1,000 samples) and PCA plot
```

### Task 0 result

| Test set | MSE |
|---|---|
| 100,000 samples × 784 features | **288.1554** |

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
| `gaussianEstimate.py` | Complete GP pipeline: Branin-Hoo, all three kernels, log-marginal-likelihood grid search, GP posterior, EI and PI acquisition, and contour plots |

### Running

```bash
pip install numpy scipy matplotlib
python gaussianEstimate.py         # writes true_/mean_/std_*.png contour plots
```

---

## 🧰 Tech

`Python` · `PyTorch` · `NumPy` · `SciPy` · `Matplotlib`
