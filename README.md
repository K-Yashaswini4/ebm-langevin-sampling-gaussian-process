# Langevin Sampling from Energy-Based Models and Gaussian-Process Regression

Two parts of a probabilistic machine learning assignment, implemented from scratch:

1. Sampling from a pretrained neural energy-based model with the Metropolis-adjusted Langevin algorithm (MALA) and the unadjusted Langevin algorithm (ULA).
2. Gaussian-process regression of the Branin-Hoo function in NumPy. It covers three kernels, hyperparameter selection by marginal likelihood, and Expected Improvement and Probability of Improvement acquisition.

Course project, CS 726 (Advanced Machine Learning), IIT Bombay, Spring 2025.

## Part 1: Langevin sampling from an energy-based model

A trained network $E(x)$ defines the target distribution $p(x) \propto \exp(-E(x))$ on $\mathbb{R}^{784}$. Both samplers use the Langevin proposal

$$x' = x - \tfrac{\tau}{2}\nabla E(x) + \sqrt{\tau}\,\xi, \qquad \xi \sim \mathcal{N}(0, I).$$

ULA accepts every proposal. This makes it cheaper (one gradient per step), but it carries an $O(\tau)$ discretization bias. MALA adds a Metropolis-Hastings correction with acceptance probability

$$\alpha = \min\left(1,\ \exp\big(E(x) - E(x') + \log q(x \mid x') - \log q(x' \mid x)\big)\right),$$

where $q$ is the Gaussian density of the Langevin proposal. This makes the target distribution exactly stationary, at the cost of two gradient evaluations per step.

The scripts record acceptance rate and run time. Both chains are projected onto their first two principal components (PCA in NumPy), so the samples can be compared on the same axes.

| File | Description |
|---|---|
| `get_results.py` | `EnergyRegressor`, a 13-layer MLP (784 to 1). Loads `trained_model_weights.pth` and reports the test MSE |
| `sampling_algos.py` | MALA and ULA samplers on the trained model, with a PCA plot of both chains |

The trained model reaches a test MSE of 288.16 on 100,000 samples.

```bash
pip install torch numpy matplotlib
python get_results.py       # test MSE of the energy model
python sampling_algos.py    # MALA and ULA chains (1,000 burn-in, 1,000 samples) and PCA plot
```

`trained_model_weights.pth` and `A4_test_data.pt` are course files and are not included. Place them next to the scripts before running.

## Part 2: Gaussian-process regression of Branin-Hoo

The target is the Branin-Hoo function on $x_1 \in [-5, 10]$, $x_2 \in [0, 15]$:

$$f(x_1, x_2) = \left(x_2 - \frac{5.1}{4\pi^2}x_1^2 + \frac{5}{\pi}x_1 - 6\right)^2 + 10\left(1 - \frac{1}{8\pi}\right)\cos x_1 + 10.$$

`gaussianEstimate.py` implements the following in NumPy and SciPy:

- RBF, Matérn ($\nu = 3/2$) and rational quadratic kernels;
- the GP posterior mean and standard deviation via Cholesky factorization, on a 100 x 100 grid;
- a grid search over length scale and signal variance that maximizes the log marginal likelihood, with the noise variance fixed at $10^{-4}$;
- Expected Improvement and Probability of Improvement (with $\xi = 0.01$) for choosing new training points, refitting the GP after each addition.

Every combination of kernel, training-set size ($n \in \{10, 20, 50, 100\}$) and acquisition rule produces contour plots of the true function, the posterior mean and the posterior standard deviation.

```bash
pip install numpy scipy matplotlib
python gaussianEstimate.py
```
