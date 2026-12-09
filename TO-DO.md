# TO-DO: the math behind the top NeurIPS papers (2016–2025)

A reading series that fills the gaps between the existing posts and the math used by the 100
most influential NeurIPS papers of 2016–2025. Posts are listed in reading order: each one only
assumes the posts above it and the existing posts linked below.

## Already on the blog (link to these, don't rewrite them)

Probability foundations, matrix calculus, matrix decompositions, the Hessian, gradient descent
and Adam, backpropagation, regularization, PCA, Bayesian statistics, sampling and MCMC (incl.
Langevin), importance sampling, game theory, optimal transport, online learning and regret,
foundations of reinforcement learning, RLHF / PPO / DPO / GRPO, diffusion models (DDPM / DDIM),
Gaussian processes, μTransfer, A/B testing.

## Part 1: gaps in the foundations

- [x] **1. Convex optimization and duality** (`convex-optimization-and-duality`):
  Lagrangians, KKT conditions, LP and Fenchel duality.
  Unlocks GAIL, Equality of Opportunity, SwAV, the dual form of WGAN.
- [x] **2. Statistical estimation** (`statistical-estimation`):
  theory of maximum likelihood, exponential families, Fisher information, proper scoring rules,
  Bradley–Terry, unbiased estimators.
  Unlocks InstructGPT, DPO, SimPO, deep ensembles, the pass@k estimator.

## Part 2: math for families of papers

- [x] **3. Information theory for deep learning** (`information-theory-for-deep-learning`):
  f-divergences, variational bounds on mutual information, InfoNCE, rate–distortion, bits per
  dimension.
  Unlocks InfoGAN, contrastive learning (SupCon, wav2vec 2.0, ALBEF), learned image compression.
- [x] **4. Latent-variable models** (`latent-variable-models`):
  EM, variational inference, the reparameterization trick, VAE and VQ-VAE, normalizing flows.
  Unlocks VQ-VAE 1 and 2, Glow, LLaDA.
- [x] **5. Fourier analysis and sampling** (`fourier-analysis-and-sampling`): Fourier transform, convolution theorem, Nyquist and
  aliasing, FFT autocorrelation.
  Unlocks positional encodings, Fourier features, StyleGAN3, Autoformer.
- [x] **6. Spectral graph theory and GNNs** (`spectral-graph-theory-and-gnns`): graph Laplacian, graph Fourier transform,
  ChebNet → GCN, the Weisfeiler–Leman test.
  Unlocks ChebNet, GraphSAGE, DiffPool, SEAL.
- [x] **7. Floating point and quantization** (`floating-point-and-quantization`): IEEE 754, error analysis, NF4,
  double quantization.
  Unlocks QLoRA, the numerical stability of FlashAttention.

## Part 3: what you need to read proofs

- [ ] **8. Real analysis for ML proofs**: limits, uniform convergence, Lipschitz functions,
  Taylor's theorem with remainder, how to read a proof.
  Unlocks every proof-heavy paper.
- [ ] **9. Measure-theoretic probability**: σ-algebras, pushforwards, Radon–Nikodym, modes of
  convergence, occupancy measures.
  Unlocks WGAN-GP, TTUR, GAIL, NCSN.

## Part 4: tracks

### Diffusion track

- [ ] **10. ODEs and numerical solvers**: existence and uniqueness, Euler / Heun / Runge–Kutta,
  the adjoint method, exponential integrators, discretization.
  Unlocks Neural ODEs, EDM, DPM-Solver, VMamba.
- [ ] **11. Stochastic calculus and score SDEs**: Brownian motion, Itô's formula,
  Fokker–Planck, reverse-time SDEs, the probability-flow ODE.
  Unlocks NCSN, score SDEs, EDM, DPM-Solver.

### GAN track

- [ ] **12. Training as a dynamical system**: gradient flow, stability, stochastic
  approximation, the two-timescale convergence proof.
  Unlocks TTUR, GAN convergence.

### Theory track

- [ ] **13. Hilbert spaces, kernels and RKHS**: basic functional analysis, positive-definite
  kernels, random features.
  Unlocks NTK, WGAN's Lipschitz critics.
- [ ] **14. High-dimensional probability and random matrices**: concentration inequalities,
  sub-Gaussian variables, near-orthogonality, Marchenko–Pastur.
  Unlocks superposition scaling, random-feature analyses.
- [ ] **15. The Neural Tangent Kernel**: a full reading of Jacot et al. with the proofs worked
  through (links to the μTransfer post).
- [ ] **16. Statistical learning theory**: PAC learning, VC dimension, Rademacher complexity,
  the domain-adaptation bound.
  Unlocks CDAN, generalized cross-entropy.
- [ ] **17. Littlestone dimension and mistake bounds**: extends the FTRL post; reads the NeurIPS
  2025 runner-up on optimal mistake bounds for transductive online learning.

## Capstone

- [ ] **18. Why diffusion models don't memorize**: ties together posts 11, 13 and 14 on the
  NeurIPS 2025 best paper.
