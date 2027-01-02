# TO-DO: a blog post for every chapter of *Deep Learning: Foundations and Concepts*

Book: Christopher M. Bishop and Hugh Bishop, *Deep Learning: Foundations and Concepts*
(Springer, 2024, doi:10.1007/978-3-031-45468-4).

Goal: one post per chapter, written so a reader with high-school maths can follow it,
with every result proved or derived, a worked example with real numbers, and exercises
with answers.

> **Chapter list status.** Checked against the book's table of contents on 2 January 2027. The
> book has 20 chapters and three appendices. Topics marked "not in the book" are extras.

## How an agent picks up a task

1. Read this file and [AGENTS.md](../AGENTS.md) (rules for writing posts) and
   [README.md](../README.md) (Markdown, front matter, math, sidenotes).
2. Pick the **first task marked `[ ]` whose "Depends on" tasks are all `[x]`**. Skip tasks
   marked `[~]` (someone else is writing them).
3. Change its marker to `[~]` and add your branch name in the same commit as the first
   change, so others see it is claimed.
4. Write the post at `src/content/posts/<slug>.mdx`, with the slug given in the task.
5. Follow the **Post checklist** below. Every item must pass before you push.
6. Change the task to `[x]` and add the post link. Push to a branch named
   `post/<slug>`. Do not open a pull request unless a person asks for one.

Write every explanation, proof, example and exercise yourself. Do not copy the book's text,
figures or exercises. Cite the book for any result you take from it, with the chapter and
equation number.

## Post checklist (applies to every task)

- **Background**: open with `## Background` (2–3 short paragraphs): what problem, why it
  matters, what the post covers.
- **Plain language first**: define every term on first use in **bold**. One idea per
  paragraph. Give an everyday analogy before the formula.
- **Proofs**: each non-definition equation is derived line by line, naming the rule used
  (chain rule, linearity of expectation, and so on). Put long derivations in a sidenote.
- **Worked example**: one small example with real numbers (for example, a 3-point dataset
  or a 2-layer network with 2 inputs). Show every intermediate step. Compute all numbers
  with a script kept outside the repo (in the scratchpad), and check one entry by hand in
  the text.
- **Figures**: at least one per important idea. Reuse an existing component in
  `src/utils/` where one fits (see `AGENTS.md`, "Visualisation components").
- **Exercises**: 3–5 exercises at the end, mixing "prove it", "compute it" and "explain
  it". Give answers in a `<details>` block under each exercise so readers can check.
- **Structure**: `## Background`, core sections, `## Worked example`, `## Exercises`,
  `## Summary` (3–5 bullets), `## References` (the book, with chapter number).
- **Front matter**: `title`, `description` (one sentence), `date` (today), and
  `tags: [Machine learning, Draft]` (or `[Math, Draft]` for a maths-only topic).
- **Register** the post in `src/utils/postVisuals.ts` (see `AGENTS.md`, "Draft folder").
- **Build and check**: `npm run build` succeeds; `grep -c katex-error dist/blog/<slug>/index.html`
  prints `0`; every figure renders; `npx biome check` passes on any new `.ts` or `.astro` file.

## Status

- Done: ch. 1 (`deep-learning-introduction`), ch. 2 (`probability-foundations`), ch. 3 (`standard-distributions`),
  ch. 4 (`single-layer-regression`), ch. 5 (`single-layer-classification`), ch. 6 (`deep-neural-networks`), ch. 7 (`gradient-descent`), ch. 8 (`backpropagation`), ch. 9 (`regularization`), ch. 10 (`convolutional-networks`), ch. 11 (`structured-distributions`), ch. 12 (`transformers-attention`), ch. 13 (`graph-neural-networks`), ch. 14 (`sampling-methods`), ch. 15 (`discrete-latent-variables`), ch. 16 (`continuous-latent-variables`), ch. 17 (`generative-adversarial-networks`), ch. 18 (`normalizing-flows`), ch. 19 (`autoencoders`), ch. 20 (`diffusion-models`), app. A (`linear-algebra-for-deep-learning`), app. B (`calculus-of-variations`), app. C (`lagrange-multipliers`), extra (`deep-reinforcement-learning`).
- The older posts `latent-variable-models` and `information-theory-for-deep-learning` cover parts
  of chapters 15 to 20; link to them and do not repeat them.

## Part 1: foundations

- [x] **Ch. 1. The Deep Learning Revolution** — slug `deep-learning-introduction` (done: `/blog/deep-learning-introduction/`)
  *Depends on: none.*
  Learning from data, polynomial curve fitting, training, validation and test sets,
  overfitting, and the bias–variance trade-off.
  - Worked example: fit polynomials of degree 0, 1 and 9 to 10 noisy points; show which one overfits.
  - Exercise: prove that the sum-of-squares error is minimised by the mean of the targets (constant model).

- [x] **Ch. 2. Probabilities** — slug `probability-foundations` (done)

- [x] **Ch. 3. Standard distributions** — slug `standard-distributions` (done: `/blog/standard-distributions/`)
  *Depends on: Ch. 2.*
  Bernoulli, categorical, Gaussian, exponential family, conjugate priors.
  - Proof: the Bernoulli distribution is in the exponential family (write $p(x\mid\mu)$ in the form $h(x)\exp(\eta x - A(\eta))$).
  - Worked example: update a Beta prior after 7 heads in 10 coin flips.
  - Exercise: show that the Gaussian's mean is $\mu$ and its variance is $\sigma^2$.

## Part 2: shallow networks

- [x] **Ch. 4. Single-layer networks: regression** — slug `single-layer-regression` (done: `/blog/single-layer-regression/`)
  *Depends on: Ch. 3.*
  Linear regression, basis functions, least squares, the geometry of the solution, the Gaussian noise model.
  - Proof: maximum likelihood with Gaussian noise gives least squares.
  - Worked example: fit a line to 4 points by hand, then check with a script.
  - Exercise: derive the normal equations from $\partial E / \partial \mathbf{w} = 0$.

- [x] **Ch. 5. Single-layer networks: classification** — slug `single-layer-classification` (done: `/blog/single-layer-classification/`)
  *Depends on: Ch. 4.*
  Logistic regression, softmax, cross-entropy loss, decision boundaries.
  - Proof: the gradient of the cross-entropy for softmax is $(\mathbf{y} - \mathbf{t})$.
  - Worked example: one gradient-descent step on 2 points.
  - Exercise: show the softmax is invariant to adding a constant to all logits.

## Part 3: deep networks and training

- [x] **Ch. 6. Deep neural networks** — slug `deep-neural-networks` (done: `/blog/deep-neural-networks/`)
  *Depends on: Ch. 5.*
  Layers, activation functions (sigmoid, tanh, ReLU), universal approximation in plain words, the forward pass.
  - Worked example: a 2-3-1 network on a small input, with every forward-pass number shown.
  - Exercise: prove that a network with only linear activations is a single linear map.

- [x] **Ch. 7. Gradient descent** — slug `gradient-descent` (done)

- [x] **Ch. 8. Backpropagation** — slug `backpropagation` (done)

- [x] **Ch. 9. Regularization** — slug `regularization` (done)

## Part 4: architectures

- [x] **Ch. 10. Convolutional networks** — slug `convolutional-networks` (done: `/blog/convolutional-networks/`)
  *Depends on: Ch. 8.*
  Convolution as weight sharing, padding, stride, pooling, translation equivariance.
  - Proof: a convolution commutes with a shift (translation equivariance).
  - Worked example: a 1-D convolution on a 6-sample signal, step by step.
  - Exercise: compute the output size for input $n$, kernel $k$, padding $p$, stride $s$.

- [x] **Ch. 11. Structured distributions** — slug `structured-distributions` (done: `/blog/structured-distributions/`)
  *Depends on: Ch. 2, Ch. 10.*
  Graphical models, conditional independence, chains and trees, sum–product message passing.
  - Worked example: the joint of a 3-node chain, marginal by message passing vs brute force.
  - Exercise: prove that a chain's joint factorises as $p(a)p(b\mid a)p(c\mid b)$.

- [x] **Ch. 12. Transformers** — slug `transformers-attention` (done: `/blog/transformers-attention/`)
  *Depends on: Ch. 6, Ch. 11.*
  Attention, queries, keys and values, scaled dot-product attention, multi-head attention, positional encoding, the transformer block.
  - Proof: why dividing by $\sqrt{d_k}$ keeps the logits' variance near 1 (assume unit-variance entries).
  - Worked example: attention over 3 tokens with 2-dimensional vectors.
  - Exercise: show that attention is invariant to a permutation of keys and values together.

- [x] **Ch. 13. Graph neural networks** — slug `graph-neural-networks` (done: `/blog/graph-neural-networks/`)
  *Depends on: Ch. 11, Ch. 12.*
  Graphs as inputs, message passing, permutation invariance and equivariance.
  - Proof: a sum over neighbours is invariant to the order of the neighbours.
  - Worked example: one message-passing step on a 4-node graph.
  - Exercise: show that a one-layer GNN cannot tell apart two graphs with the same degree sequence.
  - Related: `spectral-graph-theory-and-gnns` (already on the blog; link to it).

## Part 5: generative models

- [x] **Ch. 14. Sampling** — slug `sampling-methods` (done)

- [x] **Ch. 15. Discrete latent variables** — slug `discrete-latent-variables` (done: `/blog/discrete-latent-variables/`)
  *Depends on: Ch. 5, Ch. 14.*
  Mixtures, the EM algorithm, k-means as a limit, vector quantization.
  - Proof: EM increases the log-likelihood at each step (use Jensen's inequality).
  - Worked example: one EM iteration on a 1-D mixture of 2 Gaussians.
  - Exercise: show that k-means is EM for a mixture of equal-variance Gaussians as variance → 0.
  - Related: `latent-variable-models` (link to it; focus this post on discrete latents).

- [x] **Ch. 16. Continuous latent variables** — slug `continuous-latent-variables` (done: `/blog/continuous-latent-variables/`)
  *Depends on: Ch. 15.*
  Variational inference, the ELBO, the reparameterization trick, VAEs.
  - Proof: ELBO = log-likelihood − KL(q‖p).
  - Worked example: the ELBO for a 1-D Gaussian model with one latent.
  - Exercise: derive the KL between two Gaussians.
  - Related: `latent-variable-models` (link; go deeper here on the ELBO derivation).

- [x] **Ch. 17. Generative adversarial networks** — slug `generative-adversarial-networks` (done: `/blog/generative-adversarial-networks/`)
  *Depends on: Ch. 16.*
  The minimax game, the discriminator's optimal value, Jensen–Shannon divergence, training problems.
  - Proof: for fixed $G$, the optimal discriminator is $p_\text{data}/(p_\text{data}+p_g)$.
  - Worked example: one discriminator update on 2 real and 2 fake samples.
  - Exercise: show the JS divergence is 0 only when the two distributions are equal.
  - Related: `information-theory-for-deep-learning` (link to it).

- [x] **Ch. 18. Normalizing flows** — slug `normalizing-flows` (done: `/blog/normalizing-flows/`)
  *Depends on: Ch. 3, Ch. 16.*
  Change of variables, invertible maps, the Jacobian determinant, coupling layers.
  - Proof: the change-of-variables formula for a 1-D invertible map.
  - Worked example: a 1-D affine flow applied to a Gaussian, density checked numerically.
  - Exercise: show that the Jacobian of a triangular map has determinant equal to the product of its diagonal.
  - Related: `latent-variable-models` and `probability-foundations` (link to both).

- [x] **Ch. 19. Autoencoders** — slug `autoencoders` (done: `/blog/autoencoders/`)
  *Depends on: Ch. 6, Ch. 16.*
  Undercomplete and sparse autoencoders, denoising, the link to PCA.
  - Proof: a linear autoencoder with squared loss learns the principal subspace (state the result and prove the 1-D case).
  - Worked example: a 2-D to 1-D linear autoencoder on 4 points.
  - Exercise: show that a linear autoencoder with tied weights is PCA for 1 component.

- [x] **Ch. 20. Diffusion models** — slug `diffusion-models` (done: `/blog/diffusion-models/`)
  *Depends on: Ch. 16, Ch. 19.*
  Forward noising, the reverse denoising step, the training objective as a weighted denoising loss.
  - Proof: the closed form of the noised sample $x_t$ after $t$ steps of a Gaussian forward process.
  - Worked example: 3 noising steps on a 1-D value, with numbers.
  - Exercise: show that predicting the noise is equivalent to predicting the mean of the reverse step.
  - Related: the DDPM/DDIM material already on the blog (link to it).

- [x] **Extra (not in the book). Deep reinforcement learning** — slug `deep-reinforcement-learning` (done: `/blog/deep-reinforcement-learning/`)
  *Depends on: Ch. 6, Ch. 8.*
  Policy gradients, the REINFORCE estimator, value functions, actor–critic.
  - Proof: the REINFORCE identity $\nabla_\theta \mathbb{E}[R] = \mathbb{E}[R \nabla_\theta \log \pi_\theta]$.
  - Worked example: one REINFORCE update on a 2-action bandit.
  - Exercise: show that subtracting a baseline keeps the gradient estimate unbiased.
  - Related: `mathematical-foundations-of-reinforcement-learning` (link to it).

## Appendices

- [x] **App. A. Linear algebra** — slug `linear-algebra-for-deep-learning` (done: `/blog/linear-algebra-for-deep-learning/`)
  *Depends on: none.*
  Related: `matrix-decompositions` and `matrix-calculus` (already on the blog; link to them).

- [x] **App. B. Calculus of variations** — slug `calculus-of-variations` (done: `/blog/calculus-of-variations/`)
  *Depends on: none.*

- [x] **App. C. Lagrange multipliers** — slug `lagrange-multipliers` (done: `/blog/lagrange-multipliers/`)
  *Depends on: none.*
  Related: `convex-optimization-and-duality` (already on the blog; link to it).
