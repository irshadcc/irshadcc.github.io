// Figure data for the latent-variable models post (src/content/posts/latent-variable-models.mdx).
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";

/** A VAE's forward pass: encoder, reparameterized sample, decoder and the two loss terms. */
export const vaeNodes: BoxNode[] = [
	{
		id: "x",
		label: "x",
		sub: "data point",
		col: 0,
		row: 1,
		group: 0,
		note: "An observed data point, for example an image. The VAE's loss is the negative ELBO of this one point, averaged over a minibatch.",
	},
	{
		id: "enc",
		label: "Encoder qφ(z | x)",
		sub: "neural network",
		col: 1,
		row: 1,
		group: 1,
		note: "Amortized inference: one network maps any x to the parameters of its approximate posterior, instead of optimizing a separate q for every data point.",
	},
	{
		id: "musig",
		label: "µφ(x), σφ(x)",
		sub: "posterior parameters",
		col: 2,
		row: 1,
		group: 1,
		note: "The mean and standard deviation of a diagonal Gaussian qφ(z | x). Usually the network outputs log σ² so that σ stays positive.",
	},
	{
		id: "eps",
		label: "ε ~ N(0, I)",
		sub: "noise, no parameters",
		col: 2,
		row: 0,
		group: 4,
		note: "All the randomness lives here. Because ε does not depend on φ, the sample below is a deterministic, differentiable function of φ, and backpropagation can pass through it.",
	},
	{
		id: "z",
		label: "z = µ + σ ⊙ ε",
		sub: "reparameterization",
		col: 3,
		row: 1,
		group: 2,
		note: "The reparameterization trick. Sampling z ~ N(µ, σ²) directly would block gradients; writing it as µ + σ ⊙ ε moves the randomness into ε.",
	},
	{
		id: "dec",
		label: "Decoder pθ(x | z)",
		sub: "neural network",
		col: 4,
		row: 1,
		group: 1,
		note: "Maps a latent code to a distribution over data, for example Bernoulli pixels or a Gaussian with fixed variance. Its log density at x is the reconstruction term.",
	},
	{
		id: "rec",
		label: "Reconstruction",
		sub: "log pθ(x | z)",
		col: 4,
		row: 2,
		group: 3,
		note: "A one-sample Monte Carlo estimate of E_q[log pθ(x | z)]. For a Gaussian decoder with fixed variance it is a squared error up to constants.",
	},
	{
		id: "kl",
		label: "KL term",
		sub: "KL(qφ(z | x) ‖ p(z))",
		col: 2,
		row: 2,
		group: 3,
		note: "For a diagonal Gaussian q and a standard normal prior this is ½ Σⱼ (µⱼ² + σⱼ² − 1 − ln σⱼ²), in closed form, with no sampling.",
	},
];

export const vaeEdges: BoxEdge[] = [
	{ from: "x", to: "enc" },
	{ from: "enc", to: "musig" },
	{ from: "musig", to: "z" },
	{ from: "eps", to: "z" },
	{ from: "z", to: "dec" },
	{ from: "dec", to: "rec" },
	{ from: "musig", to: "kl" },
];

/** VQ-VAE: encoder, nearest-codebook quantization, decoder, and the prior trained afterwards. */
export const vqNodes: BoxNode[] = [
	{
		id: "x",
		label: "x",
		sub: "image",
		col: 0,
		row: 0,
		group: 0,
		note: "The input. In VQ-VAE it is mapped to a grid of latent vectors, one per spatial position.",
	},
	{
		id: "enc",
		label: "Encoder",
		sub: "zₑ(x)",
		col: 1,
		row: 0,
		group: 1,
		note: "A convolutional network whose output at each position is a continuous vector zₑ of dimension D.",
	},
	{
		id: "book",
		label: "Codebook",
		sub: "e₁, …, e_K",
		col: 2,
		row: 1,
		group: 4,
		note: "K learned vectors of dimension D. They are moved toward the encoder outputs assigned to them by the codebook loss (or by exponential moving averages).",
	},
	{
		id: "q",
		label: "Nearest code",
		sub: "z_q = nearest eₖ",
		col: 2,
		row: 0,
		group: 2,
		note: "Quantization: each vector is replaced by its nearest codebook entry. The argmin has no useful gradient, so training copies the decoder's gradient at z_q straight to zₑ (the straight-through estimator).",
	},
	{
		id: "dec",
		label: "Decoder",
		sub: "p(x | z_q)",
		col: 3,
		row: 0,
		group: 1,
		note: "Reconstructs the image from the grid of codes.",
	},
	{
		id: "prior",
		label: "Prior over codes",
		sub: "PixelCNN, trained later",
		col: 3,
		row: 1,
		group: 3,
		note: "After the autoencoder is trained, an autoregressive model is fitted to the grids of code indices. Sampling from it and decoding generates new images.",
	},
];

export const vqEdges: BoxEdge[] = [
	{ from: "x", to: "enc" },
	{ from: "enc", to: "q" },
	{ from: "book", to: "q", dashed: true },
	{ from: "q", to: "dec" },
	{ from: "q", to: "prior", dashed: true },
];
