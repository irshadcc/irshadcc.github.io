// Figure data for the spectral graph theory post (src/content/posts/spectral-graph-theory-and-gnns.mdx).
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";

/** How the graph neural networks in the post descend from spectral filtering. */
export const gnnFamilyNodes: BoxNode[] = [
	{
		id: "spectral",
		label: "Spectral filter",
		sub: "U g(Λ) Uᵀ x",
		col: 0,
		row: 1,
		group: 0,
		note: "Filter a signal in the graph Fourier basis. Exact and interpretable, but it needs the full eigendecomposition (O(n³) time, O(n²) memory) and the filter is tied to one graph's eigenvectors.",
	},
	{
		id: "cheb",
		label: "ChebNet (2016)",
		sub: "Σ θₖ Tₖ(L̃) x",
		col: 1,
		row: 1,
		group: 1,
		note: "Make the filter a degree-K polynomial of the rescaled Laplacian. No eigenvectors are needed: K sparse matrix–vector products, O(K|E|), and the filter only mixes nodes at most K hops apart.",
	},
	{
		id: "gcn",
		label: "GCN (2017)",
		sub: "σ(D̂^-½ Â D̂^-½ H W)",
		col: 2,
		row: 1,
		group: 2,
		note: "Keep only K = 1, tie the two coefficients, add self-loops and renormalize. One layer averages each node with its neighbours; depth, not polynomial degree, grows the receptive field.",
	},
	{
		id: "sage",
		label: "GraphSAGE (2017)",
		sub: "sample + aggregate",
		col: 3,
		row: 0,
		group: 3,
		note: "Inductive message passing: sample a fixed number of neighbours per layer, aggregate them (mean, LSTM or max-pooling) and concatenate with the node's own vector. Works on nodes and graphs unseen in training.",
	},
	{
		id: "gin",
		label: "GIN (2019)",
		sub: "sum + MLP",
		col: 3,
		row: 1,
		group: 3,
		note: "Sum aggregation followed by an MLP is injective on multisets, which makes a message-passing network exactly as discriminative as the 1-Weisfeiler–Leman test, the most any message-passing network can be.",
	},
	{
		id: "diffpool",
		label: "DiffPool (2018)",
		sub: "A′ = Sᵀ A S",
		col: 3,
		row: 2,
		group: 3,
		note: "Learned hierarchical pooling: a second GNN outputs a soft assignment S of nodes to clusters, and the graph is coarsened to the clusters for the next layers.",
	},
	{
		id: "seal",
		label: "SEAL (2018)",
		sub: "subgraph → link?",
		col: 3,
		row: 3,
		group: 3,
		note: "Link prediction as graph classification: extract the h-hop subgraph around a candidate pair, label nodes by their distances to the pair, and let a GNN decide whether the link exists.",
	},
];

export const gnnFamilyEdges: BoxEdge[] = [
	{ from: "spectral", to: "cheb" },
	{ from: "cheb", to: "gcn" },
	{ from: "gcn", to: "sage" },
	{ from: "gcn", to: "gin" },
	{ from: "gcn", to: "diffpool" },
	{ from: "gcn", to: "seal" },
];
