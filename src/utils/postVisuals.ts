export type SurfaceKind =
	| "saddle"
	| "loss-bowl"
	| "gaussian-peak"
	| "bimodal"
	| "ripple-wave"
	| "rl-ridge"
	| "vol-smile"
	| "roofline"
	| "terrain";

export type DiagramKind =
	| "roofline-plot"
	| "budget-valley"
	| "modular-clock"
	| "s-z-plane"
	| "taylor-curve"
	| "eigen-stretch"
	| "jacobian-grid"
	| "svd-factors"
	| "tensor-cube"
	| "two-curves"
	| "weight-fact-chain"
	| "rl-loop"
	| "rollout-policy"
	| "clip-band"
	| "float-bits"
	| "venn-entropy"
	| "encoder-bottleneck"
	| "graph-spectrum"
	| "likelihood-peak"
	| "backprop-graph"
	| "ensemble-trees"
	| "diffusion-noise"
	| "gp-band"
	| "gqa-heads"
	| "contrastive-pull"
	| "regret-curve"
	| "pca-ellipse"
	| "least-squares-line"
	| "curation-funnel"
	| "loss-mask"
	| "checkpoint-sawtooth"
	| "ellipse-to-circle"
	| "decision-boundary"
	| "deep-layers"
	| "conv-filter"
	| "bayes-net"
	| "attention-links"
	| "message-graph"
	| "mixture-clusters"
	| "latent-decoder"
	| "adversarial-pair"
	| "bent-grid"
	| "bottleneck"
	| "curve-bundle"
	| "touching-contour"
	| "cart-pole"
	| "bayes-tree"
	| "rank-collapse"
	| "eval-error-bar"
	| "l1-l2-ball"
	| "preference-pair"
	| "mcmc-walk"
	| "ab-distributions"
	| "mlir-stages"
	| "isa-split"
	| "verification"
	| "f2-matrix"
	| "block-mask"
	| "stretched-waves"
	| "triton-jit"
	| "min-cut"
	| "integer-lattice"
	| "ptx-isa"
	| "compiler-dag"
	| "loop-fusion"
	| "cute-layout"
	| "api-compose"
	| "tensor-core-mma"
	| "warp-lanes"
	| "cuda-tile"
	| "gpu-sm"
	| "gpu-allocator"
	| "ring-allreduce"
	| "ring-attention"
	| "fat-tree"
	| "shrinking-bars"
	| "expert-mesh"
	| "pathways-hub"
	| "pipeline-timeline"
	| "tensor-shard"
	| "zero-stages"
	| "parallel-mesh"
	| "subgraph-hop"
	| "transformer-block"
	| "jaxpr-trace"
	| "systolic-grid"
	| "paged-kv"
	| "draft-verify"
	| "radix-tree"
	| "bpe-merge"
	| "token-stream"
	| "hash-ring"
	| "quorum-vote"
	| "ray-actors"
	| "db-shards"
	| "hbm-stack"
	| "browser-dom"
	| "cpu-pipeline"
	| "flame-graph"
	| "order-book"
	| "lsm-tiers"
	| "two-tower"
	| "wave-packet"
	| "quantum-circuit"
	| "python-loop"
	| "tree-algo";

export type PostVisualSpec =
	| { mode: "surface"; kind: SurfaceKind }
	| { mode: "diagram"; kind: DiagramKind };

export interface SurfaceQuad {
	points: string;
	fill: string;
	edge: string;
}

export interface SurfaceMesh {
	quads: SurfaceQuad[];
}

const POST_VISUAL_MAP: Record<string, PostVisualSpec> = {
	// --- Math ---
	"hessian-matrix": { mode: "surface", kind: "saddle" },
	"convex-optimization-and-duality": { mode: "surface", kind: "saddle" },
	"game-theory": { mode: "surface", kind: "saddle" },
	"fourier-analysis-and-sampling": { mode: "surface", kind: "ripple-wave" },
	"fourier-laplace-and-z-transforms": { mode: "diagram", kind: "s-z-plane" },
	"taylor-series": { mode: "diagram", kind: "taylor-curve" },
	"number-theory": { mode: "diagram", kind: "modular-clock" },
	"matrix-calculus": { mode: "diagram", kind: "jacobian-grid" },
	"linear-algebra-for-deep-learning": {
		mode: "diagram",
		kind: "eigen-stretch",
	},
	"matrix-decompositions": { mode: "diagram", kind: "svd-factors" },
	"tensor-decompositions": { mode: "diagram", kind: "tensor-cube" },
	"importance-sampling": { mode: "diagram", kind: "two-curves" },

	// --- Machine Learning ---
	"scaling-laws": { mode: "diagram", kind: "budget-valley" },
	"gradient-descent": { mode: "surface", kind: "loss-bowl" },
	"mu-transfer": { mode: "surface", kind: "loss-bowl" },
	"bayesian-statistics-and-optimisation": { mode: "surface", kind: "bimodal" },
	"optimal-transport-machine-learning": { mode: "surface", kind: "bimodal" },
	"3d-gaussian-splatting": { mode: "surface", kind: "gaussian-peak" },
	"lidar-and-autonomous-driving": { mode: "surface", kind: "terrain" },
	"mathematical-foundations-of-reinforcement-learning": {
		mode: "surface",
		kind: "rl-ridge",
	},
	"how-weights-know-things": { mode: "diagram", kind: "weight-fact-chain" },
	"kl-divergence-estimators": { mode: "diagram", kind: "two-curves" },
	"landmark-papers-in-reinforcement-learning": {
		mode: "diagram",
		kind: "rl-loop",
	},
	"rl-for-llms-verl-and-miles": { mode: "diagram", kind: "rollout-policy" },
	"trust-region-masking-and-lr-decay": { mode: "diagram", kind: "clip-band" },
	"floating-point-and-quantization": { mode: "diagram", kind: "float-bits" },
	"information-theory-for-deep-learning": {
		mode: "diagram",
		kind: "venn-entropy",
	},
	"latent-variable-models": { mode: "diagram", kind: "encoder-bottleneck" },
	"spectral-graph-theory-and-gnns": { mode: "diagram", kind: "graph-spectrum" },
	"statistical-estimation": { mode: "diagram", kind: "likelihood-peak" },
	backpropagation: { mode: "diagram", kind: "backprop-graph" },
	"bagging-and-boosting": { mode: "diagram", kind: "ensemble-trees" },
	"diffusion-models": { mode: "diagram", kind: "diffusion-noise" },
	"gaussian-process": { mode: "diagram", kind: "gp-band" },
	"grouped-query-and-multi-head-latent-attention": {
		mode: "diagram",
		kind: "gqa-heads",
	},
	"negative-sampling-log-odds-correction": {
		mode: "diagram",
		kind: "contrastive-pull",
	},
	"online-learning-regret-ftrl": { mode: "diagram", kind: "regret-curve" },
	"principal-component-analysis": { mode: "diagram", kind: "pca-ellipse" },
	"probability-foundations": { mode: "diagram", kind: "bayes-tree" },
	"standard-distributions": { mode: "diagram", kind: "pca-ellipse" },
	"deep-learning-introduction": { mode: "diagram", kind: "taylor-curve" },
	"single-layer-regression": { mode: "diagram", kind: "least-squares-line" },
	"single-layer-classification": { mode: "diagram", kind: "decision-boundary" },
	"deep-neural-networks": { mode: "diagram", kind: "deep-layers" },
	"convolutional-networks": { mode: "diagram", kind: "conv-filter" },
	"structured-distributions": { mode: "diagram", kind: "bayes-net" },
	"transformers-attention": { mode: "diagram", kind: "attention-links" },
	"graph-neural-networks": { mode: "diagram", kind: "message-graph" },
	"discrete-latent-variables": { mode: "diagram", kind: "mixture-clusters" },
	"continuous-latent-variables": { mode: "diagram", kind: "latent-decoder" },
	"generative-adversarial-networks": {
		mode: "diagram",
		kind: "adversarial-pair",
	},
	"normalizing-flows": { mode: "diagram", kind: "bent-grid" },
	autoencoders: { mode: "diagram", kind: "bottleneck" },
	"calculus-of-variations": { mode: "diagram", kind: "curve-bundle" },
	"lagrange-multipliers": { mode: "diagram", kind: "touching-contour" },
	"deep-reinforcement-learning": { mode: "diagram", kind: "cart-pole" },
	"rank-collapse": { mode: "diagram", kind: "rank-collapse" },
	"evaluating-language-models": { mode: "diagram", kind: "eval-error-bar" },
	regularization: { mode: "diagram", kind: "l1-l2-ball" },
	"reinforcement-learning-and-llm-alignment": {
		mode: "diagram",
		kind: "preference-pair",
	},
	"sampling-methods": { mode: "diagram", kind: "mcmc-walk" },
	"ab-testing": { mode: "diagram", kind: "ab-distributions" },

	// --- Compilers ---
	"build-a-tensor-language-with-mlir": { mode: "diagram", kind: "mlir-stages" },
	"llvm-x86-arm-backend": { mode: "diagram", kind: "isa-split" },
	"formal-verification": { mode: "diagram", kind: "verification" },
	"linear-layouts": { mode: "diagram", kind: "f2-matrix" },
	"flex-attention-lowering": { mode: "diagram", kind: "block-mask" },
	"triton-jit": { mode: "diagram", kind: "triton-jit" },
	"aot-autograd": { mode: "diagram", kind: "min-cut" },
	"integer-set-relations": { mode: "diagram", kind: "integer-lattice" },
	"llvm-nvptx-backend": { mode: "diagram", kind: "ptx-isa" },
	mlir: { mode: "diagram", kind: "compiler-dag" },
	"torch-inductor": { mode: "diagram", kind: "loop-fusion" },

	// --- CUDA & GPU ---
	"nsight-compute-guide": { mode: "surface", kind: "roofline" },
	"cute-dsl": { mode: "diagram", kind: "cute-layout" },
	"cute-dsl-api": { mode: "diagram", kind: "api-compose" },
	"cute-dsl-tcgen05-mma": { mode: "diagram", kind: "tensor-core-mma" },
	"cute-dsl-warp-and-warpgroup-mma": { mode: "diagram", kind: "warp-lanes" },
	"cute-gemm-memory-access": { mode: "diagram", kind: "cuda-tile" },
	"flash-attention": { mode: "diagram", kind: "block-mask" },
	"hopper-blackwell-kernel-qa": { mode: "diagram", kind: "gpu-sm" },
	"mathematical-foundations-cute-layout": {
		mode: "diagram",
		kind: "integer-lattice",
	},
	ptx: { mode: "diagram", kind: "ptx-isa" },
	"pytorch-cuda-allocator": { mode: "diagram", kind: "gpu-allocator" },

	// --- Distributed Training ---
	"collective-communication": { mode: "diagram", kind: "ring-allreduce" },
	"distributed-topology": { mode: "diagram", kind: "fat-tree" },
	"gpu-cluster-operations": { mode: "diagram", kind: "shrinking-bars" },
	"expert-parallelism": { mode: "diagram", kind: "expert-mesh" },
	"google-pathways": { mode: "diagram", kind: "pathways-hub" },
	"pipeline-parallelism": { mode: "diagram", kind: "pipeline-timeline" },
	"context-parallelism": { mode: "diagram", kind: "ring-attention" },
	"tensor-parallelism": { mode: "diagram", kind: "tensor-shard" },
	"train-rollout-mismatch-rl-kernel": {
		mode: "diagram",
		kind: "rollout-policy",
	},
	"zero-and-fsdp": { mode: "diagram", kind: "zero-stages" },
	"choosing-a-parallelism-strategy": { mode: "diagram", kind: "parallel-mesh" },

	// --- DL Frameworks ---
	"higher-order-operators": { mode: "diagram", kind: "subgraph-hop" },
	"huggingface-transformers-internals": {
		mode: "diagram",
		kind: "transformer-block",
	},
	"jax-internals": { mode: "diagram", kind: "jaxpr-trace" },
	"pallas-kernels": { mode: "diagram", kind: "cute-layout" },
	"pytorch-on-tpu": { mode: "diagram", kind: "systolic-grid" },
	"torch-fx-graph": { mode: "diagram", kind: "compiler-dag" },

	// --- Inference ---
	"kv-cache-and-paged-attention": { mode: "diagram", kind: "paged-kv" },
	"sglang-internals": { mode: "diagram", kind: "radix-tree" },
	tokenisation: { mode: "diagram", kind: "bpe-merge" },
	"speculative-decoding": { mode: "diagram", kind: "draft-verify" },
	"vllm-internals": { mode: "diagram", kind: "token-stream" },
	"vllm-sglang-model-integration": {
		mode: "diagram",
		kind: "transformer-block",
	},

	// --- Distributed Systems, Systems, C++/Python, Databases, Other ---
	"consistent-hashing": { mode: "diagram", kind: "hash-ring" },
	"paxos-and-raft": { mode: "diagram", kind: "quorum-vote" },
	"ray-architecture": { mode: "diagram", kind: "ray-actors" },
	"payment-gateway-mysql-sharding": { mode: "diagram", kind: "db-shards" },
	"hard-system-design-problems": { mode: "diagram", kind: "fat-tree" },
	"high-bandwidth-memory": { mode: "diagram", kind: "hbm-stack" },
	"systolic-arrays": { mode: "diagram", kind: "systolic-grid" },
	"transformer-roofline": { mode: "diagram", kind: "roofline-plot" },
	"how-browsers-render-pages": { mode: "diagram", kind: "browser-dom" },
	"qemu-internals": { mode: "diagram", kind: "isa-split" },
	"cpu-microarchitecture": { mode: "diagram", kind: "cpu-pipeline" },
	"cpu-performance-lab": { mode: "diagram", kind: "flame-graph" },
	"order-book-cpp": { mode: "diagram", kind: "order-book" },
	"leveldb-rocksdb-internals": { mode: "diagram", kind: "lsm-tiers" },
	"generative-retrieval-in-recommender-systems": {
		mode: "diagram",
		kind: "radix-tree",
	},
	"retrieval-and-recall-in-recommender-systems": {
		mode: "diagram",
		kind: "two-tower",
	},
	"wifi-and-lidar-waves": { mode: "diagram", kind: "wave-packet" },
	"quantum-computing": { mode: "diagram", kind: "quantum-circuit" },
	"qubits-and-amplitudes": { mode: "diagram", kind: "quantum-circuit" },
	"measurement-and-the-born-rule": { mode: "diagram", kind: "quantum-circuit" },
	"quant-trading-interviews": { mode: "surface", kind: "vol-smile" },
	"cpython-internals": { mode: "diagram", kind: "python-loop" },
	"competitive-programming": { mode: "diagram", kind: "tree-algo" },
	"pretraining-data": { mode: "diagram", kind: "curation-funnel" },
	"post-training-data-formats": { mode: "diagram", kind: "loss-mask" },
	"long-context-architectures": { mode: "diagram", kind: "stretched-waves" },
	"pretraining-loop": { mode: "diagram", kind: "checkpoint-sawtooth" },
	"muon-optimizer": { mode: "diagram", kind: "ellipse-to-circle" },
};

export function resolvePostVisual(
	postId: string,
	folderSlug: string,
): PostVisualSpec {
	const direct = POST_VISUAL_MAP[postId];
	if (direct) return direct;

	if (folderSlug === "math") return { mode: "diagram", kind: "taylor-curve" };
	if (folderSlug === "machine-learning") {
		return { mode: "diagram", kind: "gp-band" };
	}
	if (folderSlug === "compilers" || folderSlug === "dl-frameworks") {
		return { mode: "diagram", kind: "compiler-dag" };
	}
	if (folderSlug === "cuda" || folderSlug === "gpu") {
		return { mode: "diagram", kind: "cuda-tile" };
	}
	if (folderSlug === "distributed-training") {
		return { mode: "diagram", kind: "ring-allreduce" };
	}
	if (folderSlug === "inference") {
		return { mode: "diagram", kind: "token-stream" };
	}
	return { mode: "diagram", kind: "compiler-dag" };
}

/** Viridis perceptual colormap stops matching the reference loss-landscape look. */
const VIRIDIS_STOPS: [number, number, number][] = [
	[68, 1, 84], // #440154 deep violet valley
	[72, 40, 120], // #482878
	[62, 73, 137], // #3e4989
	[49, 104, 142], // #31688e
	[38, 130, 142], // #26828e
	[31, 158, 137], // #1f9e89
	[53, 183, 121], // #35b779
	[110, 206, 88], // #6ece58
	[181, 222, 43], // #b5de2b
	[253, 231, 37], // #fde725 radiant yellow peak
];

function viridisHex(tRaw: number, darken = 1): string {
	const t = Math.max(0, Math.min(1, tRaw));
	const scaled = t * (VIRIDIS_STOPS.length - 1);
	const lo = Math.floor(scaled);
	const hi = Math.min(VIRIDIS_STOPS.length - 1, lo + 1);
	const frac = scaled - lo;
	const r = Math.round(
		(VIRIDIS_STOPS[lo][0] +
			(VIRIDIS_STOPS[hi][0] - VIRIDIS_STOPS[lo][0]) * frac) *
			darken,
	);
	const g = Math.round(
		(VIRIDIS_STOPS[lo][1] +
			(VIRIDIS_STOPS[hi][1] - VIRIDIS_STOPS[lo][1]) * frac) *
			darken,
	);
	const b = Math.round(
		(VIRIDIS_STOPS[lo][2] +
			(VIRIDIS_STOPS[hi][2] - VIRIDIS_STOPS[lo][2]) * frac) *
			darken,
	);
	return `rgb(${r},${g},${b})`;
}

/** Smooth deterministic ridge detail for rich loss-landscape texture. */
function ridgeNoise(u: number, v: number): number {
	return (
		0.075 * Math.sin(5.4 * u + 2.1 * v) * Math.cos(4.7 * v - 1.3 * u) +
		0.04 * Math.sin(9.2 * u - 7.8 * v)
	);
}

function evalSurface(kind: SurfaceKind, u: number, v: number): number {
	switch (kind) {
		case "saddle":
			return 0.72 * (u * u - v * v) + 0.06 * Math.sin(4 * u) * Math.cos(4 * v);
		case "loss-bowl": {
			const r2 = u * u + v * v;
			return (
				0.55 * r2 +
				0.34 * (1 - Math.exp(-3.4 * r2)) +
				0.22 * Math.sin(2.8 * u) * Math.cos(2.5 * v) +
				ridgeNoise(u, v) * (0.4 + 0.9 * r2)
			);
		}
		case "gaussian-peak":
			return Math.exp(-2.6 * (u * u + v * v)) + 0.05 * ridgeNoise(u, v);
		case "bimodal":
			return (
				0.95 * Math.exp(-4.2 * ((u + 0.42) ** 2 + (v - 0.24) ** 2)) +
				0.78 * Math.exp(-4.0 * ((u - 0.44) ** 2 + (v + 0.28) ** 2)) +
				0.18 * (u * u + v * v) +
				0.55 * ridgeNoise(u, v)
			);
		case "ripple-wave": {
			const r = Math.hypot(u, v);
			return Math.cos(5.2 * r) * Math.exp(-0.75 * r * r);
		}
		case "rl-ridge":
			return (
				Math.exp(-3.2 * (v - 0.34 * Math.sin(2.5 * u)) ** 2) *
					(0.55 + 0.45 * u) +
				0.4 * ridgeNoise(u, v)
			);
		case "vol-smile":
			return 0.56 * u * u + 0.42 * Math.exp(-2.1 * (v + 0.55));
		case "roofline": {
			const ramp = Math.min(0.85, 0.92 * (u + 1.02));
			return ramp * (0.52 + 0.48 * (v + 1) * 0.5);
		}
		case "terrain":
			return (
				0.74 * Math.exp(-4.6 * ((u - 0.16) ** 2 + (v + 0.08) ** 2)) +
				0.56 * Math.exp(-5.8 * ((u + 0.48) ** 2 + (v - 0.34) ** 2)) +
				0.38 * Math.exp(-7.0 * ((u - 0.52) ** 2 + (v - 0.42) ** 2)) +
				0.8 * ridgeNoise(u, v)
			);
	}
}

function fmt(n: number): string {
	return n.toFixed(1);
}

const meshCache = new Map<string, SurfaceMesh>();

/**
 * Computes a smooth, painter-sorted isometric Viridis 3D surface mesh
 * inside viewBox 0 0 96 64 for dark-obsidian tiles and high-res post covers.
 */
export function buildSurfaceMesh(
	kind: SurfaceKind,
	resolution: "tile" | "cover" = "tile",
): SurfaceMesh {
	const cacheKey = `${kind}:${resolution}`;
	const cached = meshCache.get(cacheKey);
	if (cached) return cached;

	const N = resolution === "cover" ? 24 : 15;
	const rawZ: number[][] = [];
	let zMin = Number.POSITIVE_INFINITY;
	let zMax = Number.NEGATIVE_INFINITY;

	for (let i = 0; i <= N; i++) {
		const row: number[] = [];
		const u = -1 + (2 * i) / N;
		for (let j = 0; j <= N; j++) {
			const v = -1 + (2 * j) / N;
			const z = evalSurface(kind, u, v);
			row.push(z);
			if (z < zMin) zMin = z;
			if (z > zMax) zMax = z;
		}
		rawZ.push(row);
	}

	const zSpan = Math.max(1e-6, zMax - zMin);
	const projectRaw = (u: number, v: number, zVal: number) => {
		const zNorm = ((zVal - zMin) / zSpan) * 2 - 1;
		const x = 48 + (u - v) * 19.2;
		const y = 32 + (u + v) * 8.4 - zNorm * 11.8;
		return { x, y, h: (zVal - zMin) / zSpan };
	};

	const pts: { x: number; y: number; h: number }[][] = [];
	let yMin = Number.POSITIVE_INFINITY;
	let yMax = Number.NEGATIVE_INFINITY;

	for (let i = 0; i <= N; i++) {
		const row: { x: number; y: number; h: number }[] = [];
		const u = -1 + (2 * i) / N;
		for (let j = 0; j <= N; j++) {
			const v = -1 + (2 * j) / N;
			const p = projectRaw(u, v, rawZ[i][j]);
			if (p.y < yMin) yMin = p.y;
			if (p.y > yMax) yMax = p.y;
			row.push(p);
		}
		pts.push(row);
	}

	const yOffset = 32 - (yMin + yMax) / 2;
	for (let i = 0; i <= N; i++) {
		for (let j = 0; j <= N; j++) {
			pts[i][j].y += yOffset;
		}
	}

	const quadsWithDepth: { depth: number; quad: SurfaceQuad }[] = [];
	for (let i = 0; i < N; i++) {
		for (let j = 0; j < N; j++) {
			const p00 = pts[i][j];
			const p10 = pts[i + 1][j];
			const p11 = pts[i + 1][j + 1];
			const p01 = pts[i][j + 1];
			const h = (p00.h + p10.h + p11.h + p01.h) / 4;
			// Subtle directional slope shading for crisp 3D facet relief
			const slope = (p10.h - p00.h) * 0.55 + (p01.h - p00.h) * 0.25;
			const shade = Math.max(0.82, Math.min(1.12, 0.98 + slope * 0.65));
			quadsWithDepth.push({
				depth: i + j,
				quad: {
					points: `${fmt(p00.x)},${fmt(p00.y)} ${fmt(p10.x)},${fmt(p10.y)} ${fmt(p11.x)},${fmt(p11.y)} ${fmt(p01.x)},${fmt(p01.y)}`,
					fill: viridisHex(h, shade),
					edge: viridisHex(h, shade * 0.92),
				},
			});
		}
	}
	quadsWithDepth.sort((a, b) => a.depth - b.depth);

	const mesh: SurfaceMesh = {
		quads: quadsWithDepth.map((q) => q.quad),
	};
	meshCache.set(cacheKey, mesh);
	return mesh;
}
