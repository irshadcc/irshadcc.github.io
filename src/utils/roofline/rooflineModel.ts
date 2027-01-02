// FLOPs, HBM bytes and best-case times of every operation in one Llama-style decoder block, for
// TransformerRoofline.astro and the numbers in the transformer-roofline post.
//
// Byte model: each operation reads its inputs from HBM once and writes its output back once
// (weights included), so an intensity here is the best an unfused kernel can have. One add,
// multiply, divide, exp or max counts as one FLOP. Checked against Table 1 of Yuan et al.
// (arXiv 2402.16363) for Llama 2 7B, and the totals against PaLM's 6N + 12LHQT per token.

export interface Gpu {
	name: string;
	/** Peak bf16 matmul FLOP/s on the tensor cores. */
	tensor: number;
	/** Peak FLOP/s for everything else: one operation per CUDA core and cycle. */
	vector: number;
	/** HBM bytes per second. */
	hbm: number;
}

/** 16,896 cores × 1.98 GHz = 33.5 TFLOP/s on the vector side. */
export const H100: Gpu = {
	name: "H100 SXM",
	tensor: 989e12,
	vector: 16896 * 1.98e9,
	hbm: 3.35e12,
};

export interface Block {
	/** Model width D. */
	width: number;
	/** Hidden width F of the gated MLP. */
	hidden: number;
	heads: number;
	kvHeads: number;
	/** Bytes per number (2 for bf16). */
	bytes: number;
}

export const LLAMA3_8B: Block = {
	width: 4096,
	hidden: 14336,
	heads: 32,
	kvHeads: 8,
	bytes: 2,
};

/** A block of another width with Llama 3 8B's proportions: 128-wide heads, F = 3.5 D. */
export function blockOfWidth(width: number, kvShare = 4): Block {
	const heads = width / 128;
	return {
		width,
		hidden: 3.5 * width,
		heads,
		kvHeads: Math.max(1, Math.round(heads / kvShare)),
		bytes: 2,
	};
}

export interface Workload {
	/** full: every position at once (training forward pass, prefill). decode: one new token each. */
	phase: "full" | "decode";
	/** Sequences B. */
	batch: number;
	/** Tokens per sequence L; in decode, the tokens in the cache including the new one. */
	length: number;
	/** full phase only: keep scores on the chip (fused), or write S and P to HBM (stored). */
	attention: "fused" | "stored";
}

export type Kind = "weights" | "attention" | "glue";

export interface Op {
	id: string;
	name: string;
	kind: Kind;
	flops: number;
	bytes: number;
}

/** Every operation of the block, in the order it runs. Equal neighbours are one entry. */
export function blockOps(m: Block, w: Workload): Op[] {
	const { width: D, hidden: F, heads: H, bytes: b } = m;
	const B = w.batch;
	const L = w.length;
	const N = w.phase === "full" ? B * L : B;
	const Dkv = (D / H) * m.kvHeads;
	const mat = (n: number, i: number, o: number) => ({
		flops: 2 * n * i * o,
		bytes: b * (n * i + i * o + n * o),
	});
	const times = (k: number, c: { flops: number; bytes: number }) => ({
		flops: k * c.flops,
		bytes: k * c.bytes,
	});
	const ops: Op[] = [];
	const add = (
		id: string,
		name: string,
		kind: Kind,
		c: { flops: number; bytes: number },
	) => ops.push({ id, name, kind, ...c });

	// Square, add, scale by 1/rms, multiply by the gain: 4 per number. Read x, write y.
	add("norm", "RMSNorm (two)", "glue", {
		flops: 2 * 4 * N * D,
		bytes: 2 * 2 * b * N * D,
	});
	add("q", "Q projection", "weights", mat(N, D, D));
	add("kv", "K and V projections", "weights", times(2, mat(N, D, Dkv)));
	// A 2-D rotation: 4 multiplies and 2 adds per pair of numbers.
	add("rope", "Rotary positions", "glue", {
		flops: 3 * N * (D + Dkv),
		bytes: 2 * b * N * (D + Dkv),
	});
	if (w.phase === "decode" || w.attention === "fused") {
		// Each (query, key) pair costs 2 D for the score and 2 D for the weighted sum.
		const pairs = w.phase === "decode" ? B * L : (B * L * (L + 1)) / 2;
		add("att", "Attention", "attention", {
			flops: 4 * D * pairs,
			bytes: b * (2 * N * D + 2 * B * L * Dkv),
		});
	} else {
		const S = B * H * L * L;
		add("qk", "Scores QKᵀ", "attention", {
			flops: 2 * B * L * L * D,
			bytes: b * (N * D + N * Dkv + S),
		});
		// Max, subtract, exp, sum, divide.
		add("soft", "Softmax", "glue", { flops: 5 * S, bytes: 2 * b * S });
		add("pv", "Weighted sum PV", "attention", {
			flops: 2 * B * L * L * D,
			bytes: b * (S + N * Dkv + N * D),
		});
	}
	add("o", "O projection", "weights", mat(N, D, D));
	add("up", "MLP up and gate", "weights", times(2, mat(N, D, F)));
	// SiLU x · 1 / (1 + e^−x): exp, add, divide, multiply; then multiply by the other branch.
	add("act", "SiLU × gate", "glue", { flops: 5 * N * F, bytes: 3 * b * N * F });
	add("down", "MLP down", "weights", mat(N, F, D));
	add("add", "Residual adds (two)", "glue", {
		flops: 2 * N * D,
		bytes: 2 * 3 * b * N * D,
	});
	return ops;
}

export interface Timed extends Op {
	/** FLOPs per byte. */
	intensity: number;
	peak: number;
	compute: number;
	memory: number;
	/** max(compute, memory): the best case with perfect overlap. */
	time: number;
	bound: "compute" | "memory";
	/** FLOP/s reached at the roof: flops / time. */
	rate: number;
}

export function timed(op: Op, gpu: Gpu = H100): Timed {
	const peak = op.kind === "glue" ? gpu.vector : gpu.tensor;
	const compute = op.flops / peak;
	const memory = op.bytes / gpu.hbm;
	const time = Math.max(compute, memory);
	return {
		...op,
		intensity: op.flops / op.bytes,
		peak,
		compute,
		memory,
		time,
		bound: compute >= memory ? "compute" : "memory",
		rate: op.flops / time,
	};
}

/** Matmul FLOPs the model needs: weights, plus each query with the keys it may attend to. */
export function modelFlops(m: Block, w: Workload): number {
	return blockOps(m, { ...w, attention: "fused" })
		.filter((o) => o.kind !== "glue")
		.reduce((s, o) => s + o.flops, 0);
}

export interface BlockTime {
	ops: Timed[];
	/** Seconds, with the operations run one after another. */
	time: number;
	/** modelFlops over peak × time: the best MFU this block can have with these kernels. */
	ceiling: number;
}

export function blockTime(m: Block, w: Workload, gpu: Gpu = H100): BlockTime {
	const ops = blockOps(m, w).map((o) => timed(o, gpu));
	const time = ops.reduce((s, o) => s + o.time, 0);
	return { ops, time, ceiling: modelFlops(m, w) / (gpu.tensor * time) };
}

/** KV cache of one block, in bytes, for the workload's sequences. */
export function cacheBytes(m: Block, w: Workload): number {
	return 2 * (m.width / m.heads) * m.kvHeads * m.bytes * w.batch * w.length;
}

export interface Model extends Block {
	layers: number;
	vocab: number;
}

export const LLAMA3_8B_MODEL: Model = {
	...LLAMA3_8B,
	layers: 32,
	vocab: 128256,
};

/** Seconds for one decode step of the whole model: every block plus the output matrix. */
export function decodeStep(
	m: Model,
	batch: number,
	length: number,
	gpu: Gpu = H100,
): number {
	const block = blockTime(
		m,
		{ phase: "decode", batch, length, attention: "fused" },
		gpu,
	).time;
	const head = timed(
		{
			id: "head",
			name: "Output matrix",
			kind: "weights",
			flops: 2 * batch * m.width * m.vocab,
			bytes: m.bytes * (batch * m.width + m.width * m.vocab + batch * m.vocab),
		},
		gpu,
	).time;
	return m.layers * block + head;
}

/** Trained numbers in the matrices that multiply every token (no embedding table, no norms). */
export function matmulParams(m: Model): number {
	const Dkv = (m.width / m.heads) * m.kvHeads;
	const block =
		2 * m.width * m.width + 2 * m.width * Dkv + 3 * m.width * m.hidden;
	return m.layers * block + m.width * m.vocab;
}
