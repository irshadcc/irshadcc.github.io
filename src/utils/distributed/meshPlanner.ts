// The accounting behind MeshPlanner.astro and ServingPlanner.astro: memory per GPU and time per
// step of a Llama-style model cut by tensor, context, pipeline and data parallelism, and the
// decode speed of a serving layout. A first-order model with every rate in RATES, not a
// measurement. Ranks are numbered in the order TP, CP, DP, PP, so a group uses NVLink as long as
// its members sit in the same server.

export interface Model {
	id: string;
	name: string;
	/** Width, layers, query heads, width of all key (or value) heads together, SwiGLU width, vocabulary. */
	h: number;
	L: number;
	heads: number;
	hkv: number;
	F: number;
	V: number;
}

export const MODELS: Model[] = [
	{
		id: "8b",
		name: "Llama 3 8B",
		h: 4096,
		L: 32,
		heads: 32,
		hkv: 1024,
		F: 14336,
		V: 128256,
	},
	{
		id: "70b",
		name: "Llama 3 70B",
		h: 8192,
		L: 80,
		heads: 64,
		hkv: 1024,
		F: 28672,
		V: 128256,
	},
	{
		id: "405b",
		name: "Llama 3 405B",
		h: 16384,
		L: 126,
		heads: 128,
		hkv: 1024,
		F: 53248,
		V: 128256,
	},
];

export const modelById = (id: string): Model =>
	MODELS.find((m) => m.id === id) ?? MODELS[1];

/** H100 figures, with an assumed compute rate (peak bf16 is 989 TFLOP/s). */
export const RATES = {
	peak: 989e12,
	flops: 600e12,
	hbm: 3.35e12,
	nvlink: 450e9,
	network: 50e9,
	alpha: 10e-6,
	/** Memory of one GPU, and the part left for the job after buffers and fragmentation. */
	memory: 80e9,
	usable: 72e9,
};

export const layerParams = (m: Model) =>
	2 * m.h * m.h + 2 * m.h * m.hkv + 3 * m.h * m.F;
export const headParams = (m: Model) => m.h * m.V;
/** All weights: layers, embedding and output head (norms left out: under 0.01%). */
export const totalParams = (m: Model) =>
	m.L * layerParams(m) + 2 * headParams(m);
/** Bytes kept for the backward pass per token and layer, in bf16. */
export const savedPerToken = (m: Model) => 2 * (6 * m.h + 2 * m.hkv + 4 * m.F);
/** Training FLOPs per token: 6 per multiplying weight, plus causal attention over s tokens. */
export const trainFlops = (m: Model, s: number) =>
	6 * (m.L * layerParams(m) + headParams(m)) + 6 * s * m.h * m.L;

/**
 * Seconds for a reduce-scatter or an all-gather of `bytes` over n ranks, `local` of them per
 * server: a ring inside each server, then a ring across servers on each GPU's share.
 */
export function halfReduce(bytes: number, n: number, local: number): number {
	const g = Math.max(1, Math.min(n, local));
	const r = n / g;
	return (
		(g - 1) * RATES.alpha +
		((g - 1) / g) * (bytes / RATES.nvlink) +
		(r - 1) * RATES.alpha +
		((r - 1) / r) * (bytes / g / RATES.network)
	);
}

export type State = "dp" | "zero1" | "fsdp";

export interface Plan {
	model: Model;
	gpus: number;
	/** GPUs that share NVLink. */
	server: number;
	tp: number;
	cp: number;
	pp: number;
	/** Tokens per sequence, sequences per step over the whole job, sequences per microbatch. */
	s: number;
	batch: number;
	micro: number;
	state: State;
	/** Keep only each layer's input and run the layer again in the backward pass. */
	recompute: boolean;
}

export interface Cost {
	/** Data-parallel copies and microbatches per copy; `error` says why a plan is impossible. */
	dp: number;
	m: number;
	error?: string;
	/** Bytes per GPU. */
	weights: number;
	optimizer: number;
	gathered: number;
	activations: number;
	memory: number;
	fits: boolean;
	/** Seconds per step on one GPU. */
	compute: number;
	again: number;
	bubble: number;
	tpTime: number;
	cpTime: number;
	ppTime: number;
	dpTime: number;
	/** GB that one GPU sends per step, by cut. */
	sent: { tp: number; cp: number; pp: number; dp: number };
	/** Step with no communication hidden, and with all of it behind the compute. */
	exposed: number;
	hidden: number;
	mfuExposed: number;
	mfuHidden: number;
	/** Which cuts stay on NVLink. */
	local: { tp: boolean; cp: boolean; pp: boolean; dp: boolean };
}

export function trainCost(p: Plan): Cost {
	const { model: M, tp: t, cp: c, pp, s, micro: b } = p;
	const dp = p.gpus / (t * c * pp);
	const m = p.batch / (dp * b);
	let error: string | undefined;
	if (!Number.isInteger(dp) || dp < 1)
		error = `TP × CP × PP = ${t * c * pp} needs more than ${p.gpus} GPUs.`;
	else if (M.heads % t) error = `${M.heads} heads cannot be split ${t} ways.`;
	else if (!Number.isInteger(m) || m < 1)
		error = `${p.batch} sequences are too few for ${dp} copies with ${b} per microbatch.`;

	// Memory of the fullest GPU: the first pipeline stage.
	const layers = Math.ceil(M.L / pp);
	const own =
		(layers * layerParams(M) + (pp === 1 ? 2 : 1) * headParams(M)) / t;
	const sharers = dp * c; // ranks with the same weights
	const shard = (x: boolean) => (x ? sharers : 1);
	const weights = (4 * own) / shard(p.state === "fsdp");
	const optimizer = (12 * own) / shard(p.state !== "dp");
	// FSDP holds two gathered layers (current and prefetched) and one layer's full gradients.
	const gathered =
		p.state === "fsdp" && sharers > 1 ? (3 * 2 * layerParams(M)) / t : 0;
	const tokens = (b * s) / (t * c); // one GPU's share of a microbatch's activations
	const flight = Math.min(pp, Math.max(1, m));
	const saved = savedPerToken(M) * tokens;
	const activations =
		(p.recompute
			? flight * layers * 2 * M.h * tokens + saved
			: flight * layers * saved) + (pp === 1 ? 4 * M.V * tokens : 0);
	const memory = weights + optimizer + gathered + activations;

	// Time.
	const work = (p.batch * s * trainFlops(M, s)) / p.gpus;
	const compute = work / RATES.flops;
	const again = p.recompute ? compute / 3 : 0;
	const bubble = ((pp - 1) / m) * (compute + again);
	const passes = p.recompute ? 1.5 : 1; // recomputing repeats the forward pass's collectives
	const perStep = (m * M.L) / pp; // layers run by one GPU per step

	const act = (2 * M.h * b * s) / c;
	const tpTime =
		t > 1 ? perStep * passes * 4 * 2 * halfReduce(act, t, p.server) : 0;
	const tpSent = perStep * passes * 4 * 2 * ((t - 1) / t) * act;

	const kv = (4 * M.hkv * b * s) / (c * t);
	const cpLocal = t * c <= p.server;
	const hop = (bytes: number, near: boolean) =>
		RATES.alpha + bytes / (near ? RATES.nvlink : RATES.network);
	const cpTime = perStep * passes * 2 * (c - 1) * hop(kv, cpLocal);
	const cpSent = perStep * passes * 2 * (c - 1) * kv;

	const edge = (2 * M.h * b * s) / (t * c);
	const ppLocal = p.gpus <= p.server;
	const ppTime = pp > 1 ? m * 2 * hop(edge, ppLocal) : 0;
	const ppSent = pp > 1 ? m * 2 * edge : 0;

	const grads = (2 * totalParams(M)) / (pp * t);
	const near = Math.max(1, p.server / t);
	const rounds = p.state === "fsdp" ? 3 * m : 2;
	const units = p.state === "fsdp" ? M.L / pp : 1; // FSDP runs one collective per layer
	const dpTime =
		sharers > 1 ? rounds * units * halfReduce(grads / units, sharers, near) : 0;
	const dpSent = rounds * ((sharers - 1) / sharers) * grads;

	const comm = tpTime + cpTime + ppTime + dpTime;
	const local = {
		tp: t <= p.server,
		cp: cpLocal,
		pp: ppLocal,
		dp: t * sharers <= p.server,
	};
	const near_ =
		(local.tp ? tpTime : 0) + (cpLocal ? cpTime : 0) + (ppLocal ? ppTime : 0);
	const fast = near_ + (local.dp ? dpTime : 0);
	const exposed = compute + again + bubble + comm;
	const hidden = bubble + Math.max(compute + again, fast, comm - fast);
	return {
		dp,
		m,
		error,
		weights,
		optimizer,
		gathered,
		activations,
		memory,
		fits: memory <= RATES.usable,
		compute,
		again,
		bubble,
		tpTime,
		cpTime,
		ppTime,
		dpTime,
		sent: { tp: tpSent, cp: cpSent, pp: ppSent, dp: dpSent },
		exposed,
		hidden,
		mfuExposed: work / RATES.peak / exposed,
		mfuHidden: work / RATES.peak / hidden,
		local,
	};
}

export const SIZES = [1, 2, 4, 8, 16];
export const MICRO = [1, 2, 4, 8];

/** Every mesh for the same job that is possible and fits, fastest first (nothing hidden). */
export function rankPlans(job: Plan): { plan: Plan; cost: Cost }[] {
	const out: { plan: Plan; cost: Cost }[] = [];
	for (const tp of SIZES)
		for (const cp of SIZES)
			for (const pp of SIZES)
				for (const micro of MICRO)
					for (const state of ["dp", "zero1", "fsdp"] as State[])
						for (const recompute of [false, true]) {
							const plan = { ...job, tp, cp, pp, micro, state, recompute };
							const cost = trainCost(plan);
							if (!cost.error && cost.fits) out.push({ plan, cost });
						}
	return out.sort((a, b) => a.cost.exposed - b.cost.exposed);
}

// ---- Serving.

export interface Serving {
	model: Model;
	/** Bytes per weight: 2 for bf16, 1 for FP8. */
	bytes: number;
	tp: number;
	pp: number;
	/** Cached tokens per sequence, averaged over the sequences being decoded. */
	context: number;
}

/** Bytes of KV cache per token, in bf16. */
export const kvPerToken = (m: Model) => 2 * 2 * m.hkv * m.L;

/** Sequences that fit in the memory of one replica; 0 or less when the weights do not fit. */
export function seatLimit(x: Serving): number {
	const M = x.model;
	const layers = Math.ceil(M.L / x.pp);
	const ends = x.pp === 1 ? 2 : 1;
	const weights =
		(x.bytes * (layers * layerParams(M) + ends * headParams(M))) / x.tp;
	const perSeq = (x.context * kvPerToken(M) * layers) / (M.L * x.tp);
	return Math.floor((RATES.usable - weights) / perSeq);
}

/** Seconds between two tokens of one request with n sequences in a replica, split over pp batches. */
export function tokenTime(x: Serving, n: number): number {
	const M = x.model;
	const inBatch = n / x.pp;
	const weights = x.bytes * (totalParams(M) - headParams(M)); // the embedding is a lookup
	const read = weights / (x.tp * RATES.hbm);
	const flops =
		(inBatch * 2 * (totalParams(M) - headParams(M))) / (x.tp * RATES.flops);
	const cache = (inBatch * x.context * kvPerToken(M)) / (x.tp * RATES.hbm);
	const msg = 2 * M.h * inBatch;
	const one = RATES.alpha + ((x.tp - 1) * msg) / RATES.nvlink;
	const two = 2 * (RATES.alpha + (((x.tp - 1) / x.tp) * msg) / RATES.nvlink);
	const reduce = x.tp > 1 ? 2 * M.L * Math.min(one, two) : 0;
	const hops = x.pp > 1 ? x.pp * (RATES.alpha + msg / x.tp / RATES.network) : 0;
	return Math.max(read, flops) + cache + reduce + hops;
}

export interface ServingRow {
	tp: number;
	pp: number;
	/** Sequences per replica, and what stops it from taking more. */
	seats: number;
	limit: "memory" | "target" | "weights" | "latency";
	time: number;
	/** Output tokens per second and GPU. */
	perGpu: number;
}

/** The most sequences a layout can decode within memory and a time-per-token target. */
export function serve(x: Serving, target: number): ServingRow {
	const row = { tp: x.tp, pp: x.pp };
	const room = seatLimit(x);
	if (room < 1)
		return { ...row, seats: 0, limit: "weights", time: 0, perGpu: 0 };
	const unit = x.pp; // equal batches, one per stage
	let lo = 0;
	let hi = Math.floor(room / unit);
	if (hi < 1) return { ...row, seats: 0, limit: "weights", time: 0, perGpu: 0 };
	const full = tokenTime(x, hi * unit) <= target;
	if (tokenTime(x, unit) > target)
		return {
			...row,
			seats: 0,
			limit: "latency",
			time: tokenTime(x, unit),
			perGpu: 0,
		};
	if (full) lo = hi;
	while (hi - lo > 1) {
		const mid = Math.floor((lo + hi) / 2);
		if (tokenTime(x, mid * unit) <= target) lo = mid;
		else hi = mid;
	}
	const seats = lo * unit;
	const time = tokenTime(x, seats);
	return {
		...row,
		seats,
		limit: full ? "memory" : "target",
		time,
		perGpu: seats / time / (x.tp * x.pp),
	};
}

export const LAYOUTS: [number, number][] = [
	[1, 1],
	[2, 1],
	[4, 1],
	[8, 1],
	[8, 2],
];
