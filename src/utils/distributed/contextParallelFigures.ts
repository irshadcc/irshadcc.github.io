// Cost model and figure data for the context-parallelism post: bytes sent by ring attention and
// Ulysses, time of one causal attention layer under both, one decode step on a sharded KV cache,
// and the token × head layouts before and after Ulysses' exchange. Llama 3 8B on H100s at peak
// rates, bf16 throughout.
import type { PlotSpec } from "../charts/dataPlot";
import type { LayoutPanel } from "../cute/layoutPanels";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";

export const MODEL = { layers: 32, q: 32, kv: 8, head: 128, weights: 7.5e9 };
export const D = MODEL.q * MODEL.head;
export const D_KV = MODEL.kv * MODEL.head;
const BYTES = 2;
/** FLOP/s, HBM bytes/s, and network bytes/s in one direction (400 Gb/s). */
export const HW = { flops: 989e12, hbm: 3.35e12, net: 50e9, nvlink: 450e9 };
const ALPHA = 10e-6;

/** Bytes each rank sends in one ring round. */
export const ringMessage = (L: number, p: number) => 2 * (L / p) * D_KV * BYTES;
export const ringBytes = (L: number, p: number) => (p - 1) * ringMessage(L, p);

/** Bytes each rank sends for Ulysses; KV heads are copied once there are fewer of them than ranks. */
export const ulyssesBytes = (L: number, p: number) =>
	((p - 1) / p) *
	(L / p) *
	(2 * D + 2 * Math.max(MODEL.kv, p) * MODEL.head) *
	BYTES;

/** Seconds of arithmetic for `pairs` query-key pairs over all heads: 4D FLOPs each. */
const compute = (pairs: number) => (pairs * 4 * D) / HW.flops;

/** Attention arithmetic per rank if causal work is shared equally. */
export const attentionTime = (L: number, p: number) => compute((L * L) / 2 / p);

/** A ring whose next block travels while the current one is computed. */
export function ringTime(
	L: number,
	p: number,
	how: "paired" | "contiguous",
	bw = HW.net,
): number {
	const c = L / p;
	const move = ALPHA + ringMessage(L, p) / bw;
	const first = compute((c * c) / 2);
	const later = how === "paired" ? first : compute(c * c);
	return Math.max(first, move) + (p - 2) * Math.max(later, move) + later;
}

/** Two exchanges that nothing overlaps, each p - 1 messages. */
export const ulyssesTime = (L: number, p: number, bw = HW.net) =>
	attentionTime(L, p) + 2 * (p - 1) * ALPHA + ulyssesBytes(L, p) / bw;

const pow2 = (from: number, to: number) =>
	Array.from({ length: to - from + 1 }, (_, i) => 2 ** (from + i));

const perToken = (bytes: number, L: number) => bytes / L / 1024;
const RANKS = pow2(1, 5);

export const volumePlot: PlotSpec = {
	x: {
		min: 2,
		max: 32,
		log: true,
		ticks: RANKS,
		label: "ranks p that share the sequence",
		short: "ranks",
	},
	y: {
		min: 0,
		max: 6,
		ticks: [0, 2, 4, 6],
		label: "KiB per rank and token of L",
	},
	series: [
		{
			name: "ring",
			points: RANKS.map((p) => [p, perToken(ringBytes(1, p), 1)]),
			dots: true,
		},
		{
			name: "Ulysses",
			points: RANKS.map((p) => [p, perToken(ulyssesBytes(1, p), 1)]),
			dots: true,
		},
	],
	refs: [{ x: 5, text: "equal at p = 5" }],
};

const LENGTHS = pow2(14, 20);
const slowdown = (time: (L: number) => number): [number, number][] =>
	LENGTHS.map((L) => [L / 1024, time(L) / attentionTime(L, 8)]);

export const overlapPlot: PlotSpec = {
	x: {
		min: 16,
		max: 1024,
		log: true,
		ticks: LENGTHS.map((L) => L / 1024),
		label: "sequence length L, thousands of tokens (× 1,024)",
		short: "length",
	},
	y: {
		min: 1,
		max: 8,
		log: true,
		ticks: [1, 2, 4, 8],
		format: "times",
		label: "layer time ÷ its arithmetic",
	},
	series: [
		{
			name: "ring, paired chunks",
			points: slowdown((L) => ringTime(L, 8, "paired")),
			dots: true,
		},
		{
			name: "Ulysses",
			points: slowdown((L) => ulyssesTime(L, 8)),
			dots: true,
		},
		{
			name: "ring, contiguous",
			points: slowdown((L) => ringTime(L, 8, "contiguous")),
			dots: true,
		},
	],
};

/** Seconds per token for one request with S cached tokens on p ranks. */
export function decodeTime(S: number, p: number) {
	const cache = (S * MODEL.layers * 2 * D_KV * BYTES) / p / HW.hbm;
	const weights = (MODEL.weights * BYTES) / HW.hbm;
	// Outputs and log-sums in FP32, merged by recursive doubling.
	const message = 4 * (D + MODEL.q);
	const merge = MODEL.layers * Math.log2(p) * (ALPHA + message / HW.net);
	return { cache, weights, merge, total: cache + weights + merge };
}

const SHARDS = pow2(1, 6);
const decodePoints = (
	part: keyof ReturnType<typeof decodeTime>,
): [number, number][] =>
	SHARDS.map((p) => [p, 1e3 * decodeTime(2 ** 20, p)[part]]);

export const decodePlot: PlotSpec = {
	x: {
		min: 2,
		max: 64,
		log: true,
		ticks: SHARDS,
		label: "GPUs that share the KV cache",
		short: "GPUs",
	},
	y: {
		min: 0,
		max: 30,
		ticks: [0, 10, 20, 30],
		label: "best-case ms per token",
	},
	series: [
		{ name: "whole step", points: decodePoints("total"), dots: true },
		{ name: "reading the cache", points: decodePoints("cache"), dots: true },
		{ name: "merging", points: decodePoints("merge"), dots: true },
		{
			name: "reading the weights",
			points: decodePoints("weights"),
			tone: "muted",
			dashed: true,
		},
	],
};

// Ulysses on 8 tokens × 4 heads × 4 ranks. Hues follow RingAttentionSteps' rank colours.
const HUES = { "rank 0": 245, "rank 1": 70, "rank 2": 145, "rank 3": 300 };
const TOKENS = [...Array(8).keys()];
const HEADS = [...Array(4).keys()];
const grid = (f: (t: number, h: number) => string) =>
	TOKENS.map((t) => HEADS.map((h) => f(t, h)));
const axes = {
	rowHeads: TOKENS.map((t) => `token ${t}`),
	colHeads: HEADS.map((h) => `head ${h}`),
	groupHues: HUES,
};

export const ulyssesPanels: LayoutPanel[] = [
	{
		...axes,
		tab: "Before: split by token",
		caption: "colour = the rank that holds the entry",
		cells: grid((_, h) => `→ ${h}`),
		groups: grid((t) => `rank ${t >> 1}`),
		tips: grid(
			(t, h) =>
				`token ${t}, head ${h}: on rank ${t >> 1}${t >> 1 === h ? ", stays there" : `, sent to rank ${h}`}`,
		),
		note: "Each rank holds two rows. The number is the rank an entry goes to.",
	},
	{
		...axes,
		tab: "After: split by head",
		caption: "colour = the rank that holds the entry",
		cells: grid((t) => `← ${t >> 1}`),
		groups: grid((_, h) => `rank ${h}`),
		tips: grid(
			(t, h) =>
				`token ${t}, head ${h}: on rank ${h}${t >> 1 === h ? ", never moved" : `, came from rank ${t >> 1}`}`,
		),
		note: "Each rank holds one whole column. The number is the rank an entry came from.",
	},
];

const shard = (r: number, keys: string, l: string, o: string): BoxNode => ({
	id: `s${r}`,
	label: `rank ${r}: ${keys}`,
	sub: `ℓ = ${l}, o = ${o}`,
	col: r,
	row: 1,
	group: 1 + r,
	note: `Runs attention over its own keys only. It returns the log of its sum of exponentials, ℓ = ${l}, and its own weighted average, o = ${o}.`,
});

export const decodeNodes: BoxNode[] = [
	{
		id: "q",
		label: "query of the new token",
		sub: "the same on every rank",
		col: 0.75,
		row: 0,
		w: 1.5,
		group: 0,
		note: "One row of numbers per layer, however long the cache is.",
	},
	shard(0, "scores 1, 0", "1.313", "3.462"),
	shard(1, "scores 2, 1", "2.313", "1.538"),
	shard(2, "scores 0, −1", "0.313", "3.655"),
	{
		id: "m",
		label: "merge: weights eˡ / Σ eˡ",
		sub: "o = 2.199 on every rank",
		col: 0.75,
		row: 2,
		w: 1.5,
		group: 0,
		note: "0.2447 × 3.462 + 0.6652 × 1.538 + 0.0900 × 3.655 = 2.199, the same as a softmax over all six scores.",
	},
];
export const decodeEdges: BoxEdge[] = [0, 1, 2].flatMap((r) => [
	{ from: "q", to: `s${r}` },
	{ from: `s${r}`, to: "m" },
]);
