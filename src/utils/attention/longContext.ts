// What one new token pays in an attention layer under three ways of cutting the quadratic term:
// DeepSeek sparse attention (DSA), native sparse attention (NSA) and a Mamba-attention hybrid.
// Numbers come from the published configurations; a multiply and an add are two FLOPs. Softmax,
// top-k and norms are left out. Used by the figures of the long-context post.
import type { DataSeries, PlotSpec } from "../charts/dataPlot";
import { V3, flopsPerCachedToken } from "./mlaCost";

/** DeepSeek-V3.2 (config.json at 194c67e). */
export const DSA = { indexHeads: 64, indexDim: 128, topK: 2048 };
/** NSA's 27B model (arXiv 2502.11089, section 4.1). */
export const NSA = {
	block: 32,
	stride: 16,
	select: 64,
	count: 16,
	window: 512,
};
/** Nemotron 3 Nano 30B-A3B (config.json at bf77c31). M = Mamba-2, E = MoE, * = attention. */
export const NANO = {
	pattern: "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
	qDim: 32 * 128,
	kvNumbers: 2 * 2 * 128,
	inner: 64 * 64,
	state: 128,
	groups: 8,
	conv: 4,
};

/** FLOPs for one query against one key-value entry of MLA, up-projections absorbed. */
export const mlaPair = flopsPerCachedToken(V3, "absorbed");
/** FLOPs for one query against one key of the indexer, over all its heads. */
export const indexPair = 2 * DSA.indexHeads * DSA.indexDim;

export const fullFlops = (n: number) => mlaPair * n;
export const dsaFlops = (n: number) =>
	indexPair * n + mlaPair * Math.min(n, DSA.topK);

/** Summaries that exist once n tokens are cached (equation 7 of the paper). */
export const nsaSummaries = (n: number) =>
	n < NSA.block ? 0 : Math.floor((n - NSA.block) / NSA.stride) + 1;
/** Keys one NSA query reads over its three branches. */
export const nsaKeys = (n: number) =>
	nsaSummaries(n) +
	Math.min(n, NSA.count * NSA.select) +
	Math.min(n, NSA.window);

const count = (c: string) => [...NANO.pattern].filter((x) => x === c).length;
export const layers = {
	mamba: count("M"),
	attention: count("*"),
	moe: count("E"),
};

/** FLOPs for one query against one key in Nemotron 3 Nano's attention layers. */
export const nanoPair = 4 * NANO.qDim;
/** FLOPs for one token's state update and read-out in a Mamba-2 layer. */
export const mambaStep = 5 * NANO.inner * NANO.state;
export const nanoHybridFlops = (n: number) =>
	layers.attention * nanoPair * n + layers.mamba * mambaStep;
export const nanoAllAttentionFlops = (n: number) =>
	(layers.attention + layers.mamba) * nanoPair * n;

/** Numbers one Mamba-2 layer keeps per sequence, whatever its length. */
export const mambaNumbers =
	NANO.inner * NANO.state +
	NANO.conv * (NANO.inner + 2 * NANO.groups * NANO.state);
/** Bytes per sequence, every number in two bytes. */
export const nanoStateBytes = 2 * layers.mamba * mambaNumbers;
export const nanoHybridBytes = (n: number) =>
	2 * layers.attention * NANO.kvNumbers * n + nanoStateBytes;
export const nanoAllAttentionBytes = (n: number) =>
	2 * (layers.attention + layers.mamba) * NANO.kvNumbers * n;

const powers = (from: number, to: number) =>
	Array.from({ length: to - from + 1 }, (_, i) => 2 ** (from + i));
const line = (xs: number[], f: (n: number) => number) =>
	xs.map((n): [number, number] => [n / 1024, f(n)]);
const lengths = powers(12, 20);

/** Factor by which each design cuts the work of one query, against length. */
export const savingsPlot: PlotSpec = {
	x: {
		min: 4,
		max: 1024,
		log: true,
		ticks: [4, 16, 64, 256, 1024],
		label: "context, in units of 1,024 tokens",
		short: "k tokens",
	},
	y: {
		min: 0,
		max: 18,
		ticks: [1, 5, 10, 15],
		format: "times",
		label: "less work",
	},
	series: [
		{
			name: "DSA",
			points: line(lengths, (n) => fullFlops(n) / dsaFlops(n)),
			dots: true,
		},
		{
			name: "NSA",
			points: line(lengths, (n) => n / nsaKeys(n)),
			dots: true,
		},
		{
			name: "hybrid",
			points: line(
				lengths,
				(n) => nanoAllAttentionFlops(n) / nanoHybridFlops(n),
			),
			dots: true,
		},
	] satisfies DataSeries[],
};

const memLengths = powers(8, 20);
/** Megabytes kept per sequence by Nemotron 3 Nano, and by the same model with attention only. */
export const memoryPlot: PlotSpec = {
	x: {
		min: 0.25,
		max: 1024,
		log: true,
		ticks: [0.25, 2, 16, 128, 1024],
		label: "sequence length, in units of 1,024 tokens",
		short: "k tokens",
	},
	y: {
		min: 1,
		max: 100000,
		log: true,
		ticks: [1, 10, 100, 1000, 10000],
		label: "MB per sequence",
	},
	series: [
		{
			name: "attention in all 29 layers",
			points: line(memLengths, (n) => nanoAllAttentionBytes(n) / 1e6),
			tone: 2,
		},
		{
			name: "hybrid: 6 attention, 23 Mamba-2",
			points: line(memLengths, (n) => nanoHybridBytes(n) / 1e6),
			tone: 1,
		},
		{
			name: "of which Mamba-2 state",
			points: line(memLengths, () => nanoStateBytes / 1e6),
			tone: "muted",
			dashed: true,
		},
	],
};

/** Share of the cache read when `heads` heads each pick a share p of it on their own. */
export const unionShare = (heads: number, p: number) => 1 - (1 - p) ** heads;
