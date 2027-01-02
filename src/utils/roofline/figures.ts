// Plot data for the transformer-roofline post: the best speed of one linear layer against its token
// count, a measured matmul on a CPU, and the price of a generated token against the batch size.
import type { PlotSpec } from "../charts/dataPlot";
import {
	H100,
	LLAMA3_8B,
	LLAMA3_8B_MODEL,
	cacheBytes,
	decodeStep,
	matmulParams,
} from "./rooflineModel";

/** FLOPs per byte of Y = XW with N rows, D × F weights and b bytes per number. */
export function linearIntensity(
	n: number,
	d: number,
	f: number,
	b: number,
): number {
	return 2 / (b * (1 / n + 1 / d + 1 / f));
}

const powers = (from: number, to: number) =>
	Array.from({ length: to - from + 1 }, (_, i) => 2 ** (from + i));

const best = (d: number, f: number): [number, number][] =>
	powers(0, 14).map((n) => [
		n,
		Math.min(H100.tensor, H100.hbm * linearIntensity(n, d, f, 2)) / 1e12,
	]);

export const linearLayer: PlotSpec = {
	x: {
		min: 1,
		max: 16384,
		log: true,
		ticks: [1, 4, 16, 64, 256, 1024, 4096],
		label: "tokens N sharing one pass over the weights",
		short: "tokens",
	},
	y: {
		min: 1,
		max: 2000,
		log: true,
		ticks: [1, 10, 100, 1000],
		label: "best TFLOP/s",
	},
	series: [
		{
			name: "MLP, 4,096 × 14,336",
			points: best(LLAMA3_8B.width, LLAMA3_8B.hidden),
			dots: true,
		},
		{
			name: "512 × 512 matrix",
			points: best(512, 512),
			dots: true,
		},
	],
	refs: [{ x: 325, text: "N = 325" }],
	height: 290,
};

/** One thread of a 2.3 GHz Xeon, numpy 2 + OpenBLAS, float32, 16,384 × 16,384 weights. */
export const CPU = { peak: 163.3, bandwidth: 11.19, side: 16384 };
export const cpuMeasured: [number, number][] = [
	[1, 4.7],
	[2, 1.7],
	[4, 3.6],
	[8, 7.1],
	[16, 13.4],
	[32, 24.5],
	[64, 46.1],
	[128, 64.0],
	[256, 85.2],
	[512, 103.1],
];

export const cpuRoofline: PlotSpec = {
	x: {
		min: 1,
		max: 512,
		log: true,
		ticks: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
		label: "rows N of X",
		short: "rows N",
	},
	y: {
		min: 1,
		max: 300,
		log: true,
		ticks: [1, 3, 10, 30, 100, 300],
		label: "GFLOP/s",
	},
	series: [
		{ name: "measured", points: cpuMeasured, dots: true, tone: 1 },
		{
			name: "roof",
			points: cpuMeasured.map(([n]) => [
				n,
				Math.min(
					CPU.peak,
					CPU.bandwidth * linearIntensity(n, CPU.side, CPU.side, 4),
				),
			]),
			tone: "muted",
			dashed: true,
		},
	],
	height: 280,
};

/** Dollars per GPU hour assumed in the DeepSeek-V3 report, for an H800. */
export const PRICE = 2;

const weights =
	2 *
	(matmulParams(LLAMA3_8B_MODEL) +
		LLAMA3_8B_MODEL.width * LLAMA3_8B_MODEL.vocab);

/** Sequences of this length whose caches fit beside the bf16 weights in 80 GB. */
export function mostSequences(length: number): number {
	const one = cacheBytes(LLAMA3_8B, {
		phase: "decode",
		batch: 1,
		length,
		attention: "fused",
	});
	return Math.floor((80e9 - weights) / (one * LLAMA3_8B_MODEL.layers));
}

/** Dollars per million generated tokens, best case. */
export function decodePrice(batch: number, length: number): number {
	const step = decodeStep(LLAMA3_8B_MODEL, batch, length);
	return ((step / batch) * 1e6 * PRICE) / 3600;
}

const curve = (length: number): [number, number][] => {
	const most = mostSequences(length);
	return [...powers(0, 9).filter((b) => b < most), most].map((b) => [
		b,
		decodePrice(b, length),
	]);
};

export const decodeCost: PlotSpec = {
	x: {
		min: 1,
		max: 512,
		log: true,
		ticks: [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
		label: "sequences decoded together",
		short: "sequences",
	},
	y: {
		min: 0.02,
		max: 5,
		log: true,
		ticks: [0.03, 0.1, 0.3, 1, 3],
		label: "$ per million tokens",
	},
	series: [
		{ name: "32,768 cached tokens", points: curve(32768), dots: true },
		{ name: "8,192", points: curve(8192), dots: true },
		{ name: "1,024", points: curve(1024), dots: true },
	],
	height: 300,
};
