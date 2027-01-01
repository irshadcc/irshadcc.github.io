// Figure data for the Ch. 10 post (convolutional networks). Small grids are computed here with the
// logic of chapter10.ts; results of trained networks come from the PyTorch runs described in the
// post.
import type { AlgoFigure, GraphEdge, Tone } from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { type Grid, conv1d, maxPool1d, relu } from "./chapter10";

/** A bright bar on a dark ground: one rising and one falling vertical edge. */
export const edgePicture: Grid = Array.from({ length: 6 }, () => [
	0, 0, 9, 9, 9, 0,
]);

const vertical = [
	[-1, 0, 1],
	[-1, 0, 1],
	[-1, 0, 1],
];
export const edgeKernels: Record<string, Grid> = {
	"vertical edges": vertical,
	"horizontal edges": vertical[0].map((_, i) => vertical.map((r) => r[i])),
	"2 × 2 average": [
		[0.25, 0.25],
		[0.25, 0.25],
	],
};

export const poolInput: Grid = [
	[1, 4, 0, 2],
	[3, 2, 1, 1],
	[0, 1, 8, 5],
	[6, 2, 3, 4],
];

export const transposeInput: Grid = [
	[1, 2],
	[3, 4],
];
export const transposeKernel: Grid = [
	[1, 0, 1],
	[0, 2, 0],
	[1, 0, 1],
];

/** From full connections to local ones to shared weights: 4 inputs, 3 hidden units. */
export function sharingFigure(): AlgoFigure {
	const inputs = [0, 1, 2, 3].map((i) => ({
		id: `x${i}`,
		x: 50 + i * 100,
		y: 165,
		t: `x${i + 1}`,
	}));
	const hidden = [0, 1, 2].map((j) => ({
		id: `z${j}`,
		x: 100 + j * 100,
		y: 35,
		t: `z${j + 1}`,
	}));
	const step = (
		label: string,
		note: string,
		edge: (i: number, j: number) => { t?: string; tone?: Tone } | null,
	) => ({
		label,
		note,
		panels: [
			{
				kind: "graph" as const,
				w: 400,
				h: 200,
				nodes: [...inputs, ...hidden],
				edges: hidden.flatMap((h, j) =>
					inputs.flatMap((x, i): GraphEdge[] => {
						const e = edge(i, j);
						return e ? [{ a: x.id, b: h.id, ...e }] : [];
					}),
				),
			},
		],
	});
	return {
		title: "From full connections to a convolution",
		steps: [
			step(
				"fully connected",
				"Every hidden unit sees every input: 3 × 4 = 12 connections, each with a weight of its own.",
				() => ({}),
			),
			step(
				"local",
				"Each unit keeps only two neighbouring inputs: 6 connections and 6 weights. This is locality.",
				(i, j) => (i === j || i === j + 1 ? {} : null),
			),
			step(
				"shared",
				"All units use the same two weights a and b: still 6 connections, but only 2 weights to learn. This is a convolution with a kernel of width 2.",
				(i, j) =>
					i === j
						? { t: "a", tone: "hot" }
						: i === j + 1
							? { t: "b", tone: "accent" }
							: null,
			),
		],
	};
}

export const signal = [1, 1, 4, 4, 2, 0];
export const kernel1d = [-1, 0, 1];

/** The worked example: a kernel of width 3 on six samples, then bias + ReLU, then pooling. */
export function workedFigure(): AlgoFigure {
	const a = conv1d(signal, kernel1d);
	const z = conv1d(signal, kernel1d, -1).map(relu);
	const p = maxPool1d(z, 2);
	const n = (v: number) => String(v).replace("-", "−");
	const heads = signal.map((_, i) => i + 1);
	const par = (v: number) => (v < 0 ? `(${n(v)})` : n(v));
	const conv = a.map((v, j) => ({
		label: `position ${j + 1}`,
		note: `a${j + 1} = ${kernel1d.map((w, l) => `${par(w)}·${signal[j + l]}`).join(" + ")} = ${n(v)}`,
		panels: [
			{
				kind: "grid" as const,
				colHeads: heads,
				rowHeads: ["signal x", "kernel w", "output a"],
				cells: [
					signal.map((t, i) => ({
						t,
						tone: (i >= j && i < j + 3 ? "hot" : "") as Tone,
					})),
					signal.map((_, i) =>
						i >= j && i < j + 3
							? { t: n(kernel1d[i - j]), tone: "accent" as Tone }
							: null,
					),
					a.map((t, i) =>
						i <= j
							? { t: n(t), tone: (i === j ? "good" : "") as Tone }
							: { t: "", tone: "dim" as Tone },
					),
				],
			},
		],
	}));
	return {
		title: "A 1-D convolution on six samples",
		steps: [
			...conv,
			{
				label: "bias + ReLU",
				note: `Add the bias −1 to every output and cut negative values to 0: z = (${z.join(", ")}).`,
				panels: [
					{
						kind: "grid",
						colHeads: heads.slice(0, 4),
						rowHeads: ["a", "a − 1", "z = ReLU"],
						cells: [
							a.map(n),
							a.map((v) => n(v - 1)),
							z.map((t) => ({ t, tone: (t ? "good" : "") as Tone })),
						],
					},
				],
			},
			{
				label: "max-pooling",
				note: `The larger value of each pair: p = (${p.join(", ")}).`,
				panels: [
					{
						kind: "grid",
						rowHeads: ["z", "pooled p"],
						cells: [
							z.map((t, i) => ({
								t,
								tone: (i < 2 ? "hot" : "accent") as Tone,
							})),
							[
								{ t: p[0], tone: "hot" },
								{ t: p[1], tone: "accent" },
							],
						],
					},
				],
			},
		],
	};
}

export const channelNodes: BoxNode[] = [
	{
		id: "im",
		label: "image",
		sub: "224 × 224 × 3",
		col: 0,
		row: 1,
		group: 0,
		note: "Three input channels: red, green and blue.",
	},
	...["1", "2", "64"].map((k, i) => ({
		id: `f${i}`,
		label: `filter ${k}`,
		sub: "3 × 3 × 3 + bias",
		col: 1,
		row: i,
		group: 1,
		note: "One 3 × 3 kernel per input channel, 27 weights, and one bias: 28 parameters. The three products are added into a single number per position.",
	})),
	...["1", "2", "64"].map((k, i) => ({
		id: `m${i}`,
		label: `map ${k}`,
		sub: "224 × 224",
		col: 2,
		row: i,
		group: 2,
		note: "One number per position: how strongly this filter's feature is present there.",
	})),
	{
		id: "out",
		label: "output",
		sub: "224 × 224 × 64",
		col: 3,
		row: 1,
		group: 3,
		note: "The maps are stacked as the output channels. They are the input channels of the next layer.",
	},
];
export const channelEdges: BoxEdge[] = [0, 1, 2].flatMap((i) => [
	{ from: "im", to: `f${i}` },
	{ from: `f${i}`, to: `m${i}` },
	{ from: `m${i}`, to: "out" },
]);

const unetBox = (
	id: string,
	label: string,
	sub: string,
	col: number,
	row: number,
	group: number,
	note: string,
): BoxNode => ({ id, label, sub, col, row, group, note });
export const unetNodes: BoxNode[] = [
	unetBox(
		"d1",
		"48 × 48",
		"16 channels",
		0,
		0,
		0,
		"Two things leave this map: a pooled version goes down, and an exact copy goes across.",
	),
	unetBox(
		"d2",
		"24 × 24",
		"32 channels",
		0,
		1,
		0,
		"Half the resolution, twice the channels.",
	),
	unetBox(
		"d3",
		"12 × 12",
		"64 channels",
		0,
		2,
		0,
		"Half the resolution again.",
	),
	unetBox(
		"b",
		"6 × 6",
		"64 channels",
		1,
		3,
		1,
		"The bottom of the U. These units see a large part of the picture, but each stands for an 8 × 8 block of pixels.",
	),
	unetBox(
		"u3",
		"12 × 12",
		"64 up + 64 copied",
		2,
		2,
		2,
		"A transposed convolution doubles the resolution. Its channels are joined with the copied ones, then a convolution mixes them into 32.",
	),
	unetBox(
		"u2",
		"24 × 24",
		"32 up + 32 copied",
		2,
		1,
		2,
		"The same again: 64 channels, mixed into 16.",
	),
	unetBox(
		"u1",
		"48 × 48",
		"16 up + 16 copied",
		2,
		0,
		2,
		"Full resolution: 32 channels, mixed into 16.",
	),
	unetBox(
		"o",
		"48 × 48 × 5",
		"class scores",
		3,
		0,
		3,
		"A 1 × 1 convolution turns 16 channels into one score per class, and a softmax at every pixel turns the scores into probabilities.",
	),
];
export const unetEdges: BoxEdge[] = [
	{ from: "d1", to: "d2" },
	{ from: "d2", to: "d3" },
	{ from: "d3", to: "b" },
	{ from: "b", to: "u3" },
	{ from: "u3", to: "u2" },
	{ from: "u2", to: "u1" },
	{ from: "u1", to: "o" },
	{ from: "d1", to: "u1", label: "copy", dashed: true },
	{ from: "d2", to: "u2", label: "copy", dashed: true },
	{ from: "d3", to: "u3", label: "copy", dashed: true },
];

/** Test accuracy on shapes at random positions, mean of three runs. */
export const shapesPlot: PlotSpec = {
	x: {
		min: 80,
		max: 8000,
		log: true,
		ticks: [100, 400, 1600, 6400],
		label: "training pictures",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.25, 0.5, 0.75, 1],
		format: "percent",
		label: "test accuracy",
	},
	series: [
		{
			name: "convolutional, 23,556 parameters",
			points: [
				[100, 0.958],
				[400, 0.992],
				[1600, 0.998],
				[6400, 0.998],
			],
			dots: true,
		},
		{
			name: "fully connected, 263,428 parameters",
			points: [
				[100, 0.288],
				[400, 0.329],
				[1600, 0.407],
				[6400, 0.653],
			],
			dots: true,
		},
		{
			name: "guessing",
			points: [
				[80, 0.25],
				[8000, 0.25],
			],
			tone: "muted",
			dashed: true,
		},
	],
	height: 260,
};

const stages = [
	"stage 1: 2 conv layers",
	"stage 2: 2 conv layers",
	"stage 3: 3 conv layers",
	"stage 4: 3 conv layers",
	"stage 5: 3 conv layers",
	"3 fully connected layers",
];
const share = (v: number[]) =>
	v.map((value, i) => ({
		label: stages[i],
		value: value / v.reduce((a, b) => a + b, 0),
		tone: (i === 5 ? 2 : 1) as 1 | 2,
	}));
export const vggGroups = [
	{
		name: "Parameters to learn (138 million)",
		rows: share([38720, 221440, 1475328, 5899776, 7079424, 123642856]),
	},
	{
		name: "Connections to compute (15.5 billion)",
		rows: share([
			1942814720, 2777743360, 4626628608, 4625424384, 1387567104, 123642856,
		]),
	},
];

/** VGG-16's probability for "palace" as every pixel value moves by up to ε/255. */
export const attackPlot: PlotSpec = {
	x: {
		min: 0,
		max: 8,
		ticks: [0, 2, 4, 6, 8],
		label: "size ε of the change, in units of 1/255",
		short: "ε · 255",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.25, 0.5, 0.75, 1],
		format: "percent",
		label: "probability of palace",
	},
	series: [
		{
			name: "signs of the gradient",
			points: [
				[0, 0.5508],
				[0.5, 0.0099],
				[1, 0.0009],
				[2, 0.0001],
				[4, 0.0001],
				[8, 0.0004],
			],
			dots: true,
		},
		{
			name: "random signs",
			points: [
				[0, 0.5508],
				[0.5, 0.5515],
				[1, 0.5541],
				[2, 0.5514],
				[4, 0.5751],
				[8, 0.6253],
			],
			dots: true,
		},
	],
	height: 250,
};
