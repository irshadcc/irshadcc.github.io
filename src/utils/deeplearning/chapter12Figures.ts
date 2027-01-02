// Figure data of the Ch. 12 post (transformers). The worked example, the beam search and the
// positional encodings are computed here; the measurements at the end come from a small
// transformer trained in PyTorch on the text of this blog (see the post).
import type {
	AlgoFigure,
	GraphEdge,
	GraphNode,
	GraphPanel,
	GridPanel,
	Tone,
} from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import {
	type Matrix,
	attentionWeights,
	matmul,
	transpose,
} from "../neuralnetwork/attention";
import { positions } from "./chapter12";

// ---- Worked example: three tokens, two dimensions ----

export const words = ["cat", "black", "orange"];
/** Columns: "I am a noun", "I am an adjective". */
export const X: Matrix = [
	[1, 0],
	[0, 1],
	[1, 1],
];
/** Row convention, as in the post: Q = X W. */
export const WQ: Matrix = [
	[0, 2],
	[2, 0],
];
export const WV: Matrix = [
	[1, 2],
	[3, 0],
];

export function workedExample() {
	const q = matmul(X, WQ);
	const k = X;
	const v = matmul(X, WV);
	const raw = matmul(q, transpose(k));
	const { scores, weights } = attentionWeights(q, k);
	return { q, k, v, raw, scores, weights, out: matmul(weights, v) };
}

const show = (m: Matrix, d: number, tone?: (i: number, j: number) => Tone) =>
	m.map((r, i) =>
		r.map((v, j) => ({ t: v.toFixed(d), tone: tone?.(i, j) ?? ("" as Tone) })),
	);
const grid = (
	title: string,
	m: Matrix,
	d: number,
	heads: string[] | undefined,
	tone?: (i: number, j: number) => Tone,
): GridPanel => ({
	kind: "grid",
	title,
	rowHeads: words,
	colHeads: heads,
	cells: show(m, d, tone),
	cellW: 54,
});

export function workedFigure(): AlgoFigure {
	const { q, k, v, raw, scores, weights, out } = workedExample();
	const row: (i: number) => Tone = (i) => (i === 2 ? "hot" : "");
	return {
		title: "Self-attention over three words",
		steps: [
			{
				label: "Input",
				note: "One row per word. The first number says how much the word is a noun, the second how much it is an adjective. “orange” can be both.",
				panels: [grid("X", X, 0, ["noun", "adj."])],
			},
			{
				label: "Q, K, V",
				note: "Multiply X by the three weight matrices. The queries swap the two columns and double them: a noun looks for adjectives, an adjective looks for nouns. The keys are X itself.",
				row: true,
				panels: [
					grid("Q", q, 0, undefined, row),
					grid("K", k, 0, undefined),
					grid("V", v, 0, undefined),
				],
			},
			{
				label: "Scores",
				note: "Every query times every key. Row “orange”: (2, 2)·(1, 0) = 2, (2, 2)·(0, 1) = 2 and (2, 2)·(1, 1) = 4.",
				panels: [grid("QKᵀ", raw, 0, words, row)],
			},
			{
				label: "Scale",
				note: "Divide by √2 = 1.414, because keys have two numbers.",
				panels: [grid("QKᵀ / √2", scores, 3, words, row)],
			},
			{
				label: "Softmax",
				note: "Each row becomes positive and sums to 1. Row “orange”: e^1.414 = 4.113 twice and e^2.828 = 16.919, with the sum 25.145. So the weights are 0.164, 0.164 and 0.673.",
				panels: [grid("A", weights, 3, words, row)],
			},
			{
				label: "Output",
				note: "Mix the rows of V with these weights. First number of “orange”: 0.164 · 1 + 0.164 · 3 + 0.673 · 4 = 3.346.",
				row: true,
				panels: [
					grid("A", weights, 3, words, row),
					grid("V", v, 0, undefined),
					grid("Y = AV", out, 3, undefined, row),
				],
			},
		],
	};
}

// ---- One transformer block ----

export function blockFigure(): AlgoFigure {
	const main: [string, number, string][] = [
		["in", 28, "x"],
		["p1", 262, "+"],
		["p2", 494, "+"],
		["out", 560, "out"],
	];
	const boxes: [string, number, number, string][] = [
		["n1", 78, 62, "norm"],
		["at", 194, 84, "attention"],
		["n2", 316, 62, "norm"],
		["ml", 424, 62, "MLP"],
	];
	const draw = (hot: string[]): GraphPanel => {
		const tone = (id: string): Tone => (hot.includes(id) ? "hot" : "");
		const nodes: GraphNode[] = [
			...main.map(([id, x, t]) => ({
				id,
				x,
				y: 130,
				t,
				tone: tone(id),
				r: 17,
			})),
			...boxes.map(([id, x, w, t]) => ({ id, x, y: 44, t, w, tone: tone(id) })),
		];
		const edges: GraphEdge[] = [
			["in", "p1"],
			["p1", "p2"],
			["p2", "out"],
			["in", "n1"],
			["n1", "at"],
			["at", "p1"],
			["p1", "n2"],
			["n2", "ml"],
			["ml", "p2"],
		].map(([a, b]) => ({
			a,
			b,
			directed: true,
			tone: hot.includes(a) && hot.includes(b) ? "hot" : "",
		}));
		return { kind: "graph", w: 590, h: 170, nodes, edges };
	};
	return {
		title: "One transformer block",
		steps: [
			{
				label: "The block",
				note: "The lower line is the main road: N vectors, one per token, each with D numbers. Two side roads read from it and add something back. Nothing on the main road is ever overwritten.",
				panels: [draw([])],
			},
			{
				label: "Read",
				note: "A copy of the N vectors is normalized: each vector gets mean 0 and variance 1, then a learned scale and shift.",
				panels: [draw(["in", "n1"])],
			},
			{
				label: "Talk",
				note: "Multi-head attention is the only place where tokens exchange information. Every token collects what it needs from the others.",
				panels: [draw(["n1", "at"])],
			},
			{
				label: "Add",
				note: "The result is added to the original vectors. If attention finds nothing useful, it can output zeros and the vectors pass unchanged.",
				panels: [draw(["in", "at", "p1"])],
			},
			{
				label: "Think",
				note: "A two-layer network processes each token by itself, with the same weights for all. It typically widens D numbers to 4D and goes back to D.",
				panels: [draw(["p1", "n2", "ml"])],
			},
			{
				label: "Add again",
				note: "Its output is added too. The result has the same shape as the input, N × D, so the next block can start from here.",
				panels: [draw(["p1", "ml", "p2", "out"])],
			},
		],
	};
}

// ---- Scaling by the square root of the key length ----

/** d, largest weight without and with scaling; 16 random keys, averaged over 4,000–20,000 queries. */
const SCALING: [number, number, number][] = [
	[1, 0.208, 0.208],
	[2, 0.303, 0.225],
	[4, 0.423, 0.233],
	[8, 0.563, 0.24],
	[16, 0.685, 0.243],
	[32, 0.779, 0.245],
	[64, 0.845, 0.246],
	[128, 0.889, 0.247],
	[256, 0.926, 0.249],
	[512, 0.945, 0.247],
	[1024, 0.961, 0.246],
];
export const scalingPlot: PlotSpec = {
	x: {
		min: 1,
		max: 1024,
		log: true,
		ticks: [1, 4, 16, 64, 256, 1024],
		label: "length of the keys, d",
		short: "d",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.25, 0.5, 0.75, 1],
		format: "percent",
		label: "largest of 16 weights",
	},
	height: 250,
	series: [
		{
			name: "plain dot product",
			points: SCALING.map(([d, a]) => [d, a]),
			dots: true,
			tone: 2,
		},
		{
			name: "divided by √d",
			points: SCALING.map(([d, , b]) => [d, b]),
			dots: true,
			tone: 1,
		},
	],
	refs: [{ y: 1 / 16, text: "all 16 weights equal" }],
};

// ---- Recurrent networks ----

/** Size of the error signal of a recurrent network after k steps back, for a factor g per step. */
const decay = (g: number): [number, number][] =>
	[0, 10, 20, 30, 40, 50].map((k) => [k, g ** k]);
export const recurrentPlot: PlotSpec = {
	height: 260,
	x: { min: 0, max: 50, ticks: [0, 10, 20, 30, 40, 50], label: "steps back" },
	y: {
		min: 0.001,
		max: 1000,
		log: true,
		ticks: [0.001, 0.01, 0.1, 1, 10, 100, 1000],
		label: "size of the signal",
	},
	series: [
		{ name: "g = 1.1", tone: 2, points: decay(1.1) },
		{ name: "g = 1", tone: "muted", points: decay(1), dashed: true },
		{ name: "g = 0.9", tone: 1, points: decay(0.9) },
	],
};

// ---- Masks and positions ----

const triangle = (n: number) =>
	Array.from({ length: n }, (_, i) =>
		Array.from({ length: n }, (_, j) => (j <= i ? 1 / (i + 1) : null)),
	);
export const maskPanels = [
	{
		rows: triangle(6),
		cell: 34,
		values: true,
		rowHeads: ["<s>", "the", "cat", "sat", "on", "the"],
		colHeads: ["<s>", "the", "cat", "sat", "on", "the"],
		label: "Causal mask with equal weights on all visible tokens",
	},
];

const encoding = positions(40, 32);
export const positionPanels = [
	{
		rows: encoding,
		cell: 8,
		rowHeads: encoding.map((_, p) => (p % 10 ? "" : String(p))),
		note: "position (down) × dimension (across)",
	},
	{
		rows: matmul(encoding, transpose(encoding)),
		cell: 8,
		rowHeads: encoding.map((_, p) => (p % 10 ? "" : String(p))),
		note: "dot product of every two positions",
	},
];

// ---- Greedy search against beam search ----

export function beamFigure(): AlgoFigure {
	const tree: [string, string, string, number, number, number][] = [
		["am", "I", "am", 0.5, 190, 40],
		["have", "I", "have", 0.4, 190, 130],
		["was", "I", "was", 0.1, 190, 205],
		["here", "am", "here", 0.3, 360, 20],
		["late", "am", "late", 0.25, 360, 70],
		["to", "have", "to", 0.9, 360, 130],
		["told", "was", "told", 0.5, 360, 205],
	];
	const prob: Record<string, number> = { I: 1 };
	for (const [id, parent, , p] of tree) prob[id] = prob[parent] * p;
	const draw = (
		on: string[],
		off: string[],
		final: string[] = [],
	): GraphPanel => {
		const tone = (id: string): Tone =>
			final.includes(id)
				? "good"
				: on.includes(id)
					? "hot"
					: off.includes(id)
						? "dim"
						: "";
		return {
			kind: "graph",
			w: 470,
			h: 235,
			nodes: [
				{ id: "I", x: 36, y: 110, t: "I", w: 36 },
				...tree.map(([id, , t, , x, y]) => ({
					id,
					x,
					y,
					t,
					w: 56,
					tone: tone(id),
				})),
			],
			edges: tree.map(([id, a, , p]) => ({
				a,
				b: id,
				t: String(p),
				directed: true,
				tone: tone(id),
			})),
			labels: tree
				.filter(([id, a]) => a !== "I" && !off.includes(id))
				.map(([id, , , , x, y]) => ({
					x: x + 62,
					y: y + 4,
					t: `= ${Number(prob[id].toFixed(3))}`,
				})),
		};
	};
	return {
		title: "The best first step is not always on the best path",
		steps: [
			{
				label: "The tree",
				note: "Invented probabilities for the next two words after “I”. Behind each pair stands the product of its two probabilities. (Unlikely words are left out.)",
				panels: [draw([], [])],
			},
			{
				label: "Greedy",
				note: "Greedy search takes the most likely word each time: “am” with 0.5, then “here” with 0.3. The pair has probability 0.15.",
				panels: [draw(["am", "here"], ["have", "was", "late", "to", "told"])],
			},
			{
				label: "Beam, word 1",
				note: "Beam search with width 2 keeps the two best beginnings, “am” and “have”, and drops “was”.",
				panels: [draw(["am", "have"], ["was", "here", "late", "to", "told"])],
			},
			{
				label: "Beam, word 2",
				note: "It extends both and compares complete products: 0.36 for “have to” beats 0.15 and 0.125. The less likely first word led to the better pair.",
				panels: [draw(["am", "here", "late"], ["was", "told"], ["have", "to"])],
			},
		],
	};
}

// ---- A small transformer trained on this blog ----

/** Attention of two heads (layer 1 head 2, layer 2 head 4) on one phrase; null is masked. */
const PHRASE = [..."read the key and the value"].map((c) =>
	c === " " ? "␣" : c,
);
const HEAD_NEAR: (number | null)[][] = [
	[1.0],
	[0.65, 0.35],
	[0.22, 0.62, 0.16],
	[0.12, 0.24, 0.35, 0.3],
	[0.02, 0.08, 0.18, 0.57, 0.15],
	[0.01, 0.01, 0.07, 0.1, 0.71, 0.11],
	[0.01, 0.04, 0.04, 0.13, 0.51, 0.17, 0.1],
	[0.0, 0.0, 0.03, 0.02, 0.25, 0.08, 0.48, 0.14],
	[0.01, 0.01, 0.01, 0.03, 0.02, 0.13, 0.08, 0.52, 0.21],
	[0.0, 0.01, 0.0, 0.01, 0.03, 0.01, 0.05, 0.19, 0.55, 0.14],
	[0.0, 0.0, 0.01, 0.0, 0.02, 0.0, 0.04, 0.02, 0.58, 0.22, 0.11],
	[0.0, 0.0, 0.01, 0.01, 0.02, 0.01, 0.03, 0.03, 0.22, 0.17, 0.3, 0.19],
	[0.0, 0.0, 0.0, 0.01, 0.0, 0.01, 0.0, 0.02, 0.02, 0.1, 0.33, 0.28, 0.22],
	[
		0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.02, 0.12, 0.26, 0.43,
		0.12,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01, 0.01, 0.01, 0.1, 0.36, 0.38,
		0.1,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01, 0.05, 0.25, 0.13,
		0.37, 0.16,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01, 0.07,
		0.21, 0.49, 0.16,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.02, 0.02,
		0.02, 0.09, 0.75, 0.08,
	],
	[
		0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.02, 0.02,
		0.04, 0.12, 0.52, 0.14, 0.09,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.02,
		0.01, 0.02, 0.26, 0.07, 0.46, 0.13,
	],
	[
		0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01,
		0.01, 0.02, 0.01, 0.1, 0.08, 0.52, 0.21,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01,
		0.01, 0.02, 0.02, 0.1, 0.16, 0.44, 0.21,
	],
	[
		0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0,
		0.01, 0.0, 0.01, 0.01, 0.01, 0.15, 0.31, 0.31, 0.17,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.0, 0.0,
		0.0, 0.02, 0.0, 0.03, 0.02, 0.27, 0.07, 0.35, 0.21,
	],
	[
		0.01, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		0.01, 0.0, 0.01, 0.01, 0.02, 0.03, 0.16, 0.18, 0.43, 0.1,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		0.0, 0.0, 0.0, 0.01, 0.0, 0.03, 0.01, 0.14, 0.13, 0.56, 0.1,
	],
].map((r) => [...r, ...Array<null>(26 - r.length).fill(null)]);
const HEAD_WORD: (number | null)[][] = [
	[1.0],
	[0.48, 0.52],
	[0.75, 0.22, 0.04],
	[0.22, 0.32, 0.33, 0.13],
	[0.19, 0.33, 0.18, 0.26, 0.05],
	[0.04, 0.06, 0.11, 0.31, 0.02, 0.45],
	[0.12, 0.17, 0.2, 0.07, 0.08, 0.27, 0.1],
	[0.05, 0.04, 0.03, 0.05, 0.05, 0.08, 0.06, 0.64],
	[0.02, 0.04, 0.02, 0.06, 0.02, 0.14, 0.06, 0.37, 0.27],
	[0.05, 0.04, 0.03, 0.01, 0.01, 0.05, 0.02, 0.62, 0.06, 0.11],
	[0.02, 0.01, 0.0, 0.0, 0.01, 0.02, 0.01, 0.8, 0.05, 0.05, 0.03],
	[0.01, 0.02, 0.08, 0.17, 0.14, 0.03, 0.11, 0.02, 0.13, 0.19, 0.08, 0.02],
	[0.01, 0.01, 0.01, 0.01, 0.0, 0.09, 0.02, 0.48, 0.09, 0.03, 0.04, 0.21, 0.02],
	[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.95, 0.0, 0.0],
	[
		0.0, 0.0, 0.01, 0.0, 0.0, 0.01, 0.0, 0.14, 0.08, 0.02, 0.01, 0.65, 0.03,
		0.01, 0.03,
	],
	[
		0.0, 0.0, 0.01, 0.01, 0.0, 0.0, 0.0, 0.05, 0.03, 0.0, 0.01, 0.24, 0.04,
		0.03, 0.53, 0.04,
	],
	[
		0.01, 0.02, 0.02, 0.04, 0.0, 0.14, 0.01, 0.35, 0.07, 0.02, 0.02, 0.06, 0.01,
		0.07, 0.05, 0.08, 0.02,
	],
	[
		0.0, 0.0, 0.01, 0.01, 0.0, 0.03, 0.0, 0.18, 0.02, 0.01, 0.01, 0.4, 0.0,
		0.05, 0.07, 0.08, 0.02, 0.1,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.04, 0.0, 0.0, 0.47, 0.03, 0.03,
		0.07, 0.07, 0.04, 0.04, 0.01,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.04, 0.01, 0.0, 0.18, 0.03, 0.01,
		0.01, 0.16, 0.06, 0.02, 0.02, 0.4,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.07, 0.06, 0.01, 0.01, 0.03, 0.01, 0.0,
		0.01, 0.08, 0.05, 0.07, 0.03, 0.29, 0.23,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 0.15, 0.0, 0.01,
		0.01, 0.02, 0.0, 0.01, 0.0, 0.64, 0.02, 0.0,
	],
	[
		0.01, 0.01, 0.0, 0.0, 0.02, 0.0, 0.01, 0.06, 0.06, 0.03, 0.01, 0.01, 0.05,
		0.0, 0.01, 0.03, 0.08, 0.02, 0.04, 0.26, 0.25, 0.01, 0.03,
	],
	[
		0.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01, 0.02, 0.03, 0.01, 0.03, 0.01, 0.06,
		0.0, 0.06, 0.03, 0.12, 0.0, 0.03, 0.18, 0.14, 0.07, 0.18, 0.01,
	],
	[
		0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.01, 0.0, 0.0, 0.01, 0.01, 0.0,
		0.0, 0.05, 0.03, 0.0, 0.02, 0.18, 0.06, 0.09, 0.22, 0.04, 0.22,
	],
	[
		0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.0, 0.02, 0.04, 0.02, 0.0,
		0.0, 0.02, 0.03, 0.0, 0.03, 0.09, 0.07, 0.02, 0.1, 0.1, 0.44, 0.02,
	],
].map((r) => [...r, ...Array<null>(26 - r.length).fill(null)]);
export const headPanels = [
	{ rows: HEAD_NEAR, note: "layer 1: the letters just before" },
	{ rows: HEAD_WORD, note: "layer 2: the ends of words" },
].map((p) => ({ ...p, cell: 10.5, rowHeads: PHRASE, colHeads: PHRASE }));

/** Symbols of the model, and its scores for the next one after four pieces of text. */
export const symbols = ["␣", ..."abcdefghijklmnopqrstuvwxyz"];
export const contexts = [
	{
		text: "the m",
		logits: [
			-4.567, 0.0, -4.409, -6.15, -6.864, -0.508, -7.194, -9.158, -7.16, -0.76,
			-9.146, -9.0, -3.393, -3.004, -7.221, -0.13, -4.216, -7.152, -6.064,
			-5.571, -5.592, -1.434, -6.662, -7.664, -6.555, -4.287, -8.781,
		],
	},
	{
		text: "the value and writes the r",
		logits: [
			-6.742, -1.827, -7.394, -7.343, -7.614, 0.0, -9.116, -9.004, -9.158,
			-1.972, -10.535, -9.882, -5.188, -5.004, -7.824, -1.657, -6.359, -7.903,
			-6.54, -7.525, -6.052, -1.976, -7.081, -8.532, -8.596, -6.823, -10.616,
		],
	},
	{
		text: "the probability of the d",
		logits: [
			-4.006, -0.665, -5.791, -5.315, -5.522, -0.139, -6.765, -5.75, -7.241,
			0.0, -8.328, -7.745, -5.615, -6.258, -7.356, -1.949, -4.03, -6.139,
			-2.782, -4.098, -5.314, -2.876, -7.333, -8.338, -6.948, -4.2, -9.744,
		],
	},
	{
		text: "with respect to the w",
		logits: [
			-4.729, -0.104, -6.576, -5.984, -7.033, -0.167, -7.492, -5.134, 0.0,
			-1.076, -10.247, -8.358, -5.845, -6.557, -6.394, -0.404, -6.244, -8.641,
			-0.937, -6.212, -6.917, -5.347, -7.211, -6.194, -8.41, -6.819, -9.148,
		],
	},
];

/** Bits per letter on posts that were not used for training. */
export const textGroups = [
	{
		name: "Counting tables (Markov chains)",
		rows: [
			{ label: "1 letter back", value: 3.398, tone: "muted" as const },
			{ label: "3 letters back", value: 2.098, tone: "muted" as const },
			{
				label: "5 letters back",
				note: "the best table",
				value: 1.823,
				tone: "muted" as const,
			},
			{ label: "6 letters back", value: 1.962, tone: "muted" as const },
		],
	},
	{
		name: "Transformers",
		rows: [
			{ label: "without positions", value: 1.906, tone: 2 as const },
			{ label: "with positions", value: 1.719, tone: 1 as const },
		],
	},
];
