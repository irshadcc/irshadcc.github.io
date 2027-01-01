// Figure data of the Ch. 13 post (graph neural networks). The worked example, the attention
// weights and the water molecule are computed here; the karate club run and the depth experiment
// were recorded from JAX (see the post).
import type {
	AlgoFigure,
	AlgoStep,
	GraphEdge,
	GraphNode,
	GraphPanel,
	GridPanel,
	Tone,
} from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import { type Matrix, matmul, transpose } from "../neuralnetwork/attention";
import { SMALL, maskedSoftmax, messageLayer, smallA } from "./chapter13";
import { KARATE_AT, KARATE_EDGES, KARATE_RUN } from "./karateData";

const num = (v: number, d = 0) => v.toFixed(d).replace("-", "−");
const vec = (r: number[]) => `(${r.map((v) => num(v)).join(", ")})`;

/** The four-node graph; `sub` writes a line under each node. */
function small(
	tone: (i: number) => Tone = () => "",
	edge: (i: number, j: number) => Partial<GraphEdge> = () => ({}),
	sub?: (i: number) => string,
): GraphPanel {
	return {
		kind: "graph",
		w: 265,
		h: 215,
		nodes: SMALL.at.map(([x, y], i) => ({
			id: String(i),
			x: x + 10,
			y,
			t: String(i + 1),
			tone: tone(i),
			sub: sub?.(i),
		})),
		edges: SMALL.edges.map(([i, j]) => ({
			a: String(i),
			b: String(j),
			...edge(i, j),
		})),
	};
}

// ---- Three kinds of question ----

export function tasksFigure(): AlgoFigure {
	return {
		title: "Three kinds of question",
		steps: [
			{
				label: "Node",
				note: "A question about one node: is this account a robot? What is this paper about? The answer is read from the node's own final vector.",
				panels: [small((i) => (i === 2 ? "hot" : ""))],
			},
			{
				label: "Edge",
				note: "A question about a pair: will these two people become friends? Do these two proteins bind? The answer is read from the vectors of both ends.",
				panels: [
					{
						...small((i) => (i === 1 || i === 3 ? "hot" : "")),
						edges: [
							...small().edges,
							{ a: "1", b: "3", t: "?", tone: "hot", dashed: true, bend: 30 },
						],
					},
				],
			},
			{
				label: "Graph",
				note: "A question about everything: is this molecule poisonous? The answer is read from the sum or the mean of all final vectors.",
				panels: [
					small(
						() => "hot",
						() => ({ tone: "hot" }),
					),
				],
			},
		],
	};
}

// ---- From a filter to a message ----

export function filterFigure(): AlgoFigure {
	const patch = (t: (k: number) => string, tone: (k: number) => Tone) => ({
		kind: "grid" as const,
		cellW: 46,
		cells: [0, 1, 2].map((i) =>
			[0, 1, 2].map((j) => ({ t: t(3 * i + j), tone: tone(3 * i + j) })),
		),
	});
	const star = (n: number): GraphPanel => {
		const nodes: GraphNode[] = [
			{ id: "c", x: 130, y: 95, t: "self", tone: "hot", w: 44 },
		];
		const edges: GraphEdge[] = [];
		for (let k = 0; k < n; k++) {
			const a = (2 * Math.PI * k) / n - 1.2;
			nodes.push({
				id: `n${k}`,
				x: 130 + 100 * Math.cos(a),
				y: 95 + 70 * Math.sin(a),
				t: "",
				r: 11,
				tone: "accent",
			});
			edges.push({
				a: `n${k}`,
				b: "c",
				t: "nb",
				directed: true,
				tone: "accent",
			});
		}
		return { kind: "graph", w: 260, h: 190, nodes, edges };
	};
	return {
		title: "From a filter to a message",
		steps: [
			{
				label: "Image filter",
				note: "A 3 × 3 filter has nine weights, one for each place around the centre. This needs a grid, where “top left” means something.",
				panels: [
					patch(
						(k) => `w${k + 1}`,
						() => "accent",
					),
				],
			},
			{
				label: "Share weights",
				note: "Give up the directions. One weight is left for the pixel itself, and one for all its neighbours (nb).",
				panels: [
					patch(
						(k) => (k === 4 ? "self" : "nb"),
						(k) => (k === 4 ? "hot" : "accent"),
					),
				],
			},
			{
				label: "Any graph",
				note: "Now the number of neighbours does not matter any more. The same two weights work for a node with five neighbours and for one with two.",
				row: true,
				panels: [star(5), star(2)],
			},
		],
	};
}

// ---- Worked example ----

const grid = (
	title: string,
	m: Matrix,
	tone: (i: number) => Tone = () => "",
): GridPanel => ({
	kind: "grid",
	title,
	rowHeads: ["1", "2", "3", "4"],
	cellW: 40,
	cells: m.map((r, i) => r.map((v) => ({ t: num(v), tone: tone(i) }))),
});

export const worked = messageLayer(
	smallA,
	SMALL.x,
	SMALL.wSelf,
	SMALL.wNeigh,
	SMALL.b,
);

export function workedFigure(): AlgoFigure {
	const { z, own, sent, pre, out } = worked;
	const row = (i: number): Tone => (i === 2 ? "hot" : "");
	const label = (m: Matrix) => (i: number) => vec(m[i]);
	return {
		title: "One message-passing step on four nodes",
		steps: [
			{
				label: "Input",
				note: "Two numbers per node, written below each node and as the rows of X. We follow node 3.",
				row: true,
				panels: [
					small(row, undefined, label(SMALL.x)),
					grid("X", SMALL.x, row),
				],
			},
			{
				label: "Collect",
				note: "Each node adds up the vectors of its neighbours. Node 3 gets (1, 0) + (0, 1) + (2, 0) = (3, 1). Its own vector is not part of this sum.",
				row: true,
				panels: [
					small(
						(i) => (i === 2 ? "hot" : "accent"),
						(i, j) =>
							j === 2
								? { directed: true, tone: "accent" }
								: i === 2
									? { a: "3", b: "2", directed: true, tone: "accent" }
									: { tone: "dim" },
						label(SMALL.x),
					),
					grid("Z = AX", z, row),
				],
			},
			{
				label: "Transform",
				note: "One matrix for the node itself, another for what it collected. Node 3: W_self (1, 1) = (1, 1) and W_neigh (3, 1) = (3 − 1, 1) = (2, 1).",
				row: true,
				panels: [grid("own part", own, row), grid("neighbour part", sent, row)],
			},
			{
				label: "Combine",
				note: "Add both parts and the offset b = (0, −1). Node 3: (1, 1) + (2, 1) + (0, −1) = (3, 1). ReLU would replace negative numbers by 0; here there are none.",
				row: true,
				panels: [
					grid("sum + b", pre, row),
					grid("H = ReLU(…)", out, row),
					small(row, undefined, label(out)),
				],
			},
		],
	};
}

// ---- Attention over neighbours ----

const scores = matmul(SMALL.x, transpose(SMALL.x));
const withSelf = smallA.map((r, i) => r.map((v, j) => (i === j ? 1 : v)));
const heads = ["1", "2", "3", "4"];
export const attentionPanels = [
	{
		rows: maskedSoftmax(
			scores,
			smallA.map((r) => r.map(() => 1)),
		),
		note: "transformer: everyone listens to everyone",
	},
	{
		rows: maskedSoftmax(scores, withSelf),
		note: "graph attention: only along edges",
	},
].map((p) => ({
	...p,
	cell: 46,
	values: true,
	rowHeads: heads,
	colHeads: heads,
}));

// ---- Karate club ----

export function karateFigure(): AlgoFigure {
	const notes: [number, string][] = [
		[
			0,
			"Random weights, so the colours mean nothing. Only members 1 (the instructor) and 34 (the administrator) have a label; they are drawn larger.",
		],
		[
			3,
			"After 3 training steps, the two labels begin to spread along the friendships.",
		],
		[10, "After 10 steps, all but one of the 32 other members are right."],
		[
			200,
			"After 200 steps, nothing has changed but the confidence. The one mistake is member 9, in the middle: the network puts him with the administrator, but he followed the instructor.",
		],
	];
	return {
		title: "Two labels for 34 people",
		steps: notes.map(
			([t, note]): AlgoStep => ({
				label: `step ${t}`,
				note,
				panels: [
					{
						kind: "graph",
						w: 580,
						h: 345,
						nodes: KARATE_AT.map(([x, y], i) => ({
							id: String(i),
							x,
							y,
							t: String(i + 1),
							r: i === 0 || i === 33 ? 18 : 13,
							tone:
								t === 200 && i === 8
									? "bad"
									: KARATE_RUN[t][i] > 0.5
										? "hot"
										: "accent",
						})),
						edges: KARATE_EDGES.map(([a, b]) => ({
							a: String(a),
							b: String(b),
							tone: "dim",
						})),
					},
				],
			}),
		),
	};
}

// ---- Depth ----

/** Layers, then the share of right answers without and with residual connections (10 graphs). */
const DEPTH: [number, number, number][] = [
	[1, 0.609, 0.545],
	[2, 0.798, 0.688],
	[3, 0.878, 0.75],
	[4, 0.907, 0.79],
	[8, 0.935, 0.858],
	[16, 0.726, 0.886],
	[32, 0.25, 0.907],
];
export const depthPlot: PlotSpec = {
	x: {
		min: 1,
		max: 32,
		log: true,
		ticks: [1, 2, 4, 8, 16, 32],
		label: "number of layers",
		short: "layers",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.25, 0.5, 0.75, 1],
		format: "percent",
		label: "right answers",
	},
	height: 270,
	series: [
		{
			name: "plain layers",
			points: DEPTH.map(([l, a]) => [l, a]),
			dots: true,
			tone: 2,
		},
		{
			name: "with residual connections",
			points: DEPTH.map(([l, , b]) => [l, b]),
			dots: true,
			tone: 1,
		},
		{
			name: "no graph",
			points: [
				[1, 0.325],
				[32, 0.325],
			],
			tone: "muted",
			dashed: true,
			quiet: true,
			label: { x: 1.08, y: 0.35, text: "no graph, features only: 33%" },
		},
	],
};

// ---- Edges, nodes, graph ----

export function generalFigure(): AlgoFigure {
	const withGraph = (p: GraphPanel, tone: Tone): GraphPanel => ({
		...p,
		w: 360,
		nodes: [...p.nodes, { id: "g", x: 310, y: 45, t: "graph", w: 56, tone }],
	});
	return {
		title: "One layer with vectors on edges, nodes and the graph",
		steps: [
			{
				label: "Edges",
				note: "First, every edge updates its vector from its old one, the two nodes at its ends and the graph vector.",
				panels: [
					withGraph(
						small(
							() => "accent",
							() => ({ t: "e", tone: "hot" }),
						),
						"accent",
					),
				],
			},
			{
				label: "Nodes",
				note: "Then every node adds up the new vectors of its edges, and updates itself from this sum, its old vector and the graph vector.",
				panels: [
					withGraph(
						small(
							() => "hot",
							() => ({ t: "e", tone: "accent" }),
						),
						"accent",
					),
				],
			},
			{
				label: "Graph",
				note: "Last, the graph vector is updated from its old value, the sum over all nodes and the sum over all edges. In the next layer, everyone can read it.",
				panels: [
					withGraph(
						small(
							() => "accent",
							() => ({ t: "e", tone: "accent" }),
						),
						"hot",
					),
				],
			},
		],
	};
}

// ---- A molecule in space ----

/** Water: O–H bonds of 0.957 Å with an angle of 104.5°. Rows O, H, H. */
const half = (104.5 / 2) * (Math.PI / 180);
export const water = [
	[0, 0],
	[0.957 * Math.sin(half), -0.957 * Math.cos(half)],
	[-0.957 * Math.sin(half), -0.957 * Math.cos(half)],
];
export const turn = (p: number[][], deg: number, shift: number[]) => {
	const [c, s] = [
		Math.cos((deg * Math.PI) / 180),
		Math.sin((deg * Math.PI) / 180),
	];
	return p.map(([x, y]) => [
		c * x - s * y + shift[0],
		s * x + c * y + shift[1],
	]);
};
export function waterFigure(): AlgoFigure {
	const names = ["O", "H", "H"];
	const poses: [string, number, number[], string][] = [
		[
			"As is",
			0,
			[0, 0],
			"Three atoms, their coordinates and the distances between them (in Å, a ten-billionth of a metre).",
		],
		[
			"Turned",
			70,
			[0, 0],
			"Turned by 70°. The coordinates of both hydrogen atoms change, but no distance does.",
		],
		[
			"Moved",
			70,
			[0.5, 0.4],
			"Shifted as well. Now all coordinates are different. The distances are still the same.",
		],
	];
	return {
		title: "A water molecule in three poses",
		steps: poses.map(([label, deg, shift, note]) => {
			const p = turn(water, deg, shift);
			const d = (i: number, j: number) =>
				Math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1]).toFixed(3);
			return {
				label,
				note,
				row: true,
				panels: [
					{
						kind: "graph",
						w: 290,
						h: 250,
						nodes: p.map(([x, y], i) => ({
							id: String(i),
							x: 120 + 95 * x,
							y: 115 - 95 * y,
							t: names[i],
							tone: i ? "accent" : "bad",
						})),
						edges: [
							{ a: "0", b: "1", t: d(0, 1) },
							{ a: "0", b: "2", t: d(0, 2) },
							{ a: "1", b: "2", t: d(1, 2), dashed: true },
						],
					},
					{
						kind: "grid",
						title: "coordinates",
						rowHeads: names,
						colHeads: ["x", "y"],
						cellW: 62,
						cells: p.map((r) =>
							r.map((v) => num(v + 0, 3).replace(/^−(0\.000)$/, "$1")),
						),
					},
				],
			};
		}),
	};
}
