// Figure data for the Ch. 6 post (`deep-neural-networks`), computed at build time from chapter6.ts
// and the trained weights in chapter6Data.ts. Checked against NumPy / PyTorch scripts.

import type {
	AlgoFigure,
	GraphEdge,
	GraphNode,
	Tone,
} from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import { gauss, mulberry32, normals } from "../probtheory/probTheory";
import {
	forward,
	layer,
	mixDensity,
	mixMean,
	mixMode,
	mixture,
	tent,
} from "./chapter6";
import {
	classNet,
	classPoints,
	forwardNet,
	inverseNet,
	mixtureNet,
	ringNet,
	ringPoints,
	toyPoints,
} from "./chapter6Data";
import type { RegionPanel } from "./regionPlot";
import { sigmoid } from "./regression";

type XY = [number, number];
type Three = 0 | 1 | 2;
const graph = (a: number, b: number, n: number, f: (x: number) => number) =>
	Array.from({ length: n + 1 }, (_, i) => {
		const x = a + ((b - a) * i) / n;
		return [x, f(x)] as XY;
	});
/** A curve y = f(x) as a level line for RegionPlot. */
const curve = (f: (x: number) => number, tone?: Three, thin = false) => ({
	f: (x: number, y: number) => y - f(x),
	tone,
	thin,
});

// ---- The grid classifier ----

const rng = mulberry32(11);
const normal = normals(rng);
const centres: [number, number, number, number][] = [
	[1.3, 3.0, 0.45, 0.45],
	[2.5, 1.4, 0.6, 0.4],
	[3.3, 2.6, 0.55, 0.5],
];
const flowers = centres.flatMap(([cx, cy, sx, sy], k) =>
	Array.from({ length: 50 }, () => ({
		x: Math.max(0.05, Math.min(4.95, cx + sx * normal())),
		y: Math.max(0.05, Math.min(3.95, cy + sy * normal())),
		k: k as Three,
	})),
);
const CELL = 0.5;
const cellOf = (x: number, y: number) =>
	`${Math.floor(x / CELL)},${Math.floor(y / CELL)}`;
const cells = new Map<string, number[]>();
for (const p of flowers) {
	const c = cells.get(cellOf(p.x, p.y)) ?? [0, 0, 0];
	c[p.k]++;
	cells.set(cellOf(p.x, p.y), c);
}
export const gridStats = { filled: cells.size, all: 80 };
const frame = { x: [0, 5] as XY, y: [0, 4] as XY };
export const gridPanels: RegionPanel[] = [
	{
		...frame,
		title: "150 labelled points",
		points: flowers,
		crosses: [[2.25, 2.25]],
	},
	{
		...frame,
		title: "Majority vote per cell",
		region: (x, y) => {
			const c = cells.get(cellOf(x, y));
			if (!c) return { k: "none" };
			const top = Math.max(...c);
			return {
				k: c.indexOf(top) as Three,
				strength: top / c.reduce((s, v) => s + v, 0),
			};
		},
		crosses: [[2.25, 2.25]],
	},
];

// ---- High-dimensional geometry ----

export const shellPlot: PlotSpec = {
	x: {
		min: 0,
		max: 1,
		ticks: [0, 0.2, 0.4, 0.6, 0.8, 1],
		label: "shell thickness ε",
		short: "ε",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.25, 0.5, 0.75, 1],
		label: "share of the volume",
	},
	series: [1, 2, 5, 20].map((D, i) => ({
		name: `D = ${D}`,
		points: graph(0, 1, 50, (e) => 1 - (1 - e) ** D),
		tone: (["muted", 1, 2, 3] as const)[i],
	})),
};

const logGammaHalf = (D: number): number =>
	D === 1
		? Math.log(Math.PI) / 2
		: D === 2
			? 0
			: Math.log(D / 2 - 1) + logGammaHalf(D - 2);
/** Density of the distance from the centre of a standard Gaussian in D dimensions. */
export const radial = (r: number, D: number) =>
	r === 0
		? D === 1
			? Math.sqrt(2 / Math.PI)
			: 0
		: Math.exp(
				(1 - D / 2) * Math.LN2 -
					logGammaHalf(D) +
					(D - 1) * Math.log(r) -
					(r * r) / 2,
			);
export const radialPlot: PlotSpec = {
	x: {
		min: 0,
		max: 14,
		ticks: [0, 2, 4, 6, 8, 10, 12, 14],
		label: "distance r from the centre",
		short: "r",
	},
	y: { min: 0, max: 0.8, ticks: [0, 0.2, 0.4, 0.6, 0.8], label: "p(r)" },
	series: [1, 2, 20, 100].map((D, i) => ({
		name: `D = ${D}`,
		points: graph(0, 14, 140, (r) => radial(r, D)),
		tone: (["muted", 1, 2, 3] as const)[i],
	})),
};

const stripes = Array.from({ length: 80 }, (_, i) => {
	const k = (i % 2) as 0 | 1;
	const along = 4 * rng() - 2;
	const off = (k ? -1 : 1) * (0.25 + 0.6 * rng());
	return { x: along, y: 0.9 * along + off, k };
});
export const liftPanels: RegionPanel[] = [
	{
		title: "Both measurements",
		x: [-2.5, 2.5],
		y: [-3, 3],
		region: (x, y) => ({ k: y > 0.9 * x ? 0 : 1, strength: 0.35 }),
		lines: [curve((x) => 0.9 * x)],
		points: stripes,
	},
	{
		title: "Only x₁",
		x: [-2.5, 2.5],
		y: [-3, 3],
		yLabel: " ",
		points: stripes.map((p) => ({ ...p, y: p.k ? -0.12 : 0.12 })),
	},
];

// ---- A 2-3-1 network ----

export const workedWeights = [
	[
		[1, 2],
		[-1, 1],
		[0.5, -1],
	],
	[[1.5, -2, 1]],
];
export const workedBiases = [[0, 0.5, 1], [0.2]];
/** The same function: units 1 and 3 swapped, and unit 2 with all its signs flipped. */
export const twinWeights = [
	[
		[0.5, -1],
		[1, -1],
		[1, 2],
	],
	[[1, 2, 1.5]],
];
export const twinBiases = [[1, -0.5, 0], [0.2]];

const logit = (x: number, y: number) => forward(classNet, [x, y]).y[0];
const unit = (j: number) => (x: number, y: number) =>
	forward(classNet, [x, y]).z[j];
const classOdds = (x: number, y: number) =>
	(gauss(x, -0.9, 0.38 ** 2) + gauss(x, 0.9, 0.38 ** 2)) *
		0.5 *
		gauss(y, 0.1, 0.38 ** 2) -
	gauss(x, 0, 0.45 ** 2) * gauss(y, 1.2, 0.55 ** 2);
export const classPanels: RegionPanel[] = [
	{
		title: "Two hidden units, one bent boundary",
		x: [-2.2, 2.2],
		y: [-1.2, 2.8],
		region: (x, y) => {
			const p = sigmoid(logit(x, y));
			return { k: p > 0.5 ? 0 : 1, strength: Math.abs(2 * p - 1) * 0.7 };
		},
		lines: [
			{ f: unit(0), thin: true },
			{ f: unit(1), thin: true },
			{ f: (x, y) => 50 * classOdds(x, y), tone: 2 },
			{ f: logit },
		],
		points: classPoints.map(([x, y], i) => ({ x, y, k: i < 80 ? 0 : 1 })),
	},
];

const act = (
	title: string,
	h: (a: number) => number,
	d: (a: number) => number,
): RegionPanel => ({
	title,
	x: [-4, 4],
	y: [-1.5, 3],
	xLabel: "a",
	yLabel: " ",
	lines: [curve(() => 0, undefined, true), curve(d, 1), curve(h, 0)],
});
export const smoothPanels: RegionPanel[] = [
	act("logistic sigmoid", sigmoid, (a) => sigmoid(a) * (1 - sigmoid(a))),
	act("tanh", Math.tanh, (a) => 1 - Math.tanh(a) ** 2),
	act("softplus", (a) => Math.log1p(Math.exp(a)), sigmoid),
];
const leaky = (s: number) => (a: number) => Math.max(0, a) + s * Math.min(0, a);
const leakySlope = (s: number) => (a: number) => (a > 0 ? 1 : s);
export const hingePanels: RegionPanel[] = [
	act(
		"hard tanh",
		(a) => Math.max(-1, Math.min(1, a)),
		(a) => (Math.abs(a) < 1 ? 1 : 0),
	),
	act("ReLU", leaky(0), leakySlope(0)),
	act("leaky ReLU, α = 0.2", leaky(0.2), leakySlope(0.2)),
	act("absolute value, α = −1", leaky(-1), leakySlope(-1)),
];

// ---- Depth ----

export const tentPanels: RegionPanel[] = [1, 2, 4].map((L) => ({
	title: `${L} layer${L > 1 ? "s" : ""}, ${2 * L} units`,
	x: [0, 1],
	y: [0, 1.1],
	grid: 160,
	xLabel: "x",
	yLabel: " ",
	lines: [
		curve((x) => {
			let v = x;
			for (let l = 0; l < L; l++) v = tent(v);
			return v;
		}, 0),
	],
}));

const ringHidden = (x: number, y: number) => {
	const [W1, b1, W2, b2] = ringNet;
	return layer(W2, b2, layer(W1, b1, [x, y]).map(Math.tanh)).map(Math.tanh);
};
const ringTop = (z: number[]) => layer(ringNet[4], ringNet[5], z)[0];
const ringShade = (a: number): { k: 0 | 1; strength: number } => ({
	k: a > 0 ? 0 : 1,
	strength: Math.abs(2 * sigmoid(a) - 1) * 0.6,
});
export const ringPanels: RegionPanel[] = [
	{
		title: "Input space",
		x: [-2, 2],
		y: [-2, 2],
		region: (x, y) => ringShade(ringTop(ringHidden(x, y))),
		lines: [{ f: (x, y) => ringTop(ringHidden(x, y)) }],
		points: ringPoints.map(([x, y], i) => ({ x, y, k: i < 70 ? 0 : 1 })),
	},
	{
		title: "Last hidden layer",
		x: [-1.1, 1.1],
		y: [-1.1, 1.1],
		xLabel: "z₁",
		yLabel: "z₂",
		region: (x, y) => ringShade(ringTop([x, y])),
		lines: [{ f: (x, y) => ringTop([x, y]) }],
		points: ringPoints.map(([x, y], i) => {
			const z = ringHidden(x, y);
			return { x: z[0], y: z[1], k: i < 70 ? 0 : 1 };
		}),
	},
];

const shots = [1, 2, 5, 10, 20, 50];
const accuracy = (name: string, v: number[]) => ({
	name,
	points: v.map((a, i) => [shots[i], a] as XY),
	dots: true,
});
/** Mean test accuracy of 40 runs; standard errors are at most 0.012. */
export const transferPlot: PlotSpec = {
	x: {
		min: 1,
		max: 50,
		ticks: shots,
		log: true,
		label: "labelled pictures per class",
	},
	y: {
		min: 0.4,
		max: 1,
		ticks: [0.4, 0.6, 0.8, 1],
		format: "percent",
		label: "test accuracy",
	},
	series: [
		accuracy("from scratch", [0.502, 0.517, 0.536, 0.551, 0.598, 0.698]),
		accuracy(
			"frozen layers, new output layer",
			[0.566, 0.615, 0.681, 0.756, 0.81, 0.869],
		),
		accuracy("then fine-tuned", [0.554, 0.602, 0.657, 0.735, 0.803, 0.877]),
	],
};

export const hierarchyNodes: BoxNode[] = [
	{
		id: "px",
		label: "pixels",
		sub: "input",
		col: 0,
		row: 1,
		group: 0,
		note: "One number per pixel and colour. No single pixel says anything about cats.",
	},
	{
		id: "e1",
		label: "edges",
		sub: "early layers",
		col: 1,
		row: 0,
		group: 1,
		note: "An edge depends on a handful of neighbouring pixels. Every picture contains edges, whatever it shows.",
	},
	{
		id: "e2",
		label: "colour blobs",
		sub: "early layers",
		col: 1,
		row: 2,
		group: 1,
		note: "Like edges, these are useful for every later part.",
	},
	{
		id: "p1",
		label: "eye",
		sub: "middle layers",
		col: 2,
		row: 0,
		group: 2,
		note: "An eye is a certain arrangement of edges and blobs.",
	},
	{
		id: "p2",
		label: "whiskers",
		sub: "middle layers",
		col: 2,
		row: 1,
		group: 2,
		note: "Whiskers are thin edges that fan out. The edge detectors are reused, not learned again.",
	},
	{
		id: "p3",
		label: "wheel",
		sub: "middle layers",
		col: 2,
		row: 2,
		group: 2,
		note: "A different arrangement of the same low-level features.",
	},
	{
		id: "c",
		label: "cat",
		sub: "late layers",
		col: 3,
		row: 0,
		group: 3,
		note: "A cat is an arrangement of eyes, whiskers and other parts.",
	},
	{
		id: "b",
		label: "bicycle",
		sub: "late layers",
		col: 3,
		row: 2,
		group: 3,
		note: "Shares its edges with the cat, but not its parts.",
	},
];
export const hierarchyEdges: BoxEdge[] = [
	["px", "e1"],
	["px", "e2"],
	["e1", "p1"],
	["e2", "p1"],
	["e1", "p2"],
	["e1", "p3"],
	["e2", "p3"],
	["p1", "c"],
	["p2", "c"],
	["p3", "b"],
].map(([from, to]) => ({ from, to }));

// ---- A general feed-forward network, evaluated unit by unit ----

interface Unit {
	id: string;
	name: string;
	x: number;
	y: number;
	from: [string, number][];
	bias: number;
	linear?: boolean;
}
const units: Unit[] = [
	{
		id: "z1",
		name: "z₁",
		x: 190,
		y: 50,
		from: [
			["x1", 1],
			["x2", 1],
		],
		bias: -1,
	},
	{
		id: "z2",
		name: "z₂",
		x: 300,
		y: 190,
		from: [
			["x2", 1],
			["z1", -1],
		],
		bias: 1,
	},
	{
		id: "z3",
		name: "z₃",
		x: 410,
		y: 110,
		from: [
			["z1", 1],
			["z2", -2],
		],
		bias: 0.5,
	},
	{
		id: "y1",
		name: "y₁",
		x: 540,
		y: 50,
		from: [
			["z1", 2],
			["z3", -1],
			["x1", 1],
		],
		bias: 0,
		linear: true,
	},
	{
		id: "y2",
		name: "y₂",
		x: 540,
		y: 190,
		from: [
			["z2", 3],
			["z3", 2],
		],
		bias: -1,
		linear: true,
	},
];
const sub: Record<string, string> = {
	x1: "x₁",
	x2: "x₂",
	z1: "z₁",
	z2: "z₂",
	z3: "z₃",
};
const num = (v: number) => String(v).replace("-", "−");
export function generalNetwork(): AlgoFigure {
	const value = new Map<string, number>([
		["x1", 1],
		["x2", 2],
	]);
	const draw = (now?: Unit) => {
		const tone = (id: string): Tone =>
			id === now?.id
				? "hot"
				: now?.from.some(([f]) => f === id)
					? "accent"
					: value.has(id)
						? "good"
						: "dim";
		const nodes: GraphNode[] = [
			{ id: "x1", name: "x₁", x: 60, y: 50 },
			{ id: "x2", name: "x₂", x: 60, y: 190 },
			...units,
		].map((u) => ({
			id: u.id,
			x: u.x,
			y: u.y,
			t: u.name,
			tone: tone(u.id),
			sub: value.has(u.id) ? `= ${num(value.get(u.id) ?? 0)}` : " ",
		}));
		const edges: GraphEdge[] = units.flatMap((u) =>
			u.from.map(([a, w]) => ({
				a,
				b: u.id,
				t: num(w),
				directed: true,
				tone: (u === now ? "hot" : "") as Tone,
				bend: a === "x1" && u.id === "y1" ? -46 : 0,
			})),
		);
		return [{ kind: "graph" as const, w: 600, h: 240, nodes, edges }];
	};
	const steps = [
		{
			label: "Inputs",
			note: "The inputs are given: x₁ = 1 and x₂ = 2. Numbers on the arrows are weights.",
			panels: draw(),
		},
	];
	for (const u of units) {
		const a = u.from.reduce(
			(s, [f, w]) => s + w * (value.get(f) ?? Number.NaN),
			u.bias,
		);
		const v = u.linear ? a : Math.max(0, a);
		value.set(u.id, v);
		const sum = [
			...u.from.map(([f, w]) => [w, sub[f]] as const),
			...(u.bias ? [[u.bias, ""] as const] : []),
		]
			.map(([w, name], i) => {
				const size = Math.abs(w);
				const sign = w < 0 ? (i ? " − " : "−") : i ? " + " : "";
				return sign + (name ? `${size === 1 ? "" : size}${name}` : size);
			})
			.join("");
		steps.push({
			label: u.name,
			note: `${u.name} = ${u.linear ? sum : `ReLU(${sum})`} = ${num(v)}. ${u.linear ? "Outputs have no activation function here." : "All its inputs are already known."}`,
			panels: draw(u),
		});
	}
	return { title: "Evaluating a network with skipping connections", steps };
}

// ---- Error functions ----

const noisy = (a: number, eps: number) =>
	-Math.log((1 - eps) * sigmoid(a) + eps * (1 - sigmoid(a)));
export const noisePlot: PlotSpec = {
	x: {
		min: -8,
		max: 8,
		ticks: [-8, -4, 0, 4, 8],
		label: "logit a (positive: the model agrees with the label)",
		short: "a",
	},
	y: {
		min: 0,
		max: 8,
		ticks: [0, 2, 4, 6, 8],
		label: "error for a label t = 1",
	},
	series: [0, 0.01, 0.1].map((e) => ({
		name: e ? `ε = ${e}` : "ε = 0 (cross-entropy)",
		points: graph(-8, 8, 64, (a) => noisy(a, e)),
	})),
};

// ---- Mixture density network ----

const unitBox = { x: [0, 1] as XY, y: [-0.1, 1.1] as XY };
const net1 = (n: typeof forwardNet) => (x: number) => forward(n, [x]).y[0];
export const toyPanels: RegionPanel[] = [
	{
		...unitBox,
		title: "Forward problem",
		xLabel: "x",
		yLabel: "t",
		lines: [curve(net1(forwardNet), 1)],
		points: toyPoints.map(([x, y]) => ({ x, y, k: 0 })),
	},
	{
		...unitBox,
		title: "Inverse problem",
		xLabel: "x",
		yLabel: "t",
		lines: [curve(net1(inverseNet), 1)],
		points: toyPoints.map(([y, x]) => ({ x, y, k: 0 })),
	},
];

const at = (x: number) => mixture(mixtureNet, x);
const three = [0, 1, 2] as const;
const inverse = toyPoints.map(([y, x]) => ({ x, y, k: 0 as const }));
export const mixturePanels: RegionPanel[] = [
	{
		...unitBox,
		title: "(a) Mixing coefficients",
		xLabel: "x",
		yLabel: "πₖ(x)",
		lines: three.map((k) => curve((x) => at(x).pi[k], k)),
	},
	{
		...unitBox,
		title: "(b) Means",
		xLabel: "x",
		yLabel: "μₖ(x)",
		lines: three.map((k) => curve((x) => at(x).mu[k], k)),
	},
	{
		...unitBox,
		title: "(c) Density p(t | x)",
		xLabel: "x",
		yLabel: "t",
		region: (x, t) => ({
			k: 0,
			strength: Math.min(1, mixDensity(at(x), t) / 5),
		}),
		lines: [0.5, 1.5, 3].map((c) => ({
			f: (x, t) => mixDensity(at(x), t) - c,
			thin: true,
		})),
	},
	{
		...unitBox,
		title: "(d) Mean and approximate mode",
		xLabel: "x",
		yLabel: "t",
		lines: [curve((x) => mixMean(at(x)))],
		points: [
			...inverse,
			...graph(0, 1, 60, (x) => mixMode(at(x))).map(([x, y]) => ({
				x,
				y,
				k: 1 as const,
			})),
		],
	},
];
