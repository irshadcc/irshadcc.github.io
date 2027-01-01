// Graphs and data for the figures of the Ch. 11 post (structured distributions). Numbers in the
// step-through figures are computed here with graphicalModel.ts.
import type { AlgoFigure, GridPanel, Tone } from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import { gaussianPdf, mulberry32, normalGenerator } from "../sampling/sampling";
import type { GraphEdge, GraphNode, GraphSpec } from "./graphDraw";
import {
	type BinaryNode,
	type Evidence,
	type Message,
	enumerate,
	posteriors,
	sumProduct,
} from "./graphicalModel";
import type { RegionPanel } from "./regionPlot";

type Kind = GraphNode["kind"];
const node = (
	id: string,
	x: number,
	y: number,
	label = id,
	kind?: Kind,
): GraphNode => ({ id, x, y, label, kind });
/** "a>b b>c" as a list of links. */
const links = (s: string): GraphEdge[] =>
	s
		.split(" ")
		.filter(Boolean)
		.map((e) => {
			const [from, to, bend] = e.split(/[>:]/);
			return { from, to, bend: bend ? Number(bend) : undefined };
		});

// ---- Directed graphs and factorization ----

const triangle = (edges: string): GraphSpec => ({
	w: 170,
	h: 130,
	nodes: [node("a", 30, 28), node("b", 140, 28), node("c", 85, 104)],
	edges: links(edges),
});
export const orderPanels = [
	{ graph: triangle("a>b a>c b>c"), note: "p(a) p(b | a) p(c | a, b)" },
	{ graph: triangle("c>b c>a b>a"), note: "p(c) p(b | c) p(a | b, c)" },
];

export const sixNodes: GraphSpec = {
	w: 330,
	h: 170,
	nodes: [
		node("x1", 28, 40, "x_1"),
		node("x2", 28, 130, "x_2"),
		node("x3", 120, 40, "x_3"),
		node("x4", 120, 130, "x_4"),
		node("x5", 212, 85, "x_5"),
		node("x6", 302, 85, "x_6"),
	],
	edges: links("x1>x3 x2>x3 x2>x4 x3>x5 x4>x5 x5>x6"),
};

const row = (edges: string, extra: GraphNode[] = [], top = 62): GraphSpec => ({
	w: 250,
	h: top + 40,
	nodes: [
		...[0, 1, 2, 3].map((i) =>
			node(`x${i + 1}`, 26 + 66 * i, top, `x_${i + 1}`),
		),
		...extra,
	],
	edges: links(edges),
});
const everyEarlier = "x1>x2 x2>x3 x3>x4 x1>x3:20 x2>x4:20 x1>x4:34";

export const parameterPanels = [
	{
		graph: row(everyEarlier),
		note: "Every link: 9,999 numbers",
	},
	{
		graph: row(
			"x1>x2 x2>x3 x3>x4 m1>x1 m2>x2 m3>x3 m4>x4",
			[0, 1, 2, 3].map((i) =>
				node(`m${i + 1}`, 26 + 66 * i, 14, `μ_${i + 1}`, "param"),
			),
		),
		note: "A chain: 279 numbers",
	},
	{
		graph: row("x1>x2 x2>x3 x3>x4 m1>x1 m>x2 m>x3 m>x4", [
			node("m1", 26, 14, "μ_1", "param"),
			node("m", 158, 14, "μ", "param"),
		]),
		note: "A chain with one shared table: 99 numbers",
	},
	{ graph: row(""), note: "No links: 36 numbers" },
];

// ---- Linear-Gaussian chain x1 -> x2 -> x3 ----

export const gaussianChain = {
	b: [1, -1, 2],
	w21: 2,
	w32: -0.5,
	v: [1, 1, 0.5],
};
export function chainSamples(n: number, seed = 5): [number, number, number][] {
	const { b, w21, w32, v } = gaussianChain;
	const z = normalGenerator(mulberry32(seed));
	return Array.from({ length: n }, () => {
		const x1 = b[0] + Math.sqrt(v[0]) * z();
		const x2 = b[1] + w21 * x1 + Math.sqrt(v[1]) * z();
		return [x1, x2, b[2] + w32 * x2 + Math.sqrt(v[2]) * z()];
	});
}
const cloud = chainSamples(3000);
const near = (x: number) => Math.abs(x - 1) < 0.15;
export const slicePlot: PlotSpec = {
	x: { min: -2.5, max: 4.5, ticks: [-2, -1, 0, 1, 2, 3, 4], label: "x₁" },
	y: { min: -3, max: 6, ticks: [-2, 0, 2, 4, 6], label: "x₃" },
	height: 300,
	series: [
		{
			name: "all samples",
			points: cloud
				.slice(0, 500)
				.filter((s) => !near(s[1]))
				.map((s) => [s[0], s[2]]),
			line: false,
			dots: true,
			tone: "muted",
		},
		{
			name: "samples with x₂ close to 1",
			points: cloud.filter((s) => near(s[1])).map((s) => [s[0], s[2]]),
			line: false,
			dots: true,
			tone: 2,
		},
	],
};

// ---- Parameters, plates and observations ----

const classifierPlate = (seen: boolean): GraphSpec => ({
	w: 210,
	h: 160,
	nodes: [
		node("l", 30, 28, "λ", "param"),
		node("w", 30, 100),
		node("x", 140, 34, "x_n", "param"),
		node("t", 140, 100, "t_n", seen ? "observed" : "open"),
	],
	edges: links("l>w w>t x>t"),
	plates: [{ x: 104, y: 10, w: 74, h: 138, label: "N" }],
});
export const platePanels = [
	{
		graph: {
			w: 190,
			h: 160,
			nodes: [
				node("w", 95, 34),
				node("t1", 28, 120, "t_1"),
				node("t2", 80, 120, "t_2"),
				node("dots", 122, 118, "…", "dots"),
				node("tN", 164, 120, "t_N"),
			],
			edges: links("w>t1 w>t2 w>tN"),
		},
		note: "Every target drawn",
	},
	{
		graph: {
			w: 170,
			h: 160,
			nodes: [node("w", 28, 86), node("t", 118, 86, "t_n")],
			edges: links("w>t"),
			plates: [{ x: 84, y: 54, w: 70, h: 78, label: "N" }],
		},
		note: "A plate for N copies",
	},
	{
		graph: classifierPlate(true),
		note: "With parameters, and the targets observed",
	},
	{
		graph: {
			...classifierPlate(true),
			w: 290,
			nodes: [
				node("xh", 28, 28, "x̂", "param"),
				node("th", 28, 100, "t̂"),
				node("l", 112, 28, "λ", "param"),
				node("w", 112, 100),
				node("x", 218, 34, "x_n", "param"),
				node("t", 218, 100, "t_n", "observed"),
			],
			edges: links("xh>th w>th l>w w>t x>t"),
			plates: [{ x: 182, y: 10, w: 74, h: 138, label: "N" }],
		} as GraphSpec,
		note: "With a new input and its unknown target",
	},
];

const pair = (edge: string, seen: boolean): GraphSpec => ({
	w: 190,
	h: 128,
	nodes: [
		node("x", 95, 26),
		node("y", 95, 100, "y", seen ? "observed" : "open"),
	],
	edges: links(edge),
});
export const bayesPanels = [
	{ graph: pair("x>y", false), note: "The model: p(x) p(y | x)" },
	{ graph: pair("x>y", true), note: "y is observed" },
	{ graph: pair("y>x", true), note: "Turned around: p(y) p(x | y)" },
];

// ---- Conditional independence ----

const three = (edges: string, c: [number, number], ab: number): GraphSpec => ({
	w: 180,
	h: 120,
	nodes: [node("a", 30, ab), node("b", 150, ab), node("c", ...c)],
	edges: links(edges),
});
export const threePanels = [
	{
		graph: three("c>a c>b", [90, 24], 94),
		note: "Tail-to-tail: a common cause",
	},
	{
		graph: three("a>c c>b", [90, 60], 60),
		note: "Head-to-tail: a link in a chain",
	},
	{
		graph: three("a>c b>c", [90, 94], 24),
		note: "Head-to-head: a common effect",
	},
];

/** Flu and allergy both make you sneeze; a colleague reports whether you sneezed. */
export const sneeze: BinaryNode[] = [
	{ id: "F", parents: [], p1: [0.1] },
	{ id: "A", parents: [], p1: [0.2] },
	{ id: "S", parents: ["F", "A"], p1: [0.05, 0.7, 0.8, 0.95] },
	{ id: "R", parents: ["S"], p1: [0.1, 0.9] },
];
export const sneezeNet = {
	net: sneeze,
	query: "F",
	names: { F: "flu", A: "allergy", S: "sneezing", R: "report" },
	graph: {
		w: 330,
		h: 236,
		nodes: [
			{ ...node("F", 90, 52, "flu"), bar: "above" },
			{ ...node("A", 240, 52, "allergy"), bar: "above" },
			{ ...node("S", 165, 130, "sneezing"), bar: "right" },
			{ ...node("R", 165, 208, "report"), bar: "right" },
		],
		edges: links("F>S A>S S>R"),
	} as GraphSpec,
	scenarios: [
		{ label: "Nothing observed", evidence: {} },
		{ label: "You sneeze", evidence: { S: 1 } },
		{ label: "… and have an allergy", evidence: { S: 1, A: 1 } },
		{ label: "Allergy only", evidence: { A: 1 } },
		{ label: "Only a report", evidence: { R: 1 } },
		{ label: "Report and allergy", evidence: { R: 1, A: 1 } },
	] as { label: string; evidence: Evidence }[],
};

export const separationGraph: GraphSpec = {
	w: 400,
	h: 240,
	nodes: [
		node("a", 40, 36),
		node("b", 200, 36),
		node("c", 120, 118),
		node("d", 280, 118),
		node("e", 200, 196),
		node("f", 320, 206),
		node("g", 364, 50),
	],
	edges: links("a>c b>c b>d c>e d>e e>f d>g"),
};

export const naiveGraph: GraphSpec = {
	w: 260,
	h: 130,
	nodes: [
		node("C", 130, 26, "C_k"),
		node("x1", 36, 104, "x_1"),
		node("x2", 100, 104, "x_2"),
		node("dots", 160, 102, "…", "dots"),
		node("xL", 224, 104, "x_L"),
	],
	edges: links("C>x1 C>x2 C>xL"),
};

// Two classes with axis-aligned Gaussians: mean and standard deviation per feature.
const classes = [
	{ m: [-1.1, 0.9], s: [0.55, 1] },
	{ m: [1, -0.8], s: [1.1, 0.5] },
] as const;
const density = (k: 0 | 1, x: number, y: number) =>
	gaussianPdf(x, classes[k].m[0], classes[k].s[0]) *
	gaussianPdf(y, classes[k].m[1], classes[k].s[1]);
const mix = (x: number, y: number) =>
	0.5 * (density(0, x, y) + density(1, x, y));
const plane = {
	x: [-3.5, 4] as [number, number],
	y: [-3, 4] as [number, number],
	xLabel: "x₁",
	yLabel: "x₂",
};
const LEVELS = [0.2, 0.1, 0.04, 0.012];
export const naivePanels: RegionPanel[] = [
	{
		...plane,
		title: "p(x | C₁) and p(x | C₂)",
		lines: ([0, 1] as const).flatMap((k) =>
			LEVELS.map((c) => ({
				f: (x: number, y: number) => density(k, x, y) - c,
				tone: k,
				thin: true,
			})),
		),
	},
	{
		...plane,
		title: "p(x), classes unknown",
		lines: LEVELS.map((c) => ({
			f: (x: number, y: number) => mix(x, y) - c / 2,
			thin: true,
		})),
	},
	{
		...plane,
		title: "p(C | x) and the boundary",
		region: (x, y) => {
			const p = (0.5 * density(0, x, y)) / mix(x, y);
			return { k: p > 0.5 ? 0 : 1, strength: Math.abs(2 * p - 1) };
		},
		lines: [
			{
				f: (x, y) => Math.log(density(0, x, y)) - Math.log(density(1, x, y)),
			},
		],
	},
];

export const pictureGraph: GraphSpec = {
	w: 300,
	h: 120,
	nodes: [
		node("class", 50, 22),
		node("position", 150, 22),
		node("scale", 250, 22),
		node("image", 150, 98),
	],
	edges: links("class>image position>image scale>image"),
};

export const blanketGraph: GraphSpec = {
	w: 440,
	h: 250,
	nodes: [
		node("a", 60, 30),
		node("b", 160, 30),
		node("c", 260, 30),
		node("d", 380, 30),
		node("e", 60, 125),
		node("x", 210, 125),
		node("f", 340, 125),
		node("g", 130, 218),
		node("h", 270, 218),
		node("i", 400, 218),
	],
	edges: links("a>e a>b b>x c>x c>d d>f e>g x>g x>h f>h f>i"),
};

// ---- Sequence models ----

export const sequencePanels = [
	{ graph: row("", [], 50), note: "Independent: order is ignored" },
	{
		graph: row("x1>x2 x2>x3 x3>x4", [], 50),
		note: "First-order Markov chain",
	},
	{
		graph: row("x1>x2 x2>x3 x3>x4 x1>x3:20 x2>x4:20", [], 50),
		note: "Second-order Markov chain",
	},
	{
		graph: row(everyEarlier, [], 62),
		note: "Autoregressive: nothing left out",
	},
];

/** A server that is busy (z = 1) or calm, and whether its n-th answer is slow (x = 1). */
export const busy = { start: 0.5, stay: 0.95, slowBusy: 0.8, slowCalm: 0.2 };
const zs = [1, 2, 3, 4];
export const busyNetwork: BinaryNode[] = zs.flatMap((n) => [
	{
		id: `z${n}`,
		parents: n > 1 ? [`z${n - 1}`] : [],
		p1: n > 1 ? [1 - busy.stay, busy.stay] : [busy.start],
	},
	{ id: `x${n}`, parents: [`z${n}`], p1: [busy.slowCalm, busy.slowBusy] },
]);
export const busyNet = {
	net: busyNetwork,
	query: "x4",
	names: Object.fromEntries(
		zs.flatMap((n) => [
			[`z${n}`, `busy ${n}`],
			[`x${n}`, `slow ${n}`],
		]),
	),
	graph: {
		w: 440,
		h: 196,
		nodes: zs.flatMap((n) => [
			{ ...node(`z${n}`, 110 * n - 55, 52, `z_${n}`), bar: "above" as const },
			node(`x${n}`, 110 * n - 55, 130, `x_${n}`),
		]),
		edges: links("z1>z2 z2>z3 z3>z4 z1>x1 z2>x2 z3>x3 z4>x4"),
	},
	scenarios: [
		{ label: "slow, slow, fast", evidence: { x1: 1, x2: 1, x3: 0 } },
		{ label: "fast, slow, fast", evidence: { x1: 0, x2: 1, x3: 0 } },
		{ label: "fast, fast, fast", evidence: { x1: 0, x2: 0, x3: 0 } },
		{
			label: "slow, slow, fast, and z₃ known",
			evidence: { x1: 1, x2: 1, x3: 0, z3: 1 },
		},
		{
			label: "fast, slow, fast, and z₃ known",
			evidence: { x1: 0, x2: 1, x3: 0, z3: 1 },
		},
	] as { label: string; evidence: Evidence }[],
};

// Character models trained on this blog's own text (118 posts, letters and spaces only; every
// tenth post held out): bits per character for Markov order 0 to 7. Counts + 0.01 smoothing.
export const textBits = {
	train: [4.107, 3.399, 2.724, 2.063, 1.697, 1.487, 1.309, 1.14],
	test: [4.099, 3.366, 2.7, 2.093, 1.837, 1.852, 2.024, 2.3],
};
export const textPlot: PlotSpec = {
	x: {
		min: 0,
		max: 7,
		ticks: [0, 1, 2, 3, 4, 5, 6, 7],
		label: "order M: how many letters the model looks back",
		short: "order",
	},
	y: {
		min: 0,
		max: 5,
		ticks: [0, 1, 2, 3, 4, 5],
		label: "bits per character",
	},
	height: 260,
	series: [
		{
			name: "posts it was trained on",
			points: textBits.train.map((b, i) => [i, b]),
			dots: true,
			tone: 1,
		},
		{
			name: "posts it has not seen",
			points: textBits.test.map((b, i) => [i, b]),
			dots: true,
			tone: 2,
		},
	],
	refs: [{ y: Math.log2(27), text: "guessing among 27 symbols" }],
};

// ---- Message passing ----

/** Rain in the night, a wet road in the morning, a late bus. */
export const busChain: BinaryNode[] = [
	{ id: "a", parents: [], p1: [0.3] },
	{ id: "b", parents: ["a"], p1: [0.1, 0.9] },
	{ id: "c", parents: ["b"], p1: [0.2, 0.6] },
];

const n3 = (v: number) => String(Number(v.toFixed(4)));
const tone = (t: string | number, k: Tone) => ({ t, tone: k });
const chainGraph = (
	active: [string, string][],
	observed: string[],
	sub: Record<string, string> = {},
) => ({
	kind: "graph" as const,
	w: 440,
	h: 84,
	nodes: ["a", "b", "c"].map((id, i) => ({
		id,
		x: 60 + 160 * i,
		y: 32,
		t: id,
		sub: sub[id] ?? ["rain", "wet road", "late bus"][i],
		tone: (observed.includes(id) ? "accent" : "") as Tone,
	})),
	edges: [
		["a", "b"],
		["b", "c"],
	].map(([x, y]) => {
		const back = active.some(([p, q]) => p === y && q === x);
		const on = back || active.some(([p, q]) => p === x && q === y);
		return {
			a: back ? y : x,
			b: back ? x : y,
			directed: true,
			tone: (on ? "hot" : "") as Tone,
		};
	}),
});
const message = (m: Message, title: string): GridPanel => ({
	kind: "grid",
	title,
	colHeads: [`${m.to} = 0`, `${m.to} = 1`],
	cells: [m.value.map((v) => tone(n3(v), "hot"))],
	cellW: 64,
});

export function chainFigure(): AlgoFigure {
	const find = (ms: Message[], from: string, to: string) =>
		ms.find((m) => m.from === from && m.to === to) as Message;
	const fwd = sumProduct(busChain, "c").messages;
	const back = sumProduct(busChain, "c", { c: 1 });
	const rows: { k: string; p: number; late: boolean }[] = [];
	enumerate(busChain, (z, p) =>
		rows.push({ k: `${z.a}${z.b}${z.c}`, p, late: z.c === 1 }),
	);
	const tables = (hot: string): GridPanel[] => [
		{
			kind: "grid",
			title: "p(a)",
			colHeads: ["a = 0", "a = 1"],
			cells: [
				[
					tone(0.7, hot === "a" ? "hot" : ""),
					tone(0.3, hot === "a" ? "hot" : ""),
				],
			],
			cellW: 52,
		},
		...(["b", "c"] as const).map((id): GridPanel => {
			const up = id === "b" ? "a" : "b";
			const p = busChain[id === "b" ? 1 : 2].p1;
			return {
				kind: "grid",
				title: `p(${id} | ${up})`,
				colHeads: [`${id} = 0`, `${id} = 1`],
				rowHeads: [`${up} = 0`, `${up} = 1`],
				cells: p.map((q) =>
					[n3(1 - q), n3(q)].map((t) => tone(t, hot === id ? "hot" : "")),
				),
				cellW: 52,
			};
		}),
	];
	const ab = find(fwd, "a", "b");
	const bc = find(fwd, "b", "c");
	const cb = find(back.messages, "c", "b");
	const ba = find(back.messages, "b", "a");
	const late = back.marginal("a");
	return {
		title: "A three-node chain: adding up the easy way",
		steps: [
			{
				label: "The model",
				note: "Rain in the night (a) makes the road wet (b), and a wet road makes the bus late (c). Three small tables define the joint distribution.",
				panels: [chainGraph([], []), ...tables("")],
				row: true,
			},
			{
				label: "Brute force",
				note: "All 8 joint probabilities, each a product of three numbers. The four with c = 1 add up to 0.336, the probability of a late bus.",
				panels: [
					chainGraph([], []),
					{
						kind: "grid",
						title: "p(a, b, c)",
						colHeads: rows.map((r) => r.k),
						cells: [rows.map((r) => tone(n3(r.p), r.late ? "good" : ""))],
						cellW: 52,
					},
				],
			},
			{
				label: "a → b",
				note: `First sum over a. For b = 1: 0.7 · 0.1 + 0.3 · 0.9 = ${n3(ab.value[1])}. The message has two numbers, and a is not needed any more.`,
				panels: [
					chainGraph([["a", "b"]], []),
					...tables("b"),
					message(ab, "message a → b"),
				],
				row: true,
			},
			{
				label: "b → c",
				note: `Then sum over b. For c = 1: 0.66 · 0.2 + 0.34 · 0.6 = ${n3(bc.value[1])}, as with brute force.`,
				panels: [
					chainGraph([["b", "c"]], []),
					message(ab, "message a → b"),
					...tables("c").slice(2),
					message(bc, "message b → c"),
				],
				row: true,
			},
			{
				label: "The bus is late",
				note: "Now c = 1 is observed, and we ask about the rain. Messages run backwards. The message from c to b is the column c = 1 of its table: how well each state of the road explains the delay.",
				panels: [
					chainGraph([["c", "b"]], ["c"]),
					...tables("c").slice(2),
					message(cb, "message c → b"),
				],
				row: true,
			},
			{
				label: "b → a",
				note: `Sum over b again. For a = 1: 0.1 · 0.2 + 0.9 · 0.6 = ${n3(ba.value[1])}. For a = 0: 0.9 · 0.2 + 0.1 · 0.6 = ${n3(ba.value[0])}.`,
				panels: [
					chainGraph([["b", "a"]], ["c"]),
					...tables("b").slice(1, 2),
					message(cb, "message c → b"),
					message(ba, "message b → a"),
				],
				row: true,
			},
			{
				label: "Posterior",
				note: `Multiply the prior by the message: 0.7 · 0.24 = 0.168 and 0.3 · 0.56 = 0.168. Their sum is ${n3(late.sum)}, the probability of a late bus again, and dividing by it gives p(a = 1 | c = 1) = ${n3(late.values[1])}. A late bus raises the chance of rain from 0.3 to 0.5.`,
				panels: [
					chainGraph([], ["c"]),
					{
						kind: "grid",
						title: "rain?",
						colHeads: ["a = 0", "a = 1"],
						rowHeads: [
							"prior p(a)",
							"message b → a",
							"product",
							"p(a | c = 1)",
						],
						cells: [
							[0.7, 0.3],
							ba.value.map(n3),
							[0.7, 0.3].map((p, v) => n3(p * ba.value[v])),
							late.values.map((v) => tone(n3(v), "good")),
						],
						cellW: 64,
					},
				],
				row: true,
			},
		],
	};
}

/** One letter copied by hand: r is the lost original, v a lost copy, u, s and t survive. */
export const manuscript: BinaryNode[] = [
	{ id: "r", parents: [], p1: [0.5] },
	{ id: "u", parents: ["r"], p1: [0.1, 0.9] },
	{ id: "v", parents: ["r"], p1: [0.1, 0.9] },
	{ id: "s", parents: ["v"], p1: [0.1, 0.9] },
	{ id: "t", parents: ["v"], p1: [0.1, 0.9] },
];
export const survivors: Evidence = { u: 1, s: 0, t: 0 };

export function treeFigure(): AlgoFigure {
	const run = sumProduct(manuscript, "r", survivors);
	const at: Record<string, [number, number]> = {
		r: [130, 24],
		u: [34, 118],
		v: [226, 118],
		s: [144, 214],
		t: [308, 214],
	};
	const says = (m: Message) => `(${m.value.map(n3).join(", ")})`;
	const names: Record<string, string> = {
		r: "original",
		v: "lost copy",
		u: "reads 1",
		s: "reads 0",
		t: "reads 0",
	};
	const draw = (
		now: [string, string][],
		done: [string, string][],
		marg = false,
	) => ({
		kind: "graph" as const,
		w: 345,
		h: 250,
		nodes: manuscript.map(({ id }) => ({
			id,
			x: at[id][0],
			y: at[id][1],
			t: id,
			sub: id in survivors ? names[id] : undefined,
			tone: (id in survivors ? "accent" : marg ? "good" : "") as Tone,
		})),
		// The lost nodes are named at their side, where no link runs.
		labels: ["r", "v"].map((id) => ({
			x: at[id][0] + 68,
			y: at[id][1] + 4,
			t: marg ? `p(1) = ${run.marginal(id).values[1].toFixed(3)}` : names[id],
		})),
		edges: manuscript
			.filter((n) => n.parents.length)
			.map((n) => {
				const p = n.parents[0];
				const hit = (l: [string, string][]) =>
					l.find(
						([a, b]) => (a === p && b === n.id) || (a === n.id && b === p),
					);
				const m = hit(now) ?? hit(done);
				const msg =
					m && run.messages.find((k) => k.from === m[0] && k.to === m[1]);
				return {
					a: m ? m[0] : p,
					b: m ? m[1] : n.id,
					directed: !!m,
					t: msg ? says(msg) : undefined,
					tone: (hit(now) ? "hot" : "") as Tone,
				};
			}),
	});
	const r = run.marginal("r");
	const v = run.marginal("v");
	return {
		title: "Messages on a tree: what did the original say?",
		steps: [
			{
				label: "The tree",
				note: "A letter that is either 0 or 1 is copied by hand, and every copy has a 10% chance of a mistake. The original r and one copy v are lost. Three later copies survive: u reads 1, s and t read 0.",
				panels: [draw([], [])],
			},
			{
				label: "Leaves",
				note: "Each surviving copy sends a message: how likely it is that I read this, if my source said 0 or 1? For s, which reads 0, that is (0.9, 0.1). Arrows now show messages, not links of the model.",
				panels: [
					draw(
						[
							["s", "v"],
							["t", "v"],
							["u", "r"],
						],
						[],
					),
				],
			},
			{
				label: "v → r",
				note: "v multiplies what it heard: (0.9 · 0.9, 0.1 · 0.1) = (0.81, 0.01). Then it sums over its own value. For r = 0: 0.9 · 0.81 + 0.1 · 0.01 = 0.73. For r = 1: 0.1 · 0.81 + 0.9 · 0.01 = 0.09.",
				panels: [
					draw(
						[["v", "r"]],
						[
							["s", "v"],
							["t", "v"],
							["u", "r"],
						],
					),
				],
			},
			{
				label: "Answer at r",
				note: `r multiplies its prior and both messages: 0.5 · 0.1 · 0.73 = 0.0365 for 0, and 0.5 · 0.9 · 0.09 = 0.0405 for 1. So p(r = 1) = 0.0405 / 0.077 = ${r.values[1].toFixed(3)}. One direct copy outweighs two copies of a copy.`,
				panels: [
					draw(
						[],
						[
							["v", "r"],
							["u", "r"],
							["s", "v"],
							["t", "v"],
						],
						false,
					),
				],
			},
			{
				label: "Back outwards",
				note: "For the other nodes, r sends messages back. The one to v uses everything r knows except what came from v itself: (0.5 · 0.1, 0.5 · 0.9) = (0.05, 0.45), summed over r.",
				panels: [
					draw(
						[["r", "v"]],
						[
							["u", "r"],
							["s", "v"],
							["t", "v"],
						],
					),
				],
			},
			{
				label: "All marginals",
				note: `v multiplies all three of its messages and finds p(v = 1) = ${v.values[1].toFixed(3)}: the lost copy almost certainly read 0, even though the original probably had a 1. Two messages per link give the marginal of every node.`,
				panels: [
					draw(
						[],
						[
							["r", "v"],
							["u", "r"],
							["s", "v"],
							["t", "v"],
						],
						true,
					),
				],
			},
		],
	};
}

/** Numbers quoted in the text, for the check script. */
export const quoted = {
	flu: (e: Evidence) => posteriors(sneeze, e).p.F,
	slow: (e: Evidence) => posteriors(busyNetwork, e).p.x4,
	tree: () => posteriors(manuscript, survivors).p,
};
