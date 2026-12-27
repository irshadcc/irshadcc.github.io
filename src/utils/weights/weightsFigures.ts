// Figures of the post on what weights know (src/content/posts/how-weights-know-things.mdx):
// four small worked examples for AlgoSteps, computed here, and the charts of the experiments
// for DataPlot, DataBars and HeatTable. The measurements are in weightsFigures.json, written by a
// script from the recorded results of the experiments; do not edit the JSON by hand.
import type {
	AlgoFigure,
	Cell,
	GridPanel,
	PlotPanel,
	Tone,
} from "../algorithms/algoScene";
import type { DataSeries, PlotSpec } from "../charts/dataPlot";
import data from "./weightsFigures.json";

type Pairs = [number, number][];
const pairs = (rows: number[][]) => rows as Pairs;
const percent = (v: number) => `${Math.round(v * 100)}%`;

// ---------------------------------------------------------------- worked examples

type Vec = number[];
type Mat = number[][];
/** Two decimals at most, no trailing zeros, no −0. */
const f = (v: number) =>
	String(Math.round(v * 100) / 100 || 0).replace("-", "−");
export const outer = (a: Vec, b: Vec): Mat => a.map((x) => b.map((y) => x * y));
export const add = (A: Mat, B: Mat): Mat =>
	A.map((row, i) => row.map((v, j) => v + B[i][j]));
export const times = (A: Mat, x: Vec): Vec =>
	A.map((row) => row.reduce((s, v, j) => s + v * x[j], 0));
export const dot = (a: Vec, b: Vec) => a.reduce((s, v, i) => s + v * b[i], 0);

const panel = (
	title: string,
	M: Mat,
	tone: (i: number, j: number) => Tone = () => "",
	more: Partial<GridPanel> = {},
): GridPanel => ({
	kind: "grid",
	title,
	cellW: 46,
	cells: M.map((row, i) =>
		row.map((v, j): Cell => ({ t: f(v), tone: tone(i, j) })),
	),
	...more,
});
const column = (title: string, x: Vec, tone: (i: number) => Tone = () => "") =>
	panel(
		title,
		x.map((v) => [v]),
		(i) => tone(i),
	);

/** The two facts of the worked examples: questions K, answers V, both of length 1. */
export const K: Mat = [
	[1, 0],
	[0.6, 0.8],
];
export const V: Mat = [
	[0, 1],
	[1, 0],
];
export const W2 = add(outer(V[0], K[0]), outer(V[1], K[1]));

/** Two facts stored in four weights, then read back. */
export function tinyMemoryFigure(): AlgoFigure {
	const facts = ["fact 1", "fact 2"];
	const first = outer(V[0], K[0]);
	const second = outer(V[1], K[1]);
	const read = (j: number) => {
		const y = times(W2, K[j]);
		const s = V.map((v) => dot(v, y));
		return {
			label: `ask ${j + 1}`,
			note: `Asked with question ${j + 1}, the matrix returns (${y.map(f).join(", ")}). Compared with each answer, that scores ${f(s[j])} for answer ${j + 1} and ${f(s[1 - j])} for answer ${2 - j}. The right answer comes back whole. The other one adds ${f(dot(K[0], K[1]))} of itself, because the two questions overlap by ${f(dot(K[0], K[1]))}. The right answer still wins.`,
			row: true,
			panels: [
				panel("weights W", W2),
				column(`question ${j + 1}`, K[j], () => "accent"),
				column("output", y),
				panel(
					"score of each answer",
					[s],
					(_, k): Tone => (k === j ? "good" : "dim"),
					{ colHeads: ["answer 1", "answer 2"], cellW: 66 },
				),
			],
		};
	};
	return {
		title: "Two facts in four weights",
		steps: [
			{
				label: "two facts",
				note: `Each fact is a question and an answer, both vectors of length 1. The two questions are not perpendicular: 1 · 0.6 + 0 · 0.8 = ${f(dot(K[0], K[1]))}, so they overlap.`,
				row: true,
				panels: [
					panel("questions", K, () => "accent", { rowHeads: facts }),
					panel("answers", V, () => "", { rowHeads: facts }),
				],
			},
			{
				label: "write 1",
				note: "The weights start at zero. Fact 1 adds its answer times its question: the cell in row i and column j is number i of the answer times number j of the question.",
				row: true,
				panels: [
					column("answer 1", V[0]),
					panel("question 1", [K[0]], () => "accent"),
					panel("answer × question", first, (i, j) =>
						first[i][j] ? "hot" : "",
					),
					panel("weights W", first),
				],
			},
			{
				label: "write 2",
				note: "Fact 2 is added on top. The four weights now hold both facts at once, and no fact is stored separately.",
				row: true,
				panels: [
					column("answer 2", V[1]),
					panel("question 2", [K[1]], () => "accent"),
					panel("answer × question", second, (i, j) =>
						second[i][j] ? "hot" : "",
					),
					panel("weights W", W2),
				],
			},
			read(0),
			read(1),
		],
	};
}

type Point = [number, number];
const unit = (degrees: number): Point => [
	Math.cos((degrees * Math.PI) / 180),
	Math.sin((degrees * Math.PI) / 180),
];
/** Three answers in the plane, 120 degrees apart. Answer 1 wins between 30 and 150 degrees. */
export const ANSWERS = [unit(90), unit(210), unit(330)];
const EDGES = [unit(30), unit(150)];
/** The nearest point of answer 1's cone. */
export function nearestInCone(g: Point): Point {
	const s = ANSWERS.map((u) => dot(u, g));
	if (s[0] >= s[1] && s[0] >= s[2]) return g;
	const onEdge = EDGES.map((e): Point => {
		const along = Math.max(0, dot(e, g));
		return [e[0] * along, e[1] * along];
	});
	const far = onEdge.map((q) => Math.hypot(g[0] - q[0], g[1] - q[1]));
	return onEdge[far[0] <= far[1] ? 0 : 1];
}
/** The average squared distance from a random normal point to that cone. */
export const CONE_D = 5 / 6;

/** What a cone is, and what D measures, with three answers in two dimensions. */
export function tinyConeFigure(): AlgoFigure {
	const y: Point = [0.5, 1];
	const scores = ANSWERS.map((u) => dot(u, y));
	const gs: Point[] = [
		[0.4, 1.3],
		[1.4, 0.1],
		[-1.2, -0.4],
		[0.3, -1.1],
	];
	const sq = gs.map((g) => {
		const q = nearestInCone(g);
		return (g[0] - q[0]) ** 2 + (g[1] - q[1]) ** 2;
	});
	const reach = 2.4;
	const wedge: Point[] = [
		[0, 0],
		[reach, reach * Math.tan(Math.PI / 6)],
		[reach, 1.8],
		[-reach, 1.8],
		[-reach, reach * Math.tan(Math.PI / 6)],
	];
	const plot = (more: Partial<PlotPanel>): PlotPanel => ({
		kind: "plot",
		plane: true,
		x: [-reach, reach],
		y: [-1.4, 1.8],
		w: 340,
		...more,
	});
	const arrows = ANSWERS.map((u) => ({
		pts: [[0, 0], u] as Point[],
		tone: "accent" as Tone,
		thick: true,
	}));
	const tips = ANSWERS.map(([x, y]) => ({ x, y, tone: "accent" as Tone }));
	return {
		title: "The region where answer 1 wins is a cone",
		steps: [
			{
				label: "three answers",
				note: `Three possible answers, drawn as arrows of length 1. The output y = (${y.map(f).join(", ")}) scores ${f(scores[0])} for answer 1, ${f(scores[1])} for answer 2 and ${f(scores[2])} for answer 3, so it is read as answer 1.`,
				panels: [
					plot({
						series: arrows,
						points: [
							...tips.map((p, i) => ({
								...p,
								t: `answer ${i + 1}`,
								left: i < 2,
							})),
							{ x: y[0], y: y[1], t: "y", tone: "hot" },
						],
					}),
				],
			},
			{
				label: "the cone",
				note: "Answer 1 wins in the whole shaded region. An output 1.5 times as long gets 1.5 times the scores and the same winner. So the region goes on for ever, and only the picture ends. Such a region is called a cone.",
				panels: [
					plot({
						series: [{ pts: wedge, tone: "good", fill: true }, ...arrows],
						points: [
							...tips,
							{ x: y[0], y: y[1], t: "y", tone: "hot" },
							{ x: 1.5 * y[0], y: 1.5 * y[1], t: "1.5 y", tone: "hot" },
						],
					}),
				],
			},
			{
				label: "distance",
				note: `Four points and their squared distances to the cone: ${sq.map(f).join(", ")}. A point inside counts 0. The average over all random points is D = ${f(CONE_D)}. So in this plane of 2 dimensions, the cone acts like a space of 2 − ${f(CONE_D)} = ${f(2 - CONE_D)} dimensions.`,
				panels: [
					plot({
						series: [
							{ pts: wedge, tone: "good", fill: true },
							...gs.map((g) => ({
								pts: [g, nearestInCone(g)],
								tone: "hot" as Tone,
								dashed: true,
							})),
						],
						points: gs.map((g, i) => ({
							x: g[0],
							y: g[1],
							t: f(sq[i]),
							tone: (sq[i] ? "hot" : "good") as Tone,
							left: g[0] < 0,
						})),
					}),
				],
			},
		],
	};
}

/** The rank-one change that sends question 1 to answer 2, with and without the correction. */
export function tinyEdit() {
	const wanted = V[1];
	const r = wanted.map((v, i) => v - times(W2, K[0])[i]);
	// C = average of k kᵀ over the two questions, and its inverse times question 1.
	const C = add(outer(K[0], K[0]), outer(K[1], K[1])).map((row) =>
		row.map((v) => v / 2),
	);
	const det = C[0][0] * C[1][1] - C[0][1] * C[1][0];
	const Ck = [
		(C[1][1] * K[0][0] - C[0][1] * K[0][1]) / det,
		(C[0][0] * K[0][1] - C[1][0] * K[0][0]) / det,
	];
	const u = Ck.map((v) => v / dot(K[0], Ck));
	const plain = outer(r, K[0]);
	const corrected = outer(r, u);
	return { wanted, r, C, Ck, u, plain, corrected };
}

export function tinyEditFigure(): AlgoFigure {
	const { r, u, plain, corrected } = tinyEdit();
	const before = K.map((k) => times(W2, k));
	const result = (label: string, D: Mat, note: string) => {
		const W = add(W2, D);
		const after = K.map((k) => times(W, k));
		const kept = after[1].every((v, i) => Math.abs(v - before[1][i]) < 1e-9);
		return {
			label,
			note,
			row: true,
			panels: [
				panel("change D", D, () => "hot"),
				panel("new weights", W),
				panel(
					"output for each question",
					after,
					(i) => (i === 0 || kept ? "good" : "bad"),
					{
						rowHeads: ["question 1", "question 2"],
					},
				),
			],
		};
	};
	return {
		title: "Rewriting one fact with one outer product",
		steps: [
			{
				label: "before",
				note: `The weights of the last example. Question 1 now returns (${before[0].map(f).join(", ")}) and should return answer 2, which is (1, 0). The difference is r = (${r.map(f).join(", ")}).`,
				row: true,
				panels: [
					panel("weights W", W2),
					panel("output for each question", before, () => "", {
						rowHeads: ["question 1", "question 2"],
					}),
				],
			},
			result(
				"plain write",
				plain,
				`Add r times question 1. Question 1 now gives (1, 0), as wanted. But question 2 overlaps question 1 by 0.6, so its output moves by 0.6 r = (${r.map((v) => f(0.6 * v)).join(", ")}). An output that nobody wanted to change has changed.`,
			),
			result(
				"corrected write",
				corrected,
				`Add r times (${u.map(f).join(", ")}) instead. This vector still overlaps question 1 by exactly 1, but question 2 by 0.6 − 0.75 · 0.8 = 0. Question 1 gives (1, 0), and question 2 keeps its output.`,
			),
		],
	};
}

const ROW = [1, 2, 3, 5];
const COL = [2, 3, 4, 1];
/** A 4 × 4 table with one hidden factor per row and per column. */
export const TABLE = outer(ROW, COL);

/** Filling a table that has a rule, and one that has none. */
export function tinyTableFigure(): AlgoFigure {
	const heads = [1, 2, 3, 4];
	const grid = (cell: (i: number, j: number) => Cell): GridPanel => ({
		kind: "grid",
		colHeads: heads.map((j) => `col ${j}`),
		rowHeads: heads.map((i) => `row ${i}`),
		cellW: 46,
		cells: TABLE.map((row, i) => row.map((_, j) => cell(i, j))),
	});
	const shown = (i: number, j: number) => i === 0 || j === 0;
	const val = (i: number, j: number, tone: Tone = ""): Cell => ({
		t: f(TABLE[i][j]),
		tone,
	});
	const open: Cell = { t: "?", tone: "dim" };
	return {
		title: "Seven cells decide the other nine, if the table has a rule",
		steps: [
			{
				label: "7 of 16 shown",
				note: "The rule: every cell is a hidden number of its row times a hidden number of its column. We see the first row and the first column, but not the hidden numbers.",
				panels: [grid((i, j) => (shown(i, j) ? val(i, j) : open))],
			},
			{
				label: "fill one",
				note: `Row 2 is ${f(TABLE[1][0])} where row 1 is ${f(TABLE[0][0])}, so it is ${f(TABLE[1][0] / TABLE[0][0])} times row 1 everywhere. The cell in row 2, column 2 must be ${f(TABLE[1][0])} · ${f(TABLE[0][1])} / ${f(TABLE[0][0])} = ${f((TABLE[1][0] * TABLE[0][1]) / TABLE[0][0])}.`,
				panels: [
					grid((i, j) => {
						if (i === 1 && j === 1) return val(i, j, "good");
						if (!shown(i, j)) return open;
						return val(i, j, i + j <= 1 ? "hot" : "");
					}),
				],
			},
			{
				label: "fill all",
				note: "The same step fills every other cell. Nine cells nobody showed us are now known, and they could not have been anything else.",
				panels: [grid((i, j) => val(i, j, shown(i, j) ? "" : "good"))],
			},
			{
				label: "no rule",
				note: "Now take away the rule and let every cell be drawn on its own. The same seven cells then say nothing about the other nine, and no method can do better than guess.",
				panels: [
					grid((i, j) => (shown(i, j) ? val(i, j) : { t: "?", tone: "bad" })),
				],
			},
		],
	};
}

// ---------------------------------------------------------------- memory

export const capacityPlot: PlotSpec = {
	x: {
		min: 700,
		max: 100000,
		log: true,
		ticks: [1024, 4096, 16384, 65536],
		label: "weights in the matrix",
		short: "Weights",
	},
	y: {
		min: 50,
		max: 9000,
		log: true,
		ticks: [100, 1000],
		label: "facts stored",
	},
	series: [
		{
			name: "exact theory",
			points: data.capacity.map((c) => [c.weights, c.theory]),
			tone: "muted",
		},
		{
			name: "measured",
			points: data.capacity.map((c) => [c.weights, c.measured]),
			line: false,
			dots: true,
		},
	],
};

export const trainingPlot: PlotSpec = {
	x: {
		min: 0.4,
		max: 2,
		ticks: [0.4, 0.8, 1.2, 1.6, 2],
		format: "times",
		label: "facts stored ÷ predicted limit d²/D",
		short: "Facts ÷ limit",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.25, 0.5, 0.75, 1],
		format: "percent",
		label: "facts recalled",
	},
	series: [
		...data.trained.map(
			(t): DataSeries => ({
				name: `trained, ${t.d} × ${t.d}`,
				points: pairs(t.trained),
				dots: true,
			}),
		),
		{
			name: "one pass, 48 × 48",
			points: pairs(data.trained[2].onePass),
			tone: "muted",
			dots: true,
			label: { x: 0.43, y: 0.29, text: "one pass" },
		},
	],
	refs: [{ x: 1, text: "predicted limit" }],
};

export const tracePlot: PlotSpec = {
	x: {
		min: 0,
		max: 47,
		ticks: [0, 8, 16, 24, 32, 40, 47],
		label: "layer of GPT-2 XL",
		short: "Layer",
	},
	y: {
		min: -0.02,
		max: 0.35,
		ticks: [0, 0.1, 0.2, 0.3],
		label: "probability restored",
	},
	series: [
		{
			name: "MLPs at the subject",
			points: pairs(data.trace.mlp),
			dots: true,
			label: { x: 16, y: 0.31, text: "looked up", anchor: "middle" },
		},
		{
			name: "attention at the last word",
			points: pairs(data.trace.attention),
			dots: true,
			label: { x: 30, y: 0.3, text: "carried over", anchor: "middle" },
		},
	],
};

export const editBars = data.edits.map((e) => ({
	name: e.name,
	rows: [
		{ label: "overlap corrected", value: e.corrected },
		{ label: "plain write", value: e.plain, tone: 2 as const },
	],
}));

// ---------------------------------------------------------------- new knowledge

export const completionPlot: PlotSpec = {
	x: {
		min: 0,
		max: 0.8,
		ticks: [0, 0.2, 0.4, 0.6, 0.8],
		format: "percent",
		label: "share of the table shown",
		short: "Shown",
	},
	y: {
		min: -0.4,
		max: 1.15,
		ticks: [0, 0.5, 1],
		label: "quality of unseen cells (R²)",
	},
	series: data.completion.map(
		(c): DataSeries => ({
			name: c.factors ? `${c.factors} hidden factors` : "random table",
			points: pairs(c.unseen),
			tone: c.factors ? undefined : "muted",
		}),
	),
	refs: data.completion
		.filter((c) => c.threshold)
		.map((c) => ({ x: c.threshold ?? 0, text: String(c.factors) })),
};

export const grokPlot: PlotSpec = {
	x: {
		min: 10,
		max: 7000,
		log: true,
		ticks: [10, 100, 1000, 7000],
		label: "training step",
		short: "Step",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.5, 1],
		format: "percent",
		label: "answered correctly",
	},
	series: [
		{
			name: "sums it was shown",
			points: pairs(data.clock.shown),
			tone: "muted",
			label: { x: 30, y: 0.5, text: "shown" },
		},
		{
			name: "sums it was never shown",
			points: pairs(data.clock.unseen),
			label: { x: 460, y: 0.45, text: "never shown" },
		},
	],
};

const wave = (t: number) =>
	data.neuron.amp *
	Math.cos((2 * Math.PI * data.neuron.k * t) / 59 + data.neuron.phase);
export const neuronPlot: PlotSpec = {
	x: {
		min: 0,
		max: 58,
		ticks: [0, 10, 20, 30, 40, 50, 58],
		label: "symbol a",
		short: "Symbol",
	},
	y: { min: -0.55, max: 0.55, ticks: [-0.5, 0, 0.5], label: "weight A(a, m)" },
	series: [
		{
			name: "one cosine",
			points: Array.from({ length: 233 }, (_, i) => [i / 4, wave(i / 4)]),
			quiet: true,
		},
		{
			name: "before training",
			points: data.neuron.before.map((v, i) => [i, v]),
			tone: "muted",
			line: false,
			dots: true,
		},
		{
			name: "after training",
			points: data.neuron.after.map((v, i) => [i, v]),
			tone: 1,
			line: false,
			dots: true,
		},
	],
	height: 240,
};

export const phasePlot: PlotSpec = {
	x: {
		min: -3.3,
		max: 3.3,
		ticks: [-3, -2, -1, 0, 1, 2, 3],
		label: "x + y, the two input phases added",
	},
	y: {
		min: -3.3,
		max: 3.3,
		ticks: [-3, -2, -1, 0, 1, 2, 3],
		label: "z, the output phase",
	},
	series: [
		{
			name: "z = x + y",
			points: [
				[-Math.PI, -Math.PI],
				[Math.PI, Math.PI],
			],
			tone: "muted",
			quiet: true,
		},
		{
			name: "one neuron",
			points: pairs(data.phases),
			tone: 1,
			line: false,
			dots: true,
		},
	],
	height: 320,
};

export const pricePlot: PlotSpec = {
	x: {
		min: 0,
		max: 3400,
		ticks: [0, 700, 1500, 2500, 3400],
		label: "facts to fit",
		short: "Facts",
	},
	y: {
		min: 0,
		max: 2300,
		ticks: [0, 1000, 2000],
		label: "price in weight size",
	},
	series: [
		{
			name: "random answers: only a table fits",
			points: pairs(data.price.table),
			tone: "muted",
			dots: true,
			label: { x: 1900, y: 1620, text: "a table", anchor: "end" },
		},
		{
			name: "true sums: the rule fits too",
			points: pairs(data.price.rule),
			dots: true,
			label: { x: 2700, y: 600, text: "the rule", anchor: "middle" },
		},
	],
};

export const priceUnseenPlot: PlotSpec = {
	x: {
		min: 0,
		max: 3400,
		ticks: [0, 700, 1500, 2500, 3400],
		label: "facts to fit",
		short: "Facts",
	},
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.5, 1],
		format: "percent",
		label: "unseen correct",
	},
	series: [
		{
			name: "unseen sums answered correctly",
			points: pairs(data.price.unseen),
			dots: true,
		},
	],
	height: 190,
};

// ---------------------------------------------------------------- reasoning

export const transplantBars = [
	{ name: "First fact isolated", rows: transplantRows(0) },
	{ name: "Second fact isolated", rows: transplantRows(2) },
];
function transplantRows(i: number) {
	return [
		{ label: "as trained", value: data.transplant[i], tone: "muted" as const },
		{ label: "after the transplant", value: data.transplant[i + 1] },
	];
}

const repairRows = (rows: typeof data.repair.first) =>
	rows.map((q, i) => ({
		label: q.put,
		note: `match ${q.match.toFixed(2)}`,
		value: q.right,
		tone: i < 3 ? ("muted" as const) : (1 as const),
	}));
export const repairBars = [
	{ name: "First fact isolated", rows: repairRows(data.repair.first) },
	{ name: "Second fact isolated", rows: repairRows(data.repair.second) },
];

const LEAST = 10;
export const releasedHead = [
	"Model",
	"city → country → a fact about it",
	"country → capital → first letter",
	"city → country → first letter",
	"person → birth year → last digit",
	"all of them, in steps",
];
export const releasedRows = [
	...data.released.map((m) => ({
		name: m.name,
		note: `${m.params} billion weights, ${m.year}`,
		cells: [
			...m.kinds.map((k) =>
				k.n < LEAST
					? { v: null, title: `only ${k.n} questions with both facts known` }
					: {
							v: k.once,
							title: `${k.n} questions; in steps ${percent(k.steps)}; by guessing ${percent(k.guess)}`,
						},
			),
			{ v: m.steps },
		],
	})),
	{
		name: "Guessing",
		quiet: true,
		cells: [...data.guess.map((v) => ({ v })), { v: null }],
	},
];

type Inside = typeof data.inside.small;
const insidePlot = (d: Inside, ticks: number[]): PlotSpec => ({
	x: { min: 1, max: d.capital.length, ticks, label: "layer", short: "Layer" },
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.5, 1],
		format: "percent",
		label: "share of 40 questions",
	},
	series: [
		{ name: "the country (Japan)", points: pairs(d.country), tone: "muted" },
		{
			name: "the capital (Tokyo)",
			points: pairs(d.capital),
			tone: 1,
			dots: true,
		},
		{ name: "the right letter (T)", points: pairs(d.letter), tone: 2 },
		{
			name: "the capital, when not asked for it",
			points: pairs(d.notAsked),
			tone: 3,
			dashed: true,
		},
	],
	height: 240,
});
export const insideSmall = insidePlot(
	data.inside.small,
	[2, 4, 6, 8, 10, 12, 14, 16],
);
export const insideLarge = insidePlot(
	data.inside.large,
	[4, 8, 12, 16, 20, 24, 28],
);

const all = data.moves[3];
export const moveBars = [
	{
		rows: [
			{
				label: "true facts, before any edit",
				value: all.before,
				tone: "muted" as const,
			},
			{ label: "city rewritten in the weights", value: all.edited },
			{
				label: "new city stated in the prompt",
				value: all.told,
				tone: 2 as const,
			},
		],
	},
];
