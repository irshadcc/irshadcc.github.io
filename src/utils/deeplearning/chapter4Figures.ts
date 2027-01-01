// Figure data for the Ch. 4 post (`single-layer-regression`), computed at build time from
// regression.ts and, for the bias-variance curves, from probTheory.ts (the same 100 data sets
// that BiasVarianceFits draws). Checked against an independent NumPy script.

import type { PlotSpec } from "../charts/dataPlot";
import { biasVariance, bvGrid, mulberry32 } from "../probtheory/probTheory";
import { type Mixture, lmsPath, mixturePdf } from "./regression";

const range = (a: number, b: number, n: number) =>
	Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);

/** The four points of the worked example, and their least-squares line 1.7 + 1.2x. */
export const fourX = [0, 1, 2, 3];
export const fourT = [2, 3, 3, 6];

const residuals = (w0: number, w1: number) =>
	fourX.map((x, n) => ({
		name: `residual ${n + 1}`,
		points: [
			[x, fourT[n]],
			[x, w0 + w1 * x],
		] as [number, number][],
		tone: "muted" as const,
		quiet: true,
	}));

export const fourPointPlot: PlotSpec = {
	x: { min: -0.3, max: 3.3, ticks: [0, 1, 2, 3], label: "input x" },
	y: { min: 0, max: 7, ticks: [0, 2, 4, 6], label: "target t" },
	series: [
		...residuals(1.7, 1.2),
		{
			name: "least squares, 1.7 + 1.2x",
			points: fourX.map((x) => [x, 1.7 + 1.2 * x]),
			tone: 2,
		},
		{
			name: "ridge with λ = 5, bias not penalized, 2.6 + 0.6x",
			points: fourX.map((x) => [x, 2.6 + 0.6 * x]),
			tone: 3,
			dashed: true,
		},
		{
			name: "data",
			points: fourX.map((x, n) => [x, fourT[n]]),
			line: false,
			dots: true,
			tone: 1,
		},
	],
};

/** Ellipse of weights whose sum-of-squares error exceeds the minimum (0.9) by `extra`. */
function errorContour(extra: number): [number, number][] {
	// E(w) − E_min = ½ dᵀA d with A = ΦᵀΦ = [[4, 6], [6, 14]]; d = L⁻ᵀ c √(2·extra), A = L Lᵀ.
	const r = Math.sqrt(2 * extra);
	const [l11, l21, l22] = [2, 3, Math.sqrt(5)];
	return range(0, 2 * Math.PI, 90).map((a) => {
		const d1 = (r * Math.sin(a)) / l22;
		const d0 = (r * Math.cos(a) - l21 * d1) / l11;
		return [1.7 + d0, 1.2 + d1];
	});
}

export const lmsConstant = lmsPath(fourX, fourT, () => 0.1, 200);
export const lmsDecay = lmsPath(
	fourX,
	fourT,
	(k) => 0.1 / (1 + Math.floor(k / 4) / 10),
	4000,
);

export const lmsPlot: PlotSpec = {
	x: { min: -0.5, max: 3, ticks: [0, 1, 2, 3], label: "bias w₀" },
	y: { min: -0.2, max: 2.2, ticks: [0, 1, 2], label: "slope w₁" },
	height: 340,
	series: [
		...[0.05, 0.3, 1, 2.5].map((e) => ({
			name: `E = min + ${e}`,
			points: errorContour(e),
			tone: "muted" as const,
			quiet: true,
		})),
		{
			name: "η = 0.1, first 40 updates",
			points: lmsConstant.slice(0, 41),
			tone: 2,
		},
		{
			name: "decaying η, after each of 1,000 passes",
			points: lmsDecay.filter((_, k) => k % 4 === 0),
			tone: 3,
		},
		{
			name: "least-squares solution (1.7, 1.2)",
			points: [[1.7, 1.2]],
			line: false,
			dots: true,
			tone: 1,
		},
	],
};

/** |u|^q against u for four values of q, cut off at 2. */
export const minkowskiPlot: PlotSpec = {
	x: { min: -2, max: 2, ticks: [-2, -1, 0, 1, 2], label: "f − t" },
	y: { min: 0, max: 2, ticks: [0, 0.5, 1, 1.5, 2], label: "|f − t|^q" },
	series: [0.3, 1, 2, 10].map((q, i) => {
		const reach = Math.min(2, 2 ** (1 / q));
		return {
			name: `q = ${q}`,
			points: range(-reach, reach, 200).map(
				(u) => [u, Math.abs(u) ** q] as [number, number],
			),
			tone: ([1, 2, 3, "muted"] as const)[i],
		};
	}),
};

/** Conditional density with two modes: p(t | x₀) = 0.65 N(0, 0.5²) + 0.35 N(3, 0.5²). */
export const twoModes: Mixture = [
	[0.65, 0, 0.5],
	[0.35, 3, 0.5],
];
/** [value of f, height of its marker, name] for three losses; the median is solved numerically. */
const bestValues: [number, number, string][] = [
	[0, 0.62, "mode, 0"],
	[0.3682, 0.52, "median, 0.368 (q = 1)"],
	[1.05, 0.3, "mean, 1.05 (q = 2)"],
];

export const twoModesPlot: PlotSpec = {
	x: { min: -2, max: 5, ticks: [-2, -1, 0, 1, 2, 3, 4, 5], label: "target t" },
	y: { min: 0, max: 0.7, ticks: [0, 0.2, 0.4, 0.6], label: "p(t | x₀)" },
	height: 260,
	series: [
		{
			name: "p(t | x₀)",
			points: range(-2, 5, 280).map((t) => [t, mixturePdf(twoModes, t)]),
			tone: 1,
		},
		...bestValues.map(([f, top, name]) => ({
			name,
			points: [
				[f, 0],
				[f, top],
			] as [number, number][],
			tone: 2 as const,
			quiet: true,
			label: { x: f + 0.07, y: top - 0.02 },
		})),
	],
};

/** The regression function f*(x) = 0.5 + 0.8x + 0.5 sin 5x with p(t | x₀) drawn sideways. */
const fStar = (x: number) => 0.5 + 0.8 * x + 0.5 * Math.sin(5 * x);
const X0 = 0.55;
const S0 = 0.22;
export const regressionFunctionPlot: PlotSpec = {
	x: { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], label: "input x" },
	y: { min: 0, max: 2, ticks: [0, 0.5, 1, 1.5, 2], label: "target t" },
	series: [
		{
			name: "regression function f*(x) = E[t | x]",
			points: range(0, 1, 100).map((x) => [x, fStar(x)]),
			tone: 2,
		},
		{
			name: "p(t | x₀), drawn sideways",
			points: range(-3.2, 3.2, 120).map((z) => [
				X0 + 0.2 * Math.exp((-z * z) / 2),
				fStar(X0) + S0 * z,
			]),
			tone: 1,
		},
		{
			name: "f*(x₀)",
			points: [[X0, fStar(X0)]],
			line: false,
			dots: true,
			tone: 2,
			quiet: true,
			label: { x: X0 - 0.02, y: fStar(X0) + 0.13, anchor: "end" },
		},
	],
	refs: [{ x: X0, text: "x₀" }],
};

export interface BvRow {
	lnLambda: number;
	bias2: number;
	variance: number;
	sum: number;
	/** Mean squared error of the 100 fits on 1,000 fresh noisy points. */
	test: number;
}

/** The 100 fits of BiasVarianceFits scored on one test set of 1,000 points, per ln λ. */
export const bvRows: BvRow[] = range(-3, 3, 24).map((lnLambda) => {
	const r = biasVariance(lnLambda, { keep: 100 });
	const rng = mulberry32(11);
	let total = 0;
	for (let i = 0; i < 1000; i++) {
		const g = Math.floor(rng() * bvGrid.length);
		const z =
			Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
		const t = Math.sin(2 * Math.PI * bvGrid[g]) + 0.3 * z;
		for (const f of r.fits) total += (f[g] - t) ** 2;
	}
	return {
		lnLambda,
		bias2: r.bias2,
		variance: r.variance,
		sum: r.bias2 + r.variance,
		test: total / (1000 * r.fits.length),
	};
});

const bvSeries = (key: "bias2" | "variance" | "sum" | "test") =>
	bvRows.map((r) => [r.lnLambda, r[key]] as [number, number]);

export const bvPlot: PlotSpec = {
	x: { min: -3, max: 3, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "ln λ" },
	y: { min: 0, max: 0.2, ticks: [0, 0.05, 0.1, 0.15, 0.2] },
	series: [
		{ name: "(bias)²", points: bvSeries("bias2"), tone: 1 },
		{ name: "variance", points: bvSeries("variance"), tone: 2 },
		{ name: "(bias)² + variance", points: bvSeries("sum"), tone: 3 },
		{
			name: "test error",
			points: bvSeries("test"),
			tone: "muted",
			dashed: true,
		},
	],
};
