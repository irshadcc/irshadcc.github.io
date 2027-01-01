// Figure data for the Ch. 5 post (`single-layer-classification`), computed at build time from
// classification.ts. Checked against an independent NumPy script.

import type { PlotSpec } from "../charts/dataPlot";
import { gauss, mulberry32, normals } from "../probtheory/probTheory";
import {
	type Data,
	type Gauss2D,
	Phi,
	type TwoClasses,
	bestThreshold,
	fitGlm,
	logJoint,
	logOdds,
	logisticCost,
	probitCost,
	softmax,
} from "./classification";
import type { RegionClass, RegionPanel } from "./regionPlot";
import { mixturePdf, sigmoid } from "./regression";

type XY = [number, number];
const range = (a: number, b: number, n: number) =>
	Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);
const graph = (a: number, b: number, n: number, f: (x: number) => number) =>
	range(a, b, n).map((x) => [x, f(x)] as XY);

// ---- Several classes: pairs of two-class rules, and one K-class discriminant ----

const indexOfMax = (v: number[]) => v.indexOf(Math.max(...v)) as 0 | 1 | 2;

/** One-versus-the-rest: f₁ > 0 claims C₁, f₂ > 0 claims C₂, and neither means C₃. */
export const rest1 = (x: number, y: number) => y - 0.5 * x - 0.5;
export const rest2 = (x: number, y: number) => 0.6 * x + y - 0.4;
/** One-versus-one: positive means the first class of the pair. */
export const pair12 = (x: number, y: number) => y - 0.9 * x + 0.5;
export const pair13 = (x: number, y: number) => y + 0.6 * x - 0.5;
export const pair23 = (x: number, y: number) => x + 0.1 * y + 0.2;

/** Majority vote of the three pairwise rules, or "none" for one vote each. */
export function vote(x: number, y: number): RegionClass {
	const v = [0, 0, 0];
	v[pair12(x, y) > 0 ? 0 : 1]++;
	v[pair13(x, y) > 0 ? 0 : 2]++;
	v[pair23(x, y) > 0 ? 1 : 2]++;
	return Math.max(...v) === 2 ? indexOfMax(v) : "none";
}

/** Three linear functions yₖ(x), each [w₁, w₂, w₀]. */
export const linear3 = [
	[0, 2, 0],
	[2, -1, 0],
	[-2, -1, 0],
];
const scores3 = (x: number, y: number) =>
	linear3.map(([a, b, c]) => a * x + b * y + c);

const square = { x: [-3, 3] as XY, y: [-3, 3] as XY };

export const multiPanels: RegionPanel[] = [
	{
		...square,
		title: "One versus the rest",
		region: (x, y) => {
			const [a, b] = [rest1(x, y) > 0, rest2(x, y) > 0];
			return { k: a && b ? "none" : a ? 0 : b ? 1 : 2 };
		},
		lines: [{ f: rest1 }, { f: rest2 }],
		labels: [
			{ x: -2.3, y: 0.6, text: "C₁" },
			{ x: 2.3, y: 0, text: "C₂" },
			{ x: -0.6, y: -1.8, text: "C₃" },
			{ x: 0.6, y: 2, text: "both claim it" },
		],
	},
	{
		...square,
		title: "One versus one",
		region: (x, y) => ({ k: vote(x, y) }),
		lines: [{ f: pair12 }, { f: pair13 }, { f: pair23 }],
		labels: [
			{ x: 0.9, y: 2, text: "C₁" },
			{ x: 1.6, y: -1.4, text: "C₂" },
			{ x: -1.9, y: -0.6, text: "C₃" },
			{ x: 0.1, y: 0.02, text: "?" },
		],
	},
	{
		...square,
		title: "Largest of three",
		region: (x, y) => ({ k: indexOfMax(scores3(x, y)) }),
		lines: [
			{
				f: (x, y) => {
					const s = scores3(x, y);
					return s[0] - Math.max(s[1], s[2]);
				},
			},
			{
				f: (x, y) => {
					const s = scores3(x, y);
					return s[1] - Math.max(s[0], s[2]);
				},
			},
		],
		segments: [{ from: [1.2, -2], to: [2.4, 0.9] }],
		points: [
			{ x: 1.2, y: -2, k: 1 },
			{ x: 2.4, y: 0.9, k: 1 },
		],
		labels: [
			{ x: 0, y: 1.9, text: "C₁" },
			{ x: 0.85, y: -2.3, text: "A" },
			{ x: 2.4, y: 1.25, text: "B" },
			{ x: -1.6, y: -1.2, text: "C₃" },
			{ x: 2.45, y: -1, text: "C₂" },
		],
	},
];

// ---- Least squares on three classes along a line: the middle class never wins ----

/** Points 0, 1 | 2, 3 | 4, 5; output k is intercept[k] + slope[k]·x. */
export const maskLines: XY[] = [
	[19 / 21, -8 / 35],
	[1 / 3, 0],
	[-5 / 21, 8 / 35],
];

export const maskPlot: PlotSpec = {
	x: { min: -0.5, max: 5.5, ticks: [0, 1, 2, 3, 4, 5], label: "input x" },
	y: { min: -0.4, max: 1.1, ticks: [0, 0.5, 1], label: "output yₖ(x)" },
	series: maskLines.map(([a, b], k) => ({
		name: `y${"₁₂₃"[k]}, class ${k + 1}`,
		points: range(0, 5, 5).map((x) => [x, a + b * x] as XY),
		tone: (k + 1) as 1 | 2 | 3,
		dots: true,
	})),
};

// ---- Decision theory ----

export const screeningModel: TwoClasses = { d: 2.5, prior: 0.3 };

export const rejectPlot: PlotSpec = {
	x: { min: -2, max: 5, ticks: [-2, -1, 0, 1, 2, 3, 4, 5], label: "input x" },
	y: { min: 0, max: 1, ticks: [0, 0.5, 1], label: "posterior" },
	height: 250,
	series: [
		{
			name: "p(C₁ | x), normal",
			points: graph(-2, 5, 140, (x) => sigmoid(-logOdds(screeningModel, x))),
			tone: 1,
		},
		{
			name: "p(C₂ | x), cancer",
			points: graph(-2, 5, 140, (x) => sigmoid(logOdds(screeningModel, x))),
			tone: 2,
		},
		{
			name: "rejected for θ = 0.9",
			points: [
				[0.71, 0.03],
				[2.468, 0.03],
			],
			tone: "muted",
			quiet: true,
			label: { x: 1.589, y: 0.07, text: "reject", anchor: "middle" },
		},
	],
	refs: [{ y: 0.9, text: "θ = 0.9" }, { x: 0.71 }, { x: 2.468 }],
};

/** Class-conditional densities with structure that the posterior does not need (Figure 5.8). */
const bumpy = [
	[0.45, 0.18, 0.055],
	[0.55, 0.48, 0.09],
] as [number, number, number][];
const plain = [[1, 0.72, 0.08]] as [number, number, number][];

export const structurePlot: PlotSpec = {
	x: { min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], label: "input x" },
	y: { min: 0, max: 5.5, ticks: [0, 1, 2, 3, 4, 5], label: "class density" },
	height: 220,
	series: [
		{
			name: "p(x | C₁)",
			points: graph(0, 1, 200, (x) => mixturePdf(bumpy, x)),
			tone: 1,
		},
		{
			name: "p(x | C₂)",
			points: graph(0, 1, 200, (x) => mixturePdf(plain, x)),
			tone: 2,
		},
	],
};

const post1 = (x: number) => {
	const [a, b] = [mixturePdf(bumpy, x), mixturePdf(plain, x)];
	return a / (a + b);
};
/** Where the two posteriors cross, for equal priors. */
export const structureBoundary = (() => {
	let [lo, hi] = [0.48, 0.72];
	for (let i = 0; i < 60; i++) {
		const m = (lo + hi) / 2;
		if (post1(m) > 0.5) lo = m;
		else hi = m;
	}
	return lo;
})();

export const structurePosteriorPlot: PlotSpec = {
	x: { min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1], label: "input x" },
	y: { min: 0, max: 1.05, ticks: [0, 0.5, 1], label: "posterior" },
	height: 220,
	series: [
		{ name: "p(C₁ | x)", points: graph(0, 1, 200, post1), tone: 1 },
		{
			name: "p(C₂ | x)",
			points: graph(0, 1, 200, (x) => 1 - post1(x)),
			tone: 2,
		},
	],
	refs: [{ x: structureBoundary, text: "boundary" }],
};

// ---- Generative classifiers ----

export const lambda = Math.sqrt(Math.PI / 8);

export const sigmoidPlot: PlotSpec = {
	x: { min: -6, max: 6, ticks: [-6, -4, -2, 0, 2, 4, 6], label: "a" },
	y: { min: 0, max: 1, ticks: [0, 0.5, 1] },
	height: 240,
	series: [
		{ name: "logistic sigmoid σ(a)", points: graph(-6, 6, 120, sigmoid) },
		{
			name: "scaled probit Φ(λa), λ² = π/8",
			points: graph(-6, 6, 120, (a) => Phi(lambda * a)),
			dashed: true,
		},
	],
};

const shared: [number, number, number] = [0.7, 0.35, 0.5];
const threeShared: Gauss2D[] = [
	{ mean: [-1.3, 0.3], cov: shared, prior: 1 / 3 },
	{ mean: [1.3, 0.8], cov: shared, prior: 1 / 3 },
	{ mean: [0.3, -1.3], cov: shared, prior: 1 / 3 },
];
const threeMixed: Gauss2D[] = [
	threeShared[0],
	threeShared[1],
	{ mean: [0.3, -1.3], cov: [0.9, -0.25, 0.18], prior: 1 / 3 },
];

function gaussianPanel(title: string, classes: Gauss2D[]): RegionPanel {
	const logs = (x: number, y: number) => classes.map((g) => logJoint(g, x, y));
	return {
		...square,
		title,
		region: (x, y) => {
			const p = softmax(logs(x, y));
			const k = indexOfMax(p);
			return { k, strength: (p[k] - 1 / 3) * 1.5 };
		},
		lines: [
			// Boundaries: the winner changes where one class meets the best of the others.
			...[0, 1].map((k) => ({
				f: (x: number, y: number) => {
					const a = logs(x, y);
					return a[k] - Math.max(...a.filter((_, j) => j !== k));
				},
			})),
			// Density contours one and two standard deviations from each mean.
			...classes.flatMap((g, k) =>
				[1, 2].map((s) => ({
					f: (x: number, y: number) =>
						logJoint(g, x, y) - logJoint(g, ...g.mean) + (s * s) / 2,
					tone: k as 0 | 1 | 2,
					thin: true,
				})),
			),
		],
	};
}

export const gaussianPanels = [
	gaussianPanel("Shared covariance", threeShared),
	gaussianPanel("Green has its own covariance", threeMixed),
];

/** The six-point data set of the maximum likelihood example; w = (7, −3), w₀ = −12 + ln 2. */
export const sixPoints = [
	...[
		[4, 2],
		[6, 4],
		[4, 4],
		[6, 6],
	].map(([x, y]) => ({ x, y, k: 0 as const })),
	...[
		[0, 1],
		[2, 3],
	].map(([x, y]) => ({ x, y, k: 1 as const })),
];
const sixCov: [number, number, number] = [1, 1, 5 / 3];
const sixGauss: Gauss2D[] = [
	{ mean: [5, 4], cov: sixCov, prior: 2 / 3 },
	{ mean: [1, 2], cov: sixCov, prior: 1 / 3 },
];
const sixOdds = (x: number, y: number) => 7 * x - 3 * y - 12 + Math.log(2);

export const sixPointPanels: RegionPanel[] = [
	{
		title: "Fitted Gaussians and p(C₁ | x)",
		x: [-2, 8],
		y: [-1, 8],
		region: (x, y) => {
			const p = sigmoid(sixOdds(x, y));
			return { k: p > 0.5 ? 0 : 1, strength: Math.abs(p - 0.5) * 2 };
		},
		lines: [
			{ f: sixOdds },
			...sixGauss.flatMap((g, k) =>
				[1, 2].map((s) => ({
					f: (x: number, y: number) =>
						logJoint(g, x, y) - logJoint(g, ...g.mean) + (s * s) / 2,
					tone: k as 0 | 1,
					thin: true,
				})),
			),
		],
		points: sixPoints,
		crosses: [
			[5, 4],
			[1, 2],
		],
	},
];

// ---- Fixed basis functions ----

const basisCentres: XY[] = [
	[-1, -1],
	[1, 1],
];
const basisAt = (x: number, y: number) =>
	basisCentres.map(([a, b]) =>
		Math.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 0.8 ** 2)),
	);

export const xorPoints = (() => {
	const z = normals(mulberry32(11));
	return [
		[-1, -1, 0],
		[1, 1, 0],
		[-1, 1, 1],
		[1, -1, 1],
	].flatMap(([a, b, k]) =>
		Array.from({ length: 15 }, () => ({
			x: a + 0.42 * z(),
			y: b + 0.42 * z(),
			k: k as 0 | 1,
		})),
	);
})();

const xorData: Data = {
	phi: xorPoints.map((p) => [1, ...basisAt(p.x, p.y)]),
	t: xorPoints.map((p) => (p.k === 0 ? 1 : 0)),
};
/** Logistic regression in feature space, with a small penalty that keeps the weights finite. */
export const xorFit = fitGlm(xorData, "logistic", 0.01).w;
const xorScore = (f: number[]) =>
	xorFit[0] + xorFit[1] * f[0] + xorFit[2] * f[1];
export const xorMistakes = xorPoints.filter(
	(p) => xorScore(basisAt(p.x, p.y)) > 0 !== (p.k === 0),
).length;
/** The same model on the raw inputs, for comparison. */
export const xorRaw = (() => {
	const w = fitGlm(
		{ phi: xorPoints.map((p) => [1, p.x, p.y]), t: xorData.t },
		"logistic",
	).w;
	return xorPoints.filter(
		(p) => w[0] + w[1] * p.x + w[2] * p.y > 0 !== (p.k === 0),
	).length;
})();

const shade = (a: number) => {
	const p = sigmoid(a);
	return {
		k: (p > 0.5 ? 0 : 1) as RegionClass,
		strength: Math.abs(p - 0.5) * 1.6,
	};
};
export const basisPanels: RegionPanel[] = [
	{
		title: "Input space",
		x: [-2.5, 2.5],
		y: [-2.5, 2.5],
		region: (x, y) => shade(xorScore(basisAt(x, y))),
		lines: [
			{ f: (x, y) => xorScore(basisAt(x, y)) },
			...[0, 1].map((j) => ({
				f: (x: number, y: number) => basisAt(x, y)[j] - Math.exp(-0.5),
				thin: true,
			})),
		],
		points: xorPoints,
		crosses: basisCentres,
	},
	{
		title: "Feature space",
		x: [0, 1],
		y: [0, 1],
		xLabel: "φ₁(x)",
		yLabel: "φ₂(x)",
		region: (x, y) => shade(xorScore([x, y])),
		lines: [{ f: (x, y) => xorScore([x, y]) }],
		points: xorPoints.map((p) => {
			const [x, y] = basisAt(p.x, p.y);
			return { x, y, k: p.k };
		}),
	},
];

// ---- Logistic regression ----

/** The two points of the worked example, (1, t = 0) and (3, t = 1), with a constant feature. */
export const twoPoints: Data = {
	phi: [
		[1, 1],
		[1, 3],
	],
	t: [0, 1],
};

/** Slope w₁ during gradient descent with η = 0.5 and a penalty ½λw₁² on the slope. */
function slopePath(ridge: number): XY[] {
	let [w0, w1] = [0, 0];
	const out: XY[] = [];
	const keep = new Set(range(0, 5, 50).map((e) => Math.round(10 ** e)));
	for (let k = 1; k <= 1e5; k++) {
		const e1 = sigmoid(w0 + w1);
		const e2 = sigmoid(w0 + 3 * w1) - 1;
		w0 -= 0.5 * (e1 + e2);
		w1 -= 0.5 * (e1 + 3 * e2 + ridge * w1);
		if (keep.has(k)) out.push([k, w1]);
	}
	return out;
}

export const separablePlot: PlotSpec = {
	x: {
		min: 1,
		max: 2e5,
		log: true,
		ticks: [1, 10, 100, 1000, 10000, 100000],
		label: "gradient descent step",
	},
	y: { min: 0, max: 11, ticks: [0, 2, 4, 6, 8, 10], label: "slope w₁" },
	height: 250,
	series: [
		{ name: "no penalty", points: slopePath(0), tone: 2 },
		{ name: "penalty λ = 0.1 on w₁", points: slopePath(0.1), tone: 1 },
	],
};

// ---- Probit regression ----

export const thresholdPlot: PlotSpec = {
	x: { min: 0, max: 4, ticks: [0, 1, 2, 3, 4], label: "θ or a" },
	y: { min: 0, max: 1, ticks: [0, 0.2, 0.4, 0.6, 0.8, 1] },
	height: 260,
	series: [
		{
			name: "density p(θ) of the threshold",
			points: graph(
				0,
				4,
				160,
				(t) => 0.45 * gauss(t, 1.2, 0.16) + 0.55 * gauss(t, 2.6, 0.2),
			),
			tone: 1,
		},
		{
			name: "activation f(a) = p(θ < a)",
			points: graph(
				0,
				4,
				160,
				(a) =>
					0.45 * Phi((a - 1.2) / 0.4) + 0.55 * Phi((a - 2.6) / Math.sqrt(0.2)),
			),
			tone: 2,
		},
	],
};

export const costPlot: PlotSpec = {
	x: {
		min: -6,
		max: 4,
		ticks: [-6, -4, -2, 0, 2, 4],
		label: "activation a (positive = correct side)",
		short: "a",
	},
	y: { min: 0, max: 12, ticks: [0, 4, 8, 12], label: "cost of one point" },
	height: 260,
	series: [
		{
			name: "logistic, −ln σ(a)",
			points: graph(-6, 4, 100, logisticCost),
			tone: 1,
		},
		{
			name: "probit, −ln Φ(λa)",
			points: graph(-6, 4, 100, (a) => probitCost(lambda * a)),
			tone: 2,
		},
		{
			name: "least squares, (1 − a)²",
			points: graph(1 - Math.sqrt(12), 4, 100, (a) => (1 - a) ** 2),
			tone: 3,
			dashed: true,
		},
	],
};

export const fewestMistakes = bestThreshold(screeningModel);
