// Figure data of the Ch. 15 post (discrete latent variables). The one-dimensional figures are
// computed here; the digit templates were recorded from a Python run (see the post).
import type { AlgoFigure, AlgoStep, PlotPanel } from "../algorithms/algoScene";
import type { PlotSpec } from "../charts/dataPlot";
import { normalPdf } from "../latent/em";
import type { GraphSpec } from "./graphDraw";

// ---- The model as a graph ----

export const mixtureGraph: GraphSpec = {
	w: 300,
	h: 180,
	nodes: [
		{ id: "pi", label: "π", x: 30, y: 46, kind: "param" },
		{ id: "z", label: "z_n", x: 130, y: 46 },
		{ id: "x", label: "x_n", x: 130, y: 122, kind: "observed" },
		{ id: "mu", label: "μ", x: 245, y: 100, kind: "param" },
		{ id: "S", label: "Σ", x: 245, y: 145, kind: "param" },
	],
	edges: [
		{ from: "pi", to: "z" },
		{ from: "z", to: "x" },
		{ from: "mu", to: "x" },
		{ from: "S", to: "x" },
	],
	plates: [{ x: 90, y: 14, w: 82, h: 154, label: "N" }],
};

// ---- Worked example: four points, two Gaussians ----

export const fourPoints = [1, 2, 3, 6];
export const fourStart = {
	pi: [0.5, 0.5] as [number, number],
	mu: [1, 4] as [number, number],
	var: [3, 3] as [number, number],
};

const range = (a: number, b: number, n: number) =>
	Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);

// ---- From soft to hard assignments ----

const share = (x: number, v: number) => 1 / (1 + Math.exp((-4 * (x - 2)) / v));
export const softPlot: PlotSpec = {
	x: { min: -1, max: 5, ticks: [-1, 0, 1, 2, 3, 4, 5], label: "x", short: "x" },
	y: {
		min: 0,
		max: 1,
		ticks: [0, 0.5, 1],
		label: "responsibility of cluster 2",
	},
	series: [
		...[8, 2, 0.4].map((v, i) => ({
			name: `variance ${v}`,
			tone: (i + 1) as 1 | 2 | 3,
			points: range(-1, 5, 60).map(
				(x) => [Math.round(x * 10) / 10, share(x, v)] as [number, number],
			),
		})),
		{
			name: "K-means",
			tone: "muted",
			dashed: true,
			points: [
				[-1, 0],
				[2, 0],
				[2, 1],
				[5, 1],
			],
			quiet: true,
			label: { x: 1.95, y: 0.9, text: "K-means", anchor: "end" },
		},
	],
};

// ---- A likelihood without a ceiling ----

const loglik = (pi: number, m: [number, number], v: [number, number]) =>
	fourPoints.reduce(
		(s, x) =>
			s +
			Math.log(
				(1 - pi) * normalPdf(x, m[0], v[0]) + pi * normalPdf(x, m[1], v[1]),
			),
		0,
	);
const sigmas = range(0, 6, 48).map((e) => 10 ** -e);
export const collapsePlot: PlotSpec = {
	x: {
		min: 1e-6,
		max: 1,
		log: true,
		ticks: [1e-6, 1e-4, 1e-2, 1],
		label: "standard deviation of the Gaussian on x = 6",
		short: "standard deviation",
	},
	y: {
		min: -40,
		max: 10,
		ticks: [-40, -30, -20, -10, 0, 10],
		label: "log likelihood",
	},
	series: [
		{
			name: "mixture of two",
			points: sigmas.map((s) => [s, loglik(0.25, [2, 6], [2 / 3, s * s])]),
		},
		{
			name: "one Gaussian alone",
			tone: 2,
			points: range(0, 1, 40)
				.map((e): [number, number] => {
					const s = 10 ** -e;
					return [s, loglik(1, [0, 6], [1, s * s])];
				})
				.filter((p) => p[1] > -40),
		},
	],
};

// ---- Climbing with a lower bound ----

/** Only mu2 is unknown; everything else stays at the start of the worked example. */
const LL = (m: number) => loglik(0.5, [1, m], [3, 3]);
export function bound(old: number) {
	const r = fourPoints.map((x) => {
		const a = normalPdf(x, 1, 3);
		const b = normalPdf(x, old, 3);
		return b / (a + b);
	});
	const value = (m: number) =>
		fourPoints.reduce((s, x, n) => {
			const one = Math.log((0.5 * normalPdf(x, 1, 3)) / (1 - r[n]));
			const two = Math.log((0.5 * normalPdf(x, m, 3)) / r[n]);
			return s + (1 - r[n]) * one + r[n] * two;
		}, 0);
	const N2 = r.reduce((s, v) => s + v, 0);
	const best = r.reduce((s, v, n) => s + v * fourPoints[n], 0) / N2;
	return { r, value, best };
}

export const CLIMB_START = 10;
export function climbFigure(): AlgoFigure {
	const xs = range(2, 11, 180);
	const clip = (pts: [number, number][]) => pts.filter((p) => p[1] >= -13);
	const truth = xs.map((m): [number, number] => [m, LL(m)]);
	const panel = (
		b: ((m: number) => number) | null,
		points: PlotPanel["points"],
	): PlotPanel => ({
		kind: "plot",
		x: [2, 11],
		y: [-13, -7.5],
		h: 270,
		xTicks: [2, 4, 6, 8, 10],
		yTicks: [-13, -12, -11, -10, -9, -8],
		xLabel: "µ₂",
		yLabel: "log likelihood",
		series: [
			{ pts: truth, thick: true },
			...(b
				? [
						{
							pts: clip(xs.map((m): [number, number] => [m, b(m)])),
							tone: "hot" as const,
							dashed: true,
						},
					]
				: []),
		],
		points,
	});
	const steps: AlgoStep[] = [];
	let m = CLIMB_START;
	const f = (v: number) => v.toFixed(2).replace("-", "−");
	steps.push({
		label: "Start",
		note: `The solid curve is the log likelihood for every value of µ₂. We cannot see it as a whole; we only stand at µ₂ = ${m}, at height ${f(LL(m))}.`,
		panels: [panel(null, [{ x: m, y: LL(m), t: "here", tone: "accent" }])],
	});
	for (let i = 1; i <= 3; i++) {
		const b = bound(m);
		const here = { x: m, y: LL(m), tone: "accent" as const };
		steps.push({
			label: `E ${i}`,
			note: `E step: compute the responsibilities at µ₂ = ${f(m)}. They give the dashed bound. It never rises above the curve, and it touches the curve where we stand.`,
			panels: [panel(b.value, [here])],
		});
		steps.push({
			label: `M ${i}`,
			note: `M step: go to the top of the bound, at µ₂ = ${f(b.best)}. The bound there is ${f(b.value(b.best))}, and the curve is even higher: ${f(LL(b.best))}.`,
			panels: [
				panel(b.value, [
					here,
					{ x: b.best, y: b.value(b.best), tone: "hot" },
					{ x: b.best, y: LL(b.best), tone: "good" },
				]),
			],
		});
		m = b.best;
	}
	return { title: "Climbing with a bound", steps };
}

// ---- Handwritten digits ----

type Picture = number[][];
/** First 2, 3 and 4 of scikit-learn's digits, pixels of 8 or more set to 1. */
const EXAMPLES: Picture[] = [
	[
		[0, 0, 0, 0, 1, 1, 0, 0],
		[0, 0, 0, 1, 1, 1, 0, 0],
		[0, 0, 1, 1, 1, 1, 0, 0],
		[0, 0, 0, 0, 1, 1, 0, 0],
		[0, 0, 1, 1, 1, 0, 0, 0],
		[0, 1, 1, 1, 0, 0, 0, 0],
		[0, 0, 1, 1, 1, 1, 0, 0],
		[0, 0, 0, 0, 1, 1, 1, 0],
	],
	[
		[0, 0, 0, 1, 1, 0, 0, 0],
		[0, 1, 1, 0, 1, 0, 0, 0],
		[0, 0, 0, 1, 1, 0, 0, 0],
		[0, 0, 0, 1, 1, 0, 0, 0],
		[0, 0, 0, 0, 1, 1, 0, 0],
		[0, 0, 0, 0, 0, 1, 1, 0],
		[0, 0, 1, 0, 0, 1, 1, 0],
		[0, 0, 0, 1, 1, 1, 0, 0],
	],
	[
		[0, 0, 0, 0, 1, 0, 0, 0],
		[0, 0, 0, 0, 1, 0, 0, 0],
		[0, 0, 0, 1, 0, 0, 0, 0],
		[0, 0, 0, 1, 0, 1, 1, 0],
		[0, 0, 1, 1, 0, 1, 0, 0],
		[0, 0, 1, 1, 1, 1, 0, 0],
		[0, 0, 0, 0, 1, 1, 0, 0],
		[0, 0, 0, 0, 1, 0, 0, 0],
	],
];
/** Means of a mixture of three Bernoulli distributions (best of 50 starts). */
const TEMPLATES: Picture[] = [
	[
		[0, 0, 0.78, 0.99, 0.52, 0.01, 0, 0],
		[0, 0.4, 0.99, 0.92, 0.87, 0.16, 0, 0],
		[0, 0.37, 0.6, 0.25, 0.96, 0.22, 0, 0],
		[0, 0.04, 0.1, 0.38, 0.93, 0.13, 0, 0],
		[0, 0, 0.06, 0.7, 0.69, 0.05, 0, 0],
		[0, 0, 0.32, 0.87, 0.4, 0.06, 0.03, 0],
		[0, 0.05, 0.86, 0.96, 0.86, 0.78, 0.45, 0],
		[0, 0.01, 0.81, 0.99, 0.94, 0.81, 0.49, 0.08],
	],
	[
		[0, 0, 0.55, 0.95, 0.99, 0.51, 0.02, 0],
		[0, 0.17, 0.87, 0.68, 0.81, 0.84, 0.11, 0],
		[0, 0.11, 0.27, 0.14, 0.76, 0.72, 0.02, 0],
		[0, 0.01, 0.05, 0.5, 0.9, 0.39, 0, 0],
		[0, 0, 0.06, 0.31, 0.86, 0.7, 0.08, 0],
		[0, 0.02, 0.1, 0.15, 0.35, 0.75, 0.36, 0],
		[0, 0.02, 0.45, 0.47, 0.61, 0.86, 0.34, 0],
		[0, 0, 0.57, 0.96, 0.95, 0.67, 0.14, 0.03],
	],
	[
		[0, 0, 0, 0.45, 0.84, 0.09, 0.01, 0.01],
		[0, 0, 0.16, 0.95, 0.57, 0.08, 0.08, 0.02],
		[0, 0.02, 0.74, 0.83, 0.27, 0.33, 0.22, 0.01],
		[0, 0.17, 0.96, 0.37, 0.46, 0.74, 0.47, 0],
		[0, 0.64, 0.98, 0.69, 0.89, 0.93, 0.35, 0],
		[0, 0.43, 0.76, 0.87, 0.97, 0.76, 0.02, 0],
		[0.01, 0.04, 0.18, 0.53, 0.95, 0.27, 0, 0],
		[0, 0, 0, 0.51, 0.85, 0.09, 0, 0],
	],
];
const SINGLE: Picture = [
	[0, 0, 0.43, 0.79, 0.82, 0.24, 0.01, 0],
	[0, 0.17, 0.66, 0.83, 0.74, 0.41, 0.07, 0.01],
	[0, 0.15, 0.51, 0.4, 0.65, 0.46, 0.08, 0],
	[0, 0.07, 0.36, 0.42, 0.76, 0.44, 0.16, 0],
	[0, 0.21, 0.37, 0.54, 0.83, 0.61, 0.15, 0],
	[0, 0.15, 0.37, 0.58, 0.57, 0.57, 0.16, 0],
	[0, 0.03, 0.47, 0.62, 0.79, 0.64, 0.26, 0],
	[0, 0, 0.44, 0.82, 0.91, 0.51, 0.18, 0.03],
];

const picture = (rows: Picture, note: string) => ({
	rows,
	cell: 13,
	note,
	label: note,
});
export const examplePanels = EXAMPLES.map((e, i) =>
	picture(e, `a ${["two", "three", "four"][i]}`),
);
export const templatePanels = [
	...TEMPLATES.map((t, i) => picture(t, `component ${i + 1}`)),
	picture(SINGLE, "one component only"),
];
