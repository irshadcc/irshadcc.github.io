// Figure data of the Ch. 16 post (continuous latent variables): the linear-Gaussian model on 60
// made-up points, its maximum-likelihood fit computed here, and plots of recorded results.
import type { PlotSpec } from "../charts/dataPlot";
import {
	codes,
	decoded,
	klPerDim,
	pathAverage,
	picture,
	scoreAverage,
} from "./chapter16Data";
import type { GraphSpec } from "./graphDraw";

export const linearGraph: GraphSpec = {
	w: 300,
	h: 180,
	nodes: [
		{ id: "z", label: "z_n", x: 130, y: 46 },
		{ id: "x", label: "x_n", x: 130, y: 122, kind: "observed" },
		{ id: "w", label: "w", x: 30, y: 122, kind: "param" },
		{ id: "mu", label: "μ", x: 245, y: 100, kind: "param" },
		{ id: "s", label: "σ²", x: 245, y: 145, kind: "param" },
	],
	edges: [
		{ from: "z", to: "x" },
		{ from: "w", to: "x" },
		{ from: "mu", to: "x" },
		{ from: "s", to: "x" },
	],
	plates: [{ x: 90, y: 14, w: 82, h: 154, label: "N" }],
};

// ---- Sixty points near a line ----

// biome-ignore format: a table of numbers
export const cloud: [number, number][] = [[2.41, 1.66], [-4.22, -1.74], [-0.19, -0.03], [-0.57, 0.01], [-1.54, -0.56], [-0.19, -0.42], [-2.39, -2.09], [-0.21, -0.6], [-0.74, -0.7], [4.84, 1.97], [1.01, 0.48], [-0.23, 0.17], [-0.28, -0.48], [-1.32, -0.85], [-1.03, -1.43], [-0.82, -0.44], [0.81, 0.62], [-0.86, -0.88], [1.43, 1.25], [0.0, -0.07], [-0.09, 0.14], [2.22, 1.56], [0.5, 0.49], [-0.8, -0.19], [-0.18, 0.87], [1.41, 1.03], [2.09, 1.41], [-0.65, -0.0], [-1.28, 0.27], [1.93, 0.28], [-1.72, -1.03], [-0.42, 0.02], [2.14, 0.63], [1.18, 0.53], [0.84, 0.37], [1.55, 0.11], [-4.32, -2.59], [2.13, 1.08], [-1.56, -0.95], [-2.31, -1.62], [0.04, 0.41], [2.04, 0.46], [-0.89, -0.82], [-2.15, -0.65], [0.38, 0.02], [0.05, 0.0], [2.16, 0.51], [0.94, 0.64], [-0.02, -0.04], [1.34, 0.76], [0.03, -0.33], [-1.45, -0.42], [1.13, 1.15], [0.04, 0.81], [-0.52, -0.12], [-0.84, -0.19], [0.76, 0.25], [-3.1, -2.11], [0.98, 0.87], [0.52, 1.26]];

export function fitLine(points: [number, number][]) {
	const n = points.length;
	const mean = [0, 1].map((i) => points.reduce((s, p) => s + p[i], 0) / n);
	const cov = (i: number, j: number) =>
		points.reduce((s, p) => s + (p[i] - mean[i]) * (p[j] - mean[j]), 0) / n;
	const [a, b, c] = [cov(0, 0), cov(0, 1), cov(1, 1)];
	const root = Math.hypot((a - c) / 2, b);
	const large = (a + c) / 2 + root;
	const small = (a + c) / 2 - root;
	const len = Math.hypot(b, large - a);
	const u = [b / len, (large - a) / len];
	/** Share of the way from the mean to the foot point that the posterior mean goes. */
	const shrink = (large - small) / large;
	return { mean, large, small, u, shrink };
}

const fit = fitLine(cloud);
const along = (t: number): [number, number] => [
	fit.mean[0] + t * fit.u[0],
	fit.mean[1] + t * fit.u[1],
];
export const cloudPlot: PlotSpec = {
	height: 320,
	x: { min: -5, max: 6, ticks: [-4, -2, 0, 2, 4, 6], label: "x₁" },
	y: { min: -3, max: 3, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "x₂" },
	series: [
		{ name: "data", tone: "muted", points: cloud, line: false, dots: true },
		{ name: "fitted line μ + wz", tone: 1, points: [along(-5), along(6)] },
		{
			name: "z = −2, −1, 0, 1, 2",
			tone: 2,
			line: false,
			dots: true,
			points: [-2, -1, 0, 1, 2].map((z) =>
				along(z * Math.sqrt(fit.large - fit.small)),
			),
		},
	],
};

// ---- EM for probabilistic PCA with one hidden number ----

/** Average log likelihood per point before and after each round of EM, and the last parameters. */
export function emTrace(
	points: [number, number][],
	rounds: number,
	start: [number, number] = [0, 1],
) {
	const n = points.length;
	const mean = [0, 1].map((i) => points.reduce((s, p) => s + p[i], 0) / n);
	const d = points.map((p) => [p[0] - mean[0], p[1] - mean[1]]);
	const total = d.reduce((s, [a, b]) => s + a * a + b * b, 0);
	let w: [number, number] = start;
	let s2 = 1;
	const score = () => {
		// C = w wT + s2 I has the eigenvalues m = |w|^2 + s2 (along w) and s2.
		const m = w[0] ** 2 + w[1] ** 2 + s2;
		const proj = d.reduce((s, [a, b]) => s + (a * w[0] + b * w[1]) ** 2, 0);
		const quad = (total - proj / m) / s2 / n;
		return -0.5 * (2 * Math.log(2 * Math.PI) + Math.log(m * s2) + quad);
	};
	const trace: [number, number][] = [[0, score()]];
	for (let k = 1; k <= rounds; k++) {
		const m = w[0] ** 2 + w[1] ** 2 + s2;
		const z = d.map(([a, b]) => (a * w[0] + b * w[1]) / m);
		const zz = (n * s2) / m + z.reduce((s, v) => s + v * v, 0);
		const dz = [0, 1].map((i) => d.reduce((s, p, j) => s + p[i] * z[j], 0));
		w = [dz[0] / zz, dz[1] / zz];
		s2 =
			(total -
				2 * (w[0] * dz[0] + w[1] * dz[1]) +
				zz * (w[0] ** 2 + w[1] ** 2)) /
			(2 * n);
		trace.push([k, score()]);
	}
	return { trace, w, s2 };
}

const emBest =
	-0.5 *
	(2 * Math.log(2 * Math.PI) + Math.log(fit.large) + Math.log(fit.small) + 2);

export const emPlot: PlotSpec = {
	height: 260,
	x: { min: 0, max: 20, ticks: [0, 5, 10, 15, 20], label: "round of EM" },
	y: {
		min: -3.8,
		max: -2.2,
		ticks: [-3.8, -3.4, -3, -2.6, -2.2],
		label: "log likelihood per point",
	},
	series: [
		{
			name: "EM",
			tone: 1,
			points: emTrace(cloud, 20).trace,
			dots: true,
		},
	],
	refs: [{ y: emBest, text: "exact maximum" }],
};

// ---- Two gradient estimates ----

export const averagePlot: PlotSpec = {
	x: {
		min: 1,
		max: 15000,
		log: true,
		ticks: [1, 10, 100, 1000, 10000],
		label: "number of samples",
		short: "samples",
	},
	y: { min: -1, max: 4, ticks: [-1, 0, 1, 2, 3, 4], label: "average so far" },
	series: [
		{ name: "reparameterization", tone: 1, points: pathAverage },
		{ name: "score function", tone: 2, points: scoreAverage },
	],
	refs: [{ y: 2, text: "exact" }],
};

// ---- The digit model ----

export const codesPlot: PlotSpec = {
	height: 400,
	x: { min: -3, max: 3, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "z₁" },
	y: { min: -3, max: 3, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "z₂" },
	series: [
		{
			name: "other digits",
			tone: "muted",
			points: codes.other,
			line: false,
			dots: true,
		},
		{ name: "zeros", tone: 1, points: codes.zero, line: false, dots: true },
		{ name: "fours", tone: 2, points: codes.four, line: false, dots: true },
		{ name: "sixes", tone: 3, points: codes.six, line: false, dots: true },
	],
};

export const usagePlot: PlotSpec = {
	height: 220,
	x: {
		min: 0.5,
		max: 16.5,
		ticks: [1, 4, 8, 12, 16],
		label: "latent dimension, sorted",
		short: "dimension",
	},
	y: { min: 0, max: 1.5, ticks: [0, 0.5, 1, 1.5], label: "KL (nats)" },
	series: [
		{
			name: "KL from the prior",
			points: klPerDim.map((v, i) => [i + 1, v]),
			dots: true,
		},
	],
};

export const picturePanels = [
	{ rows: picture, label: "A handwritten three", note: "test picture" },
	{ rows: decoded, label: "Its reconstruction", note: "decoded from its code" },
];
