// Figure data of the appendix B post (calculus of variations): competing curves, a curve as a
// short list of numbers, −ln p of two densities, and a wiggly target with a price on its slope.
import type { PlotSpec } from "../charts/dataPlot";
import { bestCurve, discreteBest } from "./variations";

const sample = (
	f: (x: number) => number,
	lo = 0,
	hi = 1,
	n = 120,
): [number, number][] =>
	Array.from({ length: n + 1 }, (_, i) => {
		const x = lo + ((hi - lo) * i) / n;
		return [x, f(x)];
	});

const unit = { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
const best = (x: number) => bestCurve("energy", x);

/** Three curves with the same ends, and the best one. */
export const rivalsPlot: PlotSpec = {
	x: { ...unit, label: "x" },
	y: { ...unit, label: "y" },
	series: [
		{ name: "y = x, F = 1.3333", points: sample((x) => x), tone: 2 },
		{ name: "y = x², F = 1.5333", points: sample((x) => x * x), tone: 3 },
		{
			name: "y = sinh x / sinh 1, F = 1.3130",
			points: sample(best),
			tone: 1,
		},
	],
};

/** The worked example: three free numbers against the exact solution. */
export const gridPlot: PlotSpec = {
	x: { ...unit, label: "x" },
	y: { ...unit, label: "y" },
	series: [
		{ name: "exact solution", points: sample(best), tone: 1 },
		{
			name: "best five numbers",
			points: discreteBest(4).map((v, i) => [i / 4, v]),
			tone: 2,
			dots: true,
			dashed: true,
		},
	],
};

const gauss = (x: number) => 0.5 * x * x + 0.5 * Math.log(2 * Math.PI);
const laplace = (x: number) => Math.SQRT2 * Math.abs(x) + 0.5 * Math.log(2);

/** −ln p for two densities with mean 0 and variance 1. */
export const surprisePlot: PlotSpec = {
	x: { min: -3, max: 3, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "x" },
	y: { min: 0, max: 6, ticks: [0, 2, 4, 6], label: "−ln p(x)" },
	series: [
		{ name: "Gaussian", points: sample(gauss, -3, 3), tone: 1 },
		{ name: "Laplace", points: sample(laplace, -3, 3), tone: 2 },
	],
};

/** Price λ on the squared slope, and the two parts of the target. */
export const WIGGLE = { lambda: 0.01, slow: 1, fast: 6, size: 0.4 };
const { lambda, slow, fast, size } = WIGGLE;
/** What is left of sin kπx. */
export const kept = (k: number) => 1 / (1 + lambda * (k * Math.PI) ** 2);

export const wigglePlot: PlotSpec = {
	x: { ...unit, label: "x" },
	y: { min: -0.5, max: 1.5, ticks: [-0.5, 0, 0.5, 1, 1.5] },
	series: [
		{
			name: "target t(x)",
			points: sample(
				(x) =>
					Math.sin(slow * Math.PI * x) + size * Math.sin(fast * Math.PI * x),
				0,
				1,
				240,
			),
			tone: "muted",
		},
		{
			name: "best y(x), λ = 0.01",
			points: sample(
				(x) =>
					kept(slow) * Math.sin(slow * Math.PI * x) +
					size * kept(fast) * Math.sin(fast * Math.PI * x),
				0,
				1,
				240,
			),
			tone: 1,
		},
	],
};
