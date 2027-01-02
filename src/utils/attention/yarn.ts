// Rotary frequencies, position interpolation (PI) and YaRN (arXiv 2309.00071). The ramp follows
// the released code, which is linear in the pair index i between rounded ends; `paperRamp` is the
// paper's equation 11, linear in the number of turns. Checked against jquesnelle/yarn, Hugging
// Face transformers and DeepSeek-V3.2's model.py.
import type { PlotSpec } from "../charts/dataPlot";

export interface Rope {
	/** Rotated numbers per head; d / 2 pairs. */
	d: number;
	base: number;
	/** Context length seen in pre-training. */
	trained: number;
	/** How many times longer the new context is. */
	scale: number;
	/** Pairs with more turns than this are left alone. */
	fast: number;
	/** Pairs with fewer turns than this are fully stretched. */
	slow: number;
}

/** DeepSeek-V3.2's rope_scaling. */
export const V32: Rope = {
	d: 64,
	base: 10000,
	trained: 4096,
	scale: 40,
	fast: 32,
	slow: 1,
};

export type Method = "none" | "pi" | "yarn";

export const pairs = (r: Rope) => Array.from({ length: r.d / 2 }, (_, i) => i);
/** Angle per token of pair i, in radians. */
export const theta = (r: Rope, i: number) => r.base ** ((-2 * i) / r.d);
export const wavelength = (angle: number) => (2 * Math.PI) / angle;
/** Full turns pair i makes over the trained context. */
export const turns = (r: Rope, i: number) =>
	(r.trained * theta(r, i)) / (2 * Math.PI);
/** The (fractional) pair that makes a given number of turns. */
export const pairWithTurns = (r: Rope, t: number) =>
	(r.d * Math.log(r.trained / (2 * Math.PI * t))) / (2 * Math.log(r.base));

/** First and last pair of the ramp, rounded outwards and clamped as in the released code. */
export function rampEnds(r: Rope): [number, number] {
	const low = Math.max(Math.floor(pairWithTurns(r, r.fast)), 0);
	const high = Math.min(Math.ceil(pairWithTurns(r, r.slow)), r.d - 1);
	return [low, high === low ? high + 0.001 : high];
}

const clamp = (v: number) => Math.min(1, Math.max(0, v));
/** Share of the original speed that pair i keeps: 1 = untouched, 0 = fully stretched. */
export function keep(r: Rope, i: number): number {
	const [low, high] = rampEnds(r);
	return 1 - clamp((i - low) / (high - low));
}
export const paperRamp = (r: Rope, i: number) =>
	clamp((turns(r, i) - r.slow) / (r.fast - r.slow));

/** Angle per token after the change. */
export function angle(r: Rope, method: Method, i: number): number {
	const t = theta(r, i);
	if (method === "none") return t;
	if (method === "pi") return t / r.scale;
	const g = keep(r, i);
	return ((1 - g) * t) / r.scale + g * t;
}

/** Factor on q and on k (equation 15); attention scores grow by its square. */
export const magnitude = (scale: number) =>
	scale <= 1 ? 1 : 0.1 * Math.log(scale) + 1;

/** Mean cosine over all pairs for two tokens `gap` apart: 1 means "looks like the same place". */
export const closeness = (r: Rope, method: Method, gap: number) =>
	pairs(r).reduce((s, i) => s + Math.cos(gap * angle(r, method, i)), 0) /
	(r.d / 2);

const named: [Method, string, 1 | 2 | 3][] = [
	["none", "unchanged", 2],
	["pi", "position interpolation", 3],
	["yarn", "YaRN", 1],
];

export const wavelengthPlot: PlotSpec = {
	x: { min: 0, max: 31, ticks: [0, 5, 10, 15, 20, 25, 31], label: "pair i" },
	y: {
		min: 5,
		max: 3e6,
		log: true,
		ticks: [10, 100, 1000, 10000, 100000, 1000000],
		label: "tokens per full turn",
	},
	series: named.map(([m, name, tone]) => ({
		name,
		tone,
		dots: m === "yarn",
		dashed: m === "pi",
		points: pairs(V32).map((i): [number, number] => [
			i,
			wavelength(angle(V32, m, i)),
		]),
	})),
	refs: [{ y: V32.trained, text: "trained: 4,096 tokens" }],
	height: 320,
};

export const closenessPlot: PlotSpec = {
	x: { min: 0, max: 32, ticks: [0, 8, 16, 24, 32], label: "tokens apart" },
	y: { min: 0.4, max: 1, ticks: [0.4, 0.6, 0.8, 1], label: "mean cosine" },
	series: named.map(([m, name, tone]) => ({
		name,
		tone,
		dashed: m === "none",
		points: Array.from({ length: 33 }, (_, gap): [number, number] => [
			gap,
			closeness(V32, m, gap),
		]),
	})),
};
